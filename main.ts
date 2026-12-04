// Nonogram solver for make.fun nonogram-solver-01.
//
// Why this design: the generator plants random grids at density ~0.5-0.66, so line clues
// have large slack and exact line solving alone forces almost no cells on the big puzzles.
// The solver is a ladder of stages over one exact core:
//   1. Exact per-line DP over the block automaton (bit-parallel forward/backward pass)
//      giving forced cells and contradiction detection, driven by a propagation queue.
//      Weighted/min-cost variants of the same DP provide belief marginals and exact
//      flip pricing for local search.
//   2. Belief-propagation decimation with probing and backtracking: BP marginals guide
//      batch fixings of polarized cells; contradictions flip batch cells on a stack.
//   3. Reinforced BP (external field toward current beliefs) producing low-cost grids,
//      finished by belief decimation + exact search, local search, and large-neighborhood
//      repair.
//   4. A CDCL solver (1UIP learning over line-propagation reasons, watched nogoods, LBD
//      clause deletion, Luby restarts, belief-guided decisions, line-completion
//      branching) and an LNS-CDCL variant that freezes confident cells and releases
//      conflict cores on UNSAT.
//   5. Exact DFS with probing and fewest-completions branching for small puzzles and as
//      the final fallback.
// Budgets are deterministic work counters with hard per-stage caps; the wall clock is
// never read and randomness comes from a PRNG seeded by the puzzle text, so two runs
// produce byte-identical output. See REPORT.md for measured results.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const U = 0, F = 1, E = 2;
const ENUM_CAP = 64;
const PROBE_CAP = 40;
const ENDGAME_U = 80;
const ENDGAME_BUDGET = 30000000;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols, text };
}

// ---- deterministic PRNG (mulberry32) seeded from the puzzle text ----
function fnv(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return h >>> 0;
}
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));
const logit = (p) => { p = Math.min(1 - 1e-9, Math.max(1e-9, p)); return Math.log(p / (1 - p)); };
const clampMsg = (x) => Math.max(-25, Math.min(25, x));

// ---- line automaton ----
// States: (j, r) for block j with r cells of it placed (r = 0..b[j]), laid out consecutively,
// plus a final state. Consecutive layout makes both transitions single bit shifts:
//   fill:  (j,r) -> (j,r+1)            = <<1 masked to states with r < b[j]
//   empty: (j,0) -> (j,0), (j,b[j]) -> (j+1,0) or final, final -> final
function buildLine(clue, n, base, stride) {
  const k = clue.length;
  const off = new Int32Array(k);
  let S = 1;
  for (let j = 0; j < k; j++) { off[j] = S - 1; S += clue[j] + 1; }
  const FIN = S - 1;
  const emptyNext = new Int16Array(S).fill(-1);
  const fillNext = new Int16Array(S).fill(-1);
  const accept = new Uint8Array(S);
  accept[FIN] = 1;
  emptyNext[FIN] = FIN;
  let fillSrc = 0n, zeroRun = 0n, blockEnd = 0n, acceptMask = 1n << BigInt(FIN);
  const finBit = 1n << BigInt(FIN);
  for (let j = 0; j < k; j++) {
    const o = off[j], b = clue[j];
    emptyNext[o] = o;
    emptyNext[o + b] = j + 1 < k ? off[j + 1] : FIN;
    for (let r = 0; r < b; r++) { fillNext[o + r] = o + r + 1; fillSrc |= 1n << BigInt(o + r); }
    zeroRun |= 1n << BigInt(o);
    blockEnd |= 1n << BigInt(o + b);
    if (j === k - 1) { accept[o + b] = 1; acceptMask |= 1n << BigInt(o + b); }
  }
  const revEmpty = Array.from({ length: S }, () => []);
  const revFill = Array.from({ length: S }, () => []);
  for (let s = 0; s < S; s++) {
    if (emptyNext[s] >= 0) revEmpty[emptyNext[s]].push(s);
    if (fillNext[s] >= 0) revFill[fillNext[s]].push(s);
  }
  // Word-level (4 x Uint32) versions of the bit masks for the fast line solver.
  const toWords = (mask) => {
    const w = new Uint32Array(4);
    for (let s = 0; s < S; s++) if (((mask >> BigInt(s)) & 1n) === 1n) w[s >> 5] |= 1 << (s & 31);
    return w;
  };
  const mFS = toWords(fillSrc), mZR = toWords(zeroRun | finBit), mBE = toWords(blockEnd), mACC = toWords(acceptMask);
  // Static active-state lists per position, in the exact discovery order the
  // dynamic DP passes produce when every transition is allowed. The weighted
  // marginals DP on an all-unknown line and the min-cost DP (which always
  // explores both transitions) traverse exactly these lists, so they can skip
  // the stamp bookkeeping while preserving accumulation order bit for bit.
  const fwdLists = [[0]];
  {
    const seen = new Uint8Array(S);
    for (let i = 0; i < n; i++) {
      const next = [];
      for (const s of fwdLists[i]) {
        const e = emptyNext[s];
        if (e >= 0 && !seen[e]) { seen[e] = 1; next.push(e); }
        const f = fillNext[s];
        if (f >= 0 && !seen[f]) { seen[f] = 1; next.push(f); }
      }
      for (const s of next) seen[s] = 0;
      fwdLists.push(next);
    }
  }
  const bwdLists = new Array(n + 1);
  {
    const seen = new Uint8Array(S);
    const last = [];
    for (let s = 0; s < S; s++) if (accept[s]) last.push(s);
    bwdLists[n] = last;
    for (let i = n - 1; i >= 0; i--) {
      const next = [];
      for (const t of bwdLists[i + 1]) {
        for (const s of revEmpty[t]) if (!seen[s]) { seen[s] = 1; next.push(s); }
        for (const s of revFill[t]) if (!seen[s]) { seen[s] = 1; next.push(s); }
      }
      for (const s of next) seen[s] = 0;
      bwdLists[i] = next;
    }
  }
  const flatten = (lists) => {
    const off = new Int32Array(n + 2);
    let tot = 0;
    for (let i = 0; i <= n; i++) { off[i] = tot; tot += lists[i].length; }
    off[n + 1] = tot;
    const flat = new Int16Array(tot);
    for (let i = 0; i <= n; i++) flat.set(lists[i], off[i]);
    return { off, flat };
  };
  const fwdA = flatten(fwdLists), bwdA = flatten(bwdLists);
  const viable = new Uint8Array((n + 1) * S);
  for (let i = 0; i <= n; i++) for (const s of bwdLists[i]) viable[i * S + s] = 1;
  // Transposed forward transitions: for transition i -> i+1 and target state
  // t, the predecessor states in fwdLists[i] order (kind 0 = empty step,
  // 1 = fill step). Lets the forward DP passes compute each target directly
  // while adding contributions in the same order the scatter form would.
  const predOff = new Int32Array(n * S + 1);
  const predCnt = new Int32Array(n * S);
  const predListArr = [];
  const predKindArr = [];
  {
    let off = 0;
    for (let i = 0; i < n; i++) {
      const byTarget = new Map();
      for (const s of fwdLists[i]) {
        const e = emptyNext[s];
        if (e >= 0) { if (!byTarget.has(e)) byTarget.set(e, []); byTarget.get(e).push(s * 2); }
        const f = fillNext[s];
        if (f >= 0) { if (!byTarget.has(f)) byTarget.set(f, []); byTarget.get(f).push(s * 2 + 1); }
      }
      for (let t = 0; t < S; t++) {
        predOff[i * S + t] = off;
        const lst = byTarget.get(t);
        if (lst) {
          predCnt[i * S + t] = lst.length;
          for (const v of lst) { predListArr.push(v >> 1); predKindArr.push(v & 1); off++; }
        }
      }
    }
    predOff[n * S] = off;
  }
  const predList = Int16Array.from(predListArr);
  const predKind = Uint8Array.from(predKindArr);
  return {
    n, S, base, stride, emptyNext, fillNext, accept, revEmpty, revFill,
    fillSrc, zeroRun, blockEnd, acceptMask, finBit,
    zeroRunOrFin: zeroRun | finBit,
    mFS, mZR, mBE, mACC,
    fwdOff: fwdA.off, fwdList: fwdA.flat, bwdOff: bwdA.off, bwdList: bwdA.flat, viable,
    predOff, predCnt, predList, predKind,
    costSolve: n * 16, costCount: n * S,
    cells: new Int8Array(n),
    fwdW: new Uint32Array((n + 1) * 4), bwdW: new Uint32Array((n + 1) * 4),
    fc: new Float64Array((n + 1) * S), bc: new Float64Array((n + 1) * S),
    fMin: new Float64Array((n + 1) * S), bMin: new Float64Array((n + 1) * S), lineCost: 0,
    gen: 0, fGen: new Int32Array((n + 1) * S), bGen: new Int32Array((n + 1) * S),
    dpBuf: new Float64Array((n + 1) * S), choiceBuf: new Int8Array((n + 1) * S),
    cF: new Float64Array(n), cE: new Float64Array(n), valsBuf: new Int8Array(n),
    actA: new Int16Array(S), actB: new Int16Array(S), stamp: new Int32Array(S), stampVal: 0,
    actBuf: new Int16Array((n + 1) * S), actOff: new Int32Array(n + 2),
    marg: new Float64Array(n), wF: new Float64Array(n),
    forcedPos: new Int32Array(n), forcedVal: new Int8Array(n),
    tmpCells: new Int8Array(n),
  };
}

// Exact line solve (bit-parallel): newly forced cells into forcedPos/forcedVal.
// Returns count, or -1 on contradiction.
function lineSolve(L, grid) {
  const { n, base, stride, cells } = L;
  let fixed = 0;
  for (let i = 0; i < n; i++) { const v = grid[base + i * stride]; cells[i] = v; if (v !== U) fixed++; }
  if (fixed === 0) {
    const fc = L.emptyForcedCount;
    for (let j = 0; j < fc; j++) { L.forcedPos[j] = L.emptyForcedPos[j]; L.forcedVal[j] = L.emptyForcedVal[j]; }
    return fc;
  }
  return lineSolveCells(L, cells);
}

// Word-parallel exact line solve: same automaton transitions as a BigInt
// bit-parallel pass, carried in 4 Uint32 words (S <= 106 states). Boolean
// ops are exact, so forced sets and contradictions are identical.
function lineSolveCells(L, cells) {
  const { n, fwdW, bwdW, mFS, mZR, mBE, mACC } = L;
  const fs0 = mFS[0], fs1 = mFS[1], fs2 = mFS[2], fs3 = mFS[3];
  const zr0 = mZR[0], zr1 = mZR[1], zr2 = mZR[2], zr3 = mZR[3];
  const be0 = mBE[0], be1 = mBE[1], be2 = mBE[2], be3 = mBE[3];
  fwdW[0] = 1; fwdW[1] = 0; fwdW[2] = 0; fwdW[3] = 0;
  for (let i = 0; i < n; i++) {
    const cv = cells[i], o = i * 4;
    const c0 = fwdW[o], c1 = fwdW[o + 1], c2 = fwdW[o + 2], c3 = fwdW[o + 3];
    let n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    if (cv !== F) {
      const b0 = c0 & be0, b1 = c1 & be1, b2 = c2 & be2, b3 = c3 & be3;
      n0 = (c0 & zr0) | (b0 << 1);
      n1 = (c1 & zr1) | (b1 << 1) | (b0 >>> 31);
      n2 = (c2 & zr2) | (b2 << 1) | (b1 >>> 31);
      n3 = (c3 & zr3) | (b3 << 1) | (b2 >>> 31);
    }
    if (cv !== E) {
      const d0 = c0 & fs0, d1 = c1 & fs1, d2 = c2 & fs2, d3 = c3 & fs3;
      n0 |= d0 << 1;
      n1 |= (d1 << 1) | (d0 >>> 31);
      n2 |= (d2 << 1) | (d1 >>> 31);
      n3 |= (d3 << 1) | (d2 >>> 31);
    }
    if ((n0 | n1 | n2 | n3) === 0) return -1;
    fwdW[o + 4] = n0; fwdW[o + 5] = n1; fwdW[o + 6] = n2; fwdW[o + 7] = n3;
  }
  const no = n * 4;
  if (((fwdW[no] & mACC[0]) | (fwdW[no + 1] & mACC[1]) | (fwdW[no + 2] & mACC[2]) | (fwdW[no + 3] & mACC[3])) === 0) return -1;
  bwdW[no] = mACC[0]; bwdW[no + 1] = mACC[1]; bwdW[no + 2] = mACC[2]; bwdW[no + 3] = mACC[3];
  for (let i = n - 1; i >= 0; i--) {
    const cv = cells[i], o = i * 4;
    const t0 = bwdW[o + 4], t1 = bwdW[o + 5], t2 = bwdW[o + 6], t3 = bwdW[o + 7];
    let c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    if (cv !== F) {
      const a0 = t0 & zr0, a1 = t1 & zr1, a2 = t2 & zr2, a3 = t3 & zr3;
      c0 = a0 | (((a0 >>> 1) | (a1 << 31)) & be0);
      c1 = a1 | (((a1 >>> 1) | (a2 << 31)) & be1);
      c2 = a2 | (((a2 >>> 1) | (a3 << 31)) & be2);
      c3 = a3 | ((a3 >>> 1) & be3);
    }
    if (cv !== E) {
      c0 |= ((t0 >>> 1) | (t1 << 31)) & fs0;
      c1 |= ((t1 >>> 1) | (t2 << 31)) & fs1;
      c2 |= ((t2 >>> 1) | (t3 << 31)) & fs2;
      c3 |= (t3 >>> 1) & fs3;
    }
    bwdW[o] = c0; bwdW[o + 1] = c1; bwdW[o + 2] = c2; bwdW[o + 3] = c3;
  }
  let fc = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== U) continue;
    const o = i * 4;
    const f0 = fwdW[o], f1 = fwdW[o + 1], f2 = fwdW[o + 2], f3 = fwdW[o + 3];
    const t0 = bwdW[o + 4], t1 = bwdW[o + 5], t2 = bwdW[o + 6], t3 = bwdW[o + 7];
    const canF = ((f0 & (((t0 >>> 1) | (t1 << 31)) & fs0)) | (f1 & (((t1 >>> 1) | (t2 << 31)) & fs1)) | (f2 & (((t2 >>> 1) | (t3 << 31)) & fs2)) | (f3 & ((t3 >>> 1) & fs3))) !== 0;
    const a0 = t0 & zr0, a1 = t1 & zr1, a2 = t2 & zr2, a3 = t3 & zr3;
    const canE = ((f0 & (a0 | (((a0 >>> 1) | (a1 << 31)) & be0))) | (f1 & (a1 | (((a1 >>> 1) | (a2 << 31)) & be1))) | (f2 & (a2 | (((a2 >>> 1) | (a3 << 31)) & be2))) | (f3 & (a3 | ((a3 >>> 1) & be3)))) !== 0;
    if (canF && !canE) { L.forcedPos[fc] = i; L.forcedVal[fc] = F; fc++; }
    else if (canE && !canF) { L.forcedPos[fc] = i; L.forcedVal[fc] = E; fc++; }
    else if (!canF && !canE) return -1;
  }
  return fc;
}

// Number of completions of a line given fixed cells, with early exit above cap.
// Requires lineSolveCells to have run (fwdW/bwdW valid); counts only viable paths,
// so the running total lower-bounds the final count and can stop once above cap.
function lineCountCompletions(L, cells, cap) {
  const { n, S, emptyNext, fillNext, bwdW, fc } = L;
  fc.fill(0, 0, S);
  fc[0] = 1;
  let act = L.actA, nxt = L.actB;
  act[0] = 0;
  let actN = 1;
  for (let i = 0; i < n; i++) {
    const b0 = i * S, b1 = (i + 1) * S, cv = cells[i];
    const wo = (i + 1) * 4;
    const w0 = bwdW[wo], w1 = bwdW[wo + 1], w2 = bwdW[wo + 2], w3 = bwdW[wo + 3];
    let nxtN = 0;
    let sum = 0;
    for (let ai = 0; ai < actN; ai++) {
      const s = act[ai];
      const v = fc[b0 + s];
      if (cv !== F) {
        const e = emptyNext[s];
        if (e >= 0 && (((e < 32 ? w0 : e < 64 ? w1 : e < 96 ? w2 : w3) >>> (e & 31)) & 1) === 1) {
          if (fc[b1 + e] === 0) nxt[nxtN++] = e;
          fc[b1 + e] += v; sum += v;
        }
      }
      if (cv !== E) {
        const f = fillNext[s];
        if (f >= 0 && (((f < 32 ? w0 : f < 64 ? w1 : f < 96 ? w2 : w3) >>> (f & 31)) & 1) === 1) {
          if (fc[b1 + f] === 0) nxt[nxtN++] = f;
          fc[b1 + f] += v; sum += v;
        }
      }
    }
    if (sum > cap) return sum;
    if (!nxtN) return 0;
    const tmp = act; act = nxt; nxt = tmp; actN = nxtN;
  }
  let total = 0;
  const nb = n * S;
  for (let ai = 0; ai < actN; ai++) { const s = act[ai]; if (L.accept[s]) total += fc[nb + s]; }
  return total;
}

// Enumerate up to maxK completions (arrays of cell values) of a line, preferring
// phase agreement. Requires lineSolveCells to have run (fwdW/bwdW valid, feasible).
function enumerateCompletions(L, cells, maxK, phaseAt) {
  const { n, emptyNext, fillNext, bwdW } = L;
  const out = [];
  const cur = new Int8Array(n);
  const dfs = (pos, s) => {
    if (out.length >= maxK) return;
    if (pos === n) { out.push(Int8Array.from(cur)); return; }
    const cv = cells[pos];
    const wo = (pos + 1) * 4;
    const w0 = bwdW[wo], w1 = bwdW[wo + 1], w2 = bwdW[wo + 2], w3 = bwdW[wo + 3];
    const viable = (s2) => (((s2 < 32 ? w0 : s2 < 64 ? w1 : s2 < 96 ? w2 : w3) >>> (s2 & 31)) & 1) === 1;
    if (cv !== U) {
      const s2 = cv === F ? fillNext[s] : emptyNext[s];
      if (s2 >= 0 && viable(s2)) { cur[pos] = cv; dfs(pos + 1, s2); }
      return;
    }
    const first = phaseAt(pos) === F ? F : E;
    const second = first === F ? E : F;
    let s2 = first === F ? fillNext[s] : emptyNext[s];
    if (s2 >= 0 && viable(s2)) { cur[pos] = first; dfs(pos + 1, s2); if (out.length >= maxK) return; }
    s2 = second === F ? fillNext[s] : emptyNext[s];
    if (s2 >= 0 && viable(s2)) { cur[pos] = second; dfs(pos + 1, s2); }
  };
  dfs(0, 0);
  return out;
}

// Weighted marginals under incoming weights L.wF (P(filled) per cell; known cells override).
// Fills L.marg with posterior P(filled) per cell. Returns total weight (0 = infeasible).
function lineWeightedMarginals(L, grid) {
  const { n, S, base, stride, emptyNext, fillNext, accept, fc, bc, marg, wF, fGen, bGen, actA, actB, stamp } = L;
  // Fast path for a line with no fixed cells (the RBP / root-belief case):
  // traverse the precomputed static active lists. The lists replicate the
  // dynamic discovery order, so every floating-point accumulation happens in
  // the same order as the general path below and results are identical.
  {
    let hasFixed = false;
    for (let i = 0; i < n; i++) if (grid[base + i * stride] !== U) { hasFixed = true; break; }
    if (!hasFixed) {
      const gen = ++L.gen;
      const { fwdOff, fwdList, bwdOff, bwdList, predOff, predCnt, predList, predKind } = L;
      fc[0] = 1; fGen[0] = gen;
      for (let i = 0; i < n; i++) {
        const b0 = i * S, b1 = (i + 1) * S, w = wF[i], wm = 1 - w;
        const po = i * S;
        for (let ai = fwdOff[i + 1]; ai < fwdOff[i + 2]; ai++) {
          const t = fwdList[ai];
          let sum = 0;
          const p0 = predOff[po + t], pc = predCnt[po + t];
          for (let pi = 0; pi < pc; pi++) sum += fc[b0 + predList[p0 + pi]] * (predKind[p0 + pi] ? w : wm);
          fc[b1 + t] = sum;
          fGen[b1 + t] = gen;
        }
      }
      const nb = n * S;
      bc.fill(0, nb, nb + S);
      for (let ai = bwdOff[n]; ai < bwdOff[n + 1]; ai++) { const s = bwdList[ai]; bc[nb + s] = 1; bGen[nb + s] = gen; }
      // Backward pass; the marginal numerator for cell i is accumulated in
      // the same iteration (fc[i] and bc[i+1] are both ready), in the same
      // order as a separate marginal loop would use. Numerators go to a
      // scratch buffer first: on total <= 0 the original code returns 0
      // without touching marg, and callers may read the stale marg.
      const fsumBuf = L.dpBuf;
      for (let i = n - 1; i >= 0; i--) {
        const b0 = i * S, b1 = (i + 1) * S, w = wF[i], wm = 1 - w;
        let fsum = 0;
        for (let ai = fwdOff[i]; ai < fwdOff[i + 1]; ai++) {
          const s = fwdList[ai];
          const f = fillNext[s];
          if (f >= 0 && bGen[b1 + f] === gen) fsum += fc[b0 + s] * w * bc[b1 + f];
        }
        fsumBuf[i] = fsum;
        bc.fill(0, b0, b0 + S);
        for (let ai = bwdOff[i]; ai < bwdOff[i + 1]; ai++) {
          const s = bwdList[ai];
          const e = emptyNext[s], f = fillNext[s];
          bc[b0 + s] = (e >= 0 ? wm * bc[b1 + e] : 0) + (f >= 0 ? w * bc[b1 + f] : 0);
          bGen[b0 + s] = gen;
        }
      }
      const total = bGen[0] === gen ? bc[0] : 0;
      if (total <= 0) return 0;
      for (let i = 0; i < n; i++) marg[i] = fsumBuf[i] / total;
      return total;
    }
  }
  const gen = ++L.gen;
  // forward weighted counts over active states
  fc[0] = 1; fGen[0] = gen;
  let act = actA, nxt = actB, actN = 1;
  act[0] = 0;
  const actBuf = L.actBuf, actOff = L.actOff;
  actOff[0] = 0;
  actBuf[0] = 0;
  actOff[1] = 1;
  for (let i = 0; i < n; i++) {
    const b0 = i * S, b1 = (i + 1) * S, cv = grid[base + i * stride];
    const w = cv === F ? 1 : cv === E ? 0 : wF[i];
    let nxtN = 0;
    L.stampVal++;
    for (let ai = 0; ai < actN; ai++) {
      const s = act[ai];
      const v = fc[b0 + s];
      if (w < 1) { const e = emptyNext[s]; if (e >= 0) { if (stamp[e] !== L.stampVal) { stamp[e] = L.stampVal; nxt[nxtN++] = e; fc[b1 + e] = 0; fGen[b1 + e] = gen; } fc[b1 + e] += v * (1 - w); } }
      if (w > 0) { const f = fillNext[s]; if (f >= 0) { if (stamp[f] !== L.stampVal) { stamp[f] = L.stampVal; nxt[nxtN++] = f; fc[b1 + f] = 0; fGen[b1 + f] = gen; } fc[b1 + f] += v * w; } }
    }
    const tmp = act; act = nxt; nxt = tmp; actN = nxtN;
    if (actN === 0) return 0;
    const off0 = actOff[i + 1];
    for (let ai = 0; ai < actN; ai++) actBuf[off0 + ai] = act[ai];
    actOff[i + 2] = off0 + actN;
  }
  // backward weighted counts
  const nb = n * S;
  let bAct = actA, bNxt = actB, bActN = 0;
  for (let s = 0; s < S; s++) if (accept[s]) { bc[nb + s] = 1; bGen[nb + s] = gen; bAct[bActN++] = s; }
  for (let i = n - 1; i >= 0; i--) {
    const b0 = i * S, b1 = (i + 1) * S, cv = grid[base + i * stride];
    const w = cv === F ? 1 : cv === E ? 0 : wF[i];
    let bNxtN = 0;
    L.stampVal++;
    for (let ai = 0; ai < bActN; ai++) {
      const t = bAct[ai];
      const bv = bc[b1 + t];
      // predecessors: states s with emptyNext[s] === t or fillNext[s] === t
      // empty predecessors: (j,0)->(j,0); (j,b)->(j+1,0)/FIN; FIN->FIN. fill predecessors: (j,r)->(j,r+1).
      // Enumerate via reverse maps precomputed on the line.
      const pe = L.revEmpty[t];
      for (let pi = 0; pi < pe.length; pi++) {
        const s = pe[pi];
        if (w >= 1) continue;
        if (stamp[s] !== L.stampVal) { stamp[s] = L.stampVal; bNxt[bNxtN++] = s; bc[b0 + s] = 0; bGen[b0 + s] = gen; }
        bc[b0 + s] += (1 - w) * bv;
      }
      const pf = L.revFill[t];
      for (let pi = 0; pi < pf.length; pi++) {
        const s = pf[pi];
        if (w <= 0) continue;
        if (stamp[s] !== L.stampVal) { stamp[s] = L.stampVal; bNxt[bNxtN++] = s; bc[b0 + s] = 0; bGen[b0 + s] = gen; }
        bc[b0 + s] += w * bv;
      }
    }
    const tmp = bAct; bAct = bNxt; bNxt = tmp; bActN = bNxtN;
    if (bActN === 0) return 0;
  }
  const total = bGen[0] === gen ? bc[0] : 0;
  if (total <= 0) return 0;
  for (let i = 0; i < n; i++) {
    const cv = grid[base + i * stride];
    if (cv === F) { marg[i] = 1; continue; }
    if (cv === E) { marg[i] = 0; continue; }
    const b0 = i * S, b1 = (i + 1) * S;
    let fsum = 0;
    for (let ai = actOff[i]; ai < actOff[i + 1]; ai++) {
      const s = actBuf[ai];
      const f = fillNext[s];
      if (f >= 0 && bGen[b1 + f] === gen) fsum += fc[b0 + s] * wF[i] * bc[b1 + f];
    }
    marg[i] = fsum / total;
  }
  return total;
}

// Unweighted completion count (for exact branching). Leaves bc filled for enumeration.
function lineCount(L, grid) {
  // Only backward-viable states can have a nonzero count; computing just
  // those (and treating the rest as 0) yields identical counts.
  const { n, S, base, stride, emptyNext, fillNext, accept, bc, bwdOff, bwdList, viable } = L;
  const nb = n * S;
  for (let ai = bwdOff[n]; ai < bwdOff[n + 1]; ai++) { const s = bwdList[ai]; bc[nb + s] = accept[s] ? 1 : 0; }
  for (let i = n - 1; i >= 0; i--) {
    const b0 = i * S, b1 = (i + 1) * S, cv = grid[base + i * stride];
    const allowE = cv !== F, allowF = cv !== E;
    for (let ai = bwdOff[i]; ai < bwdOff[i + 1]; ai++) {
      const s = bwdList[ai];
      let v = 0;
      if (allowE) { const e = emptyNext[s]; if (e >= 0 && viable[b1 + e]) v += bc[b1 + e]; }
      if (allowF) { const f = fillNext[s]; if (f >= 0 && viable[b1 + f]) v += bc[b1 + f]; }
      bc[b0 + s] = v;
    }
  }
  return viable[0] ? bc[0] : 0;
}

function lineCompletions(L, grid, cap) {
  const { n, S, base, stride, emptyNext, fillNext, bc, viable } = L;
  const out = [];
  const vals = new Int8Array(n);
  const rec = (i, s) => {
    if (out.length >= cap) return;
    if (i === n) { out.push(vals.slice()); return; }
    const b1 = (i + 1) * S, cv = grid[base + i * stride];
    const e = emptyNext[s], f = fillNext[s];
    const cE = cv !== F && e >= 0 && viable[b1 + e] ? bc[b1 + e] : 0;
    const cF = cv !== E && f >= 0 && viable[b1 + f] ? bc[b1 + f] : 0;
    if (cF >= cE) {
      if (cF > 0) { vals[i] = F; rec(i + 1, f); }
      if (cE > 0) { vals[i] = E; rec(i + 1, e); }
    } else {
      if (cE > 0) { vals[i] = E; rec(i + 1, e); }
      if (cF > 0) { vals[i] = F; rec(i + 1, f); }
    }
  };
  rec(0, 0);
  return out;
}


// Min-Hamming DP: L.lineCost = min flips needed to make this line satisfy its clue.
// Fills fMin/bMin so costWithCell can price a flip anywhere in the line.
function lineMinCost(L, grid) {
  // Both transitions are always explored, so the active sets are exactly the
  // precomputed static lists; min-relaxation is order-free, hence identical
  // fMin/bMin values without stamp bookkeeping.
  const { n, S, base, stride, emptyNext, fillNext, fMin, bMin, fGen, bGen, fwdOff, fwdList, bwdOff, bwdList, predOff, predCnt, predList, predKind } = L;
  const gen = ++L.gen;
  fMin[0] = 0; fGen[0] = gen;
  for (let i = 0; i < n; i++) {
    const b0 = i * S, b1 = (i + 1) * S, cv = grid[base + i * stride];
    const cE = cv === F ? 1 : 0, cF = cv === E ? 1 : 0;
    const po = i * S;
    for (let ai = fwdOff[i + 1]; ai < fwdOff[i + 2]; ai++) {
      const t = fwdList[ai];
      let best = Infinity;
      const p0 = predOff[po + t], pc = predCnt[po + t];
      for (let pi = 0; pi < pc; pi++) {
        const nv = fMin[b0 + predList[p0 + pi]] + (predKind[p0 + pi] ? cF : cE);
        if (nv < best) best = nv;
      }
      fMin[b1 + t] = best;
      fGen[b1 + t] = gen;
    }
  }
  const nb = n * S;
  bMin.fill(Infinity, nb, nb + S);
  for (let ai = bwdOff[n]; ai < bwdOff[n + 1]; ai++) { const s = bwdList[ai]; bMin[nb + s] = 0; bGen[nb + s] = gen; }
  for (let i = n - 1; i >= 0; i--) {
    const b0 = i * S, b1 = (i + 1) * S, cv = grid[base + i * stride];
    const cE = cv === F ? 1 : 0, cF = cv === E ? 1 : 0;
    bMin.fill(Infinity, b0, b0 + S);
    for (let ai = bwdOff[i]; ai < bwdOff[i + 1]; ai++) {
      const s = bwdList[ai];
      const e = emptyNext[s], f = fillNext[s];
      const vE = e >= 0 ? cE + bMin[b1 + e] : Infinity;
      const vF = f >= 0 ? cF + bMin[b1 + f] : Infinity;
      bMin[b0 + s] = vE < vF ? vE : vF;
      bGen[b0 + s] = gen;
    }
  }
  L.lineCost = bGen[0] === gen ? bMin[0] : 0;
  return L.lineCost;
}

// Min Hamming distance to a valid completion with cell i fixed to v (vs current grid).
function costWithCell(L, grid, i, v) {
  const { S, base, stride, emptyNext, fillNext, fMin, bMin, fGen, bGen, fwdOff, fwdList } = L;
  const gen = L.gen;
  const b0 = i * S, b1 = (i + 1) * S;
  const cv = grid[base + i * stride];
  const c = v === F ? (cv === E ? 1 : 0) : (cv === F ? 1 : 0);
  let best = 1e9;
  for (let ai = fwdOff[i]; ai < fwdOff[i + 1]; ai++) {
    const s = fwdList[ai];
    if (fGen[b0 + s] !== gen) continue;
    const nx = v === F ? fillNext[s] : emptyNext[s];
    if (nx < 0 || bGen[b1 + nx] !== gen) continue;
    const tot = fMin[b0 + s] + c + bMin[b1 + nx];
    if (tot < best) best = tot;
  }
  return best;
}

// Exact change in L.lineCost if cell i (currently cur) is set to v != cur.
function flipDelta(L, grid, i, v) {
  const cur = grid[L.base + i * L.stride];
  const cwV = costWithCell(L, grid, i, v);
  const cwC = costWithCell(L, grid, i, cur);
  return Math.min(cwV - 1, cwC + 1) - L.lineCost;
}

// One min-cost completion of the line (backtracks the min-Hamming DP). Requires lineMinCost.
function lineOptimalCompletion(L, grid) {
  const { n, S, base, stride, emptyNext, fillNext, bMin, bGen } = L;
  const gen = L.gen;
  const t = new Int8Array(n);
  let s = 0;
  for (let i = 0; i < n; i++) {
    const b1 = (i + 1) * S, cv = grid[base + i * stride];
    const cE = cv === F ? 1 : 0, cF = cv === E ? 1 : 0;
    const e = emptyNext[s], f = fillNext[s];
    const vE = e >= 0 && bGen[b1 + e] === gen ? cE + bMin[b1 + e] : Infinity;
    const vF = f >= 0 && bGen[b1 + f] === gen ? cF + bMin[b1 + f] : Infinity;
    if (vF <= vE) { t[i] = F; s = f; } else { t[i] = E; s = e; }
  }
  return t;
}

// Sample a completion of the line weighted by per-cell P(filled) weights wF (clamped).
function sampleCompletion(L, wF, rng) {
  const { n, S, emptyNext, fillNext, accept, bc } = L;
  const nb = n * S;
  for (let s = 0; s < S; s++) bc[nb + s] = accept[s] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const b0 = i * S, b1 = (i + 1) * S;
    const w = Math.min(0.98, Math.max(0.02, wF[i]));
    for (let s = 0; s < S; s++) {
      let v = 0;
      const e = emptyNext[s]; if (e >= 0) v += (1 - w) * bc[b1 + e];
      const f = fillNext[s]; if (f >= 0) v += w * bc[b1 + f];
      bc[b0 + s] = v;
    }
  }
  if (bc[0] <= 0) return null;
  const vals = new Int8Array(n);
  let s = 0;
  for (let i = 0; i < n; i++) {
    const b1 = (i + 1) * S;
    const w = Math.min(0.98, Math.max(0.02, wF[i]));
    const e = emptyNext[s], f = fillNext[s];
    const cE = e >= 0 ? (1 - w) * bc[b1 + e] : 0;
    const cF = f >= 0 ? w * bc[b1 + f] : 0;
    if (rng() * (cE + cF) < cF) { vals[i] = F; s = f; } else { vals[i] = E; s = e; }
  }
  return vals;
}

// ---- puzzle solver ----
function makeSolver(p) {
  const W = p.width, H = p.height, N = W * H;
  const lines = [];
  for (let y = 0; y < H; y++) lines.push(buildLine(p.rows[y], W, y * W, 1));
  for (let x = 0; x < W; x++) lines.push(buildLine(p.cols[x], H, x, W));
  for (const L of lines) {
    L.cells.fill(U);
    const fc = lineSolveCells(L, L.cells);
    L.emptyForcedCount = Math.max(0, fc);
    L.emptyForcedPos = Int32Array.from(L.forcedPos.slice(0, Math.max(0, fc)));
    L.emptyForcedVal = Int8Array.from(L.forcedVal.slice(0, Math.max(0, fc)));
  }
  const nLines = H + W;
  const baseSeed = fnv(p.text);
  const lineUnknown = new Int32Array(nLines);
  const probeScore = new Float64Array(N);

  function countUnknowns(grid) { let u = 0; for (let i = 0; i < N; i++) if (grid[i] === U) u++; return u; }

  // Propagate exact forced cells to a fixed point. Returns remaining unknowns,
  // -1 on contradiction, -2 when the work budget is exhausted.
  function propagate(grid, st, seeds) {
    const inQ = new Uint8Array(nLines);
    const q = [];
    let qh = 0;
    const push = (li) => { if (!inQ[li]) { inQ[li] = 1; q.push(li); } };
    if (seeds === null) for (let li = 0; li < nLines; li++) push(li);
    else for (const li of seeds) push(li);
    let unknowns = countUnknowns(grid);
    while (qh < q.length) {
      const li = q[qh++]; inQ[li] = 0;
      const L = lines[li];
      st.work += L.costSolve;
      if (st.work > st.budget) { st.aborted = true; return -2; }
      const fc = lineSolve(L, grid);
      if (fc < 0) return -1;
      for (let j = 0; j < fc; j++) {
        const pos = L.forcedPos[j], idx = L.base + pos * L.stride;
        if (grid[idx] === U) { grid[idx] = L.forcedVal[j]; unknowns--; push(li < H ? H + pos : pos); }
        else if (grid[idx] !== L.forcedVal[j]) return -1;
      }
    }
    if (unknowns < st.bestUnknowns) { st.bestUnknowns = unknowns; st.bestGrid = grid.slice(); }
    return unknowns;
  }

  function verify(grid) {
    const check = (clue, get, n) => {
      let bi = 0, run = 0;
      for (let i = 0; i < n; i++) {
        if (get(i) === F) run++;
        else if (run > 0) { if (clue[bi++] !== run) return false; run = 0; }
      }
      if (run > 0 && clue[bi++] !== run) return false;
      return bi === clue.length;
    };
    for (let y = 0; y < H; y++) if (!check(p.rows[y], (x) => grid[y * W + x], W)) return false;
    for (let x = 0; x < W; x++) if (!check(p.cols[x], (y) => grid[y * W + x], H)) return false;
    return true;
  }

  // ---- exact DFS: probing + min-completion branching ----
  function probeRound(grid, st, unknowns) {
    lineUnknown.fill(0);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (grid[y * W + x] === U) { lineUnknown[y]++; lineUnknown[H + x]++; }
    const cand = [];
    for (let i = 0; i < N; i++) {
      if (grid[i] !== U) continue;
      const x = i % W, y = (i / W) | 0;
      cand.push([Math.min(lineUnknown[y], lineUnknown[H + x]), i]);
    }
    cand.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const forced = new Map();
    let probed = 0;
    for (const [, idx] of cand) {
      if (probed >= PROBE_CAP) break;
      if (st.work > st.budget) { st.aborted = true; return 'aborted'; }
      if (forced.has(idx)) continue;
      probed++;
      const x = idx % W, y = (idx / W) | 0;
      const seeds = [y, H + x];
      const gF = grid.slice(); gF[idx] = F;
      const rF = propagate(gF, st, seeds);
      if (rF === -2) return 'aborted';
      const gE = grid.slice(); gE[idx] = E;
      const rE = propagate(gE, st, seeds);
      if (rE === -2) return 'aborted';
      probeScore[idx] = (rF >= 0 ? unknowns - rF : unknowns) + (rE >= 0 ? unknowns - rE : unknowns);
      if (rF === -1 && rE === -1) return 'contra';
      if (rF === -1) { forced.set(idx, E); continue; }
      if (rE === -1) { forced.set(idx, F); continue; }
      if (rF === 0) { grid.set(gF); return verify(grid) ? 'solved' : 'contra'; }
      if (rE === 0) { grid.set(gE); return verify(grid) ? 'solved' : 'contra'; }
      for (let i = 0; i < N; i++) {
        if (grid[i] === U && gF[i] !== U && gF[i] === gE[i] && !forced.has(i)) forced.set(i, gF[i]);
      }
    }
    if (forced.size === 0) return 'none';
    const seeds = new Set();
    for (const [idx, val] of forced) {
      if (grid[idx] === U) { grid[idx] = val; seeds.add((idx / W) | 0); seeds.add(H + (idx % W)); }
      else if (grid[idx] !== val) return 'contra';
    }
    const r = propagate(grid, st, [...seeds]);
    if (r === -2) return 'aborted';
    if (r === -1) return 'contra';
    return r === 0 ? (verify(grid) ? 'solved' : 'contra') : 'progress';
  }

  function exactSearch(grid, st, seeds) {
    let u = propagate(grid, st, seeds);
    if (u < 0) return null;
    if (u === 0) return verify(grid) ? grid : null;
    for (;;) {
      // Branch directly when some line has very few completions; probe otherwise.
      let bestLine = -1, bestCount = Infinity;
      for (let li = 0; li < nLines; li++) {
        const L = lines[li];
        let hasU = false;
        for (let i = 0; i < L.n; i++) if (grid[L.base + i * L.stride] === U) { hasU = true; break; }
        if (!hasU) continue;
        st.work += L.costCount;
        const c = lineCount(L, grid);
        if (c === 0) return null;
        if (c < bestCount) { bestCount = c; bestLine = li; }
      }
      if (st.work > st.budget) { st.aborted = true; return null; }
      if (bestLine < 0) return verify(grid) ? grid : null;
      if (bestCount > 6) {
        const pr = probeRound(grid, st, u);
        if (pr === 'solved') return grid;
        if (pr === 'contra' || pr === 'aborted') return null;
        if (pr === 'progress') { u = countUnknowns(grid); continue; }
        // 'none': fall through to branching with the counts already computed
      }
      const L = lines[bestLine];
      if (bestCount <= ENUM_CAP) {
        lineCount(L, grid);
        const comps = lineCompletions(L, grid, ENUM_CAP);
        for (const comp of comps) {
          if (st.work > st.budget) { st.aborted = true; return null; }
          const g = grid.slice();
          const seeds2 = new Set();
          for (let i = 0; i < L.n; i++) {
            const idx = L.base + i * L.stride;
            if (g[idx] === U) { g[idx] = comp[i]; seeds2.add(bestLine < H ? H + i : i); }
          }
          const r = exactSearch(g, st, [...seeds2]);
          if (r) return r;
          if (st.aborted) return null;
        }
        return null;
      }
      let bestCell = -1, bestScore = -1;
      for (let i = 0; i < N; i++) {
        if (grid[i] === U && probeScore[i] > bestScore) { bestScore = probeScore[i]; bestCell = i; }
      }
      if (bestCell < 0) return null;
      const x = bestCell % W, y = (bestCell / W) | 0;
      for (const val of [F, E]) {
        if (st.work > st.budget) { st.aborted = true; return null; }
        const g = grid.slice(); g[bestCell] = val;
        const r = exactSearch(g, st, [y, H + x]);
        if (r) return r;
        if (st.aborted) return null;
      }
      return null;
    }
  }

  // ---- BP-guided decimation with decision backtracking ----
  function bpAttempt(st, rng, opts) {
    const grid = new Int8Array(N);
    const aLog = new Float64Array(N), bLog = new Float64Array(N);
    for (let i = 0; i < N; i++) { aLog[i] = (rng() - 0.5) * opts.noise; bLog[i] = (rng() - 0.5) * opts.noise; }
    const dirty = new Uint8Array(nLines).fill(1);
    let u = propagate(grid, st, null);
    if (u < 0) return null;
    if (u === 0) return verify(grid) ? grid : null;
    const stack = [];
    let backtracks = 0;
    let nodes = 0;
    let endgameMark = Infinity;

    function bpSweeps() {
      for (let sweep = 0; sweep < opts.maxSweeps; sweep++) {
        let anyDirty = false;
        for (let li = 0; li < nLines; li++) if (dirty[li]) { anyDirty = true; break; }
        if (!anyDirty) break;
        if (st.work > st.budget) { st.aborted = true; return false; }
        const order = [];
        if (sweep % 2 === 0) { for (let li = 0; li < nLines; li++) order.push(li); }
        else { for (let li = H; li < nLines; li++) order.push(li); for (let li = 0; li < H; li++) order.push(li); }
        for (const li of order) {
          if (!dirty[li]) continue;
          dirty[li] = 0;
          const L = lines[li];
          const isRow = li < H;
          let hasU = false;
          for (let i = 0; i < L.n; i++) if (grid[L.base + i * L.stride] === U) { hasU = true; break; }
          if (!hasU) continue;
          for (let i = 0; i < L.n; i++) {
            const idx = L.base + i * L.stride;
            L.wF[i] = sigmoid(isRow ? bLog[idx] : aLog[idx]);
          }
          st.work += 2 * L.costCount;
          const tot = lineWeightedMarginals(L, grid);
          if (tot <= 0) return false;
          for (let i = 0; i < L.n; i++) {
            const idx = L.base + i * L.stride;
            if (grid[idx] !== U) continue;
            const perp = isRow ? bLog[idx] : aLog[idx];
            const ext = clampMsg(logit(L.marg[i]) - perp);
            const old = isRow ? aLog[idx] : bLog[idx];
            const nw = (1 - opts.damp) * old + opts.damp * ext;
            if (isRow) aLog[idx] = nw; else bLog[idx] = nw;
            if (Math.abs(nw - old) > 0.02) dirty[isRow ? H + i : i] = 1;
          }
        }
      }
      return true;
    }

    // Frames hold a snapshot plus the cells fixed at that node (a batch, least polarized
    // first, or a single decision). Backtracking restores the snapshot and flips the next
    // not-yet-flipped cell of the top frame, leaving the frame's other cells to be
    // re-decided by later decimation; an exhausted frame is popped.
    function backtrack() {
      backtracks++;
      endgameMark = Infinity;
      while (stack.length > 0) {
        const fr = stack[stack.length - 1];
        if (fr.flipIdx >= fr.cells.length) { stack.pop(); continue; }
        const c = fr.cells[fr.flipIdx++];
        grid.set(fr.grid); aLog.set(fr.aLog); bLog.set(fr.bLog);
        grid[c.idx] = c.val === F ? E : F;
        dirty.fill(1);
        const x = c.idx % W, y = (c.idx / W) | 0;
        u = propagate(grid, st, [y, H + x]);
        if (u === -2) return false;
        if (u >= 0) return true;
      }
      return false;
    }

    // Choose a decision cell: probe the most polarized candidates with propagation only.
    // Returns {cell, val, forcedGrid} where forcedGrid is set when a probe solves/contra-forces.
    function chooseDecision(cands) {
      let best = null;
      for (const idx of cands) {
        const x = idx % W, y = (idx / W) | 0;
        const bel = aLog[idx] + bLog[idx];
        const fav = opts.valueSample ? (rng() < sigmoid(bel) ? F : E) : (bel > 0 ? F : E);
        const gFav = grid.slice(); gFav[idx] = fav;
        const rFav = propagate(gFav, st, [y, H + x]);
        if (rFav === -2) return null;
        if (rFav === 0 && verify(gFav)) return { solvedGrid: gFav };
        const gAlt = grid.slice(); gAlt[idx] = fav === F ? E : F;
        const rAlt = propagate(gAlt, st, [y, H + x]);
        if (rAlt === -2) return null;
        if (rAlt === 0 && verify(gAlt)) return { solvedGrid: gAlt };
        if (rFav === -1 && rAlt === -1) return { contra: true };
        if (rFav === -1) return { cell: idx, val: fav === F ? E : F, sure: true };
        if (rAlt === -1) return { cell: idx, val: fav, sure: true };
        const score = (u - rFav) + Math.abs(bel);
        if (!best || score > best.score) best = { cell: idx, val: fav, score };
      }
      return best;
    }

    for (;;) {
      if (st.work > st.budget) { st.aborted = true; return null; }
      if (backtracks > opts.maxBacktracks) return null;
      if (nodes > opts.maxNodes) return null;
      if (u > 0 && u <= ENDGAME_U && u <= endgameMark - 4) {
        const eg = { work: 0, budget: Math.min(st.budget - st.work, ENDGAME_BUDGET), aborted: false, bestUnknowns: st.bestUnknowns, bestGrid: st.bestGrid };
        const r = exactSearch(grid.slice(), eg, null);
        st.work += eg.work;
        if (eg.bestUnknowns < st.bestUnknowns) { st.bestUnknowns = eg.bestUnknowns; st.bestGrid = eg.bestGrid; }
        if (r) return r;
        if (st.work > st.budget) { st.aborted = true; return null; }
        if (!eg.aborted) {
          if (!backtrack()) return null;
          if (u === 0) return verify(grid) ? grid : null;
          continue;
        }
        endgameMark = u;
      }
      if (!bpSweeps()) {
        if (st.aborted) return null;
        if (!backtrack()) return null;
        if (u === 0) return verify(grid) ? grid : null;
        continue;
      }
      const batch = [];
      const cands = [];
      for (let i = 0; i < N; i++) {
        if (grid[i] !== U) continue;
        const bel = aLog[i] + bLog[i];
        const pr = sigmoid(bel);
        if (pr > opts.thr) batch.push([Math.abs(bel), i, F]);
        else if (pr < 1 - opts.thr) batch.push([Math.abs(bel), i, E]);
        else cands.push([Math.abs(bel), i]);
      }
      if (batch.length > 0) {
        batch.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
        if (batch.length > opts.batchMax) batch.length = opts.batchMax;
        batch.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
        nodes++;
        stack.push({
          grid: grid.slice(), aLog: aLog.slice(), bLog: bLog.slice(),
          cells: batch.map((b) => ({ idx: b[1], val: b[2] })), flipIdx: 0,
        });
        const seeds = new Set();
        for (const b of batch) { grid[b[1]] = b[2]; seeds.add((b[1] / W) | 0); seeds.add(H + (b[1] % W)); }
        u = propagate(grid, st, [...seeds]);
        if (u === -2) return null;
        if (u < 0) { if (!backtrack()) return null; }
        else if (u === 0) return verify(grid) ? grid : null;
        continue;
      }
      if (cands.length === 0) return null;
      cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      nodes++;
      let top;
      if (opts.randTopK > 1) {
        const pool = cands.slice(0, opts.randTopK);
        // pick one cell at random, weighted by polarization
        let wsum = 0;
        for (const c of pool) wsum += c[0] + 0.05;
        let pick = rng() * wsum, chosen = pool[0][1];
        for (const c of pool) { pick -= c[0] + 0.05; if (pick <= 0) { chosen = c[1]; break; } }
        top = [chosen, ...pool.map((c) => c[1]).filter((i) => i !== chosen).slice(0, 2)];
      } else {
        top = cands.slice(0, 3).map((c) => c[1]);
      }
      const dec = chooseDecision(top);
      if (dec === null) { st.aborted = true; return null; }
      if (dec.solvedGrid) return dec.solvedGrid;
      if (dec.contra) { if (!backtrack()) return null; continue; }
      if (!dec.sure) {
        stack.push({
          grid: grid.slice(), aLog: aLog.slice(), bLog: bLog.slice(),
          cells: [{ idx: dec.cell, val: dec.val }], flipIdx: 0,
        });
      }
      grid[dec.cell] = dec.val;
      const x = dec.cell % W, y = (dec.cell / W) | 0;
      u = propagate(grid, st, [y, H + x]);
      if (u === -2) return null;
      if (u < 0) { if (!backtrack()) return null; }
      else if (u === 0) return verify(grid) ? grid : null;
    }
  }

  // ---- CDCL search: line propagation with reasons, conflict learning, backjumping ----
  // Decisions are guided by BP beliefs and VSIDS-style activity. Learned nogoods are
  // clauses forbidding a conjunction of cell assignments, propagated by watched literals.
  function cdclSolve(st, bel, rng, fixed, phaseGrid) {
    const val = new Int8Array(N);
    const level = new Int32Array(N).fill(-1);
    const reason = new Array(N).fill(null);
    const trail = new Int32Array(N);
    let trailLen = 0;
    const trailPos = new Int32Array(N).fill(-1);
    const activity = new Float64Array(N);
    const polArr = new Float64Array(N);
    for (let i = 0; i < N; i++) { polArr[i] = Math.abs(logit(bel[i])); activity[i] = polArr[i] * 0.01; }
    // Lazy max-heap of decision candidates keyed by activity + belief polarization.
    const heapKey = [], heapCell = [];
    function heapPush(cell) {
      const key = activity[cell] + polArr[cell] * 0.05;
      let i = heapKey.length;
      heapKey.push(key); heapCell.push(cell);
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (heapKey[p] >= heapKey[i]) break;
        const tk = heapKey[p]; heapKey[p] = heapKey[i]; heapKey[i] = tk;
        const tc = heapCell[p]; heapCell[p] = heapCell[i]; heapCell[i] = tc;
        i = p;
      }
      st.work += 16;
    }
    function heapPop() {
      const topCell = heapCell[0], topKey = heapKey[0];
      const lk = heapKey.pop(), lc = heapCell.pop();
      if (heapKey.length) {
        heapKey[0] = lk; heapCell[0] = lc;
        let i = 0;
        for (;;) {
          const l = i * 2 + 1, r = l + 1;
          let m = i;
          if (l < heapKey.length && heapKey[l] > heapKey[m]) m = l;
          if (r < heapKey.length && heapKey[r] > heapKey[m]) m = r;
          if (m === i) break;
          const tk = heapKey[m]; heapKey[m] = heapKey[i]; heapKey[i] = tk;
          const tc = heapCell[m]; heapCell[m] = heapCell[i]; heapCell[i] = tc;
          i = m;
        }
      }
      st.work += 16;
      return [topKey, topCell];
    }
    for (let i = 0; i < N; i++) heapPush(i);
    let varInc = 1;
    const phase = new Int8Array(N);
    for (let i = 0; i < N; i++) phase[i] = phaseGrid ? phaseGrid[i] : (bel[i] > 0.5 ? F : E);
    // nogoods: clause = {cells: Int32Array, vals: Int8Array} forbidding all cells=vals at once.
    const clauses = [];
    const watchers = Array.from({ length: 2 * N }, () => []); // watcher key: cell*2+(val==F?1:0) for literal "cell=val" becoming true
    const lineQueue = [];
    const inLineQ = new Uint8Array(nLines);
    const assignQueue = [];
    const lineDirty = new Uint8Array(nLines).fill(1);
    const lineCounts = new Float64Array(nLines);
    let decLevel = 0;
    let conflicts = 0, decisions = 0, learned = 0;

    function enqueueLine(li) { if (!inLineQ[li]) { inLineQ[li] = 1; lineQueue.push(li); } }
    function assign(cell, v, rsn) {
      if (val[cell] !== U) {
        return;
      }
      val[cell] = v;
      level[cell] = decLevel;
      reason[cell] = rsn;
      trailPos[cell] = trailLen;
      trail[trailLen++] = cell;
      phase[cell] = v;
      assignQueue.push(cell);
      enqueueLine((cell / W) | 0);
      enqueueLine(H + (cell % W));
      lineDirty[(cell / W) | 0] = 1;
      lineDirty[H + (cell % W)] = 1;
    }
    // Propagate nogoods watching newly assigned cells. Returns conflict clause or null.
    function propagateNogoods() {
      while (assignQueue.length) {
        const cell = assignQueue.pop();
        const key = cell * 2 + (val[cell] === F ? 1 : 0);
        const ws = watchers[key];
        for (let wi = ws.length - 1; wi >= 0; wi--) {
          const cid = ws[wi];
          const cl = clauses[cid];
          if (!cl) continue;
          st.work += 4;
          // find the watched literal position for this cell
          let wp = -1;
          for (let j = 0; j < cl.cells.length; j++) if (cl.cells[j] === cell && cl.vals[j] === val[cell]) { wp = j; break; }
          if (wp < 0) continue;
          // try to move the watch to another literal that is not currently true-as-assumption
          let moved = false;
          for (let j = 0; j < cl.cells.length; j++) {
            if (j === wp || j === cl.w0 || j === cl.w1) continue;
            const c2 = cl.cells[j];
            if (val[c2] !== cl.vals[j]) { // literal not false (cell unassigned or assigned opposite)
              watchers[c2 * 2 + (cl.vals[j] === F ? 1 : 0)].push(cid);
              if (cl.w0 === wp) cl.w0 = j; else cl.w1 = j;
              ws[wi] = ws[ws.length - 1]; ws.pop();
              moved = true;
              break;
            }
          }
          if (moved) continue;
          // check the other watched literal and count true-as-assumption literals
          const other = cl.w0 === wp ? cl.w1 : cl.w0;
          const oc = cl.cells[other];
          if (val[oc] !== cl.vals[other] && val[oc] !== U) continue; // clause satisfied (other cell opposite)
          let unassigned = -1, unassignedCount = 0, allTrue = true;
          for (let j = 0; j < cl.cells.length; j++) {
            const c2 = cl.cells[j];
            if (val[c2] === U) { unassigned = j; unassignedCount++; allTrue = false; }
            else if (val[c2] !== cl.vals[j]) { allTrue = false; unassignedCount = 99; break; }
          }
          if (unassignedCount === 99) continue; // satisfied
          if (allTrue) return cl; // conflict
          if (unassignedCount === 1) {
            const c2 = cl.cells[unassigned];
            const rsn = [];
            for (let j = 0; j < cl.cells.length; j++) if (j !== unassigned) rsn.push(cl.cells[j]);
            assign(c2, cl.vals[unassigned] === F ? E : F, rsn);
          }
        }
      }
      return null;
    }
    // Short line reasons: a verified subset of the line's fixed cells that alone
    // forces the target cell (windowed, expanding) or keeps the line infeasible
    // (chunk-dropping). Short reasons make learnt clauses far stronger.
    function lineReason(L, fixedPos, targetPos, targetVal) {
      const tmp = L.tmpCells;
      const test = (subset) => {
        tmp.fill(U);
        for (const p of subset) tmp[p] = val[L.base + p * L.stride];
        st.work += L.costSolve;
        const fc = lineSolveCells(L, tmp);
        if (targetPos < 0) return fc < 0;
        if (fc < 0) return false;
        for (let j = 0; j < fc; j++) if (L.forcedPos[j] === targetPos) return L.forcedVal[j] === targetVal;
        return false;
      };
      if (targetPos >= 0) {
        if (fixedPos.length > 14) {
          const subset = fixedPos.filter((p) => Math.abs(p - targetPos) <= 14);
          if (subset.length < fixedPos.length && test(subset)) return subset.map((p) => L.base + p * L.stride);
        }
        return fixedPos.map((p) => L.base + p * L.stride);
      }
      return fixedPos.map((p) => L.base + p * L.stride);
    }
    // Full propagation: nogoods + lines. Returns conflict {cells, vals} or null.
    function propagateAll() {
      for (;;) {
        const nc = propagateNogoods();
        if (nc) return nc;
        if (!lineQueue.length) return null;
        while (lineQueue.length) {
          const li = lineQueue.pop();
          inLineQ[li] = 0;
          const L = lines[li];
          st.work += L.costSolve;
          if (st.work > st.budget) { st.aborted = true; return { aborted: true }; }
          const fc = lineSolve(L, val);
          if (fc < 0) {
            const fixedPos = [];
            for (let i = 0; i < L.n; i++) {
              const idx = L.base + i * L.stride;
              if (val[idx] !== U) fixedPos.push(i);
            }
            const cells = lineReason(L, fixedPos, -1, 0);
            const vals = cells.map((idx) => val[idx]);
            return { cells: Int32Array.from(cells), vals: Int8Array.from(vals) };
          }
          if (fc > 0) {
            const fPos = Array.from(L.forcedPos.slice(0, fc));
            const fVal = Array.from(L.forcedVal.slice(0, fc));
            const fixedPos = [];
            for (let i = 0; i < L.n; i++) {
              const idx = L.base + i * L.stride;
              if (val[idx] !== U) fixedPos.push(i);
            }
            for (let j = 0; j < fc; j++) {
              const idx = L.base + fPos[j] * L.stride;
              if (val[idx] === U) assign(idx, fVal[j], lineReason(L, fixedPos, fPos[j], fVal[j]));
            }
          }
          const nc2 = propagateNogoods();
          if (nc2) return nc2;
        }
      }
    }
    function backjump(toLevel) {
      while (trailLen > 0 && level[trail[trailLen - 1]] > toLevel) {
        const cell = trail[--trailLen];
        val[cell] = U; level[cell] = -1; reason[cell] = null; trailPos[cell] = -1;
        heapPush(cell);
        lineDirty[(cell / W) | 0] = 1;
        lineDirty[H + (cell % W)] = 1;
      }
      decLevel = toLevel;
      assignQueue.length = 0;
      lineQueue.length = 0;
      inLineQ.fill(0);
    }
    // 1UIP conflict analysis. Returns {learntCells, learntVals, backLevel, uipCell, uipVal}.
    function analyze(conflict) {
      const seen = new Uint8Array(N);
      const learntCells = [], learntVals = [];
      let pathC = 0;
      // Batch decisions give each cell its own level, so a conflict may involve
      // only levels below decLevel. Analyze w.r.t. the max conflict level.
      let cLevel = 0;
      for (const c of conflict.cells) if (level[c] > cLevel) cLevel = level[c];
      if (cLevel === 0) return { learntCells: [], learntVals: [], backLevel: 0, uipCell: -1, uipVal: 0 };
      let clauseCells = conflict.cells, clauseVals = conflict.vals;
      let idx = trailLen - 1;
      let uipCell = -1, uipVal = 0;
      for (;;) {
        for (let j = 0; j < clauseCells.length; j++) {
          st.work += 2;
          const c = clauseCells[j];
          if (seen[c] || level[c] <= 0) continue;
          seen[c] = 1;
          activity[c] += varInc;
          if (level[c] >= cLevel) { pathC++; }
          else { learntCells.push(c); learntVals.push(val[c]); }
        }
        while (idx >= 0 && !seen[trail[idx]]) idx--;
        if (idx < 0) break;
        const p = trail[idx--];
        seen[p] = 0;
        pathC--;
        if (pathC <= 0) {
          uipCell = p; uipVal = val[p]; break;
        }
        const rsn = reason[p];
        if (!rsn) {
          break;
        }
        clauseCells = rsn;
        clauseVals = rsn.map((c) => val[c]);
      }
      varInc *= 1.05;
      if (varInc > 1e100) { for (let i = 0; i < N; i++) activity[i] *= 1e-100; varInc *= 1e-100; }
      // Minimize the learnt clause: a literal is redundant when every cell in its
      // reason is itself in the clause, at level 0, or redundant (recursive check).
      {
        const inClause = new Set(learntCells);
        const memo = new Map();
        const redundant = (cell) => {
          const hit = memo.get(cell);
          if (hit !== undefined) return hit;
          memo.set(cell, false); // cycle guard (reasons are trail-ordered, so no real cycles)
          const rsn = reason[cell];
          let ok = !!rsn;
          if (rsn) {
            for (const c of rsn) {
              st.work += 2;
              if (level[c] <= 0 || inClause.has(c)) continue;
              if (!redundant(c)) { ok = false; break; }
            }
          }
          memo.set(cell, ok);
          return ok;
        };
        for (let j = learntCells.length - 1; j >= 0; j--) {
          if (redundant(learntCells[j])) {
            inClause.delete(learntCells[j]);
            learntCells.splice(j, 1); learntVals.splice(j, 1);
          }
        }
      }
      learntCells.push(uipCell); learntVals.push(uipVal);
      let backLevel = 0;
      const lvlSeen = new Set();
      for (let j = 0; j < learntCells.length - 1; j++) backLevel = Math.max(backLevel, level[learntCells[j]]);
      for (const c of learntCells) lvlSeen.add(level[c]);
      return { learntCells, learntVals, backLevel, uipCell, uipVal, lbd: lvlSeen.size };
    }
    function addClause(cells, vals) {
      if (cells.length < 2) return -1;
      const cid = clauses.length;
      const cl = { cells: Int32Array.from(cells), vals: Int8Array.from(vals), w0: 0, w1: 1 };
      clauses.push(cl);
      watchers[cl.cells[0] * 2 + (cl.vals[0] === F ? 1 : 0)].push(cid);
      watchers[cl.cells[1] * 2 + (cl.vals[1] === F ? 1 : 0)].push(cid);
      learned++;
      return cid;
    }
    // On a level-0 conflict, extract the set of assumption (frozen) cells that
    // jointly cause it, by expanding conflict cells through their reasons.
    function extractCore(cells) {
      if (!fixed) return;
      const seenC = new Uint8Array(N);
      const core = [];
      const stack = Array.from(cells);
      while (stack.length) {
        const c = stack.pop();
        if (seenC[c]) continue;
        seenC[c] = 1;
        st.work += 2;
        const rsn = reason[c];
        if (rsn) { for (const rc of rsn) stack.push(rc); }
        else if (fixed[c] !== U) core.push(c);
      }
      st.core = core;
    }
    // Optional level-0 assumptions (LNS-CDCL frozen cells).
    if (fixed) {
      for (let i = 0; i < N; i++) if (fixed[i] !== U) assign(i, fixed[i], null);
    }
    // initial propagation at level 0
    for (let li = 0; li < nLines; li++) enqueueLine(li);
    let conflict = propagateAll();
    if (conflict && conflict.aborted) return null;
    if (conflict) { st.unsat = true; extractCore(conflict.cells);  return null; }
    let restartBudget = 100, conflictsSinceRestart = 0, lubyIdx = 0;
    const luby = (i) => { // Luby sequence
      let k = 1;
      while ((1 << k) - 1 < i) k++;
      if (i === (1 << k) - 1) return 1 << (k - 1);
      return luby(i - (1 << (k - 1)) + 1);
    };
    for (;;) {
      if (st.work > st.budget) { st.aborted = true;  return null; }
      conflict = propagateAll();
      if (conflict && conflict.aborted) {  return null; }
      if (conflict) {
        conflicts++; conflictsSinceRestart++;
        if (decLevel === 0) { st.unsat = true; extractCore(conflict.cells);  return null; }
        const an = analyze(conflict);
        if (an.uipCell < 0) { st.unsat = true; extractCore(conflict.cells);  return null; }
        backjump(an.backLevel);
        // assert UIP literal: force uipCell != uipVal
        const rsn = an.learntCells.slice(0, -1);
        if (an.learntCells.length >= 2 && an.learntCells.length <= 64) { const cid = addClause(an.learntCells, an.learntVals); if (cid >= 0) clauses[cid].lbd = an.lbd; }
        assign(an.uipCell, an.uipVal === F ? E : F, rsn);
        if (conflictsSinceRestart >= restartBudget) {
          backjump(0);
          conflictsSinceRestart = 0;
          restartBudget = 100 * luby(++lubyIdx);
          if (clauses.length > 6000) {
            // Drop high-LBD, long clauses; keep short / low-LBD ones.
            const scored = clauses.map((c, i) => [c ? (c.lbd || 99) * 1000 + c.cells.length : 0, i]).filter((x) => clauses[x[1]]).sort((a, b) => a[0] - b[0]);
            const drop = new Set(scored.slice(Math.floor(scored.length / 2)).map((x) => x[1]));
            for (let i = 0; i < clauses.length; i++) if (drop.has(i)) clauses[i] = null;
            for (let i = 0; i < watchers.length; i++) watchers[i] = watchers[i].filter((cid) => clauses[cid]);
          }
        }
        continue;
      }
      if (trailLen >= N) {
        const g = val.slice();
        return verify(g) ? g : null;
      }
      // Decision batch: the most polarized unassigned cells (by belief + activity),
      // assigned together at one decision level, decimation-style. Conflict learning
      // and backjumping then repair wrong batches far better than chronological flips.
      // Line-completion branching: pick the line with fewest completions and
      // branch on a whole completion (fixes many cells per decision).
      {
        let bestLi = -1, bestCnt = Infinity;
        for (let li = 0; li < nLines; li++) {
          if (lineDirty[li]) {
            const L = lines[li];
            let unk = 0;
            for (let i = 0; i < L.n; i++) { L.cells[i] = val[L.base + i * L.stride]; if (L.cells[i] === U) unk++; }
            if (unk === 0 || unk > 30) { lineCounts[li] = unk === 0 ? 1 : Infinity; }
            else {
              st.work += L.costSolve + (L.costCount >> 1);
              const fc0 = lineSolveCells(L, L.cells);
              lineCounts[li] = fc0 < 0 ? 0 : lineCountCompletions(L, L.cells, 48);
            }
            lineDirty[li] = 0;
          }
          const c = lineCounts[li];
          if (c >= 2 && c <= 48 && c < bestCnt) { bestCnt = c; bestLi = li; }
        }
        if (bestLi >= 0) {
          const L = lines[bestLi];
          for (let i = 0; i < L.n; i++) L.cells[i] = val[L.base + i * L.stride];
          st.work += L.costSolve;
          const fc0 = lineSolveCells(L, L.cells);
          if (fc0 >= 0) {
            const comps = enumerateCompletions(L, L.cells, 24, (pos) => phase[L.base + pos * L.stride]);
            st.work += 400 * comps.length + 200;
            if (comps.length) {
              let bestComp = comps[0], bestScore = -1;
              for (const comp of comps) {
                let score = 0;
                for (let i = 0; i < L.n; i++) {
                  const idx = L.base + i * L.stride;
                  if (val[idx] === U && comp[i] === phase[idx]) score++;
                }
                if (score > bestScore) { bestScore = score; bestComp = comp; }
              }
              for (let i = 0; i < L.n; i++) {
                const idx = L.base + i * L.stride;
                if (val[idx] === U) { decLevel++; assign(idx, bestComp[i], null); decisions++; }
              }
              continue;
            }
          }
        }
      }
      if (heapKey.length > 4 * N + 1024) {
        // Rebuild with fresh keys for unassigned cells only.
        heapKey.length = 0; heapCell.length = 0;
        for (let i = 0; i < N; i++) if (val[i] === U) heapPush(i);
        st.work += N * 4;
      }
      let batchN = 0;
      const deferred = [];
      let guard = 0;
      while (heapKey.length && batchN < 16 && guard++ < 40 * N) {
        const [key, cell] = heapPop();
        if (val[cell] !== U) continue;
        const trueKey = activity[cell] + polArr[cell] * 0.05;
        if (trueKey > key && heapKey.length && trueKey < heapKey[0]) { heapPush(cell); continue; }
        if (polArr[cell] < 3.5 && batchN > 0) { deferred.push(cell); break; }
        decLevel++; // one level per batch cell keeps 1UIP analysis standard
        assign(cell, phase[cell], null);
        batchN++;
        decisions++;
      }
      for (const cell of deferred) heapPush(cell);
      if (!batchN) return null;
    }
  }

  // ---- reinforced BP: BP with a growing external field toward current beliefs ----
  // Polarizes to a complete configuration; tracks the lowest-cost grid seen.
  function rbpAttempt(st, rng, opts) {
    const grid0 = new Int8Array(N);
    const aLog = new Float64Array(N), bLog = new Float64Array(N), h = new Float64Array(N);
    for (let i = 0; i < N; i++) { aLog[i] = (rng() - 0.5) * opts.noise; bLog[i] = (rng() - 0.5) * opts.noise; }
    let bestCost = Infinity, bestGrid = null;
    const bel = new Float64Array(N);
    for (let sw = 0; sw < opts.maxSweeps; sw++) {
      if (st.work > st.budget) { st.aborted = true; break; }
      for (let y = 0; y < H; y++) {
        const L = lines[y];
        for (let x = 0; x < W; x++) L.wF[x] = sigmoid(bLog[y * W + x] + h[y * W + x]);
        st.work += L.costCount;
        lineWeightedMarginals(L, grid0);
        for (let x = 0; x < W; x++) { const idx = y * W + x; const ext = clampMsg(logit(L.marg[x]) - (bLog[idx] + h[idx])); aLog[idx] = (1 - opts.damp) * aLog[idx] + opts.damp * ext; }
      }
      for (let x = 0; x < W; x++) {
        const L = lines[H + x];
        for (let y = 0; y < H; y++) L.wF[y] = sigmoid(aLog[y * W + x] + h[y * W + x]);
        st.work += L.costCount;
        lineWeightedMarginals(L, grid0);
        for (let y = 0; y < H; y++) { const idx = y * W + x; const ext = clampMsg(logit(L.marg[y]) - (aLog[idx] + h[idx])); bLog[idx] = (1 - opts.damp) * bLog[idx] + opts.damp * ext; }
      }
      for (let i = 0; i < N; i++) {
        const m = 2 * sigmoid(aLog[i] + bLog[i] + h[i]) - 1;
        h[i] += opts.gamma * m;
      }
      if (sw % 8 === 7) {
        const g = new Int8Array(N);
        let pol = 0;
        for (let i = 0; i < N; i++) {
          const pr = sigmoid(aLog[i] + bLog[i] + h[i]);
          bel[i] = pr;
          g[i] = pr > 0.5 ? F : E;
          if (pr > 0.995 || pr < 0.005) pol++;
        }
        const c = totalCost(g, st);
        if (c < bestCost) { bestCost = c; bestGrid = g; }
        if (c === 0 && verify(g)) return { grid: g, bel, bestCost: 0 };
        if (pol === N && sw > 40) break;
      }
    }
    return { grid: null, bel, bestGrid, bestCost };
  }

  // ---- local search on complete grids (min-conflicts with tabu) ----
  // Cost of a grid = sum over lines of min flips to satisfy the line's clue (lineMinCost).
  function totalCost(grid, st) {
    let t = 0;
    for (const L of lines) { st.work += L.costCount; t += lineMinCost(L, grid); }
    return t;
  }

  function localSearch(grid, st, rng) {
    let total = totalCost(grid, st);
    let best = total, bestGrid = grid.slice();
    const weights = new Float64Array(nLines).fill(1);
    const tabu = new Int32Array(N).fill(-1);
    let sinceBest = 0, sinceWeight = 0;
    for (let step = 0; ; step++) {
      if (total === 0) return verify(grid) ? grid : null;
      if (st.work > st.budget) { st.aborted = true; break; }
      // Choose a violated line, biased by weight * cost.
      let li = -1, pick = rng(), acc = 0, wsum = 0;
      for (let j = 0; j < nLines; j++) if (lines[j].lineCost > 0) wsum += weights[j] * lines[j].lineCost;
      if (wsum <= 0) break;
      pick *= wsum;
      for (let j = 0; j < nLines; j++) {
        if (lines[j].lineCost <= 0) continue;
        acc += weights[j] * lines[j].lineCost;
        if (pick <= acc) { li = j; break; }
      }
      if (li < 0) li = 0;
      const L = lines[li];
      if (rng() < 0.2) {
        // Line re-optimization: replace this line by the completion minimizing the
        // weighted perpendicular cost (this line's own cost becomes 0).
        const isRow = li < H;
        const cF = L.cF, cE = L.cE;
        for (let i = 0; i < L.n; i++) {
          const pl = isRow ? H + i : i;
          const pos = isRow ? li : li - H;
          const idx = L.base + i * L.stride;
          const cur = grid[idx];
          const cwF = costWithCell(lines[pl], grid, pos, F);
          const cwE = costWithCell(lines[pl], grid, pos, E);
          const cwCur = cur === F ? cwF : cwE;
          const costF = cur === F ? lines[pl].lineCost : Math.min(cwF - 1, cwCur + 1);
          const costE = cur === E ? lines[pl].lineCost : Math.min(cwE - 1, cwCur + 1);
          cF[i] = weights[pl] * costF;
          cE[i] = weights[pl] * costE;
          st.work += L.S;
        }
        // DP over the line automaton minimizing sum of perpendicular costs.
        const S2 = L.S, INF = 1e18;
        const dp = L.dpBuf.fill(INF);
        const choice = L.choiceBuf;
        dp[0] = 0;
        for (let i = 0; i < L.n; i++) {
          const b0 = i * S2, b1 = (i + 1) * S2;
          for (let s = 0; s < S2; s++) {
            const v = dp[b0 + s]; if (v >= INF) continue;
            const e = L.emptyNext[s];
            if (e >= 0 && v + cE[i] < dp[b1 + e]) { dp[b1 + e] = v + cE[i]; choice[b1 + e] = E; }
            const f = L.fillNext[s];
            if (f >= 0 && v + cF[i] < dp[b1 + f]) { dp[b1 + f] = v + cF[i]; choice[b1 + f] = F; }
          }
        }
        st.work += L.costCount;
        let bs = -1, bv = INF;
        for (let s = 0; s < S2; s++) if (L.accept[s] && dp[L.n * S2 + s] < bv) { bv = dp[L.n * S2 + s]; bs = s; }
        if (bs >= 0) {
          const vals = L.valsBuf;
          let s = bs;
          for (let i = L.n - 1; i >= 0; i--) {
            const ch = choice[(i + 1) * S2 + s];
            vals[i] = ch;
            // find predecessor
            const rev = ch === F ? L.revFill[s] : L.revEmpty[s];
            let ps = rev[0];
            for (const cand of rev) {
              if (dp[i * S2 + cand] + (ch === F ? cF[i] : cE[i]) === dp[(i + 1) * S2 + s]) { ps = cand; break; }
            }
            s = ps;
          }
          const changedCols = new Set();
          for (let i = 0; i < L.n; i++) {
            const idx = L.base + i * L.stride;
            if (grid[idx] !== vals[i]) { grid[idx] = vals[i]; changedCols.add(isRow ? H + i : i); }
          }
          const oldLineCost = L.lineCost;
          total -= oldLineCost;
          st.work += L.costCount;
          lineMinCost(L, grid); // refresh this line's DP for the new grid (cost is 0)
          total += L.lineCost;
          for (const pl of changedCols) {
            const old = lines[pl].lineCost;
            st.work += lines[pl].costCount;
            lineMinCost(lines[pl], grid);
            total += lines[pl].lineCost - old;
          }
          if (total < best) { best = total; bestGrid = grid.slice(); sinceBest = 0; }
          else sinceBest++;
          continue;
        }
      }
      // Candidates: cells where a min-cost completion of this line disagrees with the grid.
      const t = lineOptimalCompletion(L, grid);
      st.work += L.S;
      let bestCell = -1, bestDelta = Infinity;
      const walk = rng() < 0.03;
      for (let i = 0; i < L.n; i++) {
        const idx = L.base + i * L.stride;
        if (t[i] === grid[idx] && !walk) continue;
        const nv = grid[idx] === F ? E : F;
        const pl = li < H ? H + i : i;
        const dLine = flipDelta(L, grid, i, nv);
        const dPerp = flipDelta(lines[pl], grid, li < H ? li : li - H, nv);
        const delta = weights[li] * dLine + weights[pl] * dPerp;
        st.work += L.S;
        if (walk) { bestCell = idx; if (rng() < 0.3) break; continue; }
        if (step < tabu[idx] && total + dLine + dPerp >= best) continue;
        if (delta < bestDelta) { bestDelta = delta; bestCell = idx; }
      }
      if (bestCell < 0) {
        // All candidates tabu: flip a random disagreement cell.
        const dis = [];
        for (let i = 0; i < L.n; i++) { const idx = L.base + i * L.stride; if (t[i] !== grid[idx]) dis.push(idx); }
        bestCell = dis.length ? dis[(rng() * dis.length) | 0] : L.base + ((rng() * L.n) | 0) * L.stride;
      }
      const x = bestCell % W, y = (bestCell / W) | 0;
      grid[bestCell] = grid[bestCell] === F ? E : F;
      tabu[bestCell] = step + 8 + ((rng() * 20) | 0);
      const oldR = lines[y].lineCost, oldC = lines[H + x].lineCost;
      st.work += lines[y].costCount + lines[H + x].costCount;
      lineMinCost(lines[y], grid); lineMinCost(lines[H + x], grid);
      total += lines[y].lineCost - oldR + lines[H + x].lineCost - oldC;
      if (total < best) { best = total; bestGrid = grid.slice(); sinceBest = 0; }
      else sinceBest++;
      sinceWeight++;
      if (best <= 10 && sinceBest > 600) break; // close enough: hand off to LNS repair
      if (sinceWeight > 1200) {
        // Guided local search: raise weights of persistently violated lines.
        sinceWeight = 0;
        for (let j = 0; j < nLines; j++) if (lines[j].lineCost > 0 && weights[j] < 100) weights[j]++;
      }
      if (sinceBest > 8000) {
        // Perturb: flip a few cells in violated lines.
        sinceBest = 0;
        const k = 8 + ((rng() * 16) | 0);
        for (let tt = 0; tt < k; tt++) {
          const viol = [];
          for (let j = 0; j < nLines; j++) if (lines[j].lineCost > 0) viol.push(j);
          if (!viol.length) break;
          const lj = viol[(rng() * viol.length) | 0];
          const LL = lines[lj];
          const idx = LL.base + ((rng() * LL.n) | 0) * LL.stride;
          grid[idx] = grid[idx] === F ? E : F;
          const xx = idx % W, yy = (idx / W) | 0;
          st.work += lines[yy].costCount + lines[H + xx].costCount;
          lineMinCost(lines[yy], grid); lineMinCost(lines[H + xx], grid);
        }
        total = 0;
        for (const LL of lines) total += LL.lineCost;
        if (total < best) { best = total; bestGrid = grid.slice(); }
      }
    }
    st.lsBestCost = best;
    st.lsBestGrid = bestGrid;
    return null;
  }

  // Large-neighborhood repair: unfix the cells of violated lines (plus a growing random
  // halo of extra lines) and re-solve the subproblem exactly. An unsatisfiable subproblem
  // means fixed cells outside the neighborhood are wrong, so the halo grows; after a large
  // halo still fails, perturb the best grid seen and restart the halo.
  function lnsRepair(grid, st, rng) {
    let cur = grid.slice();
    let bestCur = cur.slice(), bestTotal = Infinity;
    let halo = 0;
    for (let round = 0; round < 80; round++) {
      if (st.work > st.budget) { st.aborted = true; return null; }
      const total = totalCost(cur, st);
      if (total === 0) return verify(cur) ? cur : null;
      if (total < bestTotal) { bestTotal = total; bestCur = cur.slice(); }
      const violRows = [], violCols = [];
      for (let y = 0; y < H; y++) if (lines[y].lineCost > 0) violRows.push(y);
      for (let x = 0; x < W; x++) if (lines[H + x].lineCost > 0) violCols.push(x);
      const rowSet = new Set(violRows), colSet = new Set(violCols);
      for (let t = 0; t < halo; t++) {
        if (rng() < 0.5) rowSet.add((rng() * H) | 0); else colSet.add((rng() * W) | 0);
      }
      const partial = cur.slice();
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        if (rowSet.has(y) || colSet.has(x)) partial[y * W + x] = U;
      }
      const eg = { work: 0, budget: Math.min(st.budget - st.work, 25000000), aborted: false, bestUnknowns: Infinity, bestGrid: null };
      const r = exactSearch(partial, eg, null);
      st.work += eg.work;
      if (r) return r;
      if (eg.aborted) {
        if (halo === 0) return null; // even the violated-lines subproblem is too hard here
        halo = Math.max(0, halo - 6);
        continue;
      }
      halo += 6;
      if (halo > 66) {
        halo = 0;
        cur = bestCur.slice();
        for (let t = 0; t < 3; t++) {
          const y = violRows.length ? violRows[(rng() * violRows.length) | 0] : (rng() * H) | 0;
          const x = violCols.length && rng() < 0.7 ? violCols[(rng() * violCols.length) | 0] : (rng() * W) | 0;
          cur[y * W + x] = cur[y * W + x] === F ? E : F;
        }
      }
    }
    return null;
  }

  // Root BP beliefs on the empty grid (guidance for completing partial grids).
  function rootBeliefs(st, rng) {
    const grid0 = new Int8Array(N);
    const aLog = new Float64Array(N), bLog = new Float64Array(N);
    for (let i = 0; i < N; i++) { aLog[i] = (rng() - 0.5) * 0.2; bLog[i] = (rng() - 0.5) * 0.2; }
    for (let sw = 0; sw < 24; sw++) {
      for (let y = 0; y < H; y++) {
        const L = lines[y];
        for (let x = 0; x < W; x++) L.wF[x] = sigmoid(bLog[y * W + x]);
        st.work += L.costCount;
        lineWeightedMarginals(L, grid0);
        for (let x = 0; x < W; x++) { const idx = y * W + x; const ext = clampMsg(logit(L.marg[x]) - bLog[idx]); aLog[idx] = 0.5 * aLog[idx] + 0.5 * ext; }
      }
      for (let x = 0; x < W; x++) {
        const L = lines[H + x];
        for (let y = 0; y < H; y++) L.wF[y] = sigmoid(aLog[y * W + x]);
        st.work += L.costCount;
        lineWeightedMarginals(L, grid0);
        for (let y = 0; y < H; y++) { const idx = y * W + x; const ext = clampMsg(logit(L.marg[y]) - aLog[idx]); bLog[idx] = 0.5 * bLog[idx] + 0.5 * ext; }
      }
      if (st.work > st.budget) break;
    }
    const bel = new Float64Array(N);
    for (let i = 0; i < N; i++) bel[i] = sigmoid(aLog[i] + bLog[i]);
    return bel;
  }

  function completeGrid(partial, bel, rng, noise) {
    const g = partial.slice();
    for (let i = 0; i < N; i++) {
      if (g[i] !== U) continue;
      const pr = sigmoid(logit(bel[i]) + (rng() - 0.5) * noise);
      g[i] = rng() < pr ? F : E;
    }
    return g;
  }

  return {
    cells: N,
    solve(budget, salt = 0) {
      const seedBase = baseSeed + salt * 104729;
      const st = { work: 0, budget, aborted: false, bestUnknowns: Infinity, bestGrid: null };
      const finish = (grid) => ({ solved: !!grid, grid: grid ?? st.bestGrid ?? new Int8Array(N), work: st.work });
      const sub = (frac) => ({ work: 0, budget: Math.max(0, Math.min(Math.floor(budget * frac), budget - st.work)), aborted: false, bestUnknowns: st.bestUnknowns, bestGrid: st.bestGrid });
      const merge = (s2) => { st.work += s2.work; if (s2.bestUnknowns < st.bestUnknowns) { st.bestUnknowns = s2.bestUnknowns; st.bestGrid = s2.bestGrid; } };
      if (N <= 1600) {
        const s2 = sub(0.5);
        const r = exactSearch(new Int8Array(N), s2, null);
        merge(s2);
        if (r) return finish(r);
      }
      const attempts = [
        { thr: 0.999, damp: 0.5, noise: 0.2, maxSweeps: 24, maxBacktracks: 600, batchMax: 100000, maxNodes: 100000, randTopK: 1, valueSample: false, frac: 0.20 },
        { thr: 0.999, damp: 0.5, noise: 0.4, maxSweeps: 10, maxBacktracks: 100000, batchMax: 1, maxNodes: 300, randTopK: 5, valueSample: true, frac: 0.09 },
        { thr: 0.999, damp: 0.5, noise: 0.8, maxSweeps: 10, maxBacktracks: 100000, batchMax: 1, maxNodes: 300, randTopK: 5, valueSample: true, frac: 0.09 },
        { thr: 0.995, damp: 0.45, noise: 1.2, maxSweeps: 10, maxBacktracks: 100000, batchMax: 2, maxNodes: 400, randTopK: 4, valueSample: true, frac: 0.09 },
        { thr: 0.9995, damp: 0.35, noise: 0.05, maxSweeps: 16, maxBacktracks: 100000, batchMax: 1, maxNodes: 500, randTopK: 3, valueSample: false, frac: 0.09 },
      ];
      // Beliefs guide completion of partial grids for local search / LNS repair.
      const belSt = sub(0.04);
      const bel = rootBeliefs(belSt, mulberry32(seedBase ^ 0x9e3779b9));
      merge(belSt);
      const rowSampledGrid = (rng) => {
        const g = new Int8Array(N);
        const wF = new Float64Array(Math.max(W, H));
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) wF[x] = bel[y * W + x];
          const comp = sampleCompletion(lines[y], wF, rng);
          for (let x = 0; x < W; x++) g[y * W + x] = comp ? comp[x] : (rng() < bel[y * W + x] ? F : E);
        }
        return g;
      };
      const lsPhase = (frac, seedSalt) => {
        const s2 = sub(frac);
        const rng = mulberry32(seedBase + seedSalt);
        const starts = [
          () => completeGrid(st.bestGrid ?? new Int8Array(N), bel, rng, 0.3),
          () => rowSampledGrid(rng),
          () => completeGrid(st.bestGrid ?? new Int8Array(N), bel, rng, 1.6),
          () => rowSampledGrid(rng),
        ];
        for (let si = 0; si < starts.length; si++) {
          if (s2.work >= s2.budget) break;
          const lsSt = { work: 0, budget: Math.floor((s2.budget - s2.work) * (si === starts.length - 1 ? 0.55 : 0.4)), aborted: false, bestUnknowns: Infinity, bestGrid: null, lsBestGrid: null, lsBestCost: Infinity };
          let r = localSearch(starts[si](), lsSt, rng);
          s2.work += lsSt.work;
          if (r) { merge(s2); return r; }
          if (lsSt.lsBestGrid && lsSt.lsBestCost <= 40) {
            r = lnsRepair(lsSt.lsBestGrid, s2, rng);
            if (r) { merge(s2); return r; }
          }
        }
        merge(s2);
        return null;
      };
      const bpRun = (a) => {
        const s2 = sub(attempts[a].frac);
        const rng = mulberry32(seedBase + a * 2654435761);
        const r = bpAttempt(s2, rng, attempts[a]);
        merge(s2);
        return r;
      };
      let r = bpRun(0);
      if (r) return finish(r);
      let rbpBel = null, rbpGrid = null;
      const big = N > 2500;
      // Reinforced BP -> belief decimation / local search -> LNS chain.
      {
        const s2 = sub(0.30);
        const rng = mulberry32(seedBase + 31337);
        const rbSt = { work: 0, budget: Math.floor(s2.budget * 0.45), aborted: false, bestUnknowns: Infinity, bestGrid: null };
        const rb = rbpAttempt(rbSt, rng, { gamma: 0.04, damp: 0.5, noise: 0.4, maxSweeps: 420 });
        s2.work += rbSt.work;
        rbpBel = rb.bel; rbpGrid = rb.bestGrid;
        if (rb.grid) { merge(s2); return finish(rb.grid); }
        if (rb.bestGrid) {
          // Fix the most polarized cells from reinforced beliefs and finish exactly;
          // adapt the threshold: unsat -> fix fewer cells, aborted -> fix more.
          let thr = 0.99;
          for (let t = 0; t < 5 && s2.work < s2.budget * 0.75; t++) {
            const partial = new Int8Array(N);
            for (let i = 0; i < N; i++) partial[i] = rb.bel[i] > thr ? F : rb.bel[i] < 1 - thr ? E : U;
            const eg = { work: 0, budget: Math.min(s2.budget - s2.work, 40000000), aborted: false, bestUnknowns: Infinity, bestGrid: null };
            const rr = exactSearch(partial, eg, null);
            s2.work += eg.work;
            if (rr) { merge(s2); return finish(rr); }
            thr = eg.aborted ? Math.max(0.9, thr - 0.04) : Math.min(0.9999, thr + (1 - thr) * 0.7);
          }
          const lsSt = { work: 0, budget: Math.floor((s2.budget - s2.work) * 0.6), aborted: false, bestUnknowns: Infinity, bestGrid: null, lsBestGrid: null, lsBestCost: Infinity };
          r = localSearch(rb.bestGrid.slice(), lsSt, rng);
          s2.work += lsSt.work;
          if (!r && lsSt.lsBestGrid) r = lnsRepair(lsSt.lsBestGrid, s2, rng);
        }
        merge(s2);
        if (r) return finish(r);
      }
      // CDCL with conflict learning, guided by reinforced beliefs.
      {
        const s2 = sub(0.30);
        const rng = mulberry32(seedBase + 55555);
        if (!rbpBel) {
          const belSt = { work: 0, budget: Math.floor(s2.budget * 0.15), aborted: false, bestUnknowns: Infinity, bestGrid: null };
          const rb = rbpAttempt(belSt, rng, { gamma: 0.04, damp: 0.5, noise: 0.4, maxSweeps: 200 });
          s2.work += belSt.work;
          if (rb.grid) { merge(s2); return finish(rb.grid); }
          rbpBel = rb.bel; rbpGrid = rb.bestGrid;
        }
        r = cdclSolve(s2, rbpBel, rng, null, rbpGrid);
        merge(s2);
        if (r) return finish(r);
      }
      // LNS-CDCL: freeze confident cells from the reinforced-BP grid, let CDCL
      // repair the free remainder; expand the free set when frozen cells prove wrong.
      {
        const s2 = sub(0.30);
        const rng = mulberry32(seedBase + 424243);
        if (!rbpBel) {
          const belSt = { work: 0, budget: Math.floor(s2.budget * 0.15), aborted: false, bestUnknowns: Infinity, bestGrid: null };
          const rb0 = rbpAttempt(belSt, rng, { gamma: 0.04, damp: 0.5, noise: 0.4, maxSweeps: 200 });
          s2.work += belSt.work;
          if (rb0.grid) { merge(s2); return finish(rb0.grid); }
          rbpBel = rb0.bel; rbpGrid = rb0.bestGrid;
        }
        const rb = { bel: rbpBel, bestGrid: rbpGrid };
        if (rb.bestGrid) {
          const lineCostArr = new Float64Array(nLines);
          for (let li = 0; li < nLines; li++) { s2.work += lines[li].costCount; lineCostArr[li] = lineMinCost(lines[li], rb.bestGrid); }
          let thr = 2.6;
          const extraFree = new Uint8Array(N);
          let aborts = 0;
          for (let t = 0; t < 14 && s2.work < s2.budget; t++) {
            const free = new Uint8Array(N);
            for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
              const i = y * W + x;
              const lg = Math.abs(logit(rb.bel[i]));
              const broken = lineCostArr[y] > 0 || lineCostArr[H + x] > 0;
              const disagree = (rb.bel[i] > 0.5) !== (rb.bestGrid[i] === F);
              if (lg < thr || disagree || (broken && lg < thr + 3) || extraFree[i]) free[i] = 1;
            }
            for (let d = 0; d < t; d++) {
              const add = [];
              for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
                const i = y * W + x;
                if (free[i]) continue;
                if ((x > 0 && free[i - 1]) || (x + 1 < W && free[i + 1]) || (y > 0 && free[i - W]) || (y + 1 < H && free[i + W])) add.push(i);
              }
              for (const i of add) free[i] = 1;
            }
            const fixed = new Int8Array(N);
            let freeN = 0;
            for (let i = 0; i < N; i++) { fixed[i] = free[i] ? U : rb.bestGrid[i]; if (free[i]) freeN++; }
            const cst = { work: 0, budget: Math.floor((s2.budget - s2.work) * (t === 13 ? 0.95 : 0.5)), aborted: false, unsat: false, core: null, bestUnknowns: Infinity, bestGrid: null };
            r = cdclSolve(cst, rb.bel, rng, fixed, rb.bestGrid);
            s2.work += cst.work;
            if (r) break;
            if (freeN > 0.85 * N) break;
            if (cst.unsat && cst.core && cst.core.length) {
              const sorted = cst.core.slice().sort((a, b) => Math.abs(logit(rb.bel[a])) - Math.abs(logit(rb.bel[b])));
              const k = Math.max(6, Math.floor(sorted.length * 0.3));
              for (let j = 0; j < k; j++) extraFree[sorted[j]] = 1;
            } else if (cst.unsat) {
              thr = Math.max(0.7, thr - 0.5);
            } else {
              aborts++;
              if (aborts >= 2) break;
              thr = Math.min(4.6, thr + 0.4);
            }
          }
        }
        merge(s2);
        if (r) return finish(r);
      }
      r = bpRun(1);
      if (r) return finish(r);
      r = lsPhase(0.22, 7919);
      if (r) return finish(r);
      r = bpRun(2);
      if (r) return finish(r);
      r = bpRun(3);
      if (r) return finish(r);
      r = lsPhase(0.16, 104729);
      if (r) return finish(r);
      r = bpRun(4);
      if (r) return finish(r);
      const s3 = sub(Math.max(0, 1 - st.work / budget));
      const r3 = exactSearch(new Int8Array(N), s3, null);
      merge(s3);
      return finish(r3);
    },
  };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === F ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Total deterministic work budget for the whole set (line-DP cost units).
// Calibrated after the runtime-hardening pass (see REPORT.md): at 1.35e9 the
// worst local wall time over the practice set plus six generated sets is
// ~16 s, i.e. ~40 s at the sandbox's measured ~2.5x slowdown, inside the
// 60 s wall with margin; higher budgets bought at most one extra solve per
// several sets while pushing the worst set past 16 s locally.
const TOTAL_WORK = 1350000000;

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, p, solver: makeSolver(p), solved: false, grid: null, workUsed: 0 };
});
const weight = (q) => Math.pow(q.solver.cells, 1.6);

{
  const totalW = puzzles.reduce((a, q) => a + weight(q), 0);
  for (const q of puzzles) {
    const budget = Math.floor(TOTAL_WORK * 0.8 * (weight(q) / totalW)) + 300000;
    const r = q.solver.solve(budget);
    q.solved = r.solved; q.grid = r.grid; q.workUsed += r.work;
  }
}
let spent = puzzles.reduce((a, q) => a + q.workUsed, 0);
for (let pass = 2; pass <= 3; pass++) {
  const unsolved = puzzles.filter((q) => !q.solved);
  const remaining = TOTAL_WORK - spent;
  if (unsolved.length === 0 || remaining <= 0) break;
  const uW = unsolved.reduce((a, q) => a + weight(q), 0);
  for (const q of unsolved) {
    const budget = Math.floor(remaining * (pass === 3 ? 1 : 0.8) * (weight(q) / uW)) + 300000;
    const r = q.solver.solve(budget, pass === 3 ? 1 : 0);
    spent += r.work; q.workUsed += r.work;
    if (r.solved) { q.solved = true; q.grid = r.grid; }
  }
}
for (const q of puzzles) {
  mkdirSync(join(O, q.id), { recursive: true });
  writeFileSync(join(O, q.id, 'solution.txt'), gridText(q.p, q.grid));
}
