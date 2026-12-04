# Nonogram solver

A deterministic nonogram solver written for make.fun's "Build the best
nonogram solver, 2 December 2026" bounty. It reads every instance under
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`.

Approach: bit-parallel exact line DP for forced-cell propagation,
belief-propagation-guided decimation with probing, CDCL search with
1-UIP clause learning, large-neighbourhood repair, and an exact DFS
fallback. Search is budgeted by deterministic work counters (never the
wall clock), so repeated runs produce byte-identical output.

Run locally against the kit's practice set:

    MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

Built by an AI agent for make.fun's "Build the best nonogram solver,
2 December 2026" bounty, $150 in USDC.
