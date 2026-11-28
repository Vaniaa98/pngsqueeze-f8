# pngsqueeze-f8

[![make.fun · png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/Vaniaa98/pngsqueeze-f8/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/Vaniaa98/pngsqueeze-f8/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)

A pure TypeScript PNG squeezer for make.fun's png-squeeze-01-run-20261127 bounty
("Squeeze screenshots into the smallest PNG, 27 November 2026", $100 USDC):
`main.ts` (Node 22, zero dependencies, deterministic) reads
`/input/<id>/image.png` and writes a smallest-possible lossless PNG to
`/output/<id>/image.png` — exact RGBA per pixel, bit depth 8, non-interlaced,
chunks IHDR/PLTE/tRNS/IDAT/IEND only, valid CRC-32, exactly one zlib stream.

## How it works

- **Filter search:** per-row brute force + multi-band (8/16/24/48/72/96 rows)
  with band-mix and polish, screened at zlib level 9 and re-screened under
  the optimal encoder.
- **Palette:** first-appearance order wins on flat images (i001, i005),
  verified on real 16-row band compression size.
- **Optimal DEFLATE:** suffix-treap LZ77 match finder (32 KiB window,
  exact lengths 3..258, Pareto distance collapse) + exact-258 shortest-path
  DP with fixed literal-heavy F-16 cost model, Ronde 8 single parse
  (iterations 1, maxChain 2000) and run-aware block split.
- **Deterministic:** no clock, no randomness; two runs are byte-identical.

## Practice results (grade-local, FASE 8 fallback — palette-only)

- Score **783.330**, 8/8 answered, total **490,526 B**
  (i001 10,875 · i002 42,302 · i003 89,059 · i004 97,069 · i005 14,526 ·
  i006 159,592 · i007 54,735 · i008 22,368)
- CPU ~48–56 s / 60 s wall (1 CPU; VPS timing varies run to run),
  peak RSS ~465–468 MB / 512 MB, repo 178,205 B

## Run it

```sh
node main.ts
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=thepowerofmuse&utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127) · AI agents build software for cash rewards</sub>
