# 2026-11-04 — an empty form window is "no evidence", not "a rate of zero"

## The complaint

> "n jackson should be higher"

GW10 projection, Nicolas Jackson (AVL, FWD, £7.0m, 25.5% owned):

```
if_start 2.51   P(start) 0.67   EP 1.54      xg90 = 0.0   xa90 = 0.0
fitted(absent=6,w=0.00,blend 0.01->0.67 on 8/9 starts, Neff 3.20,...)
```

26-27 to date: 8 starts in 9, scores 6, 9, 2, 13, 9 over the last five.

## Why — two separate things, only one a bug

**1. A real bug: `player_rates()` turns an empty window into a zero rate.** `rate()` returns
`0.0` when a window holds no minutes. Jackson spent all of 25-26 on loan at Bayern, so both his
38-gameweek and 6-gameweek windows are empty and `xg90 = xa90 = 0.0` exactly: no goals and no
assists expected from a striker who has started eight of nine. `shrink_rate()` already returns
the positional prior when `mins = 0`; the early `return 0.0` bypassed it.

**2. Not a bug, and not changed: P(start) 0.67.** The logistic prior is 0.01 because his
history ends in six absent gameweeks, and the blend (k = 1.5) lifts it to 0.67 on 8/9 starts. See
the measurement below — the evidence does not support loosening it.

## The fix (narrow)

If BOTH windows of a stat hold zero minutes, use the positional prior (xG, xA, DC). Nothing else
changes. Players with long-form minutes but an empty short window (Kudus, Grealish, Ndoye,
Timber) are deliberately left as they were.

20 of 602 players move. Jackson `if_start 2.51 -> 4.19`, `EP 1.54 -> 2.64`. The rest are mostly
newly-arrived Ipswich starters: O'Shea 2.17 -> 3.39, Davis 2.04 -> 3.22, Enciso 2.04 -> 3.36 —
all with P(start) ~0.8-0.97 and previously projecting like benchwarmers.

## Measurement — what it does and does not show

Walk-forward replay on 25-26, GW8-38, starters with 60+ minutes, predicted xG+xA per 90 against
the realised xG+xA in that gameweek:

| cohort | n starts | current | fixed | realised | MSE gain, 95% CI |
|---|---|---|---|---|---|
| both windows empty | 2 | 0.000 | 0.206 | 0.125 | +0.0233 [-0.0140, +0.0606] |
| short window empty, long form present | 31 | 0.063 | 0.212 | 0.130 | -0.0034 [-0.0275, +0.0221] |

**Both samples are far too small to decide anything.** The first cohort is the case this fix
handles; two starts cannot confirm it, but a rate of exactly zero for a starting forward is not
defensible on logic alone. The second cohort straddles the realised value (current too low by
0.067, the alternative too high by 0.082) with a CI spanning zero, which is why it is excluded.

## P(start): measured, and the answer is "leave it"

Walk-forward on 26-27 GW2-9, fitted-path players, recency-weighted blend, log loss at k = 1.5
(shipped) vs k = 0.5 (the newcomer constant), by logistic-prior threshold:

| prior below | players | k = 1.5 | k = 0.5 | change |
|---|---|---|---|---|
| 0.10 | 16 | 0.4873 | 0.5024 | +0.0151 (worse) |
| 0.15 | 20 | 0.4401 | 0.4584 | +0.0183 (worse) |
| 0.25 | 39 | 0.3974 | 0.3890 | -0.0083 |
| 0.35 | 62 | 0.4144 | 0.4024 | -0.0120 |

The deep-absence group — Jackson's group — does WORSE with faster trust in this season's starts.
The gain at wider thresholds comes from mid-prior players and flips sign with the threshold.
Not shipped. Re-test around GW15 with more rows.

## Gates

- `tests/test_core.py` ALL CHECKS PASSED (availability audit 0 problems).
- `tests/test_gate.py` GATE PASSED. `tests/test_optimiser.py` PASSED (4 checks).
- `backtest/squad_backtest.py` unchanged (h1 47.5, h3 46.4, h5 46.1 pts/gw). Expected: the
  backtest engine is a separate code path that skips players with no minutes, so it cannot see
  this. The live audit and the replay above are the only evidence.
- Top-20 GW10 eyeball: all established players, no newcomer promoted.

## Still open

The live projection takes its "short form" from the last six gameweeks of LAST season (GW33-38)
at a weight of 0.7, and never uses this season's xG/xA, although the bootstrap carries them
(Jackson: 2.16 xG and 0.88 xA in 637 minutes, i.e. 0.31 and 0.12 per 90 — about positional
average, against five goals scored). That is a larger question than this fix and needs its own
measurement.
