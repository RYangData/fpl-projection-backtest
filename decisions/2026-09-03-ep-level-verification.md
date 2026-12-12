# 2026-09-03 — "The expected points seems low" — verification

The user queried the EP level. Verified four ways. **The calculation is correct.** There is one
real bias, it is at the top of the distribution, it is ~7%, and it is a deliberate tradeoff.

## 1. Component decomposition against the FPL scoring rules — CORRECT
Added `project(..., explain={names})`, which emits every scoring component per fixture.
Haaland, GW3:

| component | value | check |
|---|---|---|
| appearance | 2.000 | 2 pts for 60+ min ✓ |
| goals | 2.967 | xG/90 0.637 × fixture 1.165 × 4 pts/goal = 2.968 ✓ |
| assists | 0.386 | xA/90 0.110 (already ×1.39 fantasy-assist) × 1.165 × 3 = 0.384 ✓ |
| def. contribution | 0.008 | P(DC) 0.004 × 2 ✓ |
| bonus | 1.143 | 28.2 bps/start × 0.040445 (FWD) = 1.140 ✓ |
| cards | −0.086 | ✓ |
| **pts if he starts** | **6.416** | sum = 6.418 ✓ |

Every term reconciles. Same done for Gabriel (DEF, clean sheet 1.897 = P(CS) 0.474 × 4) and
Lammens (GK, saves + CS). No missing or double-counted term.

## 2. FPL's own `ep_next` is NOT a benchmark — do not use it again
Our EP looked 50% below FPL's `ep_next` for top players (B.Fernandes 5.22 vs 12.50). But
`ep_next` **equals the `form` field for 593 of 626 players (95%)** and correlates 0.9866 with it.
It is a trailing average of recent points, not a forward expectation. Tell-tale: Tzolakis (a
goalkeeper) and Ajayi (a £4.0m defender) both at 10.0 — no defender has an expected 10 points.
This also puts the gate's "FPL xP scores 6.98 vs our 4.3" honest-limit note in doubt; that
comparison is worth re-auditing before it is quoted again.

## 3. Points-if-start vs realised points-per-start — UNBIASED
Removes P(start) from the comparison entirely. 247 players with 1+ start in 26-27:

| position | n | model | actual | ratio |
|---|---|---|---|---|
| GK | 22 | 3.336 | 3.000 | 0.899 |
| DEF | 95 | 3.602 | 3.389 | 0.941 |
| MID | 105 | 3.847 | 4.214 | 1.096 |
| FWD | 25 | 4.117 | 3.800 | 0.923 |
| **all** | **247** | **3.734** | **3.747** | **1.003** |

Two gameweeks, so noisy — but there is no systematic bias in the points model.

## 4. Walk-forward calibration — the real finding, at the top
| subset | n | predicted | actual | ratio |
|---|---|---|---|---|
| all rows | 29,757 | 1.008 | 1.156 | 1.147 |
| started (60+ min) | 7,815 | 2.441 | 3.824 | 1.567 |
| cameo (1–59 min) | 3,683 | 1.402 | 1.229 | 0.877 |
| did not play | 18,259 | 0.315 | 0.000 | — |

The 1.567 on starters is mostly the expected consequence of an UNCONDITIONAL projection: predict
`P(start) × pts_if_start`, then condition on him having started, and you recover ≈ 1/P(start).
Not a defect. The honest number is the aggregate, **1.147**, and it decomposes into two offsetting
errors — 0.315 × 18,259 spent on players who scored nothing, against 1.383 × 7,815 owed to
starters. Both are P(start) mass allocation, not points arithmetic.

By decile, the top end is under-projected: deciles 7–9 ratio 1.16–1.19, top decile **1.069**.

## Cause: shrinkage, and it is a deliberate tradeoff
`SHRINK_K = 9` pulls elite per-90 rates toward the positional prior. Sensitivity:

| shrink | prec@20 (ranking) | cal slope | top-decile ratio |
|---|---|---|---|
| 3.0 | 4.184 | 1.046 | 1.031 |
| 5.0 | 4.191 | 1.063 | 1.048 |
| 7.0 | 4.246 | 1.078 | 1.059 |
| **9.0 shipped** | **4.261** | 1.090 | 1.069 |
| 12.0 | 4.200 | 1.106 | 1.082 |
| 16.0 | 4.145 | 1.123 | 1.104 |

Less shrinkage buys level and sells ranking. **Squad selection depends only on ranking**, so
k=9 stays and the ~7% conservatism at the top is accepted and documented. Note MAE keeps
improving as k rises even while prec@20 falls — MAE is dominated by the ~60% of rows that score
zero, so it is the wrong metric to tune the top end on.

## Why the headline number LOOKED low
`47.93` is the sum of XI EP only. A gameweek score also includes the captain and autosubs:

| | |
|---|---|
| XI expected points (unconditional) | 47.93 |
| + captain doubling (Haaland) | 5.69 |
| + autosubs | 1.10 |
| **expected gameweek score** | **54.73** |
| + ~7% top-end conservatism | **≈58** |

Against a real FPL average of 50 (GW1) and 81 (GW2, a freak week). ~58 for an optimised squad is
sensible. Also: EP is UNCONDITIONAL — it already prices the ~7% chance each player does not
start. Conditional on all eleven starting, the same XI is worth **51.25** before the captain.

## Actions
- `project(..., explain=)` is now a permanent component-decomposition tool.
- New gate check: top-decile actual/predicted must stay in [0.95, 1.15] (currently 1.069). The
  aggregate slope hid this; nothing was guarding the level for the players you actually own.
- **Consequence worth acting on:** EP gains are ~7% understated while a transfer hit is a fixed
  −4, so the model is slightly too reluctant to take hits. Break-even on a −4 should be a
  reported gain of ~3.7, not 4.0.
- Do not quote `ep_next` or FPL `xP` as a benchmark until re-audited.
