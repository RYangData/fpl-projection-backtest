# 2026-09-16 — the current-season blend was itself too slow

## The complaint

> "konsa's starting a lot of games why is it sitll 0.6"

GW5 projection, Ezri Konsa (ARS, DEF), provenance tag as shipped:

```
fitted(absent=0,w=0.75,floored 0.83->0.83 on season 0.92,blend 0.83->0.59 on 2/4 starts)
```

26-27 to date: **0 min, 11 min, 90, 90.** Prior four seasons: **37, 35, 33, 34 starts.** He has
started his way into the Arsenal XI and the model called him a 59% starter.

## Why

`core.p_start_fitted` blends the logistic prior toward the current-season start rate:

```
n = 4, obs = starts/n = 2/4 = 0.50, w = n/(n+k) = 4/5.5 = 0.727
0.727 * 0.50 + 0.273 * 0.83 = 0.590
```

`obs` is an **unweighted season-to-date mean**. Gameweek 1 counts exactly as much as last
Saturday, so a monotone trajectory into the XI — 0, 0, 1, 1 — reports 0.50, the same number as
1, 1, 0, 0, a player who has just been dropped.

This is the **fourth instance of LEARNINGS 4b** and the most embarrassing, because the blend was
added *specifically* to fix a statistic that could not see a role change. Its own statistic could
not see a role change either. Same bug, one level down.

Not one player. `availability.audit()` check (4), live GW5 projection: **18 of 171** players who
started **both** of the last two gameweeks read P(start) < 0.60 — Konsa 0.59, Mings 0.38,
Maatsen 0.23, Adams 0.50, Schuster 0.24.

## The fix

Recency-weight the observed rate, and use the effective sample size in the blend weight:

```
w_i  = lam ** (gameweeks ago)          lam = CURRENT_SEASON_BLEND_LAMBDA = 0.7
obs  = sum(w_i * s_i) / Neff
Neff = sum(w_i)                        <- replaces n in w = n/(n+k)
```

`Neff` matters as much as the weighting. Discounting old gameweeks genuinely throws information
away, so the blend must not go on claiming four gameweeks of evidence while using 2.53 of it —
otherwise the rule is overconfident by construction, which the calibration column would catch.

`k` is unchanged at 1.5. One new parameter, not two.

Konsa: `Neff` 2.53, `obs` 0.671, `w` 0.628 → **0.730**, and the audit is clean.

## Measurement

The gate cannot referee this — `backtest/engine.py` is a separate path with its own P(start), so
`test_gate.py`/`test_squad.py` are blind to every parameter in this file. `CURRENT_SEASON_BLEND_K`
was justified in 2026-09-03 by a walk-forward log-loss and calibration replay, but that replay
lived in a scratch script and was lost. It is now **`backtest/replay_start_blend.py`**.

Design, mirroring production one season earlier: prior = logistic on the **24-25 axis only** (the
shipped `START_WEIGHTS` *are* the 24-25 fit), evidence = starts observed in 25-26 rounds 1..g-1
counting only rounds the player was registered for, label = did he start round g. 478 established
players, 17,202 player-gameweeks.

Log-loss / ECE, at k=1.5 throughout:

| rule | ALL | n=1..8 | n=2..5 |
|---|---|---|---|
| logistic only (pre-2026-09-03) | .4804 / .0908 | .4477 / .0816 | .4497 / .0859 |
| current-season rate only | .5641 / .0479 | .9787 / .0684 | 1.1172 / .0836 |
| **flat mean (shipped until today)** | **.3583 / .0343** | **.3458 / .0351** | **.3661 / .0481** |
| recency lam=0.6 | .3192 / .0293 | .3291 / .0330 | .3499 / .0372 |
| **recency lam=0.7  ← taken** | **.3196 / .0248** | **.3308 / .0312** | **.3525 / .0372** |
| recency lam=0.8 | .3237 / .0180 | .3340 / .0278 | .3561 / .0399 |

**Stratifying by `n` is the load-bearing part of that table.** An unstratified win could have come
entirely from late-season rows where `w` is nearly 1 and no transfer decision is left to make. It
does not: the win holds at n=2..5, which is where Konsa sat.

lam = 0.6, 0.7 and 0.8 all beat the flat rule on **both** metrics in **all three** strata, so this
is a plateau, not a knife edge — the same robustness property k has. 0.7 is the middle of it.
lam=0.5 has marginally the best log-loss overall (.3152) but its ECE at n=1..8 (.0389) is no
better than the flat rule's, so it is not taken. LEARNINGS 6: check calibration separately.

## The risk that had to be checked

Lowering `Neff` pulls **everyone** back toward the prior — including a benchwarmer who should stay
down. That is the model's most expensive error class (22.6% of the old engine's top-20 picks
played zero minutes). Checked by what the evidence looks like rather than by totals:

| population | flat k=1.5 | recency lam=0.7 | n |
|---|---|---|---|
| no starts yet | .0847 / .0120 | **.0836 / .0104** | 7,387 |
| started every eligible gameweek | .3432 / .0471 | **.3296 / .0435** | 1,568 |
| **mixed record — a trajectory exists** | .6063 / .0554 | **.5292 / .0362** | 8,247 |

No regression on the dangerous population (the zero-minute cap already dominates there). The
entire win is in the **mixed** stratum — log-loss −12.7%, ECE −35% — which is exactly Konsa's
population, and exactly where a flat mean destroys the information.

Beta-smoothing the weighted rate was re-tried, having been rejected for the flat rule in
2026-09-03, and again costs log-loss at every a>0 (.3196 → .3196 → .3245 at a = 0 / 0.25 / 0.5).
Not taken.

The replay asserts parity with `core.p_start_fitted` on 800 real cases before reporting anything,
because a second implementation of one idea is this repo's most productive bug source (LEARNINGS 2)
and a drifted harness would referee the wrong rule.

## Left alone deliberately

`core.newcomer_projection` blends the price-bracket prior against a flat mean too. Its k is 0.5,
so at n=4 it is already 89% rate and recency could barely move it — and there is no replay
covering the newcomer prior. Unmeasured, therefore unchanged.

## Gates

`test_core` / `test_market` / `test_gate` / `test_squad` / `test_optimiser` all pass; the audit is
clean (was 1 failure). Gate and squad backtest are numerically **unchanged**, which is the
expected result and confirms nothing leaked into the `engine.py` path.
