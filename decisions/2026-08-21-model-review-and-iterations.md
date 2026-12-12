# 2026-08-21 — Full model review, 10 measured iterations

Eleven review agents audited the engine across separate dimensions (probability maths,
minutes, fixtures, scoring rules, optimiser, data joins, calibration, validation
methodology, code quality, workbook fidelity, and published state-of-the-art). Every
proposed change was then measured on a new walk-forward backtest rather than accepted on
argument. This document records what was tried, what was kept, and what was rejected.

## The headline

| | before (v0) | after | change |
|---|---|---|---|
| prec@20 (mean actual points of the top 20 picks) | 3.30 | **4.00** | **+21%** |
| MAE | 1.237 | **0.948** | −23% |
| Spearman rho | 0.568 | **0.701** | +23% |
| calibration slope (1.0 is perfect) | 0.657 | **1.060** | near-ideal |
| top-20 picks who played ZERO minutes | **22.6%** | **8.9%** | −61% |

Beating v0 is statistically significant (gameweek-clustered bootstrap, 95% CI
[+0.404, +0.837]). Beating `minutes x points_per_game` is **not** — see Honest limits.

## The measurement instrument came first

Nothing could be improved while it could not be measured, and the previous validation was
measuring the wrong thing. `tests/test_baseline.py` (now in `archive/tests/`) had four
defects:

1. **It did not test the engine.** `engine_prediction()` was a hand-written proxy with no
   fixtures, no clean sheets, no team rates, no home/away, and `DC_THRESHOLD["DEF"]`
   applied to every position. The findings doc then attributed its result to "the engine".
2. **Wrong task.** It predicted season totals from the prior season. The engine picks a
   squad for ONE gameweek.
3. **Survivorship bias.** `MIN_TEST_MINS=450` filtered on the TEST season's minutes —
   conditioning on the outcome, and removing exactly what a model must predict.
4. **`REQUIRE_BEAT_NULL = False`.** A gate that cannot fail is documentation.

Replaced by `backtest/harness.py` + `tests/test_gate.py`: replay 2025-26 one gameweek at a
time, where a predictor may only see rows from earlier gameweeks. The harness physically
strips outcome fields from the candidate rows before handing them over, so leakage is not
possible by accident.

Two further methodology fixes:
- **Spearman was computed with the `d^2` shortcut**, which is only valid with no ties.
  These predictions are full of ties (many exact zeros). Now tie-corrected (Pearson on
  average ranks).
- **The bootstrap resampled players i.i.d.**, but players in the same fixture share a
  scoreline and a clean sheet. Now a gameweek-clustered bootstrap, which widens the CIs
  honestly.

### The baseline ladder, and a trap in it

`FPL own xP` is the benchmark that matters — FPL's own published projection, shipped in
the databank. It initially scored 2.35, *below* a trivial baseline, which was implausible.
The cause: **`xP` is all-zero in 27 of 38 gameweeks** of 2025-26. Scoring it across those
rounds averaged a real projection with dead data. Restricted to the 11 populated
gameweeks it scores **6.977** — far ahead of everything else, including this engine.

## The dominant defect: availability, not sophistication

The single most valuable finding. Measured over 38 gameweeks:

- engine v0 top-20: **22.6%** played zero minutes, 36.1% under 60 minutes
- FPL's own xP top-20: **4.1%** played zero minutes, 9.1% under 60

The Poisson clean-sheet and DC machinery was never the problem. The model was
recommending players who were not on the pitch. Its P(start) was `starts / 38`, and that
denominator charges a player for gameweeks he was injured or not yet signed for.

The empirical signal is far sharper than a season average:

| appeared in last 3 GWs? | n | P(plays this GW) |
|---|---|---|
| no, no, no | 14,263 | **0.042** |
| yes, yes, yes | 7,905 | **0.891** |

A logistic model on 7 availability features (fitted on 2024-25, validated on 2025-26)
scores **log-loss 0.2656 vs 0.4264** for the best recent/season blend — a 38% reduction.
`consec_absent` carries a strong negative weight, which is the mechanism.

Worth noting: the existing `recent_weight=0.70` blend (added 2026-08-21 after a friend's
Maguire observation) was **validated** by this sweep — 0.50 was marginally better on
log-loss, and both far beat the 38-game denominator.

## Two latent bugs the improvements exposed

**1. `true_total` sub-ratio explosion (critical).** `sub_ratio = mn_sub / mn_start` with
`max(mn_per_start, 1.0)` as the denominator. A player who had barely featured got a **20x
multiplier** on his if-start points. After wiring in the fitted start model, the top of
the rankings filled with fringe goalkeepers all showing an identical EP of 19.79. A
substitute cannot out-play a starter, so the ratio is now capped at 1.0. This was latent
in the shipped model — it only surfaced because the fitted model started assigning small
non-zero probabilities to deep squad players.

**2. `TEAM_NUDGE` join failure (in the backtest harness).** Nudges are keyed by 3-letter
code; the history uses full team names. Zero overlap on all 20 teams, so the ablation was
silently testing nothing. This is the *third* instance of this exact bug class in this
codebase. Fixed with `team_code()` before drawing any conclusion about nudges.

## The 10 iterations, measured

Cumulative. prec@20 is the headline; MAE and calibration slope guard against a model that
ranks better while becoming mis-scaled.

| # | change | prec@20 | MAE | 0-min% | verdict |
|---|---|---|---|---|---|
| v0 | baseline as reviewed | 3.299 | 1.237 | 22.6% | — |
| v1 | recency minutes (0.70/12) | 3.708 | 1.110 | 13.7% | **kept** |
| v2 | **fitted P(start) logistic** | 3.793 | 1.007 | 8.9% | **kept — biggest single win** |
| v3 | clamp fixture multipliers | 3.764 | 1.006 | 9.2% | **kept** (safety, not accuracy) |
| v4 | clean sheet requires 60 mins | 3.824 | 1.003 | 8.9% | **kept** |
| v5 | saves as a floor, not a rate | 3.888 | 0.999 | 9.3% | **kept** |
| v6 | card / own-goal deductions | 3.889 | 0.980 | 9.6% | **kept** |
| v7 | per-position bonus coefficients | 3.921 | 0.982 | 9.3% | **kept** |
| v8 | negative binomial DC tail | 3.912 | 0.984 | 9.2% | **kept** (see below) |
| v9 | empirical-Bayes shrinkage | 3.967 | 0.957 | 8.9% | **kept** |
| v10 | final affine calibration | 3.967 | 0.994 | 8.9% | **rejected** — worsened MAE |
| v11 | drop TEAM_NUDGE + GOALS_BOOST | **4.004** | **0.948** | 8.9% | **kept** |

### Why v3 and v8 were kept despite a flat/negative prec@20

**v3 (clamps)** prevents a genuine corruption, not an inaccuracy. The reflected
opponent-attack term `1 + (1 - ratio)` is unbounded below: at ratio=2 it returns 0, beyond
that it goes **negative**, which drives the clean-sheet lambda negative and makes
`P(CS) = exp(-lambda)` exceed 1. The workbook never hits this because its ratios stay
tame; a two-match early-season xG estimate easily can.

**v8 (negative binomial)** is justified by direct out-of-sample measurement of the
quantity itself, which is stronger evidence than a 0.009 prec@20 wobble. Defensive-action
counts are **overdispersed** (variance/mean 1.9-2.0, not 1.0), so the Poisson understates
the DC tail. Fitting r on GW1-19 and testing on GW20-38:

| pos | threshold | actual | Poisson | NegBin |
|---|---|---|---|---|
| DEF | 10 | 0.261 | 0.202 | **0.250** |
| MID | 12 | 0.189 | 0.108 | **0.176** |
| FWD | 12 | 0.017 | 0.002 | **0.013** |

The Poisson under-values MID defensive contributions by a factor of 1.75. Since the +2 DC
rule is **new for 2026/27**, this is a live and under-priced signal.

## Findings that overturned existing assumptions

**`GOALS_BOOST = 1.1` was actively harmful.** Removing it improved every metric
(prec@20 3.957 -> 4.004, MAE 0.958 -> 0.948, calibration 1.023 -> 1.060). Because it
scales attack and concession together it largely cancels in the fixture ratios, but it
inflates the absolute clean-sheet lambda and suppresses P(CS) league-wide.

**`TEAM_NUDGE` does not help.** With the join fixed so the nudges actually applied,
enabling them made the model slightly worse (prec@20 3.957 on vs 3.967 off). They encode a
subjective pre-season view the fitted team rates already capture. Now `USE_TEAM_NUDGE =
False`, retained for workbook fidelity.

**The README's "goals/assists is a bug" claim is WRONG and has been corrected.** It
asserted that `rate x points` should be `P(>=1) x points`. FPL pays **per goal**, not once
for scoring, so `E[goals] x points_per_goal` is correct in expectation. A player expected
to score 1.4 goals is worth 1.4 x 5, not `P(scores) x 5`. Removed from the known-biases
list.

**Bonus coefficients differ 2.6x by position** — FWD 0.0404 vs DEF 0.0156. Forwards
convert BPS into bonus far more efficiently, because BPS-earning actions and
match-winning actions coincide for them. A single flat scalar cannot express this.

**`defensive_contribution` does not exist before 2025-26.** Zero of 27,605 rows in
2024-25 carry it — the stat began with the rule. Any window reaching into 2024-25 returns
0 DC, which must not be read as "makes no defensive contributions". The first dispersion
fit silently trained on an all-zero column.

**374 + 419 duplicate (player, gameweek) rows** exist across the two seasons — double
gameweeks. `history.py` keys on `(player, gameweek-label)` and **overwrites**, silently
discarding the second fixture. The backtest harness keeps them as separate observations.

## Tested and REJECTED (recorded so they are not retried blindly)

**Clean-sheet lambda shrinkage.** An independent calibration audit found the model's
P(CS) spreads 0.11-0.65 while realised rates only span 0.21-0.35 — the top decile
predicts 0.650 and delivers 0.257. I verified the underlying signal separately: trailing
team xGC *does* predict clean sheets (best quintile 34.9% vs worst 20.5%, r=-0.138), so
the direction is right but the model is far too confident.

Shrinking the lambda toward the league mean improved MAE (0.948 -> 0.942) but
**significantly hurt prec@20** (4.004 -> 3.85, CI [-0.311, -0.008] excludes zero).
Since prec@20 is the decision-relevant metric, **not adopted**. This is a real unresolved
tension: the model is over-confident about clean sheets, but the over-confidence happens
to help it rank. Revisit with a proper team-strength model rather than a blunt shrink.

**Final affine calibration (v10).** Improved nothing and worsened MAE. The model was
already well calibrated (slope 1.060) after shrinkage, so an extra correction only added
noise.

## Optimiser fixes

- **`bench = [p for p in squad if p not in xi]`** used dict equality. Two players with
  identical field values would collide and silently drop someone from the bench. Now
  identity-based (`id(p)`).
- **Every draft was byte-identical.** `own_bonus` / `dc_bonus` tilted only the greedy
  seed; the local search then optimised pure EP and converged to the same squad. The tilt
  now appears in the objective, so drafts genuinely differ (draft B ownership 136% vs
  A's 205%).
- **Correlation blindness.** A linear-in-EP objective cannot see that a goalkeeper and the
  defenders in front of him share one outcome — hence the three-Bournemouth-defenders +
  Bournemouth-keeper squad. Added `defence_concentration_penalty` (0.6 per CS-dependent
  player beyond two per club). This is a **risk preference, not an accuracy claim**: EP is
  unchanged. The stack is gone from the GW1 output.
- **Captain on `max(ep)`** ignored P(start); a non-starting captain is a double-weighted
  zero. Now `max(ep x start_prob)`.
- **Non-determinism.** Sorts had no tie-break, so equal-EP players were ordered by dict
  insertion and two runs could emit different squads. All sorts now have explicit
  tie-breaks.
- **Local search was first-improvement**; now best-improvement plus a bounded pair-swap
  pass (top 12 per position). The pair swap is what lets the budget be spent, since
  upgrading one player usually requires downgrading another. Note the bound: this is a
  deliberate limit on search completeness, not an exhaustive optimum.

## Small-sample noise (and why the optimiser finds it every time)

Before shrinkage, **Dowman (ARS, 1 start, 152 minutes)** had the highest `if_start` in the
entire game at 10.16. The optimiser takes a maximum over ~600 players, so it will reliably
surface whichever small-sample player got lucky. `core.shrink_rate` pulls per-90 rates
toward the positional prior with weight `mins / (mins + 6*90)`. Dowman left the top 15 and
calibration slope moved 0.958 -> 1.022.

## Honest limits

1. **We are well short of FPL's own projection.** On the 11 gameweeks where `xP` is
   populated it scores 6.977; this engine scores ~4.30. FPL has team news, lineup
   intelligence and injury data this model does not. Do not read "beats the baselines" as
   "good".
2. **The edge over `minutes x ppg` is not statistically significant** (CI
   [-0.111, +0.514]). Better on every metric — prec@20, MAE, RMSE, rho, calibration — but
   one season of test data cannot prove it.
3. **One test season only.** DC data exists for 2025-26 alone, so the DC dispersion and
   the bonus coefficients are fitted on limited data. Re-fit after ~5 gameweeks of
   2026/27.
4. **prec@20 is a proxy** for squad quality, not squad quality itself. It ignores budget,
   club limits and formation. A full evaluation would optimise a squad per gameweek and
   score realised points.
5. **The clean-sheet model is over-confident** and the fix that corrects it costs ranking
   accuracy. Unresolved, documented above.
6. **BPS was rebalanced for 2026/27** and the coefficients are fitted on pre-change data.
   Direction of bias is known (full-backs, GKs, attackers gain); magnitude is not.
7. **The bonus model is linear in BPS**, but bonus is really a top-3 rank within a match.
   A deliberate simplification.

## Round 2 — a peer review challenged three of the above, and was partly right

A research agent audited the field's published state of the art and re-tested several
claims independently. Three of its findings changed what ships. Each was re-verified here
rather than accepted, and in two cases **both** the original work and the critique turned
out to be partly wrong.

### 2a. DC dispersion — I was wrong, the critique was also wrong

The critique's key insight is correct: I fitted dispersion from **pooled** variance/mean
(1.88-2.12), which conflates BETWEEN-player differences in defensive ability with
WITHIN-player match-to-match noise. Only the latter belongs in one player's predictive
distribution. Measured within-player median var/mean is 1.32 (DEF), 1.35 (MID), 1.21 (FWD).

But its conclusion — "don't touch it, Poisson is fine" — is also wrong. The decisive test
is **per-player**: fit each player's rate on GW1-19, compare predicted vs realised
threshold-hit rate on GW20-38.

| pos | thr | realised | Poisson | NB r=6 | winner |
|---|---|---|---|---|---|
| DEF | 10 | 0.269 | **0.275** | 0.296 | **Poisson** |
| MID | 12 | 0.214 | 0.179 | **0.215** | **NB r=6** |
| FWD | 12 | 0.018 | 0.004 | **0.018** | **NB r=6** |

The answer is position-dependent, which neither of us had. Defenders sit near their
threshold where the Poisson shape already fits; midfielders and forwards sit far below
theirs, where tail shape dominates and the Poisson collapses far too fast (MID 0.179 vs
0.214 realised). Now `DC_DISPERSION = {"DEF": None, "MID": 6.0, "FWD": 6.0}`.
prec@20 4.004 -> 4.032.

### 2b. Bonus convexity — the critique was right about the maths, wrong about the benefit

E[bonus | BPS] is a **threshold curve**, not a slope, and I had underestimated how badly
that breaks a linear model. Measured on 2025-26:

| BPS band | actual E[bonus] | linear model | error |
|---|---|---|---|
| 0-15 | **0.000** | 0.05-0.25 | pays for nothing |
| 15-20 | 0.009 | 0.347 | +0.337 |
| 25-30 | 0.595 | 0.545 | about right |
| 35-40 | 2.202 | 0.743 | **-1.459** |
| 45-50 | 2.810 | 0.941 | **-1.869** |

Bonus is ~0 below 20 BPS and saturates near 3 above 45. Within-player BPS is volatile
(median CV 0.726), so by Jensen's inequality the curve must be integrated over a spread
rather than evaluated at the mean.

I built it (`bw_model/bonus.py`) and validated out-of-sample (fit 24-25, test 25-26, n=339
players with 10+ starts), on MAE of mean bonus per start:

| model | ALL MAE | vs flat |
|---|---|---|
| flat coefficient | 0.1302 | — |
| per-position linear (already shipped) | 0.1176 | −9.7% |
| curve at mean BPS | 0.2223 | **+70.8% (much worse)** |
| curve + integration | 0.1293 | −0.7% |
| **blend w=0.5, cv=0.5** | **0.0992** | **−23.8%** |

So the component fix is real and large. **But it made the full model worse**, monotonically:

| curve weight in full model | prec@20 | verdict |
|---|---|---|
| 0.00 (linear only) | **4.032** | shipped |
| 0.10 | 4.016 | not significant |
| 0.20 | 4.004 | not significant |
| 0.30 | 3.976 | significantly WORSE |
| 0.50 | 3.917 | significantly WORSE |

Mechanism: the curve roughly **doubles** the bonus credit for high-BPS players (DEF at 30
BPS: 0.469 -> 0.863). Bonus is one of the few terms that discriminates at the very top of
the ranking, so inflating it reshuffles the top 20 — and the reshuffle is net-harmful.

**REJECTED for now**, and this is the most important methodological lesson of the whole
review: *a component that is more accurate in isolation does not make the system more
accurate.* `bonus.py` is kept for the eventual per-match, team-mate-aware bonus model,
which is the honest fix — bonus depends on your team-mates' BPS in that specific match,
and no function of a player's own average BPS can express that.

### 2c. DC fixture direction — the critique found a real gap I had missed

DC and clean sheets respond to fixture difficulty in **opposite** directions, and the model
had no DC fixture term at all. Verified on 2025-26 starters, split at median opponent
xG/match:

| | vs strong attack | vs weak attack | delta |
|---|---|---|---|
| DEF defensive contributions | 7.72 | 7.19 | **+0.53** |
| DEF clean-sheet rate | 0.201 | 0.342 | −0.142 |
| MID defensive contributions | 7.96 | 7.75 | **+0.21** |
| MID clean-sheet rate | 0.230 | 0.376 | −0.145 |

Facing a strong attack means more defending, so more clearances, blocks, interceptions and
tackles — exactly where clean sheets collapse. Added `DC_FIXTURE_SENSITIVITY = 0.15`.

Shipped honestly: the gain is real but **not statistically significant** (prec@20 4.043 vs
4.032, CI spans zero). It ships because the direction is directly measured and the previous
behaviour was *missing a signal*, not because the aggregate delta proves anything.

### 2d. Documentation corrections forced by round 2

- **The DefCon rule is NOT new for 26/27.** It was introduced for **2025/26**. Our own data
  proves it — DC is recorded throughout 2025-26. The README's "most likely source of
  genuine edge: the rule is new and under-priced" was a year out of date and has been
  corrected in four places.
- Confirmed independently: the goals/assists "bug" is not a bug (see above).

### 2e. Accepted as context, not yet acted on

- **The realistic per-gameweek ceiling is R^2 ~0.15** for the best public models
  (FPL Review's "Ultimate Truth" study, n=3,730), with a perfect-information ceiling of
  ~0.17.

  **MEASURED, and it is the least flattering number in this document.** R^2 depends
  enormously on the population scored, and the published studies score starters:

  | population | n | RMSE | MAE | R^2 |
  |---|---|---|---|---|
  | all rows (incl. non-players) | 29,757 | 1.968 | 0.948 | **+0.300** |
  | played (mins > 0) | 11,498 | 3.039 | 1.993 | **−0.046** |
  | starters (mins >= 60) | 7,815 | 3.506 | 2.396 | **−0.233** |

  The +0.300 headline is an artefact: ~18,000 of those rows are players who did not play,
  and correctly predicting a near-zero for them is easy. **On the population the field
  actually competes on, the model is worse than predicting the mean** (R^2 −0.233, RMSE
  3.506 vs the field's ~2.80).

  This does not invalidate the prec@20 improvements — ranking the top of the pool and
  regressing points on a fixed population are different tasks, and squad selection needs
  the former. But it decisively answers "is this model good?": **conditional on a player
  starting, it has no useful idea how many points he will score.** Essentially all of its
  measured skill is in predicting *who plays*. That is genuinely valuable for squad
  selection and genuinely unimpressive as a points model, and both halves of that sentence
  should be kept in view.
- Sertalp Bilal — who introduced MILP to FPL — finished his first fully-optimised season at
  rank 304,304 (top 4%). Managers with 4+ consecutive top-10k finishes have only ~30%
  chance of repeating. Do not tune on rank outcomes.
- Multi-period production defaults worth adopting later: horizon 6-8 GWs, time decay 0.85
  per GW, free-transfer value ~1.75 pts, bank value 0.10 pts/£m, bench weights
  0.30/0.10/0.03, and a **hard same-team GK+DEF limit of 2** — which is essentially the
  concentration penalty added above, and is apparently the only covariance handling anyone
  actually ships.
- **Nobody publicly models player-player covariance or CVaR.** Sensitivity analysis
  (re-solve with noise injected, keep moves that survive) is the pragmatic substitute.

## Round 3 — "why is there no Arsenal in the team?" found another real bug

A one-line user question exposed a systematic bias none of the eleven review agents caught.
Arsenal had **zero** players in the recommended squad, which is implausible for one of the
strongest sides in the league — so it was worth checking rather than defending.

**Diagnosis.** No Arsenal player exceeded P(start) 0.79, the lowest maximum of any
established club (every other big side had someone at 0.85-0.89). The cause was not
Arsenal-specific weakness but the shape of the fitted window. Distinct starters used in a
4-gameweek block, 2025-26:

| team | GW20-23 | GW35-38 | change |
|---|---|---|---|
| **Arsenal** | 15 | **22** | **+7 — largest rotation rise in the league** |
| Man City | 20 | 24 | +4 |
| Everton | 16 | **12** | −4 (least rotation) |
| Spurs | 20 | **12** | −8 |

On the final day Saliba, Rice, Raya, Trossard, Saka and Odegaard all played **0 minutes** —
the title was settled and they were rested. Only 1 of 23 Arsenal players started all four of
GW35-38. The fitted P(start) model uses a **4-gameweek window**, so GW38 was 25% of its
evidence, and it read "rested on the final day" as "not a first-choice player".

Effect of ending the window at GW36 instead of GW38:

| player | end GW38 | end GW36 | delta |
|---|---|---|---|
| Saliba | 0.520 | **0.857** | +0.336 |
| Rice | 0.530 | **0.865** | +0.335 |
| Raya | 0.560 | **0.878** | +0.318 |
| Saka | 0.453 | 0.689 | +0.236 |
| Gabriel | 0.645 | 0.850 | +0.205 |
| Tarkowski | 0.875 | 0.869 | −0.006 (played GW38) |
| Senesi | 0.875 | 0.875 | 0.000 (played GW38) |

The bias fell hardest on precisely the clubs whose players are most worth owning, and it
handed the squad to Everton/Spurs/Bournemouth defenders purely because those clubs happened
to field settled teams in dead rubbers.

**Fix.** `ROTATION_DEAD_ZONE_GWS = 2` plus `core.effective_last_gw()`: when a trailing
window would end inside the final two gameweeks of a season, step it back. Applies only
pre-season, when the projection reaches into last season's tail; once real 26/27 gameweeks
exist the window sits in live football and the guard is inert.

Importantly, the **window LENGTH of 4 is not the problem** and was not changed — it wins the
log-loss sweep with or without the final rounds (0.2656 vs 0.2640). Only the window's
END POSITION was contaminated.

**Result:** Arsenal go from 0 players to Rice (EP 4.93), Saka (4.87) and Gabriel (4.82)
ranked 6th/7th/8th overall. The GW1 squad now spends the **full £100.0m** (was £96.5m) and
XI EP rises **52.3 -> 53.7**.

**Honest caveat on validation.** The walk-forward gate is **unchanged at prec@20 4.043**,
because it walks mid-season gameweeks where the guard never fires. So this fix is justified
by direct measurement of the distortion (the tables above) and by seven new regression
assertions — **not** by an improvement in the backtest score. The backtest cannot see this
class of bug at all, which is itself worth remembering: a season-boundary artefact is
invisible to a mid-season replay.

**Wider consequence — an earlier conclusion was partly an artefact.** The "premiums are not
worth their price, so leave money unspent" finding was inflated by this bug: it was
suppressing P(start) for exactly the expensive players at strong, rotating clubs. The
direction still holds (cheap defenders remain excellent value under the DC rule) but the
magnitude was overstated, and the squad now spends the full budget.

## What ships

`bw_model/control.py`, `core.py`, `project.py` now carry the fitted start model,
per-position bonus coefficients, negative binomial DC, shrinkage, the saves floor, card
deductions, the 60-minute clean-sheet condition, fixture clamps, `GOALS_BOOST = 1.0` and
`USE_TEAM_NUDGE = False`. `model/pick_squad.py` carries the optimiser fixes.

New: `tests/test_core.py` (44 assertions, all currently passing, each guarding a defect
found in this review) and `tests/test_gate.py` (walk-forward gate that CAN fail).
`tests/test_baseline.py` moved to `archive/tests/`.

Reproduce: `python3 backtest/run_iterations.py`, `python3 tests/test_gate.py`,
`python3 tests/test_core.py`.
