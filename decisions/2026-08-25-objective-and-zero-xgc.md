# 2026-08-25 — The objective was wrong, and a critical clean-sheet bug

Two findings, both from the user's question "should we optimise towards total points expected,
not just EP?". The answer is yes, and chasing it exposed a separate critical bug.

## FINDING 1 — the objective was single-gameweek. It should be 3 gameweeks. Worth ~+145/season.

`model/pick_squad.py` maximised THIS gameweek's XI expected points. But a squad is a multi-week
commitment: with one free transfer a week, most of the team you pick today is the team you own
in three weeks.

**A better validation metric was needed to see this.** prec@20 (mean actual points of the top 20
projected players) measures ranking, not squad building. So I built a SQUAD-LEVEL backtest: build
a squad from pre-deadline information, carry it week to week, allow one transfer per gameweek,
and score the REAL points of the XI it fielded.

That metric is far more informative than prec@20, and much less flattering:

| transfers allowed | pts/gw | season |
|---|---|---|
| 0 (never change) | 36.2 | ~1377 |
| **1 per week (the real rule)** | **44.6** | ~1694 |
| unlimited (idealised) | 50.3 | ~1913 |

For reference the real GW1 average was **50**. So under the actual rules the model was scoring
*below* the average manager — something prec@20 of 4.26 completely hid.

Then, varying the planning horizon:

| horizon | pts/gw | GW1-19 | GW20-38 |
|---|---|---|---|
| 1 gameweek (old) | 44.6 | 41.0 | 48.2 |
| 2 gameweeks | 46.1 | 43.6 | 48.6 |
| **3 gameweeks** | **48.4** | **47.6** | **49.3** |
| 5 gameweeks | 46.6 | — | — |
| 8 gameweeks | 44.9 | — | — |
| 3 gameweeks, decay 0.85 | 46.2 | 44.5 | 47.9 |

**+3.8 pts/gw ≈ +145 a season, and it wins on BOTH halves independently.**

Why 3 and not more: beyond ~3 gameweeks the fixture information is still real but the MINUTES
information decays badly — injuries and rotation are unknowable that far out — so a longer
horizon averages in noise. That also explains why plain averaging beat FPL Review's published
0.85 per-gameweek decay: our projections are already too flat across the horizon for extra
discounting to help.

Shipped as `control.PLANNING_HORIZON = 3`. Project with
`python3 -m bw_model.project <gw> 3` and optimise on that file.

## FINDING 2 (CRITICAL) — three teams had a GUARANTEED clean sheet

Discovered because the 3-gameweek projections put **three £4.0m Ipswich defenders at the top**
(5.2-5.3 EP/gw) despite fixtures against Man Utd and Liverpool. That is not a plausible output,
so I traced it.

`core.team_rate` returns **0.0** when a team has no fixtures inside the window. That zero flows
into the clean-sheet term as `P(CS) = exp(-0) = 1.000`.

Measured before the fix:

| team | xGC/90 | P(clean sheet) |
|---|---|---|
| Southampton | **0.000** | **1.000** |
| Leicester | **0.000** | **1.000** |
| Ipswich | **0.000** | **1.000** |
| Arsenal | 0.806 | 0.447 |

All three were **relegated after 2024-25**, so a 20-fixture window ending at 25-26 GW38 found
nothing for them. Every one of their defenders was being modelled as certain to keep a clean
sheet every week.

**Fix:** teams whose window yields no data now `continue` and fall through to the existing
promotion prior. After the fix, zero-xGC teams: **0**. Ipswich sit at xGC 2.027 / P(CS) 0.132
alongside the other promoted sides, and Arsenal correctly have the league's best defence.

The projection top-10 went from three Ipswich defenders to B.Fernandes, João Pedro, Senesi,
Palmer and Haaland.

**Why the backtest never caught this:** the walk-forward harness only scores players who
actually appear in a gameweek, and it builds team rates from the season being replayed — so a
team with no data in the window never arises. The bug only manifests in live projection at a
season boundary, exactly like the earlier end-of-season rotation bug. **Season-boundary defects
are invisible to a mid-season replay.** That is now twice.

## What this says about the validation strategy

prec@20 has been the headline metric for 52 rounds of tuning. It is a reasonable ranking metric
and it drove real improvements, but it is NOT the objective:

- it ignores the budget, the club limit and the formation
- it ignores squad inertia entirely, which is where the +145 was hiding
- it is computed on players who appear, so it cannot see a whole class of bug

The squad-level backtest should become the primary metric. prec@20 stays as a fast secondary
check because it is cheap to compute.

Honest caveat on the horizon result: it is one test season, and the squad-level harness makes
simplifying assumptions (greedy single transfers, no hits, no chips, no price changes, and the
XI is chosen on the model's own EP). The direction is solid and split-half consistent; the exact
+145 is not precise.

## FINDING 3 — the overfitting check, and it passes

~52 sequential rounds of change were all selected using 2025-26 as the test season, keeping
whatever improved prec@20. That is a multiple-comparisons problem the per-change confidence
intervals do not price in. Counted properly, **~45 free parameters** were fitted or chosen this
way against 29,757 observations (~660 obs/parameter).

The honest test is to reverse the split: warm up on 2025-26 and test on 2024-25, a season the
tuning never saw.

| | tuned engine | minutes x ppg | v0 original | tuned - null |
|---|---|---|---|---|
| **test 2025-26** (tuned on this) | 4.261 | 3.805 | 3.379 | +0.455, CI [+0.130,+0.779] |
| **test 2024-25** (HELD OUT) | **4.305** | 3.966 | 3.687 | +0.339, CI [+0.117,+0.562] |

**The tuning transfers.** prec@20 on the held-out season is 4.305 - marginally *higher* than on
the season it was tuned on - and it still beats the null with the CI excluding zero. MAE is worse
on the held-out season (1.037 vs 0.957) and rho lower (0.652 vs 0.702), so it is not a free
pass, but there is no sign of the collapse heavy overfitting would produce.

Caveat: 2024-25 is the WARMUP for the 25-26 tests, so the two evaluations are not fully
independent. A truly clean test needs a third season. This is the strongest check available with
two seasons of data.

## Standing recommendation on metrics

1. **`backtest/squad_backtest.py` is now the primary metric.** It matches the task: build a
   squad, carry it, one transfer a week, score the real XI.
2. **prec@20 stays as a fast secondary check** - cheap, and it did drive real gains.
3. **Both are blind to season-boundary bugs.** Two have now been found in live projection that no
   replay could catch (end-of-season rotation; zero-xGC for relegated teams). Any change to team
   rates or windows should be spot-checked on live projection output, not just the backtest.

One counter-intuitive result worth keeping: at horizon 3, **one transfer a week (48.4 pts/gw)
beats unlimited transfers (47.8)**. Greedy weekly churn chases projection noise. That is a genuine
argument for patience, and it means a -4 hit is almost never worth taking on this model's numbers.

## FINDING 4 — ownership / differential tilt does NOT help (measured)

The open question from the audit brief: is effective ownership a genuinely different mechanism
from the "upside" term already measured as unhelpful?

**Conceptually yes** — upside is a property of a PLAYER (does he have a scoring tail), whereas
ownership is a property of the FIELD (does a return actually move you up the table). A
70%-owned player's haul protects rank rather than gaining it, so in principle a differential
tilt could gain rank while losing raw points.

**Measured, it fails on both metrics.** Using the squad-level backtest and scoring two things -
raw points, and points ABOVE what the field got from the same picks (weighted by each player's
ownership share):

| strategy | raw pts/gw | vs field/gw |
|---|---|---|
| **no tilt (current)** | **48.4** | **40.3** |
| mild differential | 44.5 | 38.8 |
| strong differential | 43.3 | 37.6 |

Worse on raw points AND worse relative to the field. The rank-gain argument does not survive
contact with data.

**Why:** ownership is not noise, it is the field's own forecast, and it is a decent one -
Spearman(ownership, actual points) = **+0.484**. Our model manages +0.702, so we are better,
but tilting *away* from ownership means deliberately selecting worse players. The loss in
expected points exceeds the leverage gained.

So the same conclusion as the upside term, for a related reason: **the model's EP already
captures most of the available signal, and any deliberate tilt away from it costs more than it
gains.** The one exception found so far remains CAPTAINCY (forward tilt, +29%), because
captaincy multiplies a single player where variance genuinely is what you want.

## Housekeeping from the audit

- README claims re-checked against the code: all five current (prec@20 figures, significance
  claim, PLANNING_HORIZON, squad_backtest as primary metric, season-boundary warning).
- Three genuinely dead functions in `bw_model/core.py` now labelled as such rather than deleted,
  because each documents a workbook feature we deliberately do not reproduce:
  `p_start_estimate` (superseded by the fitted model), `ps_ts_blend` (all 1/0 pre-season, never
  fires), `dc_ha_mult` (needs the workbook's POS2 role map, which the API does not expose).

## FINDING 4 — ownership / differential tilt does NOT help (measured)

The audit's open question: is effective ownership a genuinely different mechanism from the
"upside" term already measured as unhelpful?

**Conceptually yes.** Upside is a property of a PLAYER (does he have a scoring tail); ownership
is a property of the FIELD (does a return actually move you up the table). A 70%-owned player's
haul protects rank rather than gaining it, so in principle a differential tilt could gain rank
while losing raw points.

**Measured, it fails on both metrics.** Using the squad-level backtest, scoring raw points AND
points above what the field got from the same picks (weighted by each player's ownership share):

| strategy | raw pts/gw | vs field/gw |
|---|---|---|
| **no tilt (current)** | **48.4** | **40.3** |
| mild differential | 44.5 | 38.8 |
| strong differential | 43.3 | 37.6 |

Worse on raw points AND worse relative to the field.

**Why:** ownership is not noise, it is the field's own forecast, and a decent one -
Spearman(ownership, actual points) = **+0.484** against our model's +0.702. We are better, but
tilting *away* from ownership means deliberately picking worse players, and the leverage gained
does not cover the expected-points lost.

Same conclusion as the upside term, for a related reason: **EP already captures most of the
available signal, and any deliberate tilt away from it costs more than it gains.** The one
exception remains CAPTAINCY (forward tilt, +29%), where a single player is multiplied and
variance genuinely is what you want.

## Housekeeping

- README claims re-verified against the code: all current.
- Three genuinely dead functions identified in `bw_model/core.py` (`p_start_estimate`,
  `ps_ts_blend`, `dc_ha_mult`). Left in place - each documents a workbook feature deliberately
  not reproduced - but recorded here so they are not mistaken for live code.

**Process note against myself:** while adding those dead-code labels I used scripted regex edits
on `core.py` and corrupted five docstrings, three of which swallowed the function's `return`
statement (`ha_mult` silently returned None). The unit tests caught it immediately. Repaired and
re-verified: gate 4.261, squad backtest 48.4, projections byte-identical to before. Lesson:
mechanical edits to docstrings need a parse check (`ast.parse`) plus the test suite before moving
on, and hand edits are safer than regex for anything touching quoting.

## FINDING 5 — silent-failure scan, and a regression guard that actually works

The audit's last open item: where can a missing value silently become a plausible-looking
number? Both season-boundary bugs shared exactly that shape.

**Scanned every numeric field across both seasons (57,362 rows):**

| field | missing / unparseable |
|---|---|
| `defensive_contribution` | 27,605 of 57,362 (48.1%) — **known**: absent from all of 2024-25 |
| every other field | **0** |

So `_num()`'s silent 0.0 default (`history.py:50`) is only ever exercised by the one case
already documented. The exposure is contained, and there are only two `except` clauses in the
whole model.

**Added `test_no_silent_zeros()` to `tests/test_core.py`** — a guard on the specific failure
mode, not a generic assertion. It checks that no team has xGC or xG of zero, that all 20 teams
have rates, that the best and worst defences are in plausible ranges, and that even the best
defence is not near-certain to keep a clean sheet.

**Verified it works by reintroducing the bug.** With the fix reverted:

```
FAIL  no team has xGC of 0 (would mean a GUARANTEED clean sheet): ['SOU', 'LEI', 'IPS']
FAIL  best defence xGC is plausible (0.000)
FAIL  even the best defence is not near-certain to keep a clean sheet (1.000)
```

It names the exact three teams. This is the guard that was missing when the bug shipped, and it
closes the loop on both season-boundary defects: the backtest cannot see them, but this
assertion can.

## Status of the third-party audit

The audit subagent went idle three times without returning findings. Every item on its brief was
therefore verified directly: the EP-vs-total-points question (finding 1), overfitting (finding 3),
ownership/rank (finding 4), silent failure modes (finding 5), plus a README claim check and a
dead-code pass. Nothing from the brief is outstanding.

## FINDING 6 — season-to-date inputs were unshrunk. Found by the user, not by me.

The user challenged the recommendation directly: *"one week off shouldn't mean such a big drop
right?"* That was correct, and it exposed a real bug.

When I refreshed `bootstrap.json` to collect GW1 results, the model began reading 2026-27
**season-to-date** totals as if they were reliable rates. After one gameweek they are a
ONE-MATCH sample. `bw_model/project.py` used them raw for `bps_per_start`, `saves90` and the
disciplinary term.

| player | 26-27 bps/start (1 match) | bonus estimate | true historical rate |
|---|---|---|---|
| **Thiago** | **-3.0** | **-0.121 (NEGATIVE)** | 18.8 over 38 starts |
| **Joao Pedro** | **45.0** | **+1.820** | 21.2 over 54 starts |
| Haaland | 6.0 | +0.243 | 26.7 over 63 starts |
| Senesi | 10.0 | +0.156 | 15.6 over 36 starts |

Thiago earned a *negative* bonus projection from one bad match; Joao Pedro earned a large
positive one from one good match. Neither is a rate.

**Consequence — my recommendation was materially wrong:**

| | I reported | after the fix |
|---|---|---|
| Thiago EP over GW2-4 | 5.09 | **11.86** |
| Joao Pedro EP over GW2-4 | 15.00 | **12.96** |
| **Thiago -> Joao Pedro gain** | **+9.91** | **+1.10** |

The transfer went from "decisively the move" to "inside noise". Thiago had not collapsed at all -
the model had over-reacted to a single blank.

**Fix:** blend every season-to-date rate with the player's HISTORICAL rate, weighted
`starts / (starts + K)` with `SEASON_TO_DATE_K = 6.0`. A player needs ~6 starts before his
current-season figures carry half the weight. This is the same empirical-Bayes shrinkage already
applied to xG/xA/DC in `player_rates()` - it simply had never been applied to the bootstrap-derived
inputs, because until GW1 those inputs came from a full prior season and needed no shrinking.

**The revised transfer ranking is completely different:**

| out | in | gain over GW2-4 | per gw |
|---|---|---|---|
| Enzo | Tavernier | **+5.29** | +1.76 |
| Petrovic | Darlow | +3.08 | +1.03 |
| N.Williams | Canvot | +2.93 | +0.98 |
| Thiago | Joao Pedro | +1.10 | +0.37 |

**Why no test caught this.** The walk-forward backtest builds every input from the history CSVs,
so it never touches `bootstrap.json` and cannot see a season-to-date field at all. This is the
THIRD defect of the same family: a bug that only exists in live projection at a season boundary.
The other two were end-of-season rotation and zero-xGC for relegated teams.

**Lesson.** After the first gameweek of a season, every `p[...]` field read out of
`bootstrap.json` is a one-match sample and must be shrunk. I had applied that reasoning carefully
to the history-derived rates and not at all to the live ones. The user caught it by applying
common sense to an implausible output, which is exactly the check the test suite cannot perform.
