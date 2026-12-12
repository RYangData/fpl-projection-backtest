# 2026-09-01 — Zero-minute P(start) cap

## Trigger
Building a hypothetical wildcard squad surfaced four players with **zero minutes all season**
(Borges Rodrigues 0.869, Struijk 0.855, Welbeck 0.757, Darlow) reading P(start) ≈ 0.86.

## Root cause
`SEASON_FLOOR_WEIGHT` suppression fired correctly, but that only removed the *floor*. The fitted
logistic's 7 features are all computed on the **history axis** (25-26 and earlier) and cannot see
the current season at all. A player who was a regular last season therefore still scores like a
starter no matter how long he has been out of the current XI. Same bug class as the earlier
"season-to-date rates unshrunk" and "zero-xGC clean sheet" findings: a code path that never sees
the live data it needs to contradict its prior.

## Measurement (2025-26, empirical)
P(starts GW N+1 | zero minutes across the first N gameweeks):

| N | P(start) |
|---|----------|
| 1 | 0.018 |
| 2 | 0.014 |
| 3 | 0.021 |
| 4 | 0.006 |
| 5 | 0.003 |

Control: a player who *did* play the first two gameweeks starts with P = 0.733.

## Fix
`control.ZERO_MINUTE_START_CAP = {1: 0.06, 2: 0.04, 3: 0.03, 4: 0.02}` with
`ZERO_MINUTE_CAP_FLOOR = 0.015` from 5 gameweeks onward. Caps are set ~2-3× the measured rate
so the model is conservative rather than absolute. Applied in `core.p_start_fitted` **after** the
season floor and **before** the availability `chance` multiplier, so live injury news can still
push a capped player lower but never higher. Provenance tag gains `CAPPED`.

Plumbing: `project.py` derives `gws_played_this_season` from `sum(finished)` over
`boot["events"]` and `not_playing_this_season` from `minutes == 0`.

## Effect
- 44 of 582 players capped; the four phantoms now read **0.040**.
- Real starters unchanged: Haaland 0.825, B.Fernandes 0.869, Senesi 0.875, Lammens 0.868.
- Validation gate still passes: prec@20 **4.261**, Spearman 0.702.
- 6 new regression tests in `tests/test_core.py`.

## Knock-on
Invalidated the earlier "top-heavy is 1.8 EP/gw worse" measurement — that gap was an artefact of
phantom players inflating the balanced squad's bench. Re-measured post-fix: bench-weight-zero gives
XI EP 44.59 vs 44.54 balanced. The structure question is a **non-decision**; the price/return curve
is flat above £4.4m so freed bench money has nowhere good to go.
