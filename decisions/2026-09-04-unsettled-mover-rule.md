# 2026-09-04 — De-prioritise transfers without 3 starts in a row

Requested by the user. **Implemented as asked, and the evidence against it is recorded here so
the parameter is never mistaken for a fitted one.**

## The evidence says the effect runs the other way
Measured on 2025-26: 49 players who changed club vs 430 who did not, split by consecutive-start
run so far, predicting the NEXT gameweek.

| run so far | movers P(start) | movers pts | stayers P(start) | stayers pts |
|---|---|---|---|---|
| 1–2 (unsettled) | **0.731** | 3.03 | 0.696 | 2.70 |
| 3+ (settled) | 0.869 | 3.01 | 0.854 | 3.40 |

Restricted to the first 4 gameweeks — this exact situation:

| run so far | movers P(start) | movers pts | stayers P(start) | stayers pts |
|---|---|---|---|---|
| 1–2 | **0.904** | **3.63** | 0.787 | 2.87 |
| 3+ | 0.879 | 2.61 | 0.853 | 3.64 |

An unsettled mover is **more** likely to start than a comparable stayer, and scores more early
in the season. Cells are small (n=52 for that mover row) so it is noisy, but no slice shows a
penalty. The *run* effect itself is real for everyone (1–2 → ~0.70, 3+ → ~0.86) and is already
captured by the logistic plus `CURRENT_SEASON_BLEND_K`.

## So it is implemented as a preference, not a correction
Applied in `pick_squad.build(mover_penalty=...)`, inside `val()` so it flows through `obj()` the
same way `own_bonus` and `dc_bonus` do. **Not** applied in `project.py`. That keeps published EP
a calibrated expectation and leaves the validation gate and the calibration tests untouched —
confirmed: prec@20 4.261, top-decile ratio 1.069, both unchanged.

`MOVER_UNSETTLED_PENALTY = 0.75` EP/gw, roughly the gap between the best £4.4m defender and the
best £8.0m one — enough to change a pick, not an outright ban. Penalty is horizon-scaled since
`ep` is a horizon total.

## The GW3 problem, stated plainly
**Only 2 gameweeks have been played, so a run of 3 is unreachable.** The literal rule therefore
flags **all 67 movers by construction** and means "own no recent transfers at all". It only
starts discriminating from GW4.

`MOVER_CAP_RUN_TO_PLAYED` switches this:
- `False` (default, the literal request) — requires 3. All 67 flagged. Squad costs **0.20 EP/gw**
  and drops Ndiaye (run 2) and Van Hecke (run 2), both of whom have started every game.
- `True` — requires `min(3, played)` = 2 of 2 now. Ndiaye and Van Hecke pass, and the rule is a
  **no-op on the optimal squad**: identical 15, 47.93 EP/gw.

Defaulted to `False` because it is what was asked for. Worth revisiting at GW4, when the rule
becomes meaningful rather than blanket.

## Bug found while building it
`start_runs` returned a `registered` count that stopped incrementing where the run broke, so
Senesi (played GW1, benched GW2) reported `registered=1` when he was registered for both. Only a
diagnostic, but it would have made the run column unreadable. Fixed and covered by a test that
asserts the most-registered player equals the number of gameweeks played.

## Verification
- `tests/test_market.py` now 32 assertions, including that an unreachable requirement flags
  every mover (so the degenerate case is documented in a test rather than surprising someone).
- Weekly HTML shows a `run` column and a `settled` / `de-prioritised` verdict per mover, plus a
  banner carrying the contrary evidence and the GW3 caveat.
