# 2026-09-03 — The history axis cannot see the current season (parts 2 and 3)

## Trigger
The user asked whether Bradley Barcola (PSG → Liverpool, £8.0m MID) could be justified.
Answering it required trusting the newcomer path, which turned out to be broken, and the
audit invariant written to check that then exposed a third, wider instance.

## Bug A — `if_start` carried two different units (reporting only)
The established path wrote `if_start_sum`, a HORIZON TOTAL; the newcomer path wrote `nc_pts`,
a PER-GAME value. Same CSV column. Barcola read 3.71 against Szoboszlai's 13.36 and looked
3.5× worse per start when the true gap was 3.71 vs 4.45 a game. EP was correct in both paths —
only the diagnostic lied, and it lied to me: my first break-even table for the user was wrong
because of it. Fixed by summing `nc_pts * ha_mult(home)` over fixtures.

## Bug B — the newcomer prior was price-only and blind for 5 gameweeks
`NEWCOMER_START_BY_PRICE` sets P(start) from price alone, and `NEWCOMER_MIN_GWS = 5` kept a
player on that prior for five gameweeks regardless of what he did. Of 171 fit players who
played 60+ minutes in BOTH GW1 and GW2, **89 read P(start) < 0.70**, most pinned at exactly
0.129 — the bottom price bracket — despite 90/90 minutes. van Ewijk (11.9% owned) projected
0.45 EP/gw; Tzolakis (90/90 in goal) 0.43.

MEASURED on 2025-26, 472 newcomers, 4,980 player-gameweeks — P(start GW N+1 | S of first N):

| N | S=0 | S=N |
|---|-----|-----|
| 1 | 0.034 | 0.848 |
| 2 | 0.035 | 0.857 |
| 3 | 0.036 | 0.833 |
| 4 | 0.017 | 0.900 |

One start beats any price bracket. Log-loss for `w·observed + (1−w)·price_prior`, `w = N/(N+k)`:

| model | log-loss |
|---|---|
| price prior only (old) | 0.4327 |
| observed rate only | 0.4187 |
| **blend k=0.5** | **0.2139** |

`NEWCOMER_CURRENT_SEASON_K = 0.5`. Log-loss halves.

## Bug C — the fitted logistic had the same blindness, and this was the big one
Found by the new audit invariant, not by me reading code. The logistic and the season floor are
both computed on the history axis, so any player whose role changed over the summer is judged on
last season forever. `ZERO_MINUTE_START_CAP` patched the 0-minute tail; Bug B patched players
with no PL history; **everyone in the middle was untouched**.

35 fit players who started BOTH GW1 and GW2 still read P(start) < 0.60:

| player | P(start) | minutes | EP/gw | fairly read |
|---|---|---|---|---|
| Wissa | 0.246 | 90/90 | 1.51 | ~5.3 |
| Isak | 0.401 | 90/90 | 2.01 | ~4.3 |
| Havertz | 0.368 | 90/90 | 1.90 | ~4.4 |
| Ødegaard | 0.466 | 90/90 | 2.07 | ~3.8 |
| Branthwaite | 0.189 | 90/90 | 0.94 | ~4.3 |

Every one had an injury-hit or role-changed 25-26. Wissa alone was a hidden top-three forward.

MEASURED by walk-forward replay — fit the logistic on 24-25 ONLY so it is blind to 25-26 exactly
as production is blind to 26-27, then predict 25-26 GW N+1 from the rate observed over the first
N. 369 established players, 5,370 player-gameweeks:

| model | log-loss |
|---|---|
| logistic only (old) | 0.6116 |
| current-season rate only | 0.8280 |
| **blend k=1.5** | **0.3964** |

Neither source works alone — that is the point. 35% better. Flat across k=1.0–2.0.
`CURRENT_SEASON_BLEND_K = 1.5`. k=1.5 here vs 0.5 for newcomers because the logistic is a far
better prior than a price bracket and should not be displaced as fast.

## Calibration — checked, because a log-loss win can hide it
ECE over 10 bands: logistic-only ran **+0.09 to +0.28 hot** (the 0.7–0.8 band predicted 0.758
against an actual 0.482); blended ECE is **0.033**, worst band +0.085. A large calibration
improvement, not just a log-loss one.

Residual, stated plainly: still ~+0.05 hot in the upper bands, and at N=2 — i.e. GW3, the first
live use — players predicted above 0.85 came in at **0.823** against a predicted 0.920. Published
EP is therefore ~5% optimistic this early. Rankings are barely affected (the inflation is broadly
shared); absolute EP totals are, so **47.93 XI EP/gw is not comparable to the 44.59 I quoted
before these fixes**.

Beta-smoothing the observed rate, `(S+a)/(N+2a)`, was tried to remove the residual and made it
worse at every `a>0` (ECE 0.034 at a=0.25, 0.044 at a=0.5, vs 0.033 at a=0). The hotness is
inherited from the logistic prior, not from an overconfident small-sample rate.

## New audit invariant
`availability.audit` check (4): the converse of check (3). Check (3) only ever looked *downward*
(a flagged player must not read high). Nothing checked that a player who has started every
gameweek reads like a starter. Fires when >10% of players who started both of the last two
gameweeks read P(start) < 0.60. **This invariant, not code review, is what found Bug C.**

## Verification
- `tests/test_core.py`: 21 new assertions across the three fixes; all pass.
- `availability.audit()`: 0 problems (was 1, reporting 35/172 players).
- Walk-forward gate: PASSED, prec@20 4.261 — **but it cannot see any of this.**
  `backtest/engine.py` is a separate code path with no newcomer branch and its own P(start).
  The evidence here is the log-loss and calibration replays, not the gate. That divergence
  between the backtest and live paths is now the single biggest structural risk in the repo:
  it has hidden the majority of bugs found this season.

## Answer to the original question
No — Barcola does not make the squad, under pure-EP, differential, or DC-tilted drafts. He
projects 1.98 EP/gw, 86th of 263 midfielders, on `3.64 pts/start × P(start) 0.544`. The bar is
the 10th-best midfielder at 4.12/gw, which needs 4.57 pts/start even at a nailed P(start) of
0.90 — above Szoboszlai (4.45), Gakpo (4.29) and Wirtz (4.41). He would have to be immediately
undroppable AND Liverpool's best attacker. Correctly, `eligible_gws = 0` leaves him on the price
prior rather than punishing him for starts he could not have made.
