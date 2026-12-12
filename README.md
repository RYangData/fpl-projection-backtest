# FPL projection engine with a walk-forward backtest

A personal project: a Python re-implementation of the FPL Benchwarmers
Fantasy Premier League projection method, plus the validation the original
spreadsheet lacked. The interesting part is less the model than the measuring:
a walk-forward backtest that replays a season one gameweek at a time, a ladder
of baselines the engine must beat, a gameweek-clustered bootstrap for
significance, and dated decision records for every change, including the ones
that made it worse.

## Result

Walk-forward backtest, test season 2025-26 (warm-up 2024-25), 29,757 player-gameweek
predictions. Measured in this repo with `python3 tests/test_gate.py` after
`python3 scripts/fetch_data.py --history`:

| Predictor | MAE | Spearman rho | prec@20 |
|---|---|---|---|
| **engine** | **0.957** | **0.702** | **4.261** |
| minutes x points-per-game | 1.060 | 0.614 | 3.805 |
| last gameweek's points | 1.144 | 0.699 | 3.378 |
| season points-per-game | 1.479 | 0.563 | 3.313 |
| form, last 6 gameweeks | 1.493 | 0.558 | 3.208 |
| constant 2.7 | 2.479 | n/a | 0.501 |

- **prec@20** is the mean actual points of the 20 players the predictor ranks highest
  each gameweek: the quantity that turns into a squad.
- The engine beats every baseline on prec@20. Against the strongest,
  minutes x points-per-game, the margin is **+0.455** (95% CI **[+0.130, +0.779]**,
  bootstrap that resamples whole gameweeks, because players in one fixture share a
  scoreline).
- **It is well short of FPL's own projection.** On the 11 gameweeks where the
  databank has FPL's `xP` populated, `xP` scores prec@20 **6.977** against the
  engine's **4.768**. FPL has team news; this model mostly does not.
- Calibration slope 1.090. The top decile of projections realises 7% more than
  projected (3.607 vs 3.375), a known cost of the shrinkage that maximises ranking.
- Squad level (`python3 tests/test_squad.py`: build a squad from pre-deadline
  information, carry it with one transfer a week, score the real XI): **46.45
  points per gameweek**, with a minimum detectable effect of about 6 points, so it is
  a break detector, not a referee for small changes.

All of this rests on one test season. The decision records in `decisions/` (start
with [`2026-08-21-model-review-and-iterations.md`](decisions/2026-08-21-model-review-and-iterations.md))
log how the engine got here and what each change measured at the time; those
historical figures were not re-run for this README.

The blunt version: almost all of the measured skill is in predicting **who plays**.
Conditional on a player starting, the model knows little about how many points he
will score.

### How it is measured

`backtest/harness.py` ingests the warm-up season, then for each test gameweek hands
every predictor only rows from earlier gameweeks, with the outcome columns scrubbed
from the candidate list. It scores the prediction against what each player actually
returned, then ingests that gameweek and moves on. `tests/test_gate.py` turns this
into a gate that can fail: floors on prec@20 and MAE, a must-beat list of baselines,
and bounds on calibration.

## Run it

Python 3.10+, standard library only.

```bash
python3 scripts/fetch_data.py --history   # 2 seasons from Vaastav's databank (~11 MB, not committed)
python3 tests/test_core.py                # unit assertions
python3 tests/test_gate.py                # the walk-forward backtest above

python3 scripts/fetch_data.py             # also pulls live FPL bootstrap + fixtures
python3 -m bw_model.project 4 3           # project GW4 over a 3-gameweek horizon
python3 tests/test_squad.py               # squad-level backtest
python3 tests/test_optimiser.py           # optimiser search-quality gate
```

`tests/test_market.py` checks the weekly transfer and injury scan against in-season
state (the live bootstrap and the per-gameweek files the scan saves week by week). On a
fresh clone that state does not exist, so it prints SKIP and exits cleanly. Likewise
`tests/test_squad.py` and `tests/test_optimiser.py` skip their live-pool checks until a
projection file exists (`python3 -m bw_model.project 4 3`).

### Weekly use during a season

```bash
python3 -m bw_model.project <gw> 3                  # always the 3-gameweek horizon
python3 model/pick_squad.py --gw <gw> --bank 0.4 --src bw_projections_gw<gw>_h3.csv
python3 model/render_html.py --gw <gw> --src drafts_gw<gw>.json
python3 model/ledger.py confirm --gw <gw> --draft A
python3 model/ledger.py score   --gw <gw> --entry-id <your FPL id>
python3 model/ledger.py report
```

A 3-gameweek objective measured +3.8 points per gameweek over a single-gameweek one
(see `decisions/2026-08-25-objective-and-zero-xgc.md`). Both backtests are blind to
season-boundary bugs; after any change to team rates or windows, eyeball the top of
the live projection for implausible names.

## Layout

| Path | What |
|---|---|
| `bw_model/control.py` | ~60 model parameters, each traceable to its source cell |
| `bw_model/core.py` | the maths: Poisson variants, Understat repair, minutes model, form ramp |
| `bw_model/history.py` | cross-season loaders (player / team / DC-by-opponent grid) |
| `bw_model/availability.py` | injury / rotation / market signals + a live audit the backtest cannot do |
| `bw_model/project.py` | full pipeline, driven by a single gameweek pointer |
| `model/pick_squad.py` | squad optimiser (greedy + local search), `--bank` buffer |
| `model/render_html.py` | team sheets -> `teams/gwNN.html`, multiple drafts as tabs |
| `model/ledger.py` | what was ACTUALLY played + realised score + model accuracy |
| `model/chip_watch.py` | chip windows, expiry warnings, double/blank gameweek scanner |
| `model/render_weekly.py` | per-gameweek weekly routine checklist |
| `model/render_gw_pitch.py` | the week's recommendation + justification |
| `backtest/render_maths.py` | visual explainer of all the maths |
| `backtest/harness.py` | **walk-forward backtest**: replay a season gameweek by gameweek |
| `backtest/baselines.py` | the baseline ladder, incl. FPL's own `xP` |
| `backtest/engine.py` | the engine as a backtestable predictor (versioned) |
| `backtest/run_iterations.py` | the 10 measured iterations -> `results.json` |
| `tests/test_gate.py` | **validation gate** (walk-forward, and it CAN fail) |
| `tests/test_core.py` | unit assertions, one per defect found in review |
| `tests/test_optimiser.py` | search-quality gate on `pick_squad.build` (no known optimum needed) |
| `analysis/calibration_report.py` | component-level bias decomposition (predicted vs realised per scoring term) |
| `decisions/` | dated decision records and findings |
| `data/history/` | two seasons of per-gameweek data (Vaastav's databank) |
| `ledger/season.json` | the season record |

## The model

**Per-category probabilities, then points.** Not a single regression.

- **Clean sheets** — Poisson at k=0: `P(CS) = e^-lambda`; two-or-more-conceded via the tail
  `1 - e^-lambda(1+lambda)`, with `lambda` = team xGC/90 scaled to minutes-per-start.
- **Defensive Contribution** (introduced 2025/26, continues in 26/27) — threshold 10 (DEF) / 12
  (MID, FWD), on real per-90 defensive actions. Reproduces the original to 15 significant
  figures. NOT an edge on novelty grounds — see the correction note below.
- **Understat repair** — `corrected = r * (0.8182 + 0.0909r)`, a quadratic that compresses
  the tails because Understat overstates weak attacks and understates strong defences.
- **Cross-season rolling window** — one continuous 76-gameweek axis over two seasons, so a
  "last 6 gameweeks" window in August uses real data instead of resetting to empty.
- **Fixture multipliers** — opponent stat vs league average; the opponent-*attack* term is
  reflected as `1 + (1 - ratio)`. Plus +/-5% home/away.
- **`if_start` vs `true_total`** — points assuming he starts, then multiplied by P(start)
  with a substitute-appearance term.
- **In-season form ramp** *(our addition)* — the original hardcodes short-form weight to
  **zero**, permanently ignoring current-season form. Given the weak prior, we ramp it
  0.0 (GW1) -> 0.7 (GW8+). See `core.sf_weight_for_gameweek`.

## Where we deliberately differ from the original

Verified defects in the source workbook that we did **not** reproduce:
- the team nudge is silently dropped from its bonus term (mis-parenthesised)
- home/away is applied **twice** to substitute appearances
- red cards are disabled (`B34 = B35 = 0`)
- a botched fill-right in the `%1` column that would break once in-season

We also **gate the bench-appearance route on P(start)** — without it, unavailable players
accrue phantom points (this produced identical EPs for every player until fixed).

## Known biases — read before trusting a number

1. **We are well short of FPL's own projection.** On the 11 gameweeks where `xP` is
   populated it scores 6.977 prec@20; this engine scores 4.768. FPL has team news and lineup
   intelligence the model does not.
2. **The edge over `minutes x ppg` rests on one season.** The gameweek-clustered bootstrap
   CI is [+0.130, +0.779], so it is significant within 2025-26, but there is no second test
   season yet.
3. **Bonus is linear in BPS**, but bonus is really a top-3 *rank* within a match. The
   per-position coefficients are fitted, but on pre-rebalance data — FPL changed BPS for
   26/27, so re-fit after ~5 gameweeks.
4. **The clean-sheet model is over-confident.** It spreads P(CS) 0.11-0.65 where realised
   rates span only 0.21-0.35. Shrinking it fixes calibration but *costs* ranking accuracy,
   so it is deliberately not applied. Genuinely unresolved — see the decision doc.
5. **Newcomers are unpriceable here.** Players with no PL history project ~0 by
   construction — use the `fpl-transfer-scout` skill rather than trusting the zero.
6. **DC data starts in 2025-26.** `defensive_contribution` is absent from every 2024-25
   row, so DC dispersion and rates rest on a single season.
7. **Double gameweeks are lossy in `history.py`** — it keys on (player, GW) and overwrites,
   discarding the second fixture. The backtest harness handles them correctly.
8. **Season-boundary artefacts are invisible to the backtest.** The walk-forward gate replays
   mid-season gameweeks, so a bug that only fires when a window reaches the end of a season
   cannot be caught by it. One such bug (end-of-season rotation suppressing P(start) for
   rotating clubs — Arsenal lost ~0.33 on Saliba, Rice and Raya) was found only by a user
   asking why a strong team had no players in the squad. See `ROTATION_DEAD_ZONE_GWS`.

### Corrections made 2026-08-21
Three claims previously in this README were **wrong** and have been removed. Recorded here
because each would have led to bad work:

1. **"Goals/assists use `rate x points` where they should use `P(>=1)`."** FPL pays *per
   goal*, so `E[goals] x points_per_goal` is correct in expectation. Implementing the
   "fix" would have made the model worse.
2. **"Defensive Contribution is new for 26/27, so it is under-priced."** The rule was
   introduced for **2025/26** and merely continues in 26/27. Our own data proves it — DC is
   recorded throughout the 2025-26 season. The field has had a full season to price it, so
   there is no novelty edge. The DC engine is still worth having, just not for that reason.
3. **DC dispersion was fitted from pooled variance** (var/mean 1.9-2.1). That conflates
   between-player ability with within-player match noise; only the latter belongs in a
   single player's predictive distribution (within-player is 1.2-1.35). Per-player
   out-of-sample calibration then showed **DEF is better served by the Poisson** and only
   MID/FWD need the negative binomial. Both the original fit and the peer critique that
   flagged it ("don't touch it at all") were partly wrong.

**Standing lesson:** a component that is better in isolation is not necessarily better in
the system. The bonus threshold-curve predicts bonus 24% more accurately than the linear
model, yet blending it in made squad-relevant accuracy significantly *worse* at every
weight tested. Only the end-to-end measurement decides. See the decision doc.

## Companion skills

During the season the engine was paired with Claude Code skills (kept outside this
repo) that bring in what the API and model cannot derive: injury and suspension
news, likely starters, newcomer quality, and price moves.

## Data sources
- **FPL API** (`bootstrap-static`, `fixtures`) — prices, ownership, status, news,
  per-90 expected stats, and the new `price_change_projections`.
- **Vaastav's Fantasy-Premier-League databank** — per-gameweek history, two seasons,
  including per-GW `defensive_contribution` / CBIT / tackles / recoveries.

## Attribution
The methodology is reverse-engineered from the freely published **FPL Benchwarmers** 2026/27
workbook. This repository contains an independent Python implementation and analysis. The
spreadsheets are the author's work and are not redistributed here. `bw_model/control.py`
carries the workbook's scalar model parameters with their cell references, so each one is
traceable; the workbook's hand-set per-club "nudge" table is not reproduced.

Historical data: [Vaastav Anand's Fantasy-Premier-League databank](https://github.com/vaastav/Fantasy-Premier-League).
Live data: the official FPL API. Neither is committed; `scripts/fetch_data.py` downloads them.

## Licence

MIT for the code in this repository, see [LICENSE](LICENSE).
