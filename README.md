[![CI](https://github.com/RYangData/fpl-projection-backtest/actions/workflows/ci.yml/badge.svg)](https://github.com/RYangData/fpl-projection-backtest/actions/workflows/ci.yml)

# FPL projection engine with a walk-forward backtest

A personal project: a Python re-implementation of the FPL Benchwarmers Fantasy Premier
League projection method, plus the validation the original spreadsheet lacked. The
interesting part is the measuring rather than the model: a walk-forward backtest that
replays a season one gameweek at a time, a ladder of baselines the engine must beat, a
gameweek-clustered bootstrap for significance, and dated decision records for every
change, including the ones that made it worse. Standard library only.

## Result

Walk-forward backtest on the 2025-26 season (2024-25 as warm-up), 29,757 player-gameweek
predictions. CI reproduces it on every push; the quickstart below reproduces it locally.

| Predictor | MAE | Spearman rho | prec@20 |
|---|---|---|---|
| **engine** | **0.957** | **0.702** | **4.261** |
| minutes x points-per-game | 1.060 | 0.614 | 3.805 |
| last gameweek's points | 1.144 | 0.699 | 3.378 |
| season points-per-game | 1.479 | 0.563 | 3.313 |
| form, last 6 gameweeks | 1.493 | 0.558 | 3.208 |
| constant 2.7 | 2.479 | n/a | 0.501 |
| position + fixture dummy | 3.040 | 0.035 | 1.401 |

**prec@20** is the mean actual points of the 20 players a predictor ranks highest each
gameweek, the quantity that turns into a squad.

- The engine beats every baseline on prec@20. Against the strongest, minutes x
  points-per-game, the margin is **+0.455, 95% CI [+0.130, +0.779]**, from a bootstrap
  that resamples whole gameweeks (players in one fixture share a scoreline).
- **It is well short of FPL's own projection.** On the 11 gameweeks where the databank
  has FPL's `xP` populated, `xP` scores prec@20 **6.977** against the engine's **4.768**.
  FPL has team news; this model mostly does not.
- Almost all of the measured skill is in predicting **who plays**. Conditional on a
  start, the model knows little about how many points a player will score.
- Every number above rests on one test season.

## Quickstart

Python 3.12 or newer (the code uses PEP 701 f-strings). No packages to install.

```bash
git clone https://github.com/RYangData/fpl-projection-backtest.git
cd fpl-projection-backtest
python3 scripts/fetch_data.py --history   # two seasons from a pinned databank commit, ~11 MB
python3 tests/test_core.py                # unit assertions               -> ALL CHECKS PASSED
python3 tests/test_gate.py                # the backtest above, ~3 s      -> GATE PASSED
python3 tests/test_squad.py               # squad-level backtest, ~1 min  -> SQUAD GATE PASSED
```

## Architecture

```mermaid
flowchart LR
    V["Vaastav databank<br/>pinned commit"]:::store --> FD["scripts/fetch_data.py"]:::code
    API["FPL API<br/>bootstrap, fixtures"]:::store --> FD
    FD --> HIST["data/history<br/>2024-25, 2025-26 CSVs"]:::store
    FD --> LIVE["data/bootstrap.json<br/>data/fixtures.json"]:::store
    CTRL["bw_model/control.py<br/>model parameters"]:::code

    subgraph BT["Backtest, run by CI"]
        HAR["backtest/harness.py<br/>walk-forward replay"]:::code
        ENG["backtest/engine.py"]:::code
        BAS["backtest/baselines.py<br/>LADDER"]:::code
        SQB["backtest/squad_backtest.py"]:::code
        GATE{"tests/test_gate.py<br/>tests/test_squad.py"}:::code
        HAR --> ENG & BAS
        ENG & BAS --> GATE
        SQB --> GATE
    end

    subgraph WK["Live season path"]
        MKT["bw_model/market.py<br/>team news scan"]:::code
        PRJ["bw_model/project.py<br/>live projection"]:::code
        CSV["bw_projections_gw_h.csv"]:::store
        AUD["availability.audit"]:::code
        TRF["model/transfers.py<br/>ranked by XI-EP delta"]:::code
        PICK["model/pick_squad.py<br/>drafts A, B, C"]:::code
        MKT -. "then" .-> PRJ
        PRJ --> CSV
        PRJ -. "then" .-> AUD
        CSV --> TRF & PICK
    end

    HIST --> HAR & SQB & PRJ
    LIVE --> MKT & PRJ & AUD
    CTRL -.-> ENG & PRJ
    TRF & PICK --> MGR["manager picks the team"]:::human
    MGR --> LED["model/ledger.py<br/>confirm, score"]:::store

    classDef code fill:#e6f4f1,stroke:#0f766e,color:#15171c;
    classDef agent fill:#fdf1e3,stroke:#b45309,color:#15171c;
    classDef store fill:#eef1f5,stroke:#475569,color:#15171c;
    classDef human fill:#e8eefc,stroke:#1d4ed8,color:#15171c;
```

Two paths share one data fetch and one parameter file. The backtest path replays history
through `backtest/engine.py` and the baseline ladder and is what CI runs; the live path
(`weekly.py` runs the market scan, projection, availability audit and transfer ranking in
that order) reads the current FPL API and never touches the backtest. `bw_model/project.py`
and `backtest/engine.py` are separate implementations, so a green gate says nothing about
the live path; `availability.audit` is the only check on it.

## Workflow: the walk-forward gate

```mermaid
flowchart TD
    W["ingest 2024-25 in full<br/>as warm-up"]:::code --> G["next 2025-26 gameweek, 1 to 38"]:::code
    G --> N{"at least 50 player rows?"}:::code
    N -- no --> MORE
    N -- yes --> SC["scrub points, minutes, bonus<br/>and other outcomes"]:::code
    SC --> P["engine and every baseline<br/>predict from earlier gameweeks"]:::code
    P --> S["score this gameweek:<br/>prec@20, MAE"]:::code
    S --> I["ingest the gameweek's results"]:::code
    I --> MORE{"gameweeks left?"}:::code
    MORE -- yes --> G
    MORE -- no --> C1{"prec@20 at least 4.10?"}:::code
    C1 -- yes --> C2{"MAE at most 1.00?"}:::code
    C2 -- yes --> C3{"prec@20 above each of<br/>6 MUST_BEAT baselines?"}:::code
    C3 -- yes --> CI["gameweek-clustered bootstrap CI<br/>printed, not gated"]:::code
    CI --> C4{"calibration slope<br/>in 0.85 to 1.20?"}:::code
    C4 -- yes --> C5{"top-decile actual / predicted<br/>in 0.95 to 1.15?"}:::code
    C1 & C2 & C3 & C4 & C5 -- no --> F["add to fails,<br/>keep checking"]:::code
    C5 -- yes --> E{"any fails?"}:::code
    F -.-> E
    E -- yes --> FAIL["GATE FAILED, exit 1"]:::code
    E -- no --> PASS["GATE PASSED, exit 0"]:::code

    classDef code fill:#e6f4f1,stroke:#0f766e,color:#15171c;
    classDef agent fill:#fdf1e3,stroke:#b45309,color:#15171c;
    classDef store fill:#eef1f5,stroke:#475569,color:#15171c;
    classDef human fill:#e8eefc,stroke:#1d4ed8,color:#15171c;
```

Every predictor sees only gameweeks before the one it is scoring, with the outcome columns
removed from the candidate rows. All five checks run and failures are collected, so a
failing run lists every broken threshold at once. The bootstrap interval is printed for
each baseline (and labelled significant when its lower bound is above zero), but the gate
itself fails only on the point estimate.

## How it works

`backtest/harness.py` ingests the warm-up season, then for each test gameweek hands every
predictor only rows from earlier gameweeks, with outcome columns scrubbed from the
candidate list. It scores the predictions against what each player returned, ingests that
gameweek and moves on. `tests/test_gate.py` turns this into a gate that can fail.

The engine computes per-category probabilities and then points, not a single regression:
Poisson clean sheets from team expected goals conceded, a defensive-contribution threshold
model, a minutes model that gives P(start), and fixture multipliers on a continuous
cross-season window. The detail, the workbook defects deliberately not reproduced, and
the full list of known biases are in [`docs/model.md`](docs/model.md).

## Decisions that mattered

- **Rank quality is the gate metric, not MAE.** About 60% of player-gameweeks score
  zero, so MAE mostly rewards predicting blanks. prec@20 measures what a squad needs, and
  the bootstrap resamples whole gameweeks rather than player rows so the CIs are not
  narrowed by players who share a fixture. The squad-level backtest is the most relevant
  metric but has a minimum detectable effect of about 6 points per gameweek, so it is
  kept as a break detector, not a referee for small changes
  ([`LEARNINGS.md`](LEARNINGS.md), section 1).
- **A better component is rejected if the system gets worse.** Shrinking the
  over-confident clean-sheet model improved MAE (0.948 to 0.942) but cut prec@20 from
  4.004 to 3.85 (CI [-0.311, -0.008]), so it was not adopted. A bonus threshold curve
  predicted bonus 24% more accurately than the linear model, yet blending it in made
  squad-relevant accuracy worse at every weight tested
  ([`decisions/2026-08-21-model-review-and-iterations.md`](decisions/2026-08-21-model-review-and-iterations.md)).
- **Plan over three gameweeks, not one.** When it was measured, a 3-gameweek objective
  beat a single-gameweek one by 3.8 points per gameweek in the squad backtest, on both
  halves of the season; 2-, 5- and 8-gameweek horizons and a 0.85 per-week decay did
  worse ([`decisions/2026-08-25-objective-and-zero-xgc.md`](decisions/2026-08-25-objective-and-zero-xgc.md)).
  These are historical figures from the decision records, not re-run for this README.

## Testing

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on Python 3.12 from a
fresh checkout: fetch the backtest data, byte-compile every module, then run all five
test files. Results from a fresh clone in a cleared environment:

| Test | What it checks | Fresh clone |
|---|---|---|
| `tests/test_core.py` | unit assertions, one per defect found in review | ALL CHECKS PASSED |
| `tests/test_gate.py` | walk-forward backtest: prec@20 >= 4.10, MAE <= 1.00, prec@20 above 6 baselines (bootstrap CIs reported, all currently above zero), calibration slope 1.090 within [0.85, 1.20], top-decile actual/predicted within [0.95, 1.15] | GATE PASSED |
| `tests/test_squad.py` | squad built from pre-deadline data, carried with one transfer a week, real XI scored | PASSED, 46.45 pts/gw (floor 43.0); the live-pool check skips |
| `tests/test_optimiser.py` | search quality of `pick_squad.build` on a live projection | SKIP, needs a projection file |
| `tests/test_market.py` | weekly transfer and injury scan | SKIP, needs in-season state |

`scripts/fetch_data.py` pins the databank to one commit, so the backtest inputs are the
same bytes on every run.

## Running it during a season

These need live data (`python3 scripts/fetch_data.py` without `--history` also pulls the
public FPL API). They were used week by week during the season and are not run by CI.

```bash
python3 -m bw_model.project <gw> 3        # project over a 3-gameweek horizon
python3 tests/test_optimiser.py           # optimiser gate, now with a live pool
python3 model/pick_squad.py --gw <gw> --bank 0.4 --src bw_projections_gw<gw>_h3.csv
python3 model/render_html.py --gw <gw> --src drafts_gw<gw>.json
python3 model/ledger.py confirm --gw <gw> --draft A
python3 model/ledger.py score   --gw <gw> --entry-id <your FPL id>
```

`python3 weekly.py --gw <gw> --squad ledger` runs the weekly sequence in a fixed order.

## Limits and next steps

- **One test season.** The CIs are within 2025-26, not across seasons. A second test
  season becomes possible once 2026-27 completes.
- **Two code paths.** `bw_model/project.py` (live) and `backtest/engine.py` (backtest) are
  separate implementations, and the backtest never sees injury or transfer news, so the
  gate can pass while the live path is wrong. The weekly availability audit is the only
  check on that gap today.
- **Season boundaries are invisible to the backtest**, which replays mid-season gameweeks.
- **Newcomers project about zero**, having no Premier League history.
- **Bonus is linear in BPS**, fitted on data from before FPL's BPS change for 2026-27.

## Status

Not verified for this README: the live projection, optimiser and market scan against the
current season's FPL API; the `agents/` experiments; `backtest/run_iterations.py`; and the
HTML renderers. Figures in `decisions/` and `research/` were measured at the time and not
re-run.

## Layout

| Path | What |
|---|---|
| `bw_model/` | the engine: parameters (`control.py`), maths (`core.py`), loaders, availability, live pipeline |
| `backtest/` | walk-forward harness, baselines, the engine as a backtestable predictor, squad backtest |
| `model/` | squad optimiser, ledger, chip watch and the HTML renderers |
| `tests/` | the five gates above |
| `analysis/` | component-level calibration and bias decomposition |
| `agents/` | standalone experiments: MCMC, CVaR, NSGA-II, gradient boosting, game theory |
| `decisions/` | dated decision records, including changes that made things worse |
| `research/` | explore/exploit benchmark rounds |
| `season/`, `teams/`, `ledger/` | weekly picks, team sheets and the season record, GW1-10 |
| `reports/` | rendered HTML explainers of the model and its maths |
| `archive/` | the superseded first-generation engine, kept because `decisions/` refers to it |
| `scripts/fetch_data.py` | downloads the public data; nothing under `data/` is committed |

## Data and attribution

The methodology is reverse-engineered from the freely published **FPL Benchwarmers**
2026/27 workbook. This repository is an independent Python implementation and analysis;
the spreadsheets are the author's work and are not redistributed. `bw_model/control.py`
carries the workbook's scalar model parameters with their cell references so each one is
traceable; the workbook's hand-set per-club "nudge" table is not reproduced.

Historical data: [Vaastav Anand's Fantasy-Premier-League databank](https://github.com/vaastav/Fantasy-Premier-League).
Live data: the official FPL API. Neither is committed.

## Licence

MIT for the code in this repository, see [LICENSE](LICENSE).
