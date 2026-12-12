# 2026-08-22 — Audit against the official FPL rules

Ground truth is the FPL API itself: `data/bootstrap.json` ships the authoritative rules in
`game_config.scoring`, `game_config.rules` and `chips`. Secondary sources were not trusted
over it (the public rules page is JS-rendered and returned no usable text).

A subagent was tasked with this audit but went idle without reporting, so everything below
was verified directly.

## Scoring compliance — 14 of 14 elements now modelled

| element | official | modelled? | where |
|---|---|---|---|
| long_play (60+ mins) | 2 | yes | `project.py` flat 2.0 |
| short_play (<60 mins) | 1 | **no** | see below — deliberately not fixed |
| goals_scored | GK 10 / DEF 6 / MID 5 / FWD 4 | yes | `control.SCORING` |
| assists | 3 | yes | `control.ASSIST_PTS` |
| clean_sheets | GK 4 / DEF 4 / MID 1 / FWD 0 | yes | `SCORING` + P(60) gate |
| goals_conceded | −1 per 2 (GK/DEF) | yes | `core.poisson_ge2` |
| saves | 1 per 3 | yes | `core.saves_points` (floor, not rate) |
| penalties_saved | +5 | **FIXED 2026-08-22** | was in `backtest/engine.py` only |
| penalties_missed | −2 | yes | `project.py` disciplinary |
| yellow_cards | −1 | yes | `project.py` disciplinary |
| red_cards | −3 | yes | `project.py` disciplinary |
| own_goals | −2 | yes | `project.py` disciplinary |
| bonus | 1–3 | yes | per-position linear |
| defensive_contribution | +2 (GK 0) | yes | NegBin MID/FWD, Poisson DEF |

**Bug found and fixed: `penalties_saved` (+5) was implemented in the backtest engine but
NOT in the production pipeline.** The two code paths had silently diverged. Worth only
~0.07 pts per GK start (11 penalties saved across 757 GK starts in 2025-26, = 2.8 pts over
a season), but a divergence between the measured model and the shipped model is a
correctness problem regardless of size.

**`short_play` deliberately not fixed.** Conditional on STARTING, only 7.06% of starts end
before 60 minutes, so E[appearance | start] is 1.9294 against the model's flat 2.0 — an
over-credit of 0.07 pts per start. Not worth the complexity. (Note the pooled figure looks
alarming — 32% of all APPEARANCES earn 1 point — but that includes substitute cameos, which
the model already routes through a separate sub term.)

## The big omission: CHIPS. Eight of them, none modelled.

`bootstrap.json` lists **8 chips — two of each type**, one per half of the season:

| chip | first half | second half |
|---|---|---|
| wildcard | GW2–19 | GW20–38 |
| freehit | GW2–19 | GW20–38 |
| bboost | GW1–19 | GW20–38 |
| 3xc | GW1–19 | GW20–38 |

The GW19/20 split means **an unused first-half chip is lost**, so they cannot be hoarded
indefinitely. Nothing in `bw_model/` or `model/pick_squad.py` references chips at all.

Measured value from 2025-26 data:

| chip | plain single gameweek | well-timed |
|---|---|---|
| Triple Captain | ~3.6 pts (mean started score) | 8–12 (best single score in a typical GW is ~17) |
| Bench Boost | ~6.7 pts (4 × 1.67 mean squad-filler score, blanks included) | 12–20 on a DGW with all 4 starting |

Both roughly **double** in a double gameweek, which is the whole argument for patience.
As of 2026-08-22 **no doubles or blanks are scheduled anywhere in the season** — they appear
once cup rounds are drawn and fixtures are postponed, typically from ~GW18.

## Transfer mechanics — also unmodelled

- **`max_extra_free_transfers = 4`** — free transfers bank up to 5 (1 + 4). The optimiser is
  single-gameweek and models no transfer planning whatsoever.
  Measured option value of holding one: swapping a median available player for the best at
  his position gains **0.7–2.3 EP** depending on position (DEF 2.29, GK 1.08, FWD 1.04,
  MID 0.74). A realistic in-squad upgrade is smaller, so the public-solver convention of
  **~1.5–1.75 pts per banked FT** is consistent with what this data shows.
- **`transfers_sell_on_fee = 0.5`** with `element_sell_at_purchase_price: false` — you sell
  at purchase price plus half of any rise. Not modelled; churn quietly erodes team value.
- **−4 per extra transfer** — not modelled. `model/pick_squad.py` has only a `--bank` buffer
  (line 238); no hit accounting, no multi-week horizon.
- **`transfers_cap = 20`** per gameweek.

## Handled correctly (verified, not assumed)

- **Double gameweeks** — `project.py:221` loops over every fixture for the player's team and
  sums, so a player with 2 fixtures correctly gets roughly double EP.
- **Blank gameweeks** — `project.py:175` skips players whose team has no fixture, so they
  project ~0 rather than carrying a phantom score.
- **Max 3 per club, 2/5/5/3 quota, £100.0m, valid XI shapes** — all enforced and asserted in
  `pick_squad.check()`.
- **Vice-captain** — chosen on EP × P(start), and the GW2 recommendation deliberately places
  the vice in a different match from the captain.

## Not active, but worth watching

`game_config.scoring` contains seven `mng_*` keys (`mng_win`, `mng_draw`, `mng_loss`,
`mng_clean_sheets`, `mng_goals_scored`, `mng_underdog_win`, `mng_underdog_draw`) plus
`underdog_differential = 5`. These are the scoring hooks for the **Assistant Manager chip**
from 2024/25. **All values are currently 0 and no manager chip appears in the chips list**,
so it is not active in 2026/27 — but the hooks remain, so FPL could switch it on. Re-check
`game_config.scoring` for non-zero `mng_*` values at each refresh.

## Ranked highest-EV work outstanding

1. **Chip planning** (worth 20–50 pts over a season if timed well vs badly). Needs a
   fixture-scanner that flags doubles/blanks as they appear and a use-it-or-lose-it warning
   before GW19. Highest value by a wide margin because it is currently *zero*.
2. **Multi-gameweek transfer planning with FT banking and hit accounting.** The optimiser is
   myopic; every real solver is multi-period with time decay (~0.85/GW), an FT value
   (~1.75 pts) and a bank value (~0.10 pts/£m).
3. **Team value / sell-on fee tracking.** Compounds all season and is invisible right now.
4. **Effective-ownership awareness for captaincy.** Rank is relative; a 70%-owned captain
   protects rank rather than gaining it. Cheap to compute — `selected_by_percent` is in the
   API.
5. **Re-fit the bonus coefficients on 26/27 BPS weightings** after ~5 gameweeks. FPL
   rebalanced BPS; the current per-position coefficients are fitted on pre-change data.

Explicitly NOT worth doing: modelling `short_play` separately (0.07 pts/start), the
`mng_*` hooks while they are zero, `transfers_cap` (20 is unreachable in normal play), and
H2H league tiebreak rules (not the game being played).
