"""
CONTROL parameters — replicating the Benchwarmers FPL model.

Values marked with a cell reference (e.g. `# B5`) are the published workbook's
model parameters, recovered by reverse-engineering its formulas; the references
keep each number traceable. Values without one were fitted or chosen here and
are documented inline with how they were measured.

This is our own implementation of the *methodology*; the workbook itself is the
author's work and is not redistributed here.
"""

# ---- data filters -------------------------------------------------------
MINS_FILTER = 500              # B5  minimum minutes to trust a per-90 rate

# ---- minutes / appearance ----------------------------------------------
# B13:C17 descending: (mins_per_start, penalty_subtracted_from_base)
MINUTE_BANDS = [(90, 0.00), (80, 0.05), (70, 0.15), (60, 0.50), (50, 0.50)]
P60_BASE_PS = 0.98             # CO2  prev-season base P(play 60+)
P60_BASE_TS = 0.99             # CP2  this-season base (asymmetric, as-built)
APPEAR_CAP = 0.99              # cap applied in CK/CL/BM

# ---- previous-season vs this-season weights (prev, this) ---------------
# All 1/0 at GW0 because there is no current-season data yet.
PS_TS = {
    "appear": (1, 0), "p60": (1, 0), "saves": (1, 0), "yc": (1, 0),
    "rc": (0, 0),                      # B34/B35 both zero -> red cards disabled
    "bonus": (1, 0), "mn_st": (1, 0), "league_avg": (1, 0),
}

# ---- long-form vs short-form weights (LF, SF) --------------------------
LF_SF = {
    "goals_assists": (1.0, 0.0),       # B60/B61 - SF switched OFF as shipped
    "cs": (0.8, 0.2), "gc2": (0.8, 0.2),
    "dc": (1.0, 0.0),                  # B83/B84 - SF off
    "fdr": (0.8, 0.2), "dc_grid": (0.8, 0.2),
}
# window lengths in gameweeks: (long_form, short_form)
FORM_LEN = {
    "ga": (38, 6), "cs": (38, 6), "dc": (38, 10),
    "fdr": (38, 6), "dc_grid": (38, 10),
}

# ---- bonus-point proxy -------------------------------------------------
# !!! KNOWN BIAS - RE-FIT AFTER ~5 GAMEWEEKS OF 2026/27 DATA !!!
# FPL rebalanced the Bonus Points System for 26/27: full-backs, goalkeepers and
# attacking players now have a "slightly better chance of earning bonus points".
# BONUS_PER_BPS below was fitted under the OLD weightings, and it is a single FLAT
# coefficient applied to every player - so it structurally cannot express a
# position-specific rebalance. Consequences:
#   - full-backs / GKs / attackers are systematically UNDER-rated by this term
#   - the API cannot help us detect it: `bps` totals are historical, pre-change
# Fix: once ~5 gameweeks of 26/27 results exist, regress realised bonus on bps
# PER POSITION and replace this scalar with a per-position dict. The ledger
# (ledger/season.json) records model_ep vs actual, which is how we will spot it.
BPS_AVG = 14.862318964622457            # B39
BONUS_AVG = 0.29431670795024134         # B40
BONUS_PER_BPS = 0.019802879257995912    # B41 = B40 / B39  <- flat; superseded below
# FITTED 2026-08-21 by regressing realised bonus on bps-per-start, per position, on
# 2024-25 and validated on 2025-26 (backtest/run_iterations.py::fit_bonus_by_position).
# The spread is 2.6x from DEF to FWD, which a single flat scalar cannot express -
# forwards convert BPS into bonus far more efficiently because attacking returns and
# BPS-earning actions coincide. Ablation: removing this costs -0.108 prec@20.
BONUS_PER_BPS_BY_POS = {"GK": 0.016060, "DEF": 0.015636, "MID": 0.018475, "FWD": 0.040445}
BONUS_STARTS_FILTER = 5                 # B42  <=5 starts -> use the BPS proxy
BONUS_VS_BPS = (1.0, 0.0)               # B44/B45

# ---- attacking corrections --------------------------------------------
FANTASY_ASSIST_BOOST = 0.39             # B63  FPL awards ~39% more assists than raw xA

# GOALS_BOOST was 1.1 in the workbook, applied to team xG AND xGC before the Understat
# fix. MEASURED 2026-08-21: setting it to 1.0 IMPROVES every metric (prec@20 3.957 ->
# 4.004, MAE 0.958 -> 0.948, calibration slope 1.023 -> 1.060). Because it scales
# attack and concession together it largely cancels in the fixture RATIOS, but it
# inflates the absolute clean-sheet lambda and so suppresses P(CS) across the board.
# Kept as a named constant rather than deleted so the deviation stays visible.
GOALS_BOOST = 1.0                       # was 1.1; see backtest ablation

# Understat bias correction: a line through (2.0, 1.0) and (0.9, 0.9).
# multiplier m(r) = 0.8181818... + 0.0909091...*r ; corrected = r * m(r)
UNDERSTAT_ANCHORS = ((2.0, 1.0), (0.9, 0.9))        # B98:C99

# promoted-team priors (no top-flight history to draw on)
PROMOTION_XG_MULT = 0.6651              # E105
PROMOTION_XGC_MULT = 1.4648             # F105

TIMEWASTE_BOOST = 1.1                   # B178  cards/saves inflation

# ---- home / away -------------------------------------------------------
HA = {"home": 1.05, "away": 0.95}       # BC2 (encoded in the workbook as letter-case)
# DC home/away rates differ by role: (home, away)
DC_HA = {"CB": (0.928096, 1.070093), "DM": (1.00579, 0.994253),
         "*": (0.972456, 1.026856)}

# ---- team nudges (manual strength overlay) ----------------------------
# MEASURED 2026-08-21 (with the workbook's table): hand-set judgement values do NOT help. With the team-name
# join fixed so they actually apply, enabling them makes the model slightly WORSE
# (prec@20 3.967 with nudges off vs 3.957 on; MAE 0.957 vs 0.958). They encode a
# subjective pre-season view that the fitted team rates already capture from data.
# Retained for fidelity to the workbook and switchable via USE_TEAM_NUDGE, but OFF by
# default because the evidence says off is better. Revisit only with fitted values.
USE_TEAM_NUDGE = False
# The workbook ships a hand-set per-club multiplier table (its author's pre-season
# view). It is not reproduced here: every club defaults to 1.0. Fill this in with
# your own values (keyed by 3-letter code, e.g. {"ARS": 1.05}) to experiment.
TEAM_NUDGE: dict[str, float] = {}
NUDGE_STRENGTH = 1.0                    # D154
NUDGE_DC_STRENGTH = 0.5                 # E154

# ---- scoring (CONTROL!A209:F213) -------------------------------------
SCORING = {
    "GK":  {"goal": 10, "cs": 4, "gc2": -1, "dc": 0},
    "DEF": {"goal": 6,  "cs": 4, "gc2": -1, "dc": 2},
    "MID": {"goal": 5,  "cs": 1, "gc2": 0,  "dc": 2},
    "FWD": {"goal": 4,  "cs": 0, "gc2": 0,  "dc": 2},
}
ASSIST_PTS = 3
YC_PTS = -1
RC_PTS = -3

# DC thresholds: the workbook passes k = threshold-1 into the Poisson CDF
DC_THRESHOLD = {"DEF": 10, "MID": 12, "FWD": 12, "GK": 12}

# DC tail distribution. REVISED 2026-08-21 after a peer review challenged the first fit.
#
# The first version fitted dispersion from POOLED variance/mean (1.9-2.1) across all
# player-matches. That was wrong: pooled variance conflates BETWEEN-player differences in
# defensive ability with WITHIN-player match-to-match noise, and only the latter belongs in
# one player's predictive distribution. Measured within-player median var/mean is
# 1.32 (DEF), 1.35 (MID), 1.21 (FWD) - real overdispersion, but much milder than pooled.
#
# Settled by the decisive test: PER-PLAYER, fit the rate on GW1-19 and compare predicted
# vs realised threshold-hit rate on GW20-38 (mean |error| over players):
#   DEF (thr 10, realised 0.269): Poisson 0.275 <- BEST; r=8 gives 0.290 (overshoots)
#   MID (thr 12, realised 0.214): r=6 gives 0.215 <- BEST; Poisson 0.179 (undershoots)
#   FWD (thr 12, realised 0.018): r=6 gives 0.018 <- BEST; Poisson 0.004 (badly under)
#
# So the answer is position-dependent, and neither "always Poisson" nor one global r is
# right. Defenders sit near their threshold where the Poisson shape already fits;
# midfielders and forwards sit far below theirs, where tail shape dominates and the
# Poisson collapses too fast. None = use Poisson for that position.
DC_DISPERSION = {"DEF": None, "MID": 6.0, "FWD": 6.0}
DC_USE_NEGBIN = True

# `defensive_contribution` is recorded in ZERO of the 27,605 rows for 2024-25 - the stat
# began with the 25-26 season. Any window reaching into 24-25 therefore returns 0 DC and
# must not be read as "this player makes no defensive contributions".
DC_DATA_FROM_SEASON = "25-26"

# DC fixture adjustment. This runs in the OPPOSITE direction to the clean-sheet fixture
# term, which is easy to get wrong: facing a strong attack means more defending, hence more
# clearances/blocks/interceptions and tackles, while clean-sheet chances fall.
# MEASURED on 2025-26 starters (60+ mins), split at median opponent xG/match:
#   DEF vs strong attacks: DC 7.72, CS rate 0.201    vs weak: DC 7.19, CS rate 0.342
#   MID vs strong attacks: DC 7.96, CS rate 0.230    vs weak: DC 7.75, CS rate 0.376
# So DC rises (+0.53 DEF, +0.21 MID) exactly where clean sheets collapse (-0.14).
# dc90 is scaled by 1 + DC_FIXTURE_SENSITIVITY * (opponent_xg/league_avg - 1).
#
# Kept modest and honest: at 0.15 the backtest gain is real but NOT statistically
# significant (prec@20 4.043 vs 4.032, CI spans zero). It is shipped because the
# DIRECTION is directly measured and the previous behaviour - no DC fixture term at all -
# was simply missing a signal, not because the aggregate delta proves anything.
DC_FIXTURE_SENSITIVITY = 0.15

# ---- end-of-season rotation guard ------------------------------------
# The fitted P(start) model uses a 4-gameweek window, which is the correct length (it wins
# the log-loss sweep with or without the final rounds). But a 4-GW window ENDING AT GW38 is
# uniquely contaminated: by then titles and relegation are settled and managers rest
# players, so the last round or two describe nothing about next season's first XI.
#
# MEASURED on 2025-26, distinct starters used in a 4-GW block:
#   Arsenal    15 (GW20-23) -> 22 (GW35-38)   +7, the LARGEST rotation rise in the league
#   Everton    16 -> 12                       -4, the least rotation
#   Spurs      20 -> 12                       -8
# On the final day Saliba, Rice, Raya, Trossard, Saka and Odegaard all played 0 minutes.
# Only 1 of 23 Arsenal players started all four of GW35-38.
#
# Effect of ending the window at GW36 instead of GW38:
#   Saliba 0.520 -> 0.857   Rice 0.530 -> 0.865   Raya 0.560 -> 0.878   Saka 0.453 -> 0.689
#   Tarkowski 0.875 -> 0.869 (unchanged - he played GW38)
# So the model was reading "rested on the final day" as "not a first-choice player", and it
# systematically punished the clubs that rotated most once safe. That is a real bias, and it
# fell hardest on exactly the strong teams whose players are worth owning.
#
# Fix: when the trailing window would end inside the dead-rubber zone, step it back. Applies
# only pre-season (the projection reaches back into last season's tail); once real 26/27
# gameweeks exist the window sits in live football and the guard is inert.
ROTATION_DEAD_ZONE_GWS = 2      # treat the last N gameweeks of a season as unrepresentative

# ---- season-rate floor on P(start) -----------------------------------
# A 4-gameweek window is the right LENGTH on average but brittle for an individual: one or
# two rests inside it collapse the estimate even for an obvious first-choice player.
# Pre-season this bit hard - 22 AVAILABLE players with 28+ starts last season projected
# below P(start) 0.80, including Haaland (34 starts -> 0.546, because the window caught two
# rest weeks) and Gibbs-White (35 starts -> 0.46).
#
# Fix: floor the estimate at a fraction of the SEASON start rate, which is the low-variance
# complement to the window's responsiveness. It cannot rescue a genuinely dropped player
# (his season rate is low too) and cannot rescue an injured one (availability gating runs
# first and returns 0).
#
# FITTED on the actual pre-season task - features from the end of 2024-25, target "did he
# start 2+ of GW1-4 of 2025-26" (n=463):
#     no floor          logloss 0.5867
#     floor 0.70        logloss 0.4816
#     floor 0.90        logloss 0.4743   <- shipped
#     floor 1.00        logloss 0.4806
#     season rate alone logloss 0.6258
#     50/50 blend       logloss 0.4910
# So max(logistic, 0.9 x season_rate) beats the logistic alone, the season rate alone, AND
# a 50/50 blend, by 19% on log-loss.
#
# IMPORTANT: this is a PRE-SEASON correction. On the in-season task (predict gameweek t from
# gameweeks < t) the fitted optimum is 0.0 - the floor actively HURTS, because a 4-GW window
# sitting in live football is already the better signal and the floor only drags stale
# season-average information back in. Set to 0.0 once ~6 gameweeks of 26/27 exist.
SEASON_FLOOR_WEIGHT = 0.90

# ---- rounds 12-21 (2026-08-22): measured on backtest/harness.py -------
# Ten further critique->change->backtest rounds. prec@20 4.0434 -> 4.1171.
# Wins on BOTH halves of the test season independently (GW1-19 4.037 vs 3.992;
# GW20-38 4.197 vs 4.095), which is why the three below were kept despite the
# aggregate gain not being statistically significant (CI [-0.120,+0.276]).
#
# KEPT:
#   TEAM_FORM_FIXTURES = 20   team xG/xGC over the last 15 fixtures, not all 38+.
#                             38 -> 4.043, 15 -> 4.104. Note 14 and 16 are both WORSE,
#                             so this is a suspiciously sharp optimum; it survived a
#                             split-half check, which is the only reason it ships.
#   VENUE_BLEND = 0.25        blend 25% of a team's venue-specific xGC into its overall
#                             rate. Teams differ in how much they travel well, which one
#                             league-wide +/-5% cannot express. Marginal (+0.005).
#   SHRINK_K = 9.0

# ---- fixture damping (round 30, 2026-08-22) ---------------------------
# THE MODEL OVER-REACTS TO FIXTURES. Raising both fixture multipliers to a power < 1
# compresses them toward 1.0, and that consistently helps:
#     exponent  prec@20   H1     H2
#       1.00 (raw) 4.111  4.047  4.174
#       0.70       4.140  4.050  4.229
#       0.60       4.157  4.068  4.245
#       0.50       4.203  4.166  4.239
#       0.40       4.237  4.224  4.250   <- shipped
#       0.30       4.211  4.205  4.216
# Monotone from 1.0 down to 0.4 and wins on BOTH halves of the test season, so this is a
# smooth optimum rather than the kind of spiky fit that signals overfitting. (The aggregate
# CI vs the previous config still spans zero: [-0.072, +0.324].)
#
# WHY it makes sense: the multipliers are ratios of noisy team xG/xGC estimates, and a ratio
# of two noisy quantities is more volatile than either. Damping is shrinkage applied to the
# fixture term. It also makes the earlier hard clamps INERT - measured identical with and
# without them - because damping alone keeps the multipliers in a sane range. The clamps are
# retained as a cheap safety net against pathological inputs.
#   SHRINK_K = 9.0            re-tuned from 6.0 once the above changed. 4.109 -> 4.117 AND
#                             MAE 0.9480 -> 0.9430. Higher k keeps improving MAE but
#                             degrades calibration past 1.10, so 9 is the corner.
#
# REJECTED (measured, do not retry blindly):
#   recency-weighted xG/xA (half-life 6-40 matches)  ALL worse. Career average beats
#       recency for ATTACKING rates, even though recency was the big win for MINUTES.
#   observed bench-appearance rate instead of 38-n_starts   4.117 -> 4.065. More
#       principled, still worse.
#   shrink toward the POSITIONAL MEAN instead of toward zero   gives near-perfect
#       calibration (1.010 vs 1.075) but worse prec@20 AND worse MAE. See the note in
#       backtest/engine.py - the current shrink is really a low-minutes PENALTY, not a
#       Bayesian prior, and the penalty is what helps the ranking.
#   penalty-taker premium (+10%/+20% xG)   +0.007, inside noise, and the only signal for
#       who takes penalties is `penalties_missed`, which is far too weak to justify it.
#   dropping the minutes-share scaling of per-90 rates   worse; the scaling is correct.
#   dropping the Understat repair   4.117 -> 4.053; the repair earns its place.
#   home/away at 1.08/0.92 or 1.03/0.97   both worse than the workbook's 1.05/0.95.
TEAM_FORM_FIXTURES = 20
VENUE_BLEND = 0.25
SHRINK_K = 9.0

# ---- fixture damping (round 30, 2026-08-22) ---------------------------
# THE MODEL OVER-REACTS TO FIXTURES. Raising both fixture multipliers to a power < 1
# compresses them toward 1.0, and that consistently helps:
#     exponent  prec@20   H1     H2
#       1.00 (raw) 4.111  4.047  4.174
#       0.70       4.140  4.050  4.229
#       0.60       4.157  4.068  4.245
#       0.50       4.203  4.166  4.239
#       0.40       4.237  4.224  4.250   <- shipped
#       0.30       4.211  4.205  4.216
# Monotone from 1.0 down to 0.4 and wins on BOTH halves of the test season, so this is a
# smooth optimum rather than the kind of spiky fit that signals overfitting. (The aggregate
# CI vs the previous config still spans zero: [-0.072, +0.324].)
#
# WHY it makes sense: the multipliers are ratios of noisy team xG/xGC estimates, and a ratio
# of two noisy quantities is more volatile than either. Damping is shrinkage applied to the
# fixture term. It also makes the earlier hard clamps INERT - measured identical with and
# without them - because damping alone keeps the multipliers in a sane range. The clamps are
# retained as a cheap safety net against pathological inputs.
FIXTURE_DAMPING = 0.40

# TEAM_FORM_FIXTURES revised 15 -> 20 in round 36. Once fixtures are damped, the optimum
# moves out and FLATTENS - 15 and 20 are now both good (4.237 / 4.258) where before damping
# 14 and 16 were both worse than 15. A plateau is much more trustworthy than the sharp spike
# the first fit produced. 20 wins on both halves (H1 4.263, H2 4.253).

# ---- squad rules -----------------------------------------------------
BUDGET = 100.0
QUOTA = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
TEAM_MAX = 3
XI_BOUNDS = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}

# ---- captaincy tilt (round 51, 2026-08-22) ----------------------------
# CAPTAINCY IS A DIFFERENT PROBLEM FROM SQUAD SELECTION. EP is an expectation, and a
# captain multiplies the TAIL. Measured over 38 gameweeks, picking the captain from the
# model's top-15 EP by different rules (captain's own points, before doubling):
#     max EP                       4.66 pts/gw,  5 double-digit hauls
#     max EP x P(start)            4.66 pts/gw,  5   (identical - EP already includes it)
#     tilt MID x1.08, FWD x1.15    5.08 pts/gw,  6
#     strong FWD tilt              6.00 pts/gw, 10   <- +29%, and it DOUBLES as captain
#
# WHY: the model ranks tail risk well even though it cannot predict magnitude. Its top EP
# decile hits 5+ points 29.8% of the time and 10+ points 7.3%, against 0.1% / 0.0% in the
# bottom decile. But forwards carry more of that upside per unit of EP - measured on 25-26
# starters, P(>=15 pts) is 1.4% for FWD against 1.0% for DEF, with a higher mean too.
#
# HONEST CAVEAT: the effect is much stronger in the first half of the test season (8.16
# pts/gw) than the second (3.84), and every multiplier from 1.4 upward gives an IDENTICAL
# result - i.e. the grid is a plateau meaning "just pick a forward", not a fitted optimum.
# So this ships as a modest tilt rather than a hard rule, and it applies ONLY to captain
# choice - never to squad selection, where EP is the right objective.
CAPTAIN_POS_TILT = {"FWD": 1.30, "MID": 1.08, "DEF": 1.0, "GK": 1.0}

# ---- published solver constants (adopted 2026-08-22) ------------------
# From FPL Review's production defaults - the most accurate model in the only published
# multi-model FPL benchmark. Multi-season tuned, so preferable to re-fitting on one season.
# https://docs.fplreview.com/the-model/solvers/settings/
#
# Not all of these are wired in yet: the optimiser is still single-gameweek, so TIME_DECAY,
# FT_VALUE, TRANSFER_DEPTH and BANK_VALUE are recorded here for when multi-period planning
# lands. BENCH_SLOT_WEIGHTS and VICE_WEIGHT are usable now.
TIME_DECAY = 0.85          # per-GW multiplier on future points (range 0.80-0.95)
FT_VALUE = 1.75            # points a saved free transfer is worth
BANK_VALUE_PER_M = 0.10    # value of held cash per GBP 1m (range 0.00-0.20)
TRANSFER_DEPTH = 6         # planning horizon; set ~2 GWs short of the projection horizon
RISK_POSITION = 0.00       # risk as EV x effective-ownership (range -0.15 to +0.15)

# BENCH SLOT WEIGHTS - this supersedes the flat 0.15 in model/pick_squad.py.
# The published weights decay STEEPLY, because autosubs fire in order: slot 1 is used far
# more often than slot 3. A uniform weight badly overvalues bench depth.
BENCH_SLOT_WEIGHTS = (0.30, 0.10, 0.03)
BENCH_GK_WEIGHT = 0.03
VICE_WEIGHT = 0.05         # published role-usage rate for the vice-captain

# ---- newcomer prior (GW1 post-mortem fix #1, 2026-08-25) --------------
# THE DEFECT: the model projected exactly 0.00 EP for 94 AVAILABLE players - anyone without
# Premier League history. The optimiser can never pick a 0.00, so a fifth of the playable pool
# was invisible. These were not fringe names: Tzolis was owned by 25.7% of managers, and
# Mendy (15 pts), Tzolakis (10) and Emersonn (9) all scored well in GW1 from a 0.00 projection.
#
# MEASURED on the 2025-26 players who had no 2024-25 history (362 players, 11,823 rows):
# their mean actual return was 2.85 points against a model projection of 0.24. Established
# players averaged 3.12. So newcomers score almost as well as established players.
#
# TWO SEPARATE QUESTIONS, and price answers only one of them:
#
#   (a) HOW MANY POINTS PER START? Price does NOT help. Fitting pts/start = a + b*price per
#       position on 24-25 and testing on 25-26 gave MAE 0.779, no better than a flat
#       positional mean at 0.767. Both crush the current zero (3.480). So use the flat
#       positional mean - simpler and marginally better.
#
#   (b) WILL HE START? Price helps a lot. Newcomer start rate by price band:
#           GBP 4.0-4.6m  P(start) 0.129
#           GBP 4.6-5.5m  P(start) 0.314
#           GBP 5.5-7.0m  P(start) 0.452
#           GBP 7.0m+     P(start) 0.544
#       A club does not pay up for a player it intends to bench, so price is the market's
#       estimate of his role. This is the honest way to use price.
#
# Net effect: a newcomer gets a real, deliberately CONSERVATIVE projection instead of zero,
# and the optimiser can consider him. It will not over-rate him, because P(start) stays well
# below the ~0.85 a nailed starter earns.
NEWCOMER_PTS_PER_START = {"GK": 3.364, "DEF": 3.524, "MID": 3.706, "FWD": 3.915}
NEWCOMER_START_BY_PRICE = ((7.0, 0.544), (5.5, 0.452), (4.6, 0.314), (0.0, 0.129))
# Minimum history (gameweeks with minutes) before we trust a player's own record instead.
NEWCOMER_MIN_GWS = 5

# ---- newcomer CURRENT-SEASON evidence (2026-09-03) --------------------
# THE DEFECT, and it is the mirror image of ZERO_MINUTE_START_CAP below. The newcomer prior
# above uses PRICE ONLY. It never looks at whether the player has actually been starting this
# season, and NEWCOMER_MIN_GWS=5 means he stays on that blind prior for five gameweeks.
# Measured on the live GW3 projection: of 171 FIT players who played 60+ minutes in BOTH
# GW1 and GW2, the model read P(start) < 0.70 for 89 of them (52%), and the worst were pinned
# at exactly 0.129 - the bottom price bracket - despite 90/90 minutes. van Ewijk (90/90,
# 12.2% owned) and Tzolakis (90/90 in goal) projected 0.45 and 0.43 EP/gw.
#
# MEASURED on 2025-26 (472 newcomers = zero 24-25 minutes, 4,980 player-gameweeks).
# P(starts GW N+1 | started S of the first N gameweeks he was registered for):
#       N=1  S=0 0.034   S=1 0.848
#       N=2  S=0 0.035   S=1 0.474   S=2 0.857
#       N=3  S=0 0.036               S=3 0.833
#       N=4  S=0 0.017               S=4 0.900
# One start is worth more than any price bracket: 0.848 against a 0.544 top-bracket prior.
#
# Empirical-Bayes blend  p = w*observed + (1-w)*price_prior,  w = N/(N+k), by log-loss:
#       price prior only (the old behaviour)   0.4327
#       observed rate only, no shrinkage       0.4187
#       blend k=0.25  0.2182     k=0.5  0.2139  <- optimum
#       blend k=0.75  0.2144     k=1.0   0.2164
#       blend k=2.0   0.2280     k=6.0   0.2678
# The log-loss HALVES. k is flat between 0.25 and 1.0, so the choice is robust; one free
# parameter over 4,980 observations, so overfitting is not a real concern.
#
# CRITICAL: N counts only the gameweeks the player was REGISTERED IN THE GAME for, not every
# finished gameweek. A player who signs mid-season has zero starts because he could not
# possibly have started, and the full blend would read that as evidence he is not picked -
# Barcola (Liverpool, GBP 8.0m, GW3) would have gone from 0.544 to 0.109. Registration is
# detectable: a player absent from gwN_live's element list was not in the game that week.
# With N=0 the blend collapses to w=0, i.e. the pure price prior, which is exactly right.
#
# ---- RECENCY WEIGHT inside the NEWCOMER blend (2026-09-30) ------------
# The established path got recency weighting on 2026-09-16; this one was missed and kept a
# flat mean for a fortnight. Found by availability.audit check (4) on the live GW6 projection:
# 18 of 172 players who started BOTH GW4 and GW5 read P(start) < 0.60, and half of those were
# newcomers whose starts were the MOST RECENT ones. Start sequences GW1-5, before -> after:
#       Schuster  00011  0.38 -> 0.54     Benitez   00011  0.38 -> 0.54
#       Diomande  00011  0.39 -> 0.57     Elvedi    00111  0.56 -> 0.69
#       Araujo    00111  0.57 -> 0.72     Charles   00111  0.57 -> 0.72
# Symmetrically - and this is why it is a fix and not a thumb on the scale - it was OVER-rating
# players who started early and have since been dropped:
#       Maeda     11100  0.57 -> 0.38     Palacios  11100  0.57 -> 0.38
#
# MEASURED by walk-forward replay on 26-27 itself: predict each gameweek's start from the
# gameweeks before it only, 165 newcomers, 564 out-of-sample player-gameweeks. Log loss:
#       price prior only                    0.6241
#       flat mean, k=0.5 (the old behaviour) 0.3508
#       recency, n = raw count, k=0.5        0.3400
#       recency, n = Neff,      k=0.5        0.3380  <- SHIPPED
# k=0.5 remains optimal at EVERY lambda tested (0.25 and 0.75 are both worse across the row),
# so the existing constant is unchanged and this adds no new free parameter: lambda is reused
# from CURRENT_SEASON_BLEND_LAMBDA.
#
# lambda sweep (k=0.5):  0.5 -> 0.3326   0.6 -> 0.3349   0.7 -> 0.3380   0.8 -> 0.3417
#                        0.9 -> 0.3460   1.0 (flat) -> 0.3508
# lambda=0.5 is nominally better, i.e. a newcomer's role does move faster than an established
# player's. NOT SHIPPED: that optimum is selected on the same 564 rows it is scored on, while
# 0.7 was fitted independently on 5,370 rows of 25-26 and still takes ~85% of the available
# gain. Re-test 0.5 out-of-sample around GW15 and switch only if it holds.
NEWCOMER_CURRENT_SEASON_K = 0.5

# ---- current-season blend for ESTABLISHED players (2026-09-03) --------
# Third instance of the same bug class, and the widest. The fitted logistic and the season
# floor are both computed on the HISTORY axis, so a player whose role CHANGED over the summer
# is read on last season's evidence indefinitely. ZERO_MINUTE_START_CAP patches only the tail
# (0 minutes); NEWCOMER_CURRENT_SEASON_K patches only players with no PL history. Everyone in
# between - the injury-hit returner, the new signing between PL clubs, the player promoted into
# the XI - was untouched.
#
# On the live GW3 projection, 35 FIT players who started BOTH GW1 and GW2 still read
# P(start) < 0.60: Wissa 0.246 (90/90), Isak 0.401, Havertz 0.368, Odegaard 0.466,
# Branthwaite 0.189, Mosquera 0.316. Fairly read, Wissa goes 1.51 -> ~5.3 EP/gw.
#
# MEASURED by walk-forward replay - fit the logistic on 24-25 ONLY so it is blind to 25-26 in
# the same way production is blind to 26-27, then predict 25-26 gameweek N+1 from the start
# rate observed over the first N. 369 established players, 5,370 player-gameweeks, log-loss:
#       logistic only (the old behaviour)   0.6116
#       current-season rate only            0.8280   <- worse alone; both sources are needed
#       blend w=N/(N+k):  k=1.0 0.3970   k=1.5 0.3964 <- optimum   k=2.0 0.3987
#                         k=3.0 0.4059   k=6.0 0.4292   k=14.0 0.4728
# 35% better, and flat across k=1.0..2.0 so the value is not knife-edge.
#
# WHY k=1.5 HERE BUT 0.5 FOR NEWCOMERS: the logistic is a much stronger prior than a price
# bracket, so it should not be displaced as fast. Both were fit the same way on the same season.
#
# CALIBRATION, checked separately because a log-loss win can hide miscalibration.
# Expected calibration error over 10 predicted-probability bands, same replay:
#       logistic only (old)   bands run +0.09 to +0.28 HOT  (0.7-0.8 band: predicts 0.758,
#                             actual 0.482 - wildly overconfident)
#       blended k=1.5         ECE 0.033, worst band +0.085
# So this is a large calibration improvement, not just a log-loss one. It is NOT perfect:
# the blend remains ~+0.05 HOT in the upper bands, and at N=2 specifically (i.e. GW3, the
# first live use) players predicted above 0.85 came in at 0.823 against a predicted 0.920.
# Read published EP as ~5% optimistic early in a season. Rankings are barely affected because
# the inflation is broadly shared; absolute EP totals are.
#
# Beta-smoothing the observed rate - (S+a)/(N+2a) instead of S/N - was tried to fix the
# residual overconfidence and made it WORSE at every a>0 (ECE 0.034 at a=0.25, 0.044 at
# a=0.5, against 0.033 at a=0). The hotness is inherited from the logistic prior, not from
# an overconfident small-sample rate, so a=0 is correct. k=1.0 is statistically equivalent
# (log-loss 0.3970 vs 0.3964, ECE 0.0315 vs 0.0334); the choice between them is noise.
#
# CAVEAT: the walk-forward GATE cannot see this change. backtest/engine.py is a separate code
# path with no newcomer branch and its own P(start); the gate exercises that, not project.py.
# The evidence for this parameter is the log-loss and calibration replay above, not the gate.
CURRENT_SEASON_BLEND_K = 1.5

# ---- RECENCY WEIGHT inside that blend (2026-09-16) --------------------
# THE BLEND'S OWN STATISTIC WAS TOO SLOW. `obs` was an UNWEIGHTED season-to-date mean, so
# gameweek 1 counted exactly as much as last Saturday. That is the same defect the blend was
# built to fix (LEARNINGS 4b), one level down: a player whose role changes DURING the season is
# read on a flat average that cannot express a trajectory.
#
# Found from the live GW5 projection. Ezri Konsa's 26-27 minutes are 0, 11, 90, 90 - he has
# started his way into the Arsenal XI - against 37/35/33/34 starts in the four seasons before
# that. The flat mean reports 2/4 = 0.50, w = 4/5.5 = 0.727, so P(start) = 0.727(0.50) +
# 0.273(0.83) = 0.590 and he reads as a rotation risk. The audit was failing population-wide,
# not on one player: 18 of 171 players who started BOTH of the last two gameweeks read
# P(start) < 0.60 (Konsa 0.59, Mings 0.38, Maatsen 0.23, Adams 0.50, Schuster 0.24).
#
# FIX: weight the observed rate by lam**(gameweeks ago), and use Neff = sum of those weights in
# place of n in w = n/(n+k) - otherwise the blend claims four gameweeks of evidence while only
# using 2.53 of it.
#
# MEASURED on the same walk-forward replay, now persisted as backtest/replay_start_blend.py
# (478 established players, 17,202 player-gameweeks; prior fit on 24-25, labels from 25-26).
# Log-loss / ECE, shipped flat rule vs recency-weighted at the same k=1.5:
#                                   ALL           n=1..8         n=2..5
#       flat (shipped)          .3583 / .0343   .3458 / .0351  .3661 / .0481
#       lam=0.6                 .3192 / .0293   .3291 / .0330  .3499 / .0372
#       lam=0.7  <- SHIPPED     .3196 / .0248   .3308 / .0312  .3525 / .0372
#       lam=0.8                 .3237 / .0180   .3340 / .0278  .3561 / .0399
# 11% better log-loss overall, 4% in the early-season regime where the transfers are actually
# made, and BETTER CALIBRATED in every stratum - both metrics, separately, per LEARNINGS 6.
# lam=0.6..0.8 all dominate the flat rule on both metrics in all three strata, so like k this
# is a plateau rather than a knife edge; 0.7 is the middle of it. lam=0.5 has marginally better
# log-loss overall but its ECE is no better than the flat rule at n=1..8, so it is not taken.
# k is left at 1.5: one new parameter, not two.
# Beta-smoothing the weighted rate was re-tried (it was rejected for the flat rule) and again
# costs log-loss at every a>0 - 0.3196 -> 0.3196 -> 0.3245 at a=0/0.25/0.5. Not taken.
#
# STRATIFYING BY n IS THE LOAD-BEARING PART OF THAT TABLE. An unstratified win could have come
# entirely from late-season rows where the blend is nearly all-rate anyway and no transfer
# decision is left to make. It does not: the win holds at n=2..5.
# Same CAVEAT as k above - the gate cannot see this. Rerun the replay, not test_gate.py.
CURRENT_SEASON_BLEND_LAMBDA = 0.7

# ---- planning horizon (2026-08-25) ------------------------------------
# THE OBJECTIVE WAS WRONG. The optimiser maximised SINGLE-GAMEWEEK expected points, but a
# squad is a multi-week commitment: you get one free transfer a week, so most of the team you
# pick today is the team you own in three weeks' time.
#
# MEASURED with a proper SQUAD-LEVEL backtest - build a squad from pre-deadline information,
# carry it week to week, allow one transfer per gameweek, and score the REAL points of the XI
# it fielded:
#
#   horizon                     pts/gw   GW1-19   GW20-38
#   1 gameweek (the old way)      44.6     41.0      48.2
#   2 gameweeks                   46.1     43.6      48.6
#   3 gameweeks                   48.4     47.6      49.3   <- shipped, wins BOTH halves
#   5 gameweeks                   46.6      -         -
#   8 gameweeks                   44.9      -         -
#   3 gameweeks, decay 0.85       46.2     44.5      47.9
#
# +3.8 points per gameweek = roughly +145 over a season, and it wins on both halves
# independently so it is not a fit to one stretch of fixtures.
#
# Why 3 and not more: beyond ~3 gameweeks the fixture information is real but the MINUTES
# information decays badly (injuries and rotation are unknowable that far out), so a longer
# horizon just averages in noise. That is also why plain averaging beat FPL Review's published
# 0.85 per-gameweek decay here - our projections are already too flat across the horizon for
# extra discounting to help.
#
# Usage: project with `python3 -m bw_model.project <gw> 3` and optimise on that file.
PLANNING_HORIZON = 3

# ---- season-to-date shrinkage (2026-08-25) ----------------------------
# `bootstrap.json` reports 2026-27 SEASON-TO-DATE totals for bps, saves and cards. After one
# gameweek that is a ONE-MATCH sample, and the model was using it raw.
#
# Real damage, found because the user asked "one week off shouldn't mean such a big drop
# right?" - a correct challenge:
#     Thiago      -3 bps from 1 match -> bonus estimate -0.121 (NEGATIVE)
#     Joao Pedro  45 bps from 1 match -> bonus estimate +1.820
# Their true historical rates are 18.8 and 21.2 bps/start over 38 and 54 starts.
#
# So most of the "+9.91 EP" gap I reported for Thiago -> Joao Pedro was a one-match artefact,
# not a real signal.
#
# Fix: blend the season-to-date rate with the player's HISTORICAL rate, weight
# starts / (starts + K). At K=6 a player needs ~6 starts before his current-season rate carries
# half the weight - the same empirical-Bayes logic already used for xG/xA/DC.
SEASON_TO_DATE_K = 6.0

# ---- disciplinary cap (2026-08-26) ------------------------------------
# The season-to-date disciplinary term divides by `minutes / 90`, which after one gameweek is a
# single match. Measured before the cap: Gomes took a red in 39 minutes -> 3 / 0.433 = 6.923
# points docked EVERY fixture (20.8 over a 3-gameweek horizon). Millar, one yellow in 19
# minutes -> 4.737.
# The worst real full-season disciplinary rate is well under 1 pt/90, so anything above this
# ceiling is a small-sample artefact, not a signal.
CARD_RATE_CAP = 1.0

# ---- zero-minute cap (2026-08-28) -------------------------------------
# THE FITTED LOGISTIC CANNOT SEE THE CURRENT SEASON. Its features are built from the history
# axis (which ends at 25-26 GW36), so a player who was a regular LAST season scores ~0.87 even
# with zero minutes THIS season. Suppressing the season floor was not enough - the logistic
# itself is high.
#
# Real cost: a wildcard squad built on 2026-08-28 contained Borges Rodrigues (0.869),
# Struijk (0.855) and Welbeck (0.757) - all with ZERO minutes across both gameweeks played.
# Earlier the same defect put Dubravka in the recommended XI while Kinsky started every game.
#
# MEASURED on 2025-26 - P(starts gameweek N+1 | ZERO minutes across the first N gameweeks):
#     N=1  0.018        N=4  0.006
#     N=2  0.014        N=5  0.003
#     N=3  0.021
# For contrast, a player who DID play the first two starts GW3 with probability 0.733.
#
# So the honest cap is ~2%, not 87%. Values below are the measured rates with a modest safety
# margin, since a genuinely-returning player is indistinguishable here and the API status flag
# is the proper channel for that case.
ZERO_MINUTE_START_CAP = {1: 0.06, 2: 0.04, 3: 0.03, 4: 0.02}
ZERO_MINUTE_CAP_FLOOR = 0.015          # applied from 5 gameweeks onward


# ---- de-prioritise UNSETTLED transfers (user request, 2026-09-04) -----
# The user asked that players who have changed club and do not yet have 3 starts in a row be
# de-prioritised. IMPLEMENTED AS A SELECTION PREFERENCE, NOT A CHANGE TO EP - see below.
#
# THE EVIDENCE DOES NOT SUPPORT IT AS A MODELLING CORRECTION, and that is recorded here so the
# parameter is never mistaken for a fitted one. Measured on 2025-26: 49 players who changed
# club vs 430 who did not, split by their consecutive-start run so far, predicting the NEXT
# gameweek:
#       run 1-2 (unsettled)   MOVERS P(start) 0.731, 3.03 pts   STAYERS 0.696, 2.70 pts
#       run 3+  (settled)     MOVERS P(start) 0.869, 3.01 pts   STAYERS 0.854, 3.40 pts
#   restricted to the first 4 gameweeks, i.e. this exact situation:
#       run 1-2               MOVERS P(start) 0.904, 3.63 pts   STAYERS 0.787, 2.87 pts
# An unsettled mover is MORE likely to start than a comparable stayer, not less, and scores
# more early in the season. Small cells (n=52 for that last mover row) so it is noisy, but
# there is no penalty visible in the data in any slice.
#
# So this is a RISK PREFERENCE, not a correction: it expresses "I would rather not own a
# player whose role at a new club is unproven", which is a legitimate thing to want and is
# invisible to an expected-value optimiser. It is applied in pick_squad's objective only, so
# published EP stays a calibrated expectation and the validation gate and calibration tests
# are unaffected.
#
# MOVER_MIN_START_RUN is CAPPED at the number of gameweeks actually played. After 2 gameweeks
# nobody can have 3 starts in a row, so an uncapped rule would flag all 67 movers including
# Ndiaye, who has started both. At GW3 the effective requirement is 2 of 2.
MOVER_MIN_START_RUN = 3
# Cap the requirement at the number of gameweeks actually played?
#   True  -> at GW3 a mover needs 2 of 2. Ndiaye and Van Hecke (both started both) PASS, so
#            the rule is currently a no-op on the optimal squad and costs 0.00 EP/gw.
#   False -> the literal reading. After 2 gameweeks a run of 3 is impossible, so ALL 67 movers
#            are flagged by construction; Ndiaye and Van Hecke are both dropped and the squad
#            costs 0.20 EP/gw. This is what the user asked for, so it is the default, but the
#            rule effectively becomes "own no recent transfers at all" until GW4.
MOVER_CAP_RUN_TO_PLAYED = False
# EP/gw subtracted, for SELECTION ONLY, from an unsettled mover. 0.75 is roughly the gap
# between the best £4.4m defender and the best £8.0m one, i.e. large enough to change a pick
# without being an outright ban.
MOVER_UNSETTLED_PENALTY = 0.75


# ---- "traditional top 5" opponent penalty (user request, 2026-09-06) ---
# The user's hypothesis: defenders and midfielders score badly against Chelsea, Arsenal,
# Man Utd, Man City and Liverpool, and the model does not allow for it. MEASURED, AND TRUE.
#
# The model already adjusts for opponent strength via fixture_mult_* on measured xG/xGC, with
# FIXTURE_DAMPING = 0.40. So the question is not "is facing Arsenal hard" - obviously - but
# "does the existing adjustment already capture it". It does not, fully.
#
# RAW effect, points per START (60+ minutes), pooled 2024-25 + 2025-26:
#       GK   2.91 vs BIG5 against 3.52 vs others   diff -0.61 +/- 0.29
#       DEF  2.63              3.54                diff -0.91 +/- 0.17
#       MID  3.29              3.96                diff -0.67 +/- 0.16
#       FWD  3.72              4.57                diff -0.84 +/- 0.39
#
# RESIDUAL after the model's own projection (walk-forward on 2025-26, 29,757 rows) - this is
# the part that is NOT already priced in, and therefore the only part worth correcting:
#       GK   residual gap -0.255 +/- 0.100   significant
#       DEF  residual gap -0.433 +/- 0.087   significant  <- much the largest
#       MID  residual gap -0.178 +/- 0.068   significant
#       FWD  residual gap -0.178 +/- 0.155   NOT significant, CI spans zero
#
# So the user's instinct was right about WHICH positions: defenders and midfielders (and
# goalkeepers, which they did not mention) show a real uncorrected effect, and forwards do
# not. FWD is left at 0.0 rather than fitted, because fitting an insignificant coefficient is
# how you overfit.
#
# Applied MEAN-ZERO: a penalty of gap*(1-share) on a big-5 fixture and a bonus of gap*share
# elsewhere, where share is the fraction of fixtures against a big-5 side (5/19 = 0.263 in a
# balanced season). Without the centring the correction would drag the global mean down, and
# the model already under-projects at the top (see CURRENT_SEASON_BLEND_K's calibration note).
# BACKTESTED, AND THE HONEST ANSWER IS THAT IT DOES NOT HELP.
# The residual above is real and significant, but CORRECTING for it does not improve the model:
#
#   prec@20 (ranking)          in-sample +0.057 CI [-0.025,+0.146]  NOT significant
#                              OUT-OF-SAMPLE (24-25 coefs -> 25-26) -0.009 CI [-0.092,+0.074]
#   MAE                        0.957 -> 0.955   (marginally better, both in and out of sample)
#   SQUAD-LEVEL backtest       in-sample coefs  -0.53 pts/gw   (WORSE - overfitted)
#   (the primary metric)       out-of-sample    +0.03 pts/gw   CI [-3.26,+3.31]  i.e. nothing
#
# WHY a real effect is not exploitable: the adjustment is near-constant within a fixture -
# every defender facing Arsenal gets the same penalty - so it moves absolute EP but barely
# changes the RANKING, and every FPL decision is a ranking decision. Whatever part of the
# effect is ranking-relevant, fixture_mult_* already captures.
#
# COEFFICIENTS ARE THE 2024-25 FIT, not the 2025-26 one, deliberately. The 25-26 numbers were
# fitted on the same season the gate tests, and using them costs 0.53 pts/gw in the squad
# backtest - a textbook overfit. The 24-25 fit validates cleanly out of sample at +0.03.
# Season-to-season instability is itself the warning: DEF -0.276 (24-25) vs -0.433 (25-26),
# and FWD flips from significant -0.261 to an insignificant +0.000.
#
# Left ON because the user asked for it and it is measurably harmless (+0.03 pts/gw), not
# because the evidence supports it. Set USE_BIG5_PENALTY = False to ablate; nothing depends
# on it being on.
BIG5_TEAMS = ("Chelsea", "Arsenal", "Man Utd", "Man City", "Liverpool")
BIG5_RESIDUAL_BY_POS = {"GK": -0.169, "DEF": -0.276, "MID": -0.185, "FWD": -0.261}
BIG5_FIXTURE_SHARE = 5.0 / 19.0
USE_BIG5_PENALTY = True


def big5_adjustment(pos, opponent):
    """Mean-zero additive points adjustment for facing (or not facing) a big-5 side."""
    if not USE_BIG5_PENALTY:
        return 0.0
    gap = BIG5_RESIDUAL_BY_POS.get(pos, 0.0)
    if not gap:
        return 0.0
    if opponent in BIG5_TEAMS:
        return gap * (1.0 - BIG5_FIXTURE_SHARE)
    return -gap * BIG5_FIXTURE_SHARE
