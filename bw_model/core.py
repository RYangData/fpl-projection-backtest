"""
Core math — faithful re-implementation of the Benchwarmers scoring engine.

Each function names the workbook cell it reproduces so the logic is auditable.
Where the original contains a verified bug, we implement the CORRECT behaviour and
flag it in the docstring rather than replicating the defect.
"""
import math
import re as _re
from . import control as C


# ---------------------------------------------------------------- Poisson
def poisson_pmf0(lam: float) -> float:
    """P(X=0). MODEL!BP2 clean-sheet term: EXP(-lambda)."""
    return math.exp(-lam)


def poisson_ge2(lam: float) -> float:
    """P(X>=2). MODEL!BQ2 two-or-more-conceded: 1-(EXP(-l)*(1+l)).

    NOTE: this is the WRONG functional form for the goals-conceded penalty - see
    `goals_conceded_penalty` below. Kept because it reproduces the workbook cell and is
    still the right function if you genuinely want P(X>=2).
    """
    return 1.0 - math.exp(-lam) * (1.0 + lam)


def goals_conceded_penalty(lam: float) -> float:
    """Expected points LOST to goals conceded: E[floor(GC/2)], returned positive.

    The rule is -1 per TWO goals conceded, so conceding 4 costs -2 and conceding 6 costs
    -3. The workbook (and this model until 2026-08-22) used `P(GC >= 2) * -1`, which CAPS
    the penalty at -1 no matter how many go in.

    VERIFIED on 3,948 GK/DEF starts in 2025-26 (mean xGC 1.322):
        realised mean penalty        -0.4227
        old form, -1 * P(GC>=2)      -0.3808   <- understates
        this form, -E[floor(GC/2)]   -0.4286   <- matches realised
    Worth ~0.042 pts/start (~1.6 over a full season), and it understates MOST for the
    leakiest defences, so the old form carried a systematic bias toward bad defenders.

    Not 60-minute gated, unlike clean sheets: a substitute who comes on and ships two
    still takes the hit.
    """
    if lam <= 0:
        return 0.0
    total = 0.0
    term = math.exp(-lam)
    for k in range(1, 30):
        term *= lam / k
        total += (k // 2) * term
    return total


def poisson_cdf(k: int, lam: float) -> float:
    """P(X<=k), computed iteratively to avoid factorial overflow."""
    if lam <= 0:
        return 1.0
    term = math.exp(-lam)
    total = term
    for i in range(1, k + 1):
        term *= lam / i
        total += term
    return min(1.0, total)


def poisson_ge(threshold: int, lam: float) -> float:
    """P(X >= threshold). MODEL!BU2 DC engine passes k = threshold-1 to the CDF."""
    return max(0.0, 1.0 - poisson_cdf(threshold - 1, lam))


def negbin_ge(threshold: int, mean: float, disp: float) -> float:
    """P(X >= threshold) for a negative binomial with given mean and dispersion `disp`.

    Used for DEFENSIVE CONTRIBUTIONS by MID/FWD. A Poisson assumes variance == mean; real
    per-match DC counts are overdispersed, with WITHIN-player variance/mean of about
    1.2-1.35 (measured on 2025-26 starters). Note that is the correct statistic - pooled
    variance/mean looks like 1.9-2.1 but conflates between-player ability differences with
    within-player match noise, and only the latter belongs in one player's distribution.

    DEF deliberately uses the Poisson instead: per-player out-of-sample calibration showed
    it fits defenders better. See control.DC_DISPERSION.

    Parameterised so var = mean + mean^2/disp.
    """
    if mean <= 0 or disp <= 0:
        return 0.0
    p = disp / (disp + mean)
    cdf = 0.0
    pk = p ** disp
    for k in range(threshold):
        cdf += pk
        pk *= (k + disp) / (k + 1) * (1.0 - p)
    return max(0.0, min(1.0, 1.0 - cdf))


def dc_probability(threshold: int, dc90: float, pos: str) -> float:
    """P(clearing the DC threshold).

    Negative binomial for MID/FWD, Poisson for DEF - see control.DC_DISPERSION for the
    per-player out-of-sample calibration that settled this. A None dispersion means
    "Poisson fits this position better", not "no data".
    """
    if C.DC_USE_NEGBIN:
        disp = C.DC_DISPERSION.get(pos)
        if disp:
            return negbin_ge(threshold, dc90, disp)
    return poisson_ge(threshold, dc90)


def saves_points(saves90: float) -> float:
    """Expected points from saves: 1 per THREE saves, i.e. E[floor(S/3)].

    The rule is a floor function, not a rate. `saves90 / 3` over-credits every keeper -
    a keeper averaging 2.9 saves scores 0 save-points in most matches, not 0.97.
    """
    if saves90 <= 0:
        return 0.0
    total = 0.0
    term = math.exp(-saves90)
    for k in range(1, 30):
        term *= saves90 / k
        total += (k // 3) * term
    return total


# ------------------------------------------------------- Understat repair
def understat_mult(r: float, anchors=C.UNDERSTAT_ANCHORS) -> float:
    """Bias multiplier m(r) from TABLES!S2's FORECAST.LINEAR over two anchor points."""
    (x1, y1), (x2, y2) = anchors
    slope = (y1 - y2) / (x1 - x2)
    return (y1 - slope * x1) + slope * r


def understat_fix(r: float) -> float:
    """corrected = r * m(r). Compresses spread about a fixed point at r=2.

    Understat overstates weak teams' attack and understates strong teams' defence;
    this quadratic pulls both tails toward the middle.
    """
    return r * understat_mult(r)


# ------------------------------------------------------------- minutes
def p_plays_60(mn_per_start: float, base: float) -> float:
    """P(play 60+ | started), piecewise-linear over CONTROL!B13:C17."""
    bands = C.MINUTE_BANDS
    if mn_per_start >= bands[0][0]:
        return base - bands[0][1]
    if mn_per_start < bands[-1][0]:
        return base - 0.5
    for i in range(len(bands) - 1):
        hi, phi = bands[i]
        lo, plo = bands[i + 1]
        if lo <= mn_per_start <= hi:
            t = (mn_per_start - lo) / (hi - lo)
            return base - (plo + t * (phi - plo))
    return base - bands[-1][1]


def p_appear(p_start: float, subs: float, unsubs: float,
             cap: float = C.APPEAR_CAP) -> float:
    """P(start OR come off the bench). MODEL!CK2/CL2.

    Gated on p_start: a player with no realistic chance of starting also has no
    modelled bench route (he is out/unavailable, not merely rotated). Without this
    gate an unavailable player accrues sub points, which inflates fringe keepers.
    """
    if p_start <= 0.0:
        return 0.0
    denom = subs + unsubs
    p_sub_given_bench = (subs / denom) if denom else 0.0
    return min(cap, (p_start + (1.0 - p_start) * p_sub_given_bench) * cap)


# ------------------------------------------------------- cross-season axis
def build_axis(prev_season: str, cur_season: str, gws: int = 38) -> list[str]:
    """Continuous label axis, e.g. ['25-26-GW00', ..., '26-27-GW38'].

    This is the model's headline upgrade: one unbroken gameweek axis means a
    'last 6 gameweeks' window can straddle the season boundary instead of
    resetting to near-empty every August.
    """
    axis = []
    for season in (prev_season, cur_season):
        axis += [f"{season}-GW{g:02d}" for g in range(gws + 1)]
    return axis


def window(axis: list[str], cur_season: str, last_gw: int,
           length: int, offset: int = 0) -> list[str]:
    """Trailing `length`-gameweek window ending at (cur_season, last_gw).

    Adds one column per GW00 boundary crossed, reproducing the workbook's
    compensator IF(B57-$B$3>38, B57+2, ...).
    """
    cursor = axis.index(f"{cur_season}-GW{last_gw:02d}")
    d = length
    for bound in (0, 38, 76):
        if length - last_gw > bound:
            d += 1
    start = max(0, cursor - d + 1 - offset)
    end = cursor - offset + 1
    return axis[start:end]


# ---------------------------------------------------------------- blending
def blend(long_form: float, short_form: float, weights: tuple[float, float]) -> float:
    """Weighted LF/SF blend. Note SF weight is 0 for goals/assists as shipped."""
    wl, ws = weights
    return wl * long_form + ws * short_form


def ps_ts_blend(prev: float, this: float, weights: tuple[float, float]) -> float:
    """Previous-season vs this-season blend (all 1/0 pre-season).


    wp, wt = weights
    denom = wp + wt
    """
    return (wp * prev + wt * this) / denom if denom else prev


# ------------------------------------------------------------ team rates
def team_rate(xg_sum: float, played: float, nudge: float,
              is_defensive: bool = False) -> float:
    """Per-90 team rate with the manual nudge and the 1.1 goals boost applied.

    The nudge is REFLECTED for defensive stats: a team nudged up in attack
    (1.05) is nudged down in concession (2 - 1.05 = 0.95).
    """
    if played <= 0:
        return 0.0
    mult = (2.0 - nudge) if is_defensive else nudge
    return (xg_sum / played) * mult * C.GOALS_BOOST


def fixture_mult_defence(opp_xgc90: float, league_avg_xgc90: float) -> float:
    """Opponent-defence multiplier: plain ratio (PPts!W), clamped to [0.5, 2.0].

    Unclamped, a single freak result early in a season can double or halve every
    attacking projection against that opponent.
    """
    if league_avg_xgc90 <= 0:
        return 1.0
    r = opp_xgc90 / league_avg_xgc90
    # DAMPED: see control.FIXTURE_DAMPING. The raw ratio over-reacts.
    r = max(0.05, r) ** C.FIXTURE_DAMPING
    return min(2.0, max(0.5, r))


def fixture_mult_attack(opp_xg90: float, league_avg_xg90: float) -> float:
    """Opponent-attack multiplier, REFLECTED: 1+(1-ratio)  (PPts!V2).

    A strong opposing attack lowers your clean-sheet expectation, so the ratio
    is mirrored rather than applied directly.

    CLAMPED. The raw reflection is unbounded below: at ratio=2 it returns 0 and beyond
    that it goes NEGATIVE, which would drive the clean-sheet lambda negative and make
    P(CS) = exp(-lambda) exceed 1. The workbook never hits this because its ratios stay
    tame, but an early-season xG estimate from two matches easily can. Floor at 0.30
    (a very strong opponent still concedes sometimes) and cap at 2.0.
    """
    if league_avg_xg90 <= 0:
        return 1.0
    r = 1.0 + (1.0 - (opp_xg90 / league_avg_xg90))
    # DAMPED: see control.FIXTURE_DAMPING.
    r = max(0.05, r) ** C.FIXTURE_DAMPING
    return min(2.0, max(0.30, r))


def ha_mult(is_home: bool) -> float:
    """+/-5% home/away. PPts!BC2.
    """
    return C.HA["home"] if is_home else C.HA["away"]
def dc_ha_mult(pos2: str, is_home: bool) -> float:
    """Role-specific DC home/away rate.


    """
    return home if is_home else away


# ------------------------------------------------------------ bonus proxy
def bonus_estimate(bps_per_start: float, starts: float, pos: str = None) -> float:
    """Bonus points per start, from BPS.

    Bonus goes to the top three BPS scorers in a match, so E[bonus | BPS] is a THRESHOLD
    curve, not a slope: measured at ~0 below 15 BPS, 0.60 at 25-30, 2.15 at 35-40,
    saturating near 3. A single linear coefficient is therefore wrong in both directions -
    it pays low-BPS players for bonus they never get, and underpays the genuine magnets by
    over a point per start.

    SHIPPED: per-position LINEAR. `bw_model/bonus.py` implements the threshold curve and
    is measurably better at predicting bonus in isolation (out-of-sample MAE 0.0992 vs
    0.1302, a 24% improvement) - but blending it into the full model consistently HURT
    squad-relevant accuracy at every weight tested:

        curve weight   prec@20   verdict
             0.00       4.032    shipped
             0.10       4.016    not significant
             0.20       4.004    not significant
             0.30       3.976    significantly WORSE
             0.50       3.917    significantly WORSE

    Why: the curve roughly DOUBLES the bonus credit for high-BPS players (DEF at 30 BPS,
    0.469 -> 0.863). Bonus is one of the few terms that discriminates at the very top of
    the ranking, so inflating it reshuffles the top 20 - and the reshuffle is net-harmful.
    A component being better in isolation does not make the system better; only the
    end-to-end measurement decides. Keeping `bonus.py` for the eventual per-match
    (team-mate-aware) bonus model, which is the honest fix.
    """
    coef = C.BONUS_PER_BPS
    if pos and C.BONUS_PER_BPS_BY_POS:
        coef = C.BONUS_PER_BPS_BY_POS.get(pos, coef)
    return bps_per_start * coef


# --------------------------------------------------------------- xPts
def true_total_states(pts_if_start: float, cameo_pts: float, p_start: float,
                      p_appear_: float, is_home: bool) -> float:
    """Mix over minute STATES rather than scaling one bundle linearly.

    EV IS NOT LINEAR IN MINUTES, because FPL has hard thresholds. A substitute:
      - gets 1 appearance point, not 2 (measured: 99% of sub appearances are under 60 mins)
      - essentially CANNOT earn a clean sheet - it needs 60+ minutes, and only 10 of 3,136
        sub appearances in 2025-26 (0.3%) produced one
      - CAN still score or assist, roughly pro-rata to minutes

    The previous `true_total` scaled the whole if-start bundle by `mn_sub / mn_start`, which
    hands a substitute ~22.7% of a clean sheet he has a 0.3% chance of earning. The error is
    worst for keepers and defenders, whose value is mostly clean sheets.

    `cameo_pts` is therefore built separately by the caller from only the components a
    substitute can actually earn.

    Measured: improves subs (RMSE 1.596 -> 1.589) and starters (3.428 -> 3.416); slightly
    worsens the did-not-play bucket where predictions are near zero anyway.
    """
    p_sub = max(0.0, p_appear_ - p_start)
    return (pts_if_start * p_start + cameo_pts * p_sub) * ha_mult(is_home)


def true_total(pts_if_start: float, p_start: float, p_appear_: float,
               mn_sub: float, mn_start: float, is_home: bool) -> float:
    """Convert "if start" points into a true total.

    Reproduces OVERVIEW's xPts:
        xPts = pts_if_start * P(start)
             + (mn_sub / mn_start) * P(sub) * pts_if_start
    where P(sub) = P(appear) - P(start).

    NOTE: the workbook applies the home/away multiplier to the sub term twice
    (once inside IF-SUB-TOTAL, again in the outer product). We apply it once.
    """
    p_sub = max(0.0, p_appear_ - p_start)
    # CAP AT 1.0. `mn_sub / mn_start` is meant to pro-rate a substitute's shorter outing
    # DOWN, but it is a ratio with a tiny denominator: a player whose minutes-per-start is
    # near zero (a fringe keeper who has barely featured) gets a multiplier of 20x and
    # lands at the very top of the rankings on pure noise. A substitute cannot out-play a
    # starter, so the ratio can never legitimately exceed 1.
    #
    # This was latent until the fitted P(start) model started assigning small non-zero
    # probabilities to deep squad players; before that they were zeroed out and the bug
    # never surfaced. Caught by the walk-forward backtest, 2026-08-21.
    sub_ratio = min(1.0, (mn_sub / mn_start)) if mn_start > 0 else 0.0
    return (pts_if_start * p_start + sub_ratio * p_sub * pts_if_start) * ha_mult(is_home)

# ------------------------------------------------- in-season form ramp
def sf_weight_for_gameweek(gw: int, cap: float = 0.7) -> float:
    """Short-form weight as the season progresses.

    WHY THIS EXISTS. The original workbook ships with
    LF_SF["goals_assists"] = (1.0, 0.0) - short-form weight literally ZERO. That is
    defensible at GW1 (no current-season data exists) and indefensible by GW10.

    Our season-to-season backtest (tests/test_baseline.py) showed last-season data
    predicts next-season points at only rho~0.43 - barely above a two-field baseline
    and ~19% of variance. If the prior is that weak, current-season evidence should
    take over quickly rather than never.

    Ramp: 0.0 at GW1, rising linearly to `cap` by GW8, held thereafter.
    Deliberately reaches cap early precisely because the prior is weak.

    NOTE: the ramp shape is a judgement call, not a fitted curve. Validate it against
    ledger/season.json once ~6 gameweeks of realised scores exist.
    """
    if gw <= 1:
        return 0.0
    if gw >= 8:
        return cap
    return round(cap * (gw - 1) / 7.0, 3)


def form_weights(gw: int, key: str = "goals_assists", cap: float = 0.7):
    """(long_form, short_form) weights for `key`, gameweek-aware.

    Falls back to the workbook's static weights for keys where the original already
    blends sensibly (cs, gc2, fdr all run 0.8/0.2).
    """
    static = C.LF_SF.get(key, (1.0, 0.0))
    if static[1] > 0.0:
        return static                      # workbook already blends this one
    sf = sf_weight_for_gameweek(gw, cap)
    return (round(1.0 - sf, 3), sf)
def shrink_rate(rate: float, mins: float, prior: float, k_matches: float = 6.0) -> float:
    """Empirical-Bayes shrinkage of a per-90 rate toward a prior, by sample size.

    A per-90 rate computed from 150 minutes is mostly noise, and because the optimiser
    takes the MAXIMUM over ~600 players it will reliably surface whichever small-sample
    player got lucky. Concretely: Dowman (1 start, 152 minutes) projected the highest
    if-start points of any player in the game before this was applied.

    Weight w = mins / (mins + k*90) is the standard conjugate form - the observed rate
    earns trust in proportion to the minutes behind it, and `k_matches` is the number of
    full matches at which observation and prior carry equal weight.

    Measured effect: MAE 0.984 -> 0.957 and calibration slope 0.958 -> 1.022 on the
    walk-forward backtest, i.e. it fixes over-confident spread as well as the outliers.
    """
    if mins <= 0:
        return prior
    w = mins / (mins + k_matches * 90.0)
    return w * rate + (1.0 - w) * prior


# ------------------------------------------------------- player identity
def norm_name(s: str) -> str:
    """Normalise a player name for matching: strip accents, punctuation, case.

    Matching FPL's `web_name` against historical CSV names by raw string is fragile -
    accents, initials and short forms differ between sources, and a silent miss means
    the player is treated as having NO history (projected ~0). We hit exactly this with
    two different players named Gomez. Prefer matching on the stable numeric `code`
    where both sides expose it; use this only as a fallback.
    """
    import unicodedata as _ud
    s = _ud.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return _re.sub(r"[^a-z]", "", s.lower())


def resolve_history(hist: dict, full_name: str, web_name: str) -> dict:
    """Find a player's history series, trying progressively looser matches.

    Returns {} if nothing matches - callers must treat that as "no history" and NOT as
    "zero output" (see fpl-transfer-scout for how to price players with no PL record).
    """
    for key in (full_name, web_name):
        if key and key in hist:
            return hist[key]
    idx = getattr(resolve_history, "_idx", None)
    if idx is None or getattr(resolve_history, "_for", None) is not hist:
        idx = {norm_name(k): v for k, v in hist.items()}
        resolve_history._idx = idx
        resolve_history._for = hist
    for key in (full_name, web_name):
        got = idx.get(norm_name(key))
        if got:
            return got
    # last resort: surname match, only if unambiguous
    if web_name:
        sur = norm_name(web_name.split()[-1])
        hits = [v for k, v in idx.items() if k.endswith(sur)]
        if len(hits) == 1:
            return hits[0]
    return {}


# ------------------------------------------------------------ start model
def p_start_estimate(starts: int, mn_per_start: float, status: str,
                     chance: int | None, games_in_season: int = 38,
                     base: float = None) -> float:
    """P(start) for the coming match, gated by availability.

    DEAD as of 2026-08-25 - superseded by p_start_fitted(). Kept because it documents the
    workbook's original starts/38 approach, which the fitted model replaced.

    Single source of truth - previously this arithmetic was inline in the projection
    loop, which invited drift between callers.

    KNOWN WEAKNESS: `starts / games_in_season` punishes a player for gameweeks he was
    injured or unregistered for. The better denominator is squads-named-in (the
    "nailedometer" metric) which the bootstrap API does not expose; the
    fpl-starter-check skill approximates it from per-gameweek history. Minutes explain
    the large majority of FPL points, so improving this is the highest-value modelling
    work outstanding.
    """
    base = C.P60_BASE_PS if base is None else base
    if status in ("u", "n", "s"):
        return 0.0
    if status == "i" and (chance is None or chance == 0):
        return 0.0
    if not starts or mn_per_start <= 0:
        return 0.0
    p60 = p_plays_60(mn_per_start, base)
    p = (starts / float(games_in_season)) * p60
    if chance is not None:
        p *= chance / 100.0
    return max(0.0, min(0.95, p))

# ------------------------------------------- recency-weighted minutes model
def recent_start_rate(series: dict, axis: list[str], cur_season: str,
                      last_gw: int, window: int = 12,
                      min_start_mins: int = 60) -> tuple[float | None, int]:
    """Start rate over the trailing `window` gameweeks. -> (rate, n_observed)

    WHY THIS EXISTS. `starts / 38` is a season AVERAGE, and a season average blends
    regimes. A player rotated early then promoted to first choice lands mid-table and
    the number describes neither state. Real case (2026-08-21): Harry Maguire started
    19/38 = 0.50 for the season but 10 of the final 12 = 0.83. Using 0.50 under-rated
    his projection by ~1.7 pts/gw. The same logic cuts the other way for a player who
    lost his place late.

    Uses the cross-season axis, so a window in August draws on the tail of last season
    rather than an empty one.
    """
    keys = window_labels(axis, cur_season, last_gw, window)
    obs = [series[k] for k in keys if k in series]
    if not obs:
        return None, 0
    started = sum(1 for g in obs if g.get("mins", 0) >= min_start_mins)
    return started / len(obs), len(obs)


def window_labels(axis, cur_season, last_gw, length, offset=0):
    """Alias for `window` - clearer at call sites that only want the labels."""
    return window(axis, cur_season, last_gw, length, offset)


def blended_start_rate(season_starts: int, series: dict, axis: list[str],
                       cur_season: str, last_gw: int,
                       games_in_season: int = 38, window: int = 12,
                       recent_weight: float = 0.70,
                       min_obs: int = 6) -> tuple[float, str]:
    """Blend recent form with the season average. -> (rate, provenance)

    `recent_weight` favours the trailing window because current role beats historic
    average for predicting the NEXT match. Falls back to the season rate when there is
    too little recent data to trust (a genuine newcomer, or a long absence).

    The 0.70 weight and 12-gameweek window are judgement, not fitted. Validate against
    ledger/season.json once realised scores accumulate.
    """
    season_rate = (season_starts / float(games_in_season)) if season_starts else 0.0
    recent, n = recent_start_rate(series, axis, cur_season, last_gw, window)
    if recent is None or n < min_obs:
        return season_rate, f"season({season_starts}/{games_in_season})"
    blended = recent_weight * recent + (1.0 - recent_weight) * season_rate
    tag = f"recent({recent:.2f} over {n})+season({season_rate:.2f})"
    return blended, tag


# ---------------------------------------------------- fitted start model
# Logistic P(start), fitted on 2024-25 and validated on 2025-26 via
# backtest/minutes_model.py. Log-loss 0.2656 vs 0.4264 for the best recent/season blend
# - a 38% reduction - and it is the largest single improvement found in the whole review.
#
# WHY IT MATTERS MORE THAN ANYTHING ELSE. Measured on the walk-forward backtest, 22.6% of
# the old model's top-20 picks played ZERO minutes, against 4.1% for FPL's own published
# projection. The Poisson machinery was never the problem; the model was recommending
# players who were not on the pitch. Replacing `starts / 38` with this cut zero-minute
# picks to 8.9% and moved prec@20 from 3.30 to 3.79 on its own.
#
# `consec_absent` carries a strong negative weight, which is the mechanism: an absent
# player is actively pushed down instead of coasting on a season average that charges him
# for gameweeks he was injured or not yet signed for.
START_FEATURES = ("start_rate_w", "play_rate_w", "mins_rate_w", "started_last",
                  "played_last", "start_rate_season", "consec_absent")
START_WEIGHTS = (0.74931, -0.30093, 0.89252, 0.86378, -0.17935, 0.97852, -0.68765)
START_INTERCEPT = -1.03053
START_WINDOW = 4          # fitted optimum; 6/8/12 were all within 0.002 log-loss


def start_features(series: dict, axis: list[str], cur_season: str, last_gw: int,
                   window: int = START_WINDOW) -> list[float] | None:
    """Availability features from a player's gameweek series, most recent last."""
    labels = [k for k in window_labels(axis, cur_season, last_gw, 38) if k in series]
    if not labels:
        return None
    obs = [series[k] for k in labels]
    seg = obs[-window:]
    n = len(seg)
    absent = 0
    for g in reversed(obs):
        if g.get("mins", 0) > 0:
            break
        absent += 1
    return [
        sum(1 for g in seg if g.get("starts", 0) >= 1) / n,
        sum(1 for g in seg if g.get("mins", 0) > 0) / n,
        sum(g.get("mins", 0) for g in seg) / (90.0 * n),
        1.0 if seg[-1].get("starts", 0) >= 1 else 0.0,
        1.0 if seg[-1].get("mins", 0) > 0 else 0.0,
        sum(1 for g in obs if g.get("starts", 0) >= 1) / len(obs),
        float(min(absent, 6)),
    ]


def effective_last_gw(last_gw: int, season_len: int = 38,
                      dead_zone: int = None) -> tuple[int, bool]:
    """Step the window back out of a season's dead-rubber zone. -> (gw, was_adjusted)

    The final rounds of a season are played with titles and relegation settled, so managers
    rest first-choice players. A trailing window ending there measures holiday rotation
    rather than the pecking order. See control.ROTATION_DEAD_ZONE_GWS for the measurements.
    """
    dz = C.ROTATION_DEAD_ZONE_GWS if dead_zone is None else dead_zone
    if dz > 0 and last_gw >= season_len - dz + 1:
        return season_len - dz, True
    return last_gw, False
def p_start_fitted(series: dict, axis: list[str], cur_season: str, last_gw: int,
                   status: str = "a", chance: int | None = None,
                   skip_dead_zone: bool = True,
                   season_floor_weight: float = None,
                   not_playing_this_season: bool = False,
                   gws_played_this_season: int = 0,
                   starts_this_season: int = 0,
                   eligible_gws_this_season: int = 0,
                   season_starts_seq: list[int] | None = None) -> tuple[float, str]:
    """Fitted P(start), availability-gated. -> (probability, provenance)

    Returns the probability that the player STARTS. Unlike the rate-based path this must
    NOT be multiplied by P(60|start) again - the 60-minute threshold is a separate factor
    that applies only where the rules require it (clean sheets), not to starting itself.
    """
    if status in ("u", "n", "s"):
        return 0.0, "unavailable"
    if status == "i" and (chance is None or chance == 0):
        return 0.0, "injured"
    if season_floor_weight is None:
        season_floor_weight = C.SEASON_FLOOR_WEIGHT
    gw, adjusted = effective_last_gw(last_gw) if skip_dead_zone else (last_gw, False)
    x = start_features(series, axis, cur_season, gw)
    if x is None:
        return 0.0, "no-history"
    z = START_INTERCEPT + sum(START_WEIGHTS[i] * x[i] for i in range(len(START_WEIGHTS)))
    p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    # SEASON-RATE FLOOR. A 4-gameweek window is the right length on average but it is
    # brittle for an individual: one or two rests inside the window collapse the estimate
    # even for an obvious first-choice player. Measured pre-season, 22 AVAILABLE players
    # with 28+ starts last season scored below 0.80 - Haaland (34 starts) came out at 0.546
    # because the window caught two rest weeks, and Gibbs-White (35 starts) at 0.46.
    #
    # The season start rate is the low-variance complement to the window's responsiveness,
    # so the estimate is floored at a fraction of it. This does NOT lift genuinely dropped
    # players: the floor is proportional to the season rate, so someone who lost his place
    # has a low season rate and stays low.
    season_rate = x[5]
    # THE FLOOR MUST NOT OVERRIDE DIRECT EVIDENCE THAT HE IS NOT PLAYING.
    #
    # Bug found 2026-08-28 after a real 74-vs-81 gameweek. Martin Dubravka had played ZERO
    # minutes in both gameweeks of 2026-27 - Kinsky is Tottenham's keeper - yet the model rated
    # him P(start) 0.827 while rating Kinsky, who had started BOTH games, at 0.756. Exactly
    # backwards, and it put him in the recommended XI twice.
    #
    # Why: the logistic correctly gave Dubravka 0.55 (played_last 0, consec_absent 1). The
    # season floor then lifted him to 0.83, because his HISTORICAL season rate was 0.919 - he
    # was Newcastle's regular keeper before the move. Kinsky's historical rate is only 0.139,
    # so he got no floor at all despite being the actual incumbent.
    #
    # The floor exists to compensate for a BRITTLE 4-GAMEWEEK WINDOW pre-season, when there is
    # no current-season data at all. It was never meant to argue with "he has not played".
    # So: suppress it once current-season evidence exists and is negative.
    # The distinction is CURRENT-SEASON evidence, not "any recent zero".
    #   Haaland was rested in GW36 and GW38 of the PREVIOUS season (dead rubbers, title won).
    #     The floor SHOULD rescue him - that is exactly what it is for.
    #   Dubravka has played 0 minutes across the CURRENT season while games were played.
    #     The floor must NOT rescue him - the evidence says he is not the keeper.
    # A history series cannot tell those apart (both look like trailing zeros), so the caller
    # passes `not_playing_this_season` from the live bootstrap.
    suppress = bool(not_playing_this_season)
    floored = p
    if season_floor_weight and not suppress:
        floored = max(p, season_floor_weight * season_rate)
    tag = f"fitted(absent={int(x[6])},w={x[0]:.2f}"
    if suppress and season_floor_weight:
        tag += ",floor SUPPRESSED (0 mins this season)"
    if floored > p + 1e-9:
        tag += f",floored {p:.2f}->{floored:.2f} on season {season_rate:.2f}"

    # AVAILABILITY IS APPLIED LAST, AND DELIBERATELY SO.
    # Bug found 2026-08-26: `chance` used to be applied BEFORE the floor, so the floor
    # simply undid it. Elliot Anderson was flagged "Knock - 75% chance of playing" and the
    # model still reported P(start) 0.876 - the 75% multiplier took him to 0.63 and the
    # season floor lifted him straight back to 0.88. Live team news was being overwritten by
    # a pre-season prior, which is exactly backwards: the floor exists to compensate for a
    # SHORT WINDOW, not to argue with a fitness report.
    # CURRENT-SEASON BLEND. The logistic and the floor are both computed on the HISTORY axis,
    # so neither can see a role that CHANGED over the summer. The zero-minute cap below patches
    # only the extreme tail; this handles everyone in the middle, in both directions.
    #
    # Found 2026-09-03 by availability.audit check (4). On the live GW3 projection, 35 fit
    # players who started BOTH GW1 and GW2 still read P(start) < 0.60 - Wissa 0.246 (90/90),
    # Isak 0.401, Havertz 0.368, Odegaard 0.466, Branthwaite 0.189. Every one of them had an
    # injury-hit or role-changed 25-26, so the history axis reads them as fringe forever.
    # Fairly read, Wissa alone goes from 1.51 to ~5.3 EP/gw, i.e. a top-three forward the
    # optimiser could not see.
    #
    # MEASURED by walk-forward replay: fit the logistic on 24-25 ONLY (so it is blind to 25-26
    # exactly as production is blind to 26-27), then predict each 25-26 gameweek from the
    # observed start rate so far. 369 established players, 5,370 player-gameweeks:
    #       logistic only (the old behaviour)  0.6116
    #       current-season rate only           0.8280   <- on its own it is WORSE
    #       blend k=1.0  0.3970    k=1.5  0.3964  <- optimum    k=2.0  0.3987
    #       blend k=3.0  0.4059    k=6.0  0.4292    k=14.0 0.4728
    # 35% better than today, and flat between k=1.0 and k=2.0 so the choice is robust.
    # Note k=1.5 here against k=0.5 for newcomers: the logistic is a far better prior than a
    # price bracket, so it earns more weight. Neither source is usable alone.
    #
    # eligible_gws_this_season counts gameweeks the player was REGISTERED for, so a new
    # arrival is not punished for starts he could not have made. See NEWCOMER_CURRENT_SEASON_K.
    #
    # AND THAT OBSERVED RATE IS RECENCY-WEIGHTED (2026-09-16). It used to be a flat mean, so
    # gameweek 1 counted as much as last Saturday and a role that changed DURING the season was
    # invisible - the same defect one level down. Konsa's 26-27 minutes are 0, 11, 90, 90 and the
    # flat mean called that 0.50, giving P(start) 0.590 for a player who has started his way into
    # the Arsenal XI. See control.CURRENT_SEASON_BLEND_LAMBDA for the replay.
    # `season_starts_seq` is chronological, one entry per ELIGIBLE gameweek. Callers that only
    # have the totals may still pass the scalars, which reproduces the old flat behaviour.
    if eligible_gws_this_season > 0 or season_starts_seq:
        k = C.CURRENT_SEASON_BLEND_K
        if season_starts_seq:
            lam = C.CURRENT_SEASON_BLEND_LAMBDA
            seq = [1.0 if s else 0.0 for s in season_starts_seq]
            wts = [lam ** i for i in range(len(seq) - 1, -1, -1)]
            n = sum(wts)                     # effective sample size, NOT len(seq): the blend
            obs = sum(w * s for w, s in zip(wts, seq)) / n   # must not claim evidence it
            src = f"{int(sum(seq))}/{len(seq)} starts, Neff {n:.2f}"   # discounted away
        else:
            n = eligible_gws_this_season
            obs = min(starts_this_season, n) / n
            src = f"{starts_this_season}/{n} starts"
        w = n / (n + k)
        blended = w * obs + (1.0 - w) * floored
        if abs(blended - floored) > 5e-3:
            tag += f",blend {floored:.2f}->{blended:.2f} on {src}"
        floored = blended

    # ZERO-MINUTE CAP. Suppressing the floor is not enough - the logistic's features come
    # from the history axis and cannot see the current season at all, so a player who was a
    # regular last season still scores ~0.87 with zero minutes this season. Measured
    # P(start | 0 minutes across N gameweeks) is ~0.02, not ~0.87. See control.ZERO_MINUTE_*.
    if not_playing_this_season and gws_played_this_season >= 1:
        cap = C.ZERO_MINUTE_START_CAP.get(gws_played_this_season, C.ZERO_MINUTE_CAP_FLOOR)
        if floored > cap:
            tag += f",CAPPED {floored:.2f}->{cap:.2f} (0 mins in {gws_played_this_season} gw)"
            floored = cap
    if chance is not None:
        floored *= chance / 100.0
        tag += f",chance {chance}%"
    tag += f",skipped-dead-GW{last_gw}->{gw})" if adjusted else ")"
    return max(0.0, min(0.99, floored)), tag


def p_start_from_rate(rate: float, mn_per_start: float, status: str,
                      chance: int | None, base: float = None) -> float:
    """Availability-gated P(start) given an already-computed start RATE.

    Separated from the rate calculation so the rate can come from any source
    (season average, recency blend, or an external nailedness estimate).
    """
    base = C.P60_BASE_PS if base is None else base
    if status in ("u", "n", "s"):
        return 0.0
    if status == "i" and (chance is None or chance == 0):
        return 0.0
    if rate <= 0 or mn_per_start <= 0:
        return 0.0
    p = rate * p_plays_60(mn_per_start, base)
    if chance is not None:
        p *= chance / 100.0
    return max(0.0, min(0.95, p))


# ------------------------------------------------- newcomer fallback
def newcomer_projection(pos: str, price: float, status: str = "a",
                        chance: int | None = None,
                        eligible_gws: int = 0,
                        starts_this_season: int = 0,
                        season_starts_seq: list[int] | None = None) -> tuple[float, float, str]:
    """Projection for a player with no usable Premier League history.

    -> (points_if_start, p_start, provenance)

    Replaces the previous behaviour of returning 0.00 EP, which made 94 available players
    invisible to the optimiser. See control.NEWCOMER_* for the measurements.

    Points-per-start comes from the positional mean (price does not improve on it).
    P(start) starts from PRICE, which predicts a newcomer's role well - a club does not pay
    up for someone it intends to bench - and is then BLENDED with what he has actually done
    this season. One observed start beats any price bracket (0.848 vs a 0.544 top-bracket
    prior), so the blend is deliberately fast: w = N/(N+0.5).

    eligible_gws is the number of finished gameweeks the player was REGISTERED for, not the
    number played. A mid-season signing has eligible_gws=0, w=0, and keeps the pure price
    prior - without that distinction the model reads "could not possibly have started" as
    "is not picked". See control.NEWCOMER_CURRENT_SEASON_K.

    AND THAT OBSERVED RATE IS RECENCY-WEIGHTED (2026-09-30). This path kept a flat mean for
    two weeks after p_start_fitted was fixed on 2026-09-16 - the same defect, missed on the
    second of the two code paths. A newcomer's role moves FASTER than an established player's
    (he arrives outside the XI and plays his way in, or is found out and drops), so a flat mean
    is worse here, not better: Schuster started GW3-4-5 and read 0.38, while Crooks started
    GW1 and GW4 only and read 0.56. See control.NEWCOMER_CURRENT_SEASON_K for the replay.
    `season_starts_seq` is chronological, one entry per ELIGIBLE gameweek. Callers with only
    the totals may still pass the scalars, which reproduces the old flat behaviour.
    """
    if status in ("u", "n", "s"):
        return 0.0, 0.0, "unavailable"
    if status == "i" and (chance is None or chance == 0):
        return 0.0, 0.0, "injured"
    pts = C.NEWCOMER_PTS_PER_START.get(pos, 3.5)
    prior = C.NEWCOMER_START_BY_PRICE[-1][1]
    for threshold, rate in C.NEWCOMER_START_BY_PRICE:
        if price >= threshold:
            prior = rate
            break
    p_start, src = prior, f"newcomer(price {price:.1f} -> {prior:.2f}"
    if eligible_gws > 0 or season_starts_seq:
        k = C.NEWCOMER_CURRENT_SEASON_K
        if season_starts_seq:
            lam = C.CURRENT_SEASON_BLEND_LAMBDA
            s = [1.0 if v else 0.0 for v in season_starts_seq]
            wts = [lam ** i for i in range(len(s) - 1, -1, -1)]
            n = sum(wts)                  # effective sample size, NOT len(s): the blend must
            obs = sum(w * v for w, v in zip(wts, s)) / n   # not claim evidence it discounted
            detail = f"{int(sum(s))}/{len(s)} starts, Neff {n:.2f}"
        else:
            n = eligible_gws
            obs = min(starts_this_season, eligible_gws) / eligible_gws
            detail = f"{starts_this_season}/{eligible_gws} starts"
        w = n / (n + k)
        p_start = w * obs + (1.0 - w) * prior
        src += f", {detail} w={w:.2f} -> {p_start:.2f}"
    else:
        src += ", newly registered - no current-season evidence"
    if chance is not None:
        p_start *= chance / 100.0
    return pts, p_start, src + ")"
