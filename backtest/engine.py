"""
The engine, expressed as a backtestable predictor.

`bw_model/project.py` reads live prices and status out of `data/bootstrap.json`, so it
can only ever project the UPCOMING round — it cannot be replayed historically. This
module reimplements the same scoring core against `harness.State`, which exposes only
information available before the gameweek being predicted.

It calls `bw_model.core` for the maths wherever possible, so the backtest exercises the
real functions rather than a paraphrase of them. Where the core cannot be reused (it
expects the workbook's label-axis dicts) the arithmetic is duplicated and the
divergence is noted.

VERSIONS are cumulative and each is measured: see backtest/run_iterations.py and
decisions/. v0 is the model as it stood before this review.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bw_model import control as C, core  # noqa: E402
from bw_model.history import team_code  # noqa: E402

POS_GOAL = {"GK": 10, "DEF": 6, "MID": 5, "FWD": 4}
POS_CS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
POS_DC_THR = {"GK": 12, "DEF": 10, "MID": 12, "FWD": 12}
DC_PTS = {"GK": 0, "DEF": 2, "MID": 2, "FWD": 2}

# Positional mean per-90 rates, measured on 2025-26 starters (60+ mins). These are the
# shrinkage TARGETS: a player with few minutes is pulled toward "a typical player in his
# position", which is a real prior, rather than toward zero.
POS_PRIOR = {
    "GK":  {"xg": 0.00, "xa": 0.01, "dc": 0.00},
    "DEF": {"xg": 0.05, "xa": 0.05, "dc": 7.59},
    "MID": {"xg": 0.13, "xa": 0.13, "dc": 7.78},
    "FWD": {"xg": 0.33, "xa": 0.13, "dc": 3.85},
}


# --------------------------------------------------------------- components
def _rate(hist, field, mins_field="minutes", half_life=None):
    """Per-90 rate. With `half_life` set, weights recent matches exponentially more.

    Without it (the original) a player's rate is his career average over all available
    history, so a striker in the form of his life is priced identically to his 18-month
    mean. Half-life is in MATCHES: weight = 0.5 ** (matches_ago / half_life).
    """
    if not half_life:
        m = sum(r[mins_field] for r in hist)
        return (sum(r[field] for r in hist) / m * 90.0) if m > 0 else 0.0
    num = den = 0.0
    n = len(hist)
    for i, r in enumerate(hist):
        w = 0.5 ** ((n - 1 - i) / float(half_life))
        num += w * r[field]
        den += w * r[mins_field]
    return (num / den * 90.0) if den > 0 else 0.0


def _start_rate_v0(hist):
    """starts / 38 — the season-average rate, as originally shipped."""
    return (sum(1 for r in hist if r["starts"] >= 1) / 38.0) if hist else 0.0


def _start_rate_recent(hist, window=12, w_recent=0.70, min_obs=6):
    """Recency-weighted start rate (the fix applied on 2026-08-21)."""
    if not hist:
        return 0.0
    season = sum(1 for r in hist if r["starts"] >= 1) / 38.0
    seg = hist[-window:]
    if len(seg) < min_obs:
        return season
    recent = sum(1 for r in seg if r["starts"] >= 1) / len(seg)
    return w_recent * recent + (1.0 - w_recent) * season


# Fitted on 2024-25, validated on 2025-26 (backtest/minutes_model.py).
# Log-loss 0.2656 vs 0.4264 for the best recent/season blend — a 38% reduction.
# Feature order: start_rate_w, play_rate_w, mins_rate_w, started_last, played_last,
#                start_rate_season, consec_absent   (window = 4)
START_W = [0.74931, -0.30093, 0.89252, 0.86378, -0.17935, 0.97852, -0.68765]
START_B = -1.03053
START_WINDOW = 4


def _start_rate_fitted(hist):
    """P(start) from the fitted logistic.

    Replaces `starts / 38`. That denominator charges a player for gameweeks he was
    injured or not yet signed for, which is why 22.6% of v0's top-20 picks played zero
    minutes. `consec_absent` carries a strong negative weight, so an absent player is
    correctly pushed down instead of coasting on his season average.
    """
    if not hist:
        return 0.0
    seg = hist[-START_WINDOW:]
    n = len(seg)
    absent = 0
    for r in reversed(hist):
        if r["minutes"] > 0:
            break
        absent += 1
    x = [
        sum(1 for r in seg if r["starts"] >= 1) / n,
        sum(1 for r in seg if r["minutes"] > 0) / n,
        sum(r["minutes"] for r in seg) / (90.0 * n),
        1.0 if seg[-1]["starts"] >= 1 else 0.0,
        1.0 if seg[-1]["minutes"] > 0 else 0.0,
        sum(1 for r in hist if r["starts"] >= 1) / len(hist),
        float(min(absent, 6)),
    ]
    z = START_B + sum(START_W[j] * x[j] for j in range(len(START_W)))
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def _team_rate_venue(state, team, n, field, default, home):
    """Team rate restricted to home or away fixtures.

    A side's defensive record is not venue-independent - most concede more away. The
    generic +/-5% home/away multiplier applies one league-wide number to every team,
    which cannot express that Team A is fortress-like at home while Team B travels well.
    """
    h = [a for a in state.team_hist(team, n * 2) if a.get("home") == home][-n:]
    if not h:
        return default
    return sum(a[field] for a in h) / len(h)


def _team_rate(state, team, n, field, default, decay=None):
    """Mean of a team stat over its last `n` fixtures.

    With `decay` set, uses Dixon-Coles style exponential time weighting
    w = exp(-decay * matches_ago) over a wider window instead of a hard cutoff. The
    published football-prediction literature prefers smooth decay to a step window
    because a fixture 15 games ago is not worth exactly as much as one 1 game ago,
    and one 21 games ago is not worth exactly zero.
    """
    if decay:
        h = state.team_hist(team, 60)
        if not h:
            return default
        num = den = 0.0
        m = len(h)
        for i, a in enumerate(h):
            w = math.exp(-decay * (m - 1 - i))
            num += w * a[field]
            den += w
        return num / den if den > 0 else default
    h = state.team_hist(team, n)
    if not h:
        return default
    return sum(a[field] for a in h) / len(h)


def make_engine(version="v0", **kw):
    """Build a predictor closure. Each version documents exactly what changed."""

    # ---- knobs, defaulted to v0 behaviour so a version only states its deltas
    use_recency = kw.get("use_recency", version != "v0")
    fitted_start = kw.get("fitted_start", False)
    understat = kw.get("understat", True)
    goals_boost = kw.get("goals_boost", C.GOALS_BOOST)
    nudge = kw.get("nudge", True)
    bonus_coef = kw.get("bonus_coef", C.BONUS_PER_BPS)
    bonus_by_pos = kw.get("bonus_by_pos", None)
    clamp_fixture = kw.get("clamp_fixture", False)
    cs_needs_60 = kw.get("cs_needs_60", False)
    dc_negbin = kw.get("dc_negbin", False)
    dc_disp = kw.get("dc_disp", None)
    cards = kw.get("cards", False)
    saves_floor = kw.get("saves_floor", False)
    shrink = kw.get("shrink", None)           # (k_player, k_team) empirical-Bayes
    cal = kw.get("cal", None)                 # (slope, intercept) final calibration
    big5 = kw.get("big5", False)              # traditional-top-5 opponent residual
    ha_home = kw.get("ha_home", C.HA["home"])
    ha_away = kw.get("ha_away", C.HA["away"])
    # 1.0 = trust the team's own xGC fully; 0.0 = collapse every team to the league mean.
    # Measured: the model spreads P(CS) from 0.11 to 0.65 while realised rates only span
    # 0.21-0.35, so the raw lambda is far too confident.
    cs_shrink = kw.get("cs_shrink", 1.0)
    half_life = kw.get("half_life", None)      # recency half-life in matches for xG/xA/DC
    team_form_n = kw.get("team_form_n", 38)    # how many recent team-fixtures for xG/xGC
    ha_split = kw.get("ha_split", 0.0)         # weight on venue-specific team rates
    dgw_fix = kw.get("dgw_fix", False)         # scale EP by number of fixtures this GW
    pen_boost = kw.get("pen_boost", 0.0)       # premium for designated penalty takers
    no_double_mins = kw.get("no_double_mins", False)  # don't scale per-90 by minutes-share
    dc_hl = kw.get("dc_hl", None)          # separate half-life for DC only
    cs_form = kw.get("cs_form", None)      # separate team window for xGC only
    p60_cs = kw.get("p60_cs", True)        # gate CS on P(60|start)
    xa_boost = kw.get("xa_boost", C.FANTASY_ASSIST_BOOST)
    cs_team_n = kw.get("cs_team_n", None)   # separate window for OWN xGC vs opponent
    dc_shrink_k = kw.get("dc_shrink_k", None)  # separate shrink for DC (high-count stat)
    p_app_cap = kw.get("p_app_cap", None)   # cap on P(appear)
    no_sub_route = kw.get("no_sub_route", False)   # drop the bench-appearance term entirely
    cs_pos_scale = kw.get("cs_pos_scale", None)    # per-position CS calibration
    dc_cap = kw.get("dc_cap", None)                # cap on P(DC)
    fx_pow = kw.get("fx_pow", 1.0)          # exponent on the fixture multipliers
    cs_pow = kw.get("cs_pow", 1.0)          # exponent on P(CS) - sharpen or flatten
    min_start_gate = kw.get("min_start_gate", 0.0)  # zero out players below this P(start)
    us_pow = kw.get("us_pow", None)      # damping on the Understat repair
    dc_fx_pow = kw.get("dc_fx_pow", None)  # separate damping for the DC fixture term
    team_damp = kw.get("team_damp", None)  # shrink team xGC toward league mean directly
    opp_shrink = kw.get("opp_shrink", None)   # shrink OPPONENT rates by their sample size
    use_gf = kw.get("use_gf", 0.0)            # blend actual goals into xG-based team rates
    dixon_decay = kw.get("dixon_decay", None) # Dixon-Coles style exponential time decay
    congestion = kw.get("congestion", None)   # penalise P(start) when fixtures pile up
    xgi_blend = kw.get("xgi_blend", None)     # use expected_goal_involvements directly
    bps_hl = kw.get("bps_hl", None)           # recency on the BPS/bonus term
    dc_damp = kw.get("dc_damp", None)         # shrink P(DC) toward the positional base rate
    ep_damp = kw.get("ep_damp", None)         # shrink final EP toward the pool mean
    minute_states = kw.get("minute_states", False)  # mix over minute STATES, not linear scale
    upside_w = kw.get("upside_w", 0.0)   # weight on P(haul) alongside expected points
    dc_weight = kw.get("dc_weight", 1.0)  # scale the DC term (post-mortem asked: too heavy?)

    def predict(state, cands):
        la_xgc = state.league_avg("xgc") or 1.35
        la_xg = state.league_avg("xg") or 1.35
        out = {}
        for c in cands:
            name, pos, team = c["name"], c["pos"], c["team"]
            if pos not in POS_GOAL:
                out[name] = 0.0
                continue
            hist = state.hist(name)
            if not hist:
                out[name] = 0.0
                continue

            mins = sum(r["minutes"] for r in hist)
            n_starts = sum(1 for r in hist if r["starts"] >= 1)
            if mins <= 0 or n_starts == 0:
                out[name] = 0.0
                continue
            mn_per_start = mins / n_starts
            mn_st_pct = min(1.0, mn_per_start / 90.0)

            if congestion:
                # crude congestion proxy: how many fixtures has this team had in its last
                # 3 gameweek-slots? More fixtures => more rotation => lower P(start).
                th = state.team_hist(team, 3)
                extra = max(0, len(th) - 3)
                pass
            if fitted_start:
                # the fitted logistic already models P(start) directly, so it must NOT
                # be multiplied by P(60|start) again - that is a separate factor applied
                # only where the 60-minute threshold genuinely matters (clean sheets)
                p_start = min(0.99, _start_rate_fitted(hist))
            else:
                rate = _start_rate_recent(hist) if use_recency else _start_rate_v0(hist)
                p_start = min(0.95, max(0.0, rate * core.p_plays_60(mn_per_start, C.P60_BASE_PS)))
            if p_start <= 0 or p_start < min_start_gate:
                out[name] = 0.0
                continue
            if no_sub_route:
                # is the sub route worth modelling at all? It adds a small amount to every
                # non-nailed player, which may be pure noise at the top of the ranking.
                p_app = p_start
            elif kw.get("observed_sub_rate"):
                # OBSERVED: of the matches he did not start, how often did he actually come
                # off the bench? `38 - n_starts` treats injury weeks as bench appearances,
                # which invents a scoring route that does not exist.
                non_start = [r for r in hist if r["starts"] < 1]
                came_on = sum(1 for r in non_start if r["minutes"] > 0)
                if non_start:
                    sub_rate = came_on / len(non_start)
                    p_app = core.p_appear(p_start, subs=sub_rate, unsubs=1.0 - sub_rate)
                else:
                    p_app = p_start
            else:
                benched = max(0.0, 38 - n_starts)
                p_app = core.p_appear(p_start, subs=benched * 0.25, unsubs=benched * 0.75)

            # ---- per-90 attacking rates, scaled to minutes-per-start
            msc = 1.0 if no_double_mins else mn_st_pct
            if xgi_blend:
                # xGI = xG + xA is less noisy than either alone; blend it back in, split by
                # the player's own historical xG:xA ratio so position sense is preserved.
                xgi = _rate(hist, "expected_goal_involvements", half_life=half_life) * msc
            xg90 = _rate(hist, "expected_goals", half_life=half_life) * msc
            xa90 = _rate(hist, "expected_assists", half_life=half_life) * msc
            dc90 = _rate(hist, "defensive_contribution",
                         half_life=dc_hl or half_life) * msc
            if pen_boost:
                # a designated penalty taker converts at ~0.79 vs the ~0.76 xG a pen carries,
                # AND takes them repeatedly. penalties_missed is the only signal in the data
                # for who has the duty, so it is a weak but non-zero proxy.
                pens = sum(r.get("penalties_missed", 0) for r in hist)
                if pens > 0:
                    xg90 *= (1.0 + pen_boost)
            if shrink:
                kp, _ = shrink
                # Shrink each per-90 rate toward the POSITIONAL MEAN by sample size.
                #
                # Two bugs were here until 2026-08-22:
                #   1. `xg90 *= w` shrinks toward ZERO, not toward a prior. That is a plain
                #      discount on every low-minutes player, which is not the same thing -
                #      it makes a fringe striker look worse than a fringe defender rather
                #      than making both look average for their position.
                #   2. `dc90 = dc90*w + (1-w)*dc90` is algebraically dc90. A no-op that
                #      LOOKED like it was shrinking DC. So DC was never shrunk at all.
                w = mins / (mins + kp * 90.0)
                pri = POS_PRIOR.get(pos, POS_PRIOR["MID"])
                if kw.get("shrink_to_prior", False):
                    xg90 = w * xg90 + (1 - w) * pri["xg"] * msc
                    xa90 = w * xa90 + (1 - w) * pri["xa"] * msc
                    dc90 = w * dc90 + (1 - w) * pri["dc"] * msc
                else:
                    xg90 *= w
                    xa90 *= w
                    if dc_shrink_k:
                        wd = mins / (mins + dc_shrink_k * 90.0)
                        dc90 *= wd
            xa90 *= (1.0 + xa_boost)

            # ---- team rates and fixture
            # TEAM_NUDGE is keyed by 3-letter code; the history uses full team names.
            # Without team_code() the lookup misses on all 20 teams and the nudge is a
            # silent no-op - the identical join bug already found in history.py.
            nud = C.TEAM_NUDGE.get(team_code(team), 1.0) if nudge else 1.0
            tn = team_form_n
            tn_own = cs_team_n or tn
            if ha_split > 0:
                # blend the team's overall rate with its venue-specific rate
                home = c.get("home", True)
                xgc_all = _team_rate(state, team, tn_own, "xgc", la_xgc)
                xgc_ven = _team_rate_venue(state, team, tn_own, "xgc", xgc_all, home)
                xgc = ((1 - ha_split) * xgc_all + ha_split * xgc_ven) * (2.0 - nud) * goals_boost
            else:
                xgc = _team_rate(state, team, tn_own, "xgc", la_xgc,
                                 decay=dixon_decay) * (2.0 - nud) * goals_boost
            opp = c.get("opp", "")
            opp_xgc = _team_rate(state, opp, tn, "xgc", la_xgc, decay=dixon_decay) * goals_boost
            opp_xg = _team_rate(state, opp, tn, "xg", la_xg, decay=dixon_decay) * goals_boost
            if use_gf > 0:
                # blend realised goals for/against into the xG-based rates
                opp_gf = _team_rate(state, opp, tn, "gf", la_xg)
                opp_ga = _team_rate(state, opp, tn, "gc", la_xgc)
                opp_xg = (1 - use_gf) * opp_xg + use_gf * opp_gf
                opp_xgc = (1 - use_gf) * opp_xgc + use_gf * opp_ga
            if team_damp:
                # direct shrinkage of the team rate itself, as an alternative to damping
                # the ratio. Tests whether the win came from the RATIO or the LEVEL.
                xgc = team_damp * xgc + (1 - team_damp) * la_xgc
            if understat:
                xgc = core.understat_fix(xgc)
                opp_xgc = core.understat_fix(opp_xgc)
                opp_xg = core.understat_fix(opp_xg)

            atk_mult = (opp_xgc / la_xgc) if la_xgc > 0 else 1.0
            def_mult = 1.0 + (1.0 - ((opp_xg / la_xg) if la_xg > 0 else 1.0))
            if fx_pow != 1.0:
                # does the model UNDER- or OVER-react to fixtures? >1 sharpens.
                atk_mult = max(0.05, atk_mult) ** fx_pow
                def_mult = max(0.05, def_mult) ** fx_pow
            if clamp_fixture:
                atk_mult = min(2.0, max(0.5, atk_mult))
                def_mult = min(2.0, max(0.3, def_mult))   # v0 can go NEGATIVE here

            if cs_shrink < 1.0:
                xgc = cs_shrink * xgc + (1.0 - cs_shrink) * la_xgc
            cs_lam = max(0.05, xgc * mn_st_pct * def_mult)
            p_cs = core.poisson_pmf0(cs_lam) ** cs_pow
            if cs_needs_60:
                # a clean sheet requires 60+ minutes on the pitch, so the CS credit is
                # conditional on that, not merely on starting
                p_cs *= core.p_plays_60(mn_per_start, C.P60_BASE_PS)
            # -1 per TWO conceded (E[floor(GC/2)]), not capped at -1
            p_gc2 = (core.goals_conceded_penalty(cs_lam) if kw.get("gc_floor", False)
                     else core.poisson_ge2(cs_lam))

            # ---- defensive contribution
            # DC fixture adjustment runs OPPOSITE to the clean-sheet one. Facing a strong
            # attack means more defending, so more clearances/blocks/interceptions and
            # tackles - measured on 2025-26 starters, DEF average DC 7.72 vs strong attacks
            # against 7.19 vs weak, while their clean-sheet rate falls 0.201 vs 0.342.
            # Applying the CS fixture term to DC would push it the wrong way.
            dc_fx = kw.get("dc_fixture", 0.0)
            if dc_fx:
                opp_atk_ratio = (opp_xg / la_xg) if la_xg > 0 else 1.0
                dc90 *= 1.0 + dc_fx * (opp_atk_ratio - 1.0)

            if dc_cap:
                dc90 = min(dc90, dc_cap)
            thr = POS_DC_THR[pos]
            if dc_negbin and dc90 > 0:
                r = (dc_disp or {}).get(pos) if isinstance(dc_disp, dict) else dc_disp
                # a None dispersion means "Poisson fits this position better" (DEF)
                p_dc = _nb_tail(thr, dc90, r) if r else core.poisson_ge(thr, dc90)
            else:
                p_dc = core.poisson_ge(thr, dc90)

            # ---- points if he starts
            pts = 2.0
            pts += xg90 * atk_mult * POS_GOAL[pos]
            pts += xa90 * atk_mult * C.ASSIST_PTS
            pts += p_cs * POS_CS[pos]
            pts += p_gc2 * (-1 if pos in ("GK", "DEF") else 0)
            if dc_damp:
                # damping worked for fixtures; does it work for the DC probability too?
                # Shrink toward the realised positional base rate (DEF 0.269, MID 0.214,
                # FWD 0.018 - measured on 2025-26 starters).
                base = {"DEF": 0.269, "MID": 0.214, "FWD": 0.018, "GK": 0.0}[pos]
                p_dc = dc_damp * p_dc + (1 - dc_damp) * base
            pts += p_dc * DC_PTS[pos] * dc_weight

            if pos == "GK":
                sv90 = _rate(hist, "saves")
                pts += _saves_pts(sv90, floor=saves_floor) * C.TIMEWASTE_BOOST
                pts += _rate(hist, "penalties_saved") * 5.0

            if bps_hl:
                num = den = 0.0
                n = len(hist)
                for i, r in enumerate(hist):
                    w = 0.5 ** ((n - 1 - i) / float(bps_hl))
                    num += w * r["bps"]
                    den += w * (1.0 if r["starts"] >= 1 else 0.0)
                bps_ps = (num / den) if den > 0 else 0.0
            else:
                bps_ps = sum(r["bps"] for r in hist) / n_starts
            if kw.get("bonus_curve") and bonus_by_pos:
                from bw_model import bonus as _bn
                pts += _bn.bonus_points(bps_ps, pos, bonus_by_pos,
                                        weight=kw.get("bonus_curve_w", _bn.CURVE_WEIGHT),
                                        cv=kw.get("bonus_cv", _bn.INTEGRATION_CV))
            else:
                coef = (bonus_by_pos or {}).get(pos, bonus_coef) if bonus_by_pos else bonus_coef
                pts += bps_ps * coef

            if cards:
                # negative points the original omits entirely
                pts -= _rate(hist, "yellow_cards") / 90.0 * 90.0 * 1.0
                pts -= _rate(hist, "red_cards") / 90.0 * 90.0 * 3.0
                pts -= _rate(hist, "own_goals") / 90.0 * 90.0 * 2.0
                pts -= _rate(hist, "penalties_missed") / 90.0 * 90.0 * 2.0

            if minute_states:
                # EV IS NOT LINEAR IN MINUTES. A substitute cannot earn a clean sheet (needs
                # 60+ mins - measured: only 0.3% of 3,136 sub appearances did) and gets 1
                # appearance point, not 2. Scaling the whole if-start bundle by a minutes
                # ratio credits him 22.7% of a clean sheet he can essentially never get.
                #
                # So mix over STATES and rebuild the points inside each:
                #   start  -> the full if-start bundle
                #   cameo  -> 1 appearance pt + minutes-prorated goals/assists/DC only
                p_sub = max(0.0, p_app - p_start)
                frac = min(1.0, 20.0 / max(mn_per_start, 1.0))
                cameo = 1.0
                cameo += xg90 * atk_mult * POS_GOAL[pos] * frac
                cameo += xa90 * atk_mult * C.ASSIST_PTS * frac
                cameo += p_dc * DC_PTS[pos] * frac
                ep = (pts * p_start + cameo * p_sub) * core.ha_mult(c.get("home", True))
            else:
                ep = core.true_total(pts, p_start, p_app, mn_sub=20.0,
                                     mn_start=max(mn_per_start, 1.0), is_home=c.get("home", True))
            if ha_home != C.HA["home"] or ha_away != C.HA["away"]:
                ep = ep / core.ha_mult(c.get("home", True)) * (ha_home if c.get("home") else ha_away)
            if upside_w:
                # UPSIDE. GW1 post-mortem: every big haul came from a goal or assist plus
                # bonus, never from DC (which is a flat +2 with no tail). EP maximises the
                # FLOOR; this term adds back the ceiling. Attacking expectation only.
                attack = xg90 * atk_mult * POS_GOAL[pos] + xa90 * atk_mult * C.ASSIST_PTS
                ep += upside_w * attack * p_start
            if big5:
                # measured residual the fixture multiplier does not capture; see
                # control.BIG5_RESIDUAL_BY_POS. Mean-zero, so it re-ranks without
                # shifting the global level.
                ep += C.big5_adjustment(pos, c.get("opp")) * p_start
            if cal:
                ep = cal[0] * ep + cal[1]
            out[name] = max(0.0, ep)
        return out

    return predict


def _saves_pts(saves90, floor=False):
    """1 point per 3 saves. The rule is a FLOOR, not a linear rate.

    v0 uses saves90/3 which over-credits: a keeper averaging 2.9 saves scores 0 points
    from saves most weeks, not 0.97.
    """
    if not floor:
        return saves90 / 3.0
    # E[floor(S/3)] for S ~ Poisson(saves90)
    tot = 0.0
    term = math.exp(-saves90)
    p = term
    for k in range(1, 25):
        term *= saves90 / k
        tot += (k // 3) * term
        p += term
    return tot


def _nb_tail(thr, mean, disp):
    """P(X >= thr) for a negative binomial with given mean and dispersion r.

    Defensive-action counts are OVERDISPERSED (variance > mean), so a Poisson tail
    understates the chance of clearing the DC threshold. disp = r in the NB(r, p)
    parameterisation with var = mean + mean^2/r.
    """
    if mean <= 0:
        return 0.0
    r = disp
    p = r / (r + mean)
    # P(X=k) = C(k+r-1, k) p^r (1-p)^k, accumulated iteratively
    cdf = 0.0
    pk = p ** r
    for k in range(0, thr):
        cdf += pk
        pk *= (k + r) / (k + 1) * (1 - p)
    return max(0.0, 1.0 - cdf)
