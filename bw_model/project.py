"""
Projection engine — assembles the Benchwarmers pipeline end to end.

Pipeline (mirroring the workbook's flow):
  1. cross-season axis + trailing windows          (core.build_axis / core.window)
  2. team rates: xG/xGC per 90, nudge, 1.1 boost, Understat repair
  3. player rates: xG/xA per 90 scaled to minutes-per-start
  4. per-category probabilities: CS (Poisson k=0), 2+GC (tail k>=2), DC (tail k>=10/12)
  5. fixture multipliers vs league average, +/-5% home/away
  6. "if start" points  ->  "true total" via P(start) and the sub term

One gameweek pointer drives everything, as in the original.
"""
import csv
import json
import math
import statistics
from pathlib import Path

from . import availability as A
from . import control as C
from . import core
from . import history as H

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def load_live():
    boot = json.load(open(DATA / "bootstrap.json"))
    fixtures = json.load(open(DATA / "fixtures.json"))
    return boot, fixtures


def team_rates(team_hist, axis, cur_season, last_gw, short_names):
    """Per-team xG/xGC per 90 with nudge + boost + Understat repair, and league averages."""
    # TEAM_FORM_FIXTURES (15) replaces the 38-gameweek long-form window for team rates.
    # Measured 2026-08-22: prec@20 4.043 -> 4.104, and it wins on both halves of the test
    # season independently. See control.TEAM_FORM_FIXTURES.
    lf_len, sf_len = C.TEAM_FORM_FIXTURES, C.FORM_LEN["cs"][1]
    w_lf, w_sf = C.LF_SF["cs"]
    win_lf = core.window(axis, cur_season, last_gw, lf_len)
    win_sf = core.window(axis, cur_season, last_gw, sf_len)

    out = {}
    for team, series in team_hist.items():
        # nudges measured as unhelpful; off by default (see control.USE_TEAM_NUDGE)
        nudge = C.TEAM_NUDGE.get(team, 1.0) if C.USE_TEAM_NUDGE else 1.0
        rates = {}
        for tag, win in (("lf", win_lf), ("sf", win_sf)):
            xg = H.sum_window(series, win, "xg")
            xgc = H.sum_window(series, win, "xgc")
            played = sum(1 for k in win if k in series)
            rates[tag] = (
                core.team_rate(xg, played, nudge, is_defensive=False),
                core.team_rate(xgc, played, nudge, is_defensive=True),
            )
        xg90 = core.blend(rates["lf"][0], rates["sf"][0], (w_lf, w_sf))
        xgc90 = core.blend(rates["lf"][1], rates["sf"][1], (w_lf, w_sf))
        # CRITICAL: a team with NO fixtures inside the window returns 0.0 from team_rate,
        # and an xGC of 0 means P(clean sheet) = exp(-0) = 1.000 - a guaranteed clean sheet
        # every week. This happened for real: Ipswich, Southampton and Leicester were
        # relegated after 2024-25, so a 20-fixture window ending at 25-26 GW38 found nothing
        # for them, and THREE £4.0m Ipswich defenders topped the projections at 5.3 EP/gw
        # despite fixtures against Man Utd and Liverpool.
        # Teams with no usable data must fall through to the promotion prior below.
        if xgc90 <= 0.0 or xg90 <= 0.0:
            continue
        out[team] = {
            "xg90": core.understat_fix(xg90),
            "xgc90": core.understat_fix(xgc90),
        }
    # promoted / unseen teams get the promotion priors off the league mean
    if out:
        la_xg = statistics.mean(v["xg90"] for v in out.values())
        la_xgc = statistics.mean(v["xgc90"] for v in out.values())
    else:
        la_xg, la_xgc = 1.35, 1.35
    for t in short_names:
        if t not in out:
            out[t] = {"xg90": la_xg * C.PROMOTION_XG_MULT,
                      "xgc90": la_xgc * C.PROMOTION_XGC_MULT}
    return out, la_xg, la_xgc


def player_rates(series, axis, cur_season, last_gw, mn_st_pct, pos, season_gw=1,
                 priors=None, dc_fixture_mult=1.0):
    """Per-90 xG/xA scaled to minutes-per-start, plus the DC probability.

    Rates are SHRUNK toward the positional prior by sample size (core.shrink_rate).
    Without it, a player with one start and 150 minutes can post the highest projection
    in the game purely on noise, and the optimiser - which takes a maximum over ~600
    players - will find him every time.
    """
    lf_len, sf_len = C.FORM_LEN["ga"]
    dc_lf, dc_sf = C.FORM_LEN["dc"]
    pri = priors or {}

    def rate(win, field):
        mins = H.sum_window(series, win, "mins")
        if mins <= 0:
            return 0.0
        raw = (H.sum_window(series, win, field) / mins) * 90.0 * mn_st_pct
        return core.shrink_rate(raw, mins, pri.get((pos, field), 0.0) * mn_st_pct,
                                k_matches=C.SHRINK_K)

    xg_lf = rate(core.window(axis, cur_season, last_gw, lf_len), "xg")
    xg_sf = rate(core.window(axis, cur_season, last_gw, sf_len), "xg")
    xa_lf = rate(core.window(axis, cur_season, last_gw, lf_len), "xa")
    xa_sf = rate(core.window(axis, cur_season, last_gw, sf_len), "xa")
    # gameweek-aware: the workbook hardcodes SF weight 0, which ignores current-season
    # form forever. See core.sf_weight_for_gameweek and the validation decision doc.
    ga_w = core.form_weights(season_gw, "goals_assists")
    xg = core.blend(xg_lf, xg_sf, ga_w)
    xa = core.blend(xa_lf, xa_sf, ga_w)
    # NO MINUTES IN EITHER WINDOW MEANS NO EVIDENCE, NOT A ZERO RATE (2026-11-04).
    # rate() returns 0.0 for an empty window, so a forward whose whole 38-gameweek window held
    # zero Premier League minutes (Nicolas Jackson: Bayern loan all of 25-26) projected
    # xG/90 = xA/90 = 0.0 exactly, i.e. no goals and no assists from a striker who has started
    # eight of nine games. Absent evidence the answer is the positional prior - what
    # shrink_rate() already returns when mins = 0.
    # Deliberately narrow: only the BOTH-windows-empty case. A player with long-form minutes but
    # an empty short window (Kudus, Grealish) is left alone - a 31-start replay could not tell
    # the old 0.063 from the alternative 0.212 against a realised 0.130. See
    # decisions/2026-11-04-empty-window-is-not-zero.md.
    if (H.sum_window(series, core.window(axis, cur_season, last_gw, lf_len), "mins") <= 0
            and H.sum_window(series, core.window(axis, cur_season, last_gw, sf_len), "mins") <= 0):
        xg = pri.get((pos, "xg"), 0.0) * mn_st_pct
        xa = pri.get((pos, "xa"), 0.0) * mn_st_pct

    def dc_prob(win):
        mins = H.sum_window(series, win, "mins")
        if mins <= 0:
            return 0.0
        lam = (H.sum_window(series, win, "dc") / mins) * 90.0 * mn_st_pct
        # SHRINK, exactly as `rate()` does above. Until 2026-08-26 xG/xA were shrunk at k=9
        # while DC from the SAME window was fully trusted - and because DC_DISPERSION["DEF"]
        # is None the DEF Poisson tail at threshold 10 is very rate-sensitive. Measured effect
        # of adding the neighbouring shrink: Canvot P(DC) 0.704 -> 0.364, Senesi 0.708 -> 0.547.
        # Must be fixed TOGETHER with the prior dilution above, or the shrink pulls toward a
        # target that is itself 1.75x too low.
        lam = core.shrink_rate(lam, mins, pri.get((pos, "dc"), 0.0) * mn_st_pct,
                               k_matches=C.SHRINK_K)
        # fixture adjustment runs OPPOSITE to clean sheets - see C.DC_FIXTURE_SENSITIVITY
        lam *= dc_fixture_mult
        # NB for MID/FWD, Poisson for DEF - see core.dc_probability
        return core.dc_probability(C.DC_THRESHOLD[pos], lam, pos)

    dc = core.blend(dc_prob(core.window(axis, cur_season, last_gw, dc_lf)),
                    dc_prob(core.window(axis, cur_season, last_gw, dc_sf)),
                    core.form_weights(season_gw, "dc"))
    if (H.sum_window(series, core.window(axis, cur_season, last_gw, dc_lf), "mins") <= 0
            and H.sum_window(series, core.window(axis, cur_season, last_gw, dc_sf), "mins") <= 0):
        lam = pri.get((pos, "dc"), 0.0) * mn_st_pct * dc_fixture_mult
        dc = core.dc_probability(C.DC_THRESHOLD[pos], lam, pos)       # same empty-window rule as xG/xA
    return xg, xa, dc


def positional_priors(boot, phist):
    """Mean per-90 xG/xA/DC by position, over players with enough minutes to trust.

    These are the shrinkage targets. Computed from the same history the model uses, so a
    small-sample player is pulled toward "a typical player in his position" rather than
    toward zero, which would over-penalise genuine newcomers.
    """
    tot = {}
    for p in boot["elements"]:
        pos = POS[p["element_type"]]
        name = f"{p['first_name']} {p['second_name']}".strip()
        series = core.resolve_history(phist, name, p["web_name"])
        mins = sum(g["mins"] for g in series.values())
        if mins < C.MINS_FILTER:
            continue
        for field in ("xg", "xa", "dc"):
            # DC did not exist before 2025-26 (verified: the 24-25 dc sum is exactly 0.0 across
            # 738,645 minutes). Dividing its total by BOTH seasons' minutes halved the prior -
            # measured DEF 4.459 against a true 7.810, a 1.75x dilution. Restrict the DC
            # denominator to the seasons that actually record it.
            if field == "dc":
                gws = {k: g for k, g in series.items()
                       if k.startswith(C.DC_DATA_FROM_SEASON)}
            else:
                gws = series
            s = sum(g[field] for g in gws.values())
            m = sum(g["mins"] for g in gws.values())
            if m <= 0:
                continue
            tot.setdefault((pos, field), [0.0, 0.0])
            tot[(pos, field)][0] += s
            tot[(pos, field)][1] += m
    return {k: (v[0] / v[1] * 90.0 if v[1] > 0 else 0.0) for k, v in tot.items()}


def project(gameweek: int, horizon: int = 1,
            prev_season: str = "24-25", cur_season: str = "25-26",
            last_gw: int = 38, explain: set | dict = None):
    """Project every player over `horizon` gameweeks from `gameweek`.

    `cur_season`/`last_gw` point at the END of available history (25-26 GW38);
    `gameweek` is the upcoming 26-27 fixture round being projected.

    `explain` is an optional set of web_names. For each one, a per-fixture breakdown of every
    scoring component is appended to the row under "components", so the total can be checked
    by hand against the FPL scoring rules. Added 2026-09-03 when the EP totals were queried:
    "the expected points seems low" is only answerable with the components in front of you.
    """
    explain = set(explain or ())
    boot, fixtures = load_live()
    short = {t["id"]: t["short_name"] for t in boot["teams"]}
    phist = H.load_player_history()
    thist = H.load_team_history()
    axis = core.build_axis(prev_season, cur_season)
    trates, la_xg, la_xgc = team_rates(thist, axis, cur_season, last_gw, set(short.values()))
    priors = positional_priors(boot, phist)

    # BIG5_TEAMS is written with FULL club names ("Man City"); this loop works in short codes
    # ("MCI"). Fourth instance of this repo's name-vocabulary trap, so resolve it explicitly
    # and assert the overlap rather than silently matching nothing.
    full_by_short = {t["short_name"]: t["name"] for t in boot["teams"]}
    big5_short = {sc for sc, nm in full_by_short.items() if nm in C.BIG5_TEAMS}
    if C.USE_BIG5_PENALTY and len(big5_short) != len(C.BIG5_TEAMS):
        raise ValueError(
            f"BIG5_TEAMS {C.BIG5_TEAMS} matched only {sorted(big5_short)} against current "
            f"club names {sorted(full_by_short.values())} - the penalty would be misapplied.")

    # REGISTRATION, per player. A player absent from gwN_live's element list was not in the
    # game that week, so his zero starts are not evidence about his role - he could not have
    # started. Without this the newcomer blend below reads a fresh signing as a benchwarmer.
    # See control.NEWCOMER_CURRENT_SEASON_K.
    # NOT the event-level `finished` flag - see availability.played_gameweeks for why.
    finished_gws = A.played_gameweeks(boot, fixtures)
    # ORDER MATTERS: the blend recency-weights this sequence, so it must be chronological and
    # one entry per ELIGIBLE gameweek (not per finished gameweek). See
    # control.CURRENT_SEASON_BLEND_LAMBDA.
    eligible, starts_seen, starts_seq = {}, {}, {}
    for g in sorted(finished_gws):
        live = A.load_live(g)
        for pid, st in live.items():
            eligible[pid] = eligible.get(pid, 0) + 1
            started = 1 if (st.get("starts") or 0) > 0 else 0
            starts_seq.setdefault(pid, []).append(started)
            if started:
                starts_seen[pid] = starts_seen.get(pid, 0) + 1

    gws = list(range(gameweek, gameweek + horizon))
    fx = {}
    for f in fixtures:
        if f.get("event") in gws:
            fx.setdefault(f["team_h"], []).append((f["team_a"], True))
            fx.setdefault(f["team_a"], []).append((f["team_h"], False))

    rows = []
    for p in boot["elements"]:
        pos = POS[p["element_type"]]
        team_id = p["team"]
        games = fx.get(team_id, [])
        if not games:
            continue
        name = f"{p['first_name']} {p['second_name']}".strip()
        series = core.resolve_history(phist, name, p["web_name"])

        mins = p.get("minutes", 0) or 0
        starts = p.get("starts", 0) or 0
        # MINUTES-PER-START MUST BE SHRUNK TOO. This is season-to-date, so after one gameweek
        # it is a single observation - and it is load-bearing: it gates P(clean sheet) through
        # p_plays_60 and scales EVERY per-90 rate through mn_st_pct.
        #
        # Measured 2026-08-26: Anderson was subbed at 62 minutes in GW1, giving mn_per_start
        # 62 and collapsing his p60 from 0.952 (historical) to 0.550. Enzo's 25-minute cameo
        # took his p60 to 0.480. One early substitution was permanently suppressing their
        # clean-sheet term and all their attacking rates.
        std_mps = (mins / starts) if starts else 0.0
        hist_st = [g for g in series.values() if g.get("starts", 0) >= 1]
        hist_mps = (sum(g.get("mins", 0) for g in hist_st) / len(hist_st)) if hist_st else 0.0
        w_mps = starts / (starts + C.SEASON_TO_DATE_K) if starts else 0.0
        if hist_st:
            mn_per_start = w_mps * std_mps + (1.0 - w_mps) * hist_mps
        else:
            mn_per_start = std_mps
        mn_st_pct = min(1.0, mn_per_start / 90.0) if mn_per_start else 0.0

        # P(start): the FITTED logistic (see core.p_start_fitted). This is the single
        # largest accuracy win in the model - it cut zero-minute picks in the top 20 from
        # 22.6% to 8.9% on the walk-forward backtest. Falls back to the recency blend
        # when a player has no usable history.
        chance = p.get("chance_of_playing_next_round")
        price = p["now_cost"] / 10.0
        # NEWCOMER PATH: a player with too little PL history to model. Previously these
        # returned 0.00 EP and were invisible to the optimiser - see control.NEWCOMER_*.
        played_gws = sum(1 for g in series.values() if g.get("mins", 0) > 0)
        is_newcomer = played_gws < C.NEWCOMER_MIN_GWS
        if is_newcomer:
            nc_pts, p_start, rate_src = core.newcomer_projection(
                pos, price, p["status"], chance,
                eligible_gws=eligible.get(p["id"], 0),
                starts_this_season=starts_seen.get(p["id"], 0),
                season_starts_seq=starts_seq.get(p["id"]))
            if p_start <= 0:
                continue
            # a newcomer has no bench-appearance history to model, so no sub route
            # if_start must be the HORIZON TOTAL, matching if_start_sum on the established
            # path below. Bug 2026-09-03: this path reported the PER-GAME nc_pts while the
            # established path reported a 3-gameweek sum, so the same column carried two
            # different units. Barcola read if_start 3.71 against Szoboszlai's 13.36 and
            # looked 3.5x worse per start when the real gap was 3.71 vs 4.45 a game.
            # EP was correct in both paths; only the diagnostic column lied.
            ep, nc_if_start = 0.0, 0.0
            for opp_id, home in games:
                nc_if_start += nc_pts * core.ha_mult(home)
                ep += nc_pts * p_start * core.ha_mult(home)
            rows.append({
                "id": p["id"], "name": p["web_name"], "team": short[team_id],
                "pos": pos, "price": price,
                "own": float(p["selected_by_percent"]), "status": p["status"],
                "start_prob": round(p_start, 3), "start_rate_src": rate_src,
                # DC from the positional prior rather than a flat 0.0. Small (~0.03 pts for a
                # defender - the prior is depressed because it averages over all players
                # including low-DC ones) but 0.0 was simply wrong: 60 newcomer defenders were
                # getting no defensive-contribution credit at all.
                "p_dc": round(core.dc_probability(
                    C.DC_THRESHOLD[pos], priors.get((pos, "dc"), 0.0) * mn_st_pct, pos), 3),
                "n_gw": len(games), "hist_gws": played_gws,
                "if_start": round(nc_if_start, 2), "ep": round(ep, 2),
                "ep_per_m": round(ep / price, 3),
            })
            continue
        # Has the current season started, and has he played NONE of it? That is direct
        # evidence he is not in the XI, and it must override the season-rate floor.
        # Dubravka: 0 minutes across two gameweeks of 26-27 while Kinsky started both, yet the
        # floor lifted him to 0.827 on his old Newcastle rate - above Kinsky's 0.756.
        gws_played = len(finished_gws)
        not_playing = gws_played >= 1 and (p.get("minutes", 0) or 0) == 0
        p_start, rate_src = core.p_start_fitted(
            series, axis, cur_season, last_gw, p["status"], chance,
            not_playing_this_season=not_playing,
            gws_played_this_season=gws_played,
            starts_this_season=starts_seen.get(p["id"], 0),
            eligible_gws_this_season=eligible.get(p["id"], 0),
            season_starts_seq=starts_seq.get(p["id"]))
        if rate_src == "no-history":
            start_rate, rate_src = core.blended_start_rate(
                starts, series, axis, cur_season, last_gw)
            p_start = core.p_start_from_rate(start_rate, mn_per_start, p["status"], chance)
        benched = max(0.0, 38 - starts)
        p_app = core.p_appear(p_start, subs=benched * 0.25, unsubs=benched * 0.75)

        xg90, xa90, p_dc = player_rates(series, axis, cur_season, last_gw, mn_st_pct,
                                        pos, season_gw=gameweek, priors=priors)
        xa90 *= (1.0 + C.FANTASY_ASSIST_BOOST)          # FPL "fantasy assists"
        sc = C.SCORING[pos]
        # SEASON-TO-DATE INPUTS MUST BE SHRUNK. `p["bps"]`, `p["saves"]` and the card counts
        # are 2026-27 totals, so after one gameweek they are a ONE-MATCH sample. Used raw,
        # Thiago's -3 bps from a single game produced a NEGATIVE bonus estimate while Joao
        # Pedro's 45 bps produced +1.82 - neither is a real rate. Thiago's true historical
        # rate is 18.8 bps/start over 38 starts.
        #
        # Blend the season-to-date rate with the player's HISTORICAL rate, weighted by how
        # many starts we have actually seen this season. Same empirical-Bayes logic already
        # applied to xG/xA/DC in player_rates().
        hist_starts = [g for g in series.values() if g.get("starts", 0) >= 1]
        w_std = starts / (starts + C.SEASON_TO_DATE_K) if starts else 0.0

        def blend_std(std_rate, hist_rate):
            return w_std * std_rate + (1.0 - w_std) * hist_rate

        std_bps = ((p.get("bps", 0) or 0) / starts) if starts else 0.0
        hist_bps = (sum(g["bps"] for g in hist_starts) / len(hist_starts)) if hist_starts else 0.0
        bps_per_start = blend_std(std_bps, hist_bps) if hist_starts else std_bps

        std_saves = ((p.get("saves", 0) or 0) / (mins / 90.0)) if mins else 0.0
        hist_mins = sum(g.get("mins", 0) for g in series.values())
        hist_saves = (sum(g.get("saves", 0) for g in series.values()) / hist_mins * 90.0
                      ) if hist_mins else 0.0
        saves90 = blend_std(std_saves, hist_saves) if hist_mins else std_saves

        # Negative points, which the workbook omits entirely. Small per player but they
        # fall hardest on high-CBIT defenders - exactly the profile the new DC rule
        # rewards - so leaving them out biases the DC-heavy picks upward.
        # cards are season-to-date too, so shrink them the same way (one yellow in one match
        # would otherwise imply a yellow EVERY match)
        # Season-to-date disciplinary. The denominator was `minutes / 90`, i.e. ONE match after
        # GW1, so a red card in 39 minutes docked 3/0.433 = 6.9 points EVERY fixture. Cap the
        # per-fixture rate at a sane ceiling: the worst real disciplinary rate over a full
        # season is well under 1 pt/90, so anything above CARD_RATE_CAP is a small-sample
        # artefact rather than a signal.
        per90 = (mins / 90.0) if mins else 0.0
        std_disc = 0.0
        if per90 > 0:
            std_disc = (
                (p.get("yellow_cards", 0) or 0) / per90 * -C.YC_PTS
                + (p.get("red_cards", 0) or 0) / per90 * -C.RC_PTS
                + (p.get("own_goals", 0) or 0) / per90 * 2.0
                + (p.get("penalties_missed", 0) or 0) / per90 * 2.0
            )
            std_disc = min(std_disc, C.CARD_RATE_CAP)
        # Historical disciplinary rate. Until 2026-08-26 this read a key that did not exist
        # (`yc` was never loaded by history.py), so it was structurally 0.0 and the blend
        # shrank toward zero - handing a clean sheet on cards to 275 players with minutes.
        hist_per90 = (hist_mins / 90.0) if hist_mins else 0.0
        hist_disc = 0.0
        if hist_per90 > 0:
            hist_disc = (
                sum(g.get("yc", 0) for g in series.values()) / hist_per90 * -C.YC_PTS
                + sum(g.get("rc", 0) for g in series.values()) / hist_per90 * -C.RC_PTS
                + sum(g.get("og", 0) for g in series.values()) / hist_per90 * 2.0
                + sum(g.get("pk_missed", 0) for g in series.values()) / hist_per90 * 2.0
            )
        disciplinary = (w_std * std_disc + (1.0 - w_std) * hist_disc) if hist_mins else std_disc

        if_start_sum, true_sum = 0.0, 0.0
        breakdown = []
        p_dc_last = p_dc
        for opp_id, home in games:
            me = trates.get(short[team_id], {"xg90": la_xg, "xgc90": la_xgc})
            them = trates.get(short[opp_id], {"xg90": la_xg, "xgc90": la_xgc})
            atk_mult = core.fixture_mult_defence(them["xgc90"], la_xgc)
            def_mult = core.fixture_mult_attack(them["xg90"], la_xg)

            # DC is fixture-dependent and moves OPPOSITE to clean sheets, so it has to be
            # recomputed per fixture rather than once per player.
            opp_atk_ratio = (them["xg90"] / la_xg) if la_xg > 0 else 1.0
            dc_fx = 1.0 + C.DC_FIXTURE_SENSITIVITY * (opp_atk_ratio - 1.0)
            _, _, p_dc = player_rates(series, axis, cur_season, last_gw, mn_st_pct, pos,
                                      season_gw=gameweek, priors=priors,
                                      dc_fixture_mult=dc_fx)
            p_dc_last = p_dc

            cs_lambda = max(0.05, me["xgc90"] * mn_st_pct * def_mult)
            # a clean sheet requires 60+ minutes ON THE PITCH, not merely starting
            p_cs = core.poisson_pmf0(cs_lambda) * core.p_plays_60(
                max(mn_per_start, 1.0), C.P60_BASE_PS)
            # -1 per TWO conceded, not capped at -1. See core.goals_conceded_penalty.
            p_gc2 = core.goals_conceded_penalty(cs_lambda)

            pts = 2.0                                            # appearance (60+)
            pts += xg90 * atk_mult * sc["goal"]
            pts += xa90 * atk_mult * C.ASSIST_PTS
            pts += p_cs * sc["cs"]
            pts += p_gc2 * sc["gc2"]
            pts += p_dc * sc["dc"]
            if pos == "GK":
                pts += core.saves_points(saves90) * C.TIMEWASTE_BOOST
                # penalty saves (+5). Small - 11 saved in 757 GK starts across 2025-26,
                # so ~0.07 pts/start (2.8 over a season) - but it was present in
                # backtest/engine.py and missing here, i.e. the two code paths disagreed.
                if per90 > 0:
                    pts += (p.get("penalties_saved", 0) or 0) / per90 * 5.0
            pts += core.bonus_estimate(bps_per_start, starts, pos)
            pts -= disciplinary                                   # yellows/reds/OGs
            if_start_sum += pts
            # Build the CAMEO bundle from only what a substitute can actually earn: one
            # appearance point, plus goals/assists/DC pro-rated by minutes. No clean sheet.
            frac = min(1.0, 20.0 / max(mn_per_start, 1.0))
            cameo = 1.0
            cameo += xg90 * atk_mult * sc["goal"] * frac
            cameo += xa90 * atk_mult * C.ASSIST_PTS * frac
            cameo += p_dc * sc["dc"] * frac
            ep_fx = core.true_total_states(pts, cameo, p_start, p_app, is_home=home)
            # traditional-top-5 opponent residual, scaled by P(start) since it only applies
            # when he plays. Mean-zero across a season's fixtures. See control.BIG5_* - the
            # effect is measured and significant but the correction is worth ~nothing; it is
            # on by request, not on evidence.
            ep_fx += C.big5_adjustment(pos, full_by_short[short[opp_id]]) * p_start
            true_sum += ep_fx
            if p["web_name"] in explain:
                breakdown.append({
                    "opp": short[opp_id], "home": home,
                    "appearance": 2.0,
                    "goals": xg90 * atk_mult * sc["goal"],
                    "assists": xa90 * atk_mult * C.ASSIST_PTS,
                    "clean_sheet": p_cs * sc["cs"],
                    "goals_conceded": p_gc2 * sc["gc2"],
                    "def_contrib": p_dc * sc["dc"],
                    "saves": (core.saves_points(saves90) * C.TIMEWASTE_BOOST
                              if pos == "GK" else 0.0),
                    "bonus": core.bonus_estimate(bps_per_start, starts, pos),
                    "cards": -disciplinary,
                    "if_start": pts, "cameo": cameo,
                    "p_start": p_start, "p_app": p_app, "ep": ep_fx,
                    "xg90": xg90, "xa90": xa90, "atk_mult": atk_mult,
                    "cs_lambda": cs_lambda, "p_cs": p_cs, "p_dc": p_dc,
                    "bps_per_start": bps_per_start,
                })

        rows.append({
            "id": p["id"], "name": p["web_name"], "team": short[team_id],
            "pos": pos, "price": p["now_cost"] / 10.0,
            "own": float(p["selected_by_percent"]), "status": p["status"],
            "start_prob": round(p_start, 3), "start_rate_src": rate_src,
            "p_dc": round(p_dc_last, 3),
            "n_gw": len(games), "hist_gws": len(series),
            "if_start": round(if_start_sum, 2),
            "ep": round(true_sum, 2),
            "ep_per_m": round(true_sum / (p["now_cost"] / 10.0), 3),
        })
        if breakdown:
            rows[-1]["components"] = breakdown
    return rows, gws


if __name__ == "__main__":
    import sys
    gw = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    hz = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rows, gws = project(gw, hz)
    out = DATA / f"bw_projections_gw{gw}_h{hz}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"GW{gws[0]}-{gws[-1]}: {len(rows)} players -> {out.name}")
    top = sorted(rows, key=lambda r: -r["ep"])[:15]
    print(f"\n{'EP':>6}{'ifSt':>6}{'/£m':>6}  {'PLAYER':16}{'TEAM':5}{'POS':4}{'£':>5}{'pDC':>6}{'strt':>5}{'hist':>5}")
    for r in top:
        print(f"{r['ep']:>6.2f}{r['if_start']:>6.2f}{r['ep_per_m']:>6.2f}  {r['name'][:15]:16}"
              f"{r['team']:5}{r['pos']:4}{r['price']:>5}{r['p_dc']:>6.2f}{r['start_prob']:>5.2f}{r['hist_gws']:>5}")
