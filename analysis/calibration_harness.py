"""
Historical calibration harness for the bw_model scoring core.  STDLIB ONLY.

The shipped `bw_model.project.project()` cannot be backtested: it reads live
prices/status/cumulative-totals from data/bootstrap.json, which describes the
UPCOMING season. This harness reconstructs, for each target gameweek T of
2025-26, the inputs project() would have had, using ONLY gameweeks strictly
before T, and then runs the identical scoring core (bw_model.core +
bw_model.control) to produce a per-fixture prediction that is decomposed by
scoring component.

"bootstrap analogue": project() is designed to be run at the start of a season,
so `starts/38` in blended_start_rate is a full-season denominator. To keep that
denominator honest mid-season we build the cumulative totals (minutes, starts,
bps, saves) over the TRAILING 38 GAMEWEEKS on the cross-season axis ending at
25-26 GW(T-1) -- exactly the window the engine's cross-season axis exists to
serve. Status is unknown historically, so every player is treated as available
(status='a', chance=None); the effect of that is measured separately by
restricting to rows where the player actually started.
"""
import csv
import collections
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bw_model import control as C
from bw_model import core
from bw_model import history as H
from bw_model import project as P

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "history"

GOAL_PTS = {"GK": 10, "DEF": 6, "MID": 5, "FWD": 4}
CS_PTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
DC_TH = C.DC_THRESHOLD


def _f(row, key, default=0.0):
    try:
        return float(row.get(key, "") or default)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------- ground truth
def load_gw_rows(season="2025-26"):
    rows = []
    for r in csv.DictReader(open(HIST / f"{season}_gw.csv")):
        gw = (r.get("GW") or "").strip()
        if not gw.isdigit():
            continue
        r["_gw"] = int(gw)
        rows.append(r)
    return rows


def opponent_id_map(rows):
    """opponent_team id -> full team name, recovered by pairing fixture rows."""
    pair = collections.defaultdict(set)
    for r in rows:
        pair[(r["_gw"], r["fixture"])].add((r["team"], r["opponent_team"]))
    out = {}
    for v in pair.values():
        teams = {t for t, _ in v}
        if len(teams) != 2:
            continue
        for t, o in v:
            other = [x for x in teams if x != t]
            if len(other) == 1:
                out[o] = other[0]
    return out


def actual_components(r):
    """Realised POINTS per scoring component for one player-fixture row.

    Verified to reconstruct `total_points` exactly on 11,498/11,498 played rows.
    """
    pos = r["position"]
    mins = _f(r, "minutes")
    if mins == 0:
        return None
    gc = _f(r, "goals_conceded")
    saves = _f(r, "saves")
    dc = _f(r, "defensive_contribution")
    comp = {
        "appearance": 2.0 if mins >= 60 else 1.0,
        "goals": _f(r, "goals_scored") * GOAL_PTS[pos],
        "assists": _f(r, "assists") * 3.0,
        "clean_sheets": _f(r, "clean_sheets") * CS_PTS[pos],
        "goals_conceded": (-1.0 * int(gc // 2)) if pos in ("GK", "DEF") else 0.0,
        "saves": float(int(saves // 3)) if pos == "GK" else 0.0,
        "dc": 2.0 if dc >= DC_TH[pos] else 0.0,
        "bonus": _f(r, "bonus"),
        "cards_other": (_f(r, "yellow_cards") * -1.0 + _f(r, "red_cards") * -3.0
                        + _f(r, "own_goals") * -2.0 + _f(r, "penalties_missed") * -2.0
                        + _f(r, "penalties_saved") * 5.0),
    }
    comp["_hit_cs"] = 1.0 if _f(r, "clean_sheets") > 0 else 0.0
    comp["_hit_dc"] = 1.0 if dc >= DC_TH[pos] else 0.0
    comp["_started"] = 1.0 if mins >= 60 else 0.0
    return comp


# ------------------------------------------------------- bootstrap analogue
def cumulative(series, win_keys):
    """Cumulative minutes/starts/bps/saves-proxy over a window of axis labels."""
    mins = starts = bps = 0.0
    for k in win_keys:
        g = series.get(k)
        if not g:
            continue
        mins += g["mins"]
        starts += g["starts"]
        bps += g["bps"]
    return mins, starts, bps


def saves_in_window(saves_series, win_keys):
    return sum(saves_series.get(k, 0.0) for k in win_keys)


# ---------------------------------------------------------------- prediction
def predict_row(pos, series, saves_series, axis, cur_season, last_gw,
                target_gw, trates, la_xg, la_xgc, my_code, opp_code, is_home):
    """Decomposed 'if start' points + EP for one player-fixture.

    Mirrors bw_model.project.project()'s inner loop term for term; the only
    change is that each term is retained separately instead of summed into
    `pts`, so the total is identical by construction.
    """
    win38 = core.window_labels(axis, cur_season, last_gw, 38)
    mins, starts, bps = cumulative(series, win38)
    mn_per_start = (mins / starts) if starts else 0.0
    mn_st_pct = min(1.0, mn_per_start / 90.0) if mn_per_start else 0.0

    start_rate, rate_src = core.blended_start_rate(
        int(starts), series, axis, cur_season, last_gw)
    p_start = core.p_start_from_rate(start_rate, mn_per_start, "a", None)
    benched = max(0.0, 38 - starts)
    p_app = core.p_appear(p_start, subs=benched * 0.25, unsubs=benched * 0.75)

    xg90, xa90, p_dc = P.player_rates(series, axis, cur_season, last_gw,
                                      mn_st_pct, pos, season_gw=target_gw)
    xa90 *= (1.0 + C.FANTASY_ASSIST_BOOST)
    sc = C.SCORING[pos]
    bps_per_start = (bps / starts) if starts else 0.0
    saves90 = (saves_in_window(saves_series, win38) / (mins / 90.0)) if mins else 0.0

    me = trates.get(my_code, {"xg90": la_xg, "xgc90": la_xgc})
    them = trates.get(opp_code, {"xg90": la_xg, "xgc90": la_xgc})
    atk_mult = core.fixture_mult_defence(them["xgc90"], la_xgc)
    def_mult = core.fixture_mult_attack(them["xg90"], la_xg)

    cs_lambda = max(0.05, me["xgc90"] * mn_st_pct * def_mult)
    p_cs = core.poisson_pmf0(cs_lambda)
    p_gc2 = core.poisson_ge2(cs_lambda)

    comp = {
        "appearance": 2.0,
        "goals": xg90 * atk_mult * sc["goal"],
        "assists": xa90 * atk_mult * C.ASSIST_PTS,
        "clean_sheets": p_cs * sc["cs"],
        "goals_conceded": p_gc2 * sc["gc2"],
        "dc": p_dc * sc["dc"],
        "saves": (saves90 / 3.0) * C.TIMEWASTE_BOOST if pos == "GK" else 0.0,
        "bonus": core.bonus_estimate(bps_per_start, starts),
        "cards_other": 0.0,
    }
    if_start = sum(comp.values())
    ep = core.true_total(if_start, p_start, p_app, mn_sub=20.0,
                         mn_start=max(mn_per_start, 1.0), is_home=is_home)
    scale = (ep / if_start) if if_start else 0.0
    return {
        "if_start": if_start, "ep": ep, "comp": comp, "scale": scale,
        "p_start": p_start, "p_app": p_app, "p_cs": p_cs, "p_gc2": p_gc2,
        "p_dc": p_dc, "cs_lambda": cs_lambda, "mn_st_pct": mn_st_pct,
        "xg90": xg90, "xa90": xa90, "saves90": saves90,
        "bps_per_start": bps_per_start, "starts": starts, "mins": mins,
        "atk_mult": atk_mult, "def_mult": def_mult, "rate_src": rate_src,
    }


def run(first_gw=6, last_target=38, out_path=None):
    gw_rows = load_gw_rows("2025-26")
    id2name = opponent_id_map(gw_rows)
    phist = H.load_player_history()
    thist = H.load_team_history()
    axis = core.build_axis("24-25", "25-26")

    # per-player saves series (history.py does not carry saves)
    saves_hist = collections.defaultdict(dict)
    for season, tag in (("2024-25", "24-25"), ("2025-26", "25-26")):
        p = HIST / f"{season}_gw.csv"
        if not p.exists():
            continue
        for r in csv.DictReader(open(p)):
            gw = (r.get("GW") or "").strip()
            if not gw.isdigit():
                continue
            saves_hist[r["name"]][f"{tag}-GW{int(gw):02d}"] = _f(r, "saves")

    by_gw = collections.defaultdict(list)
    for r in gw_rows:
        by_gw[r["_gw"]].append(r)

    short_names = {H.team_code(n) for n in id2name.values()}
    out = []
    for T in range(first_gw, last_target + 1):
        trates, la_xg, la_xgc = P.team_rates(thist, axis, "25-26", T - 1, short_names)
        for r in by_gw[T]:
            name = r["name"]
            series = phist.get(name, {})
            # strictly no leakage: drop anything at or after the target gameweek
            series = {k: v for k, v in series.items()
                      if not (k.startswith("25-26") and int(k[-2:]) >= T)}
            if not series:
                continue
            sv = {k: v for k, v in saves_hist.get(name, {}).items()
                  if not (k.startswith("25-26") and int(k[-2:]) >= T)}
            pos = r["position"]
            my_code = H.team_code(r["team"])
            opp_code = H.team_code(id2name.get(r["opponent_team"], ""))
            is_home = str(r.get("was_home", "")).lower() == "true"
            pred = predict_row(pos, series, sv, axis, "25-26", T - 1, T,
                               trates, la_xg, la_xgc, my_code, opp_code, is_home)
            act = actual_components(r)
            rec = {
                "gw": T, "name": name, "pos": pos, "team": my_code,
                "opp": opp_code, "home": is_home,
                "ep": pred["ep"], "if_start": pred["if_start"],
                "actual": _f(r, "total_points"),
                "xP_fpl": _f(r, "xP"),
                "played": 1 if act else 0,
                "mins_actual": _f(r, "minutes"),
                "p_start": pred["p_start"], "p_app": pred["p_app"],
                "p_cs": pred["p_cs"], "p_gc2": pred["p_gc2"],
                "p_dc": pred["p_dc"], "cs_lambda": pred["cs_lambda"],
                "mn_st_pct": pred["mn_st_pct"], "scale": pred["scale"],
                "hist_starts": pred["starts"], "hist_mins": pred["mins"],
                "bps_per_start": pred["bps_per_start"],
                "saves90": pred["saves90"],
                "xg90": pred["xg90"], "xa90": pred["xa90"],
            }
            for k, v in pred["comp"].items():
                rec[f"p_{k}_pts"] = v
            if act:
                for k, v in act.items():
                    rec[("a" + k) if k.startswith("_") else f"a_{k}_pts"] = v
            out.append(rec)
        print(f"  GW{T}: {len(by_gw[T])} rows", file=sys.stderr)

    if out_path:
        keys = sorted({k for r in out for k in r})
        with open(out_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(out)
    return out


if __name__ == "__main__":
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    dest = ROOT / "data" / "calibration_backtest.csv"
    recs = run(first, 38, dest)
    print(f"{len(recs)} predictions -> {dest}")
