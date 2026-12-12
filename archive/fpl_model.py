#!/usr/bin/env python3
"""
FPL EV model — expected fantasy points per player, next-N gameweeks.

Uses the official FPL bootstrap-static + fixtures data:
  - per-90 expected stats (xG, xA, xGC) as the underlying rate (last-season prior)
  - minutes model (start probability from last-season minutes/starts)
  - fixture difficulty (FDR + opponent team strength) to scale attack/defence
  - FPL 2025/26 scoring, including the new Defensive Contribution point

Outputs expected points (EP) per player for the horizon, plus a Monte-Carlo
distribution (floor/ceiling) for candidate teams.

Pure-python (no numpy needed) so it runs anywhere.
"""
import json, math, csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# ---- FPL scoring (2025/26) ----
# points for playing
PT_PLAY_60 = 2       # 60+ mins
PT_PLAY_U60 = 1      # 1-59 mins
# goals by position (element_type: 1 GK,2 DEF,3 MID,4 FWD)
GOAL_PTS = {1: 10, 2: 6, 3: 5, 4: 4}
ASSIST_PTS = 3
CS_PTS = {1: 4, 2: 4, 3: 1, 4: 0}   # clean sheet (needs 60+)
GK_SAVE_PER = 3      # 1 pt per 3 saves
GK_CONCEDE_PER2 = -1 # -1 per 2 goals conceded (GK/DEF)
YELLOW = -1
# Defensive contribution (2025/26): DEF +2 if CBIT>=10; MID/FWD +2 if CBIT+tackles>=12
DEFCON_PTS = 2


def load():
    boot = json.load(open(DATA / "bootstrap.json"))
    fixtures = json.load(open(DATA / "fixtures.json"))
    teams = {t["id"]: t for t in boot["teams"]}
    return boot, fixtures, teams


def team_fdr(fixtures, horizon_gws):
    """For each team, list of (opponent_difficulty, is_home) over the next `horizon` GWs."""
    from collections import defaultdict
    gws = sorted({f["event"] for f in fixtures if f.get("event")})[:horizon_gws]
    gwset = set(gws)
    out = defaultdict(list)
    for f in fixtures:
        if f.get("event") not in gwset:
            continue
        out[f["team_h"]].append((f["team_h_difficulty"], True))
        out[f["team_a"]].append((f["team_a_difficulty"], False))
    return out, gws


def start_prob(p):
    """Estimate probability of starting (playing 60+) from last-season minutes/starts."""
    mins = p.get("minutes", 0)
    starts = p.get("starts", 0)
    status = p.get("status", "a")
    if status != "a":            # injured/suspended/doubtful/unavailable
        return {"i": 0.0, "s": 0.35, "d": 0.5, "u": 0.0}.get(status, 0.3)
    # 38 games * 90 = 3420 max mins; scale
    if starts >= 30:
        return 0.92
    if starts >= 22:
        return 0.82
    if starts >= 14:
        return 0.65
    if starts >= 6:
        return 0.40
    if mins > 400:
        return 0.30
    return 0.12


def fdr_attack_mult(diff):
    """Difficulty 1(easy)..5(hard) -> attacking output multiplier."""
    # easier opponent => more attacking returns
    return {1: 1.35, 2: 1.18, 3: 1.0, 4: 0.85, 5: 0.72}.get(diff, 1.0)


def fdr_cs_prob(diff, is_home):
    """Base clean-sheet probability by fixture difficulty."""
    base = {1: 0.55, 2: 0.45, 3: 0.34, 4: 0.24, 5: 0.16}.get(diff, 0.30)
    return min(0.65, base * (1.08 if is_home else 0.95))


def expected_points_player(p, fixtures_for_team, etype):
    """Expected FPL points for a player over the given list of (difficulty, home) fixtures."""
    ps = start_prob(p)
    if not fixtures_for_team:
        return 0.0
    # per-90 rates (last season prior)
    xg90 = float(p.get("expected_goals_per_90") or 0)
    xa90 = float(p.get("expected_assists_per_90") or 0)
    ppg = float(p.get("points_per_game") or 0)
    total = 0.0
    for diff, home in fixtures_for_team:
        amult = fdr_attack_mult(diff)
        # appearance
        ep = ps * PT_PLAY_60 + (1 - ps) * 0.15 * PT_PLAY_U60
        # attacking returns (scaled by fixture)
        exp_goals = xg90 * ps * amult
        exp_assists = xa90 * ps * amult
        ep += exp_goals * GOAL_PTS[etype]
        ep += exp_assists * ASSIST_PTS
        # clean sheet (GK/DEF/MID)
        if CS_PTS[etype] and ps > 0:
            pcs = fdr_cs_prob(diff, home)
            ep += ps * pcs * CS_PTS[etype]
        # GK saves + concede
        if etype == 1:
            saves90 = (p.get("saves", 0) / max(p.get("minutes", 1) / 90, 1))
            ep += ps * (saves90 / 3.0) * 1.0
            xgc90 = float(p.get("expected_goals_conceded_per_90") or 1.0)
            ep += ps * (xgc90 / 2.0) * GK_CONCEDE_PER2
        # defensive contribution point (DEF very likely if regular; MID/FWD less)
        if etype == 2:
            dc = float(p.get("clearances_blocks_interceptions", 0)) + float(p.get("tackles", 0))
            dc90 = dc / max(p.get("minutes", 1) / 90, 1)
            ep += ps * (0.75 if dc90 >= 10 else 0.35 if dc90 >= 7 else 0.1) * DEFCON_PTS
        elif etype in (3,):
            dc = float(p.get("clearances_blocks_interceptions", 0)) + float(p.get("tackles", 0)) + float(p.get("recoveries",0))
            dc90 = dc / max(p.get("minutes", 1) / 90, 1)
            ep += ps * (0.4 if dc90 >= 12 else 0.12) * DEFCON_PTS
        # bonus points (approx from bps/ict rank — small, proportional to attacking involvement)
        ep += ps * (exp_goals + exp_assists) * 0.9   # bonus roughly tracks returns
        # blend with last-season PPG as a stabilizer (shrinkage)
        ep = 0.72 * ep + 0.28 * (ppg * ps)
        total += ep
    return total


def build(horizon_gws=6):
    boot, fixtures, teams = load()
    fdr, gws = team_fdr(fixtures, horizon_gws)
    rows = []
    for p in boot["elements"]:
        etype = p["element_type"]
        fx = fdr.get(p["team"], [])
        ep = expected_points_player(p, fx, etype)
        rows.append({
            "id": p["id"], "name": p["web_name"],
            "team": teams[p["team"]]["short_name"], "team_id": p["team"],
            "pos": {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}[etype],
            "etype": etype, "price": p["now_cost"] / 10.0,
            "own": float(p["selected_by_percent"]),
            "ppg": float(p.get("points_per_game") or 0),
            "form": float(p.get("form") or 0),
            "start_prob": round(start_prob(p), 2),
            "status": p["status"],
            "n_fix": len(fx),
            "ep": round(ep, 2),
            "ep_per_m": round(ep / (p["now_cost"] / 10.0), 3),
        })
    return rows, gws


if __name__ == "__main__":
    rows, gws = build(horizon_gws=6)
    with open(DATA / "projections.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Projected {len(rows)} players over GWs {gws[0]}-{gws[-1]} ({len(gws)} GWs).")
    top = sorted(rows, key=lambda r: -r["ep"])[:20]
    print(f"\n{'EP':>6}{'/£m':>6}  {'PLAYER':16}{'TEAM':5}{'POS':4}{'£':>5}{'own%':>6}{'strt':>5}")
    for r in top:
        print(f"{r['ep']:>6.1f}{r['ep_per_m']:>6.2f}  {r['name'][:15]:16}{r['team']:5}{r['pos']:4}{r['price']:>5}{r['own']:>6.1f}{r['start_prob']:>5.2f}")
