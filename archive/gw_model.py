#!/usr/bin/env python3
"""
GW projection model — rebuilt 2026-08-20 with Defensive Contribution now priceable.

Adopts the core mechanism from the Benchwarmers spreadsheet design:
  - ONE gameweek pointer drives everything (set GW, all projections re-aim)
  - Poisson clean sheets from team xGC  (P(CS) = exp(-xGC_adj))
  - Fixture multiplier = opponent stat / league average
  - Flat +/-5% home/away applied to the final projection
  - "if_start" score vs "true_total" (multiplied by start probability)
  - ~40% assist inflation (FPL awards "fantasy assists" raw xA misses)

NEW vs earlier attempts: clearances_blocks_interceptions / tackles / recoveries are now
POPULATED in the FPL API (379/366/395 non-zero), so Defensive Contribution is modelled from
real per-90 rates instead of a guessed positional prior.

Pure stdlib.
"""
import json, math, csv
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
GOAL_PTS = {"GK": 10, "DEF": 6, "MID": 5, "FWD": 4}
ASSIST_PTS = 3
CS_PTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
DC_PTS = 2
DC_THRESHOLD = {"DEF": 10.0, "MID": 12.0, "FWD": 12.0}  # CBIT (DEF) / CBIT+tackles (MID/FWD)
ASSIST_INFLATION = 1.40
HOME_EDGE = 1.05
AWAY_EDGE = 0.95


def load():
    boot = json.load(open(DATA / "bootstrap.json"))
    fixtures = json.load(open(DATA / "fixtures.json"))
    return boot, fixtures


def team_strength(boot, fixtures):
    """League-average-relative attack/defence from last season's goals, for fixture multipliers."""
    played = [f for f in fixtures if f.get("finished") and f.get("team_h_score") is not None]
    scored, conceded, games = defaultdict(float), defaultdict(float), defaultdict(int)
    for f in played:
        h, a = f["team_h"], f["team_a"]
        scored[h] += f["team_h_score"]; conceded[h] += f["team_a_score"]; games[h] += 1
        scored[a] += f["team_a_score"]; conceded[a] += f["team_h_score"]; games[a] += 1
    ids = [t["id"] for t in boot["teams"]]
    if not games:   # pre-season: fall back to FPL's own strength ratings
        att = {t["id"]: (t.get("strength_attack_home", 3) + t.get("strength_attack_away", 3)) / 2 or 3
               for t in boot["teams"]}
        dfn = {t["id"]: (t.get("strength_defence_home", 3) + t.get("strength_defence_away", 3)) / 2 or 3
               for t in boot["teams"]}
        # normalise around 1.0
        ma = sum(att.values()) / len(att) or 1
        md = sum(dfn.values()) / len(dfn) or 1
        return ({k: v / ma for k, v in att.items()}, {k: v / md for k, v in dfn.items()})
    gpg_for = {t: scored[t] / max(games[t], 1) for t in ids}
    gpg_ag = {t: conceded[t] / max(games[t], 1) for t in ids}
    lg_for = sum(gpg_for.values()) / len(ids)
    lg_ag = sum(gpg_ag.values()) / len(ids)
    return ({t: gpg_for[t] / lg_for for t in ids}, {t: gpg_ag[t] / lg_ag for t in ids})


def start_prob(p):
    """Probability of starting (60+ mins). Uses status, chance_of_playing and last-season starts."""
    st = p.get("status", "a")
    chance = p.get("chance_of_playing_next_round")
    if st in ("u", "n"):
        return 0.0
    base_chance = 1.0 if chance is None else chance / 100.0
    if st == "i" and (chance == 0 or chance is None):
        return 0.0
    if st == "s":
        return 0.0
    starts, mins = p.get("starts", 0) or 0, p.get("minutes", 0) or 0
    if starts >= 30:   base = 0.92
    elif starts >= 22: base = 0.82
    elif starts >= 14: base = 0.62
    elif starts >= 6:  base = 0.38
    elif mins > 400:   base = 0.28
    else:              base = 0.10
    return round(base * base_chance, 3)


def dc_probability(p, pos, mins):
    """P(hit the Defensive Contribution threshold in a match), from real per-90 rates."""
    if pos == "GK" or mins <= 0:
        return 0.0
    per90 = mins / 90.0
    cbit = float(p.get("clearances_blocks_interceptions") or 0) / per90
    tk = float(p.get("tackles") or 0) / per90
    rec = float(p.get("recoveries") or 0) / per90
    if pos == "DEF":
        rate, thr = cbit, DC_THRESHOLD["DEF"]
    else:
        rate, thr = cbit + tk + rec, DC_THRESHOLD["MID"]
    if rate <= 0:
        return 0.0
    # Poisson: P(count >= threshold) with mean = per-match rate
    k = int(math.ceil(thr))
    cum, term = 0.0, math.exp(-rate)
    for i in range(k):
        if i: term *= rate / i
        cum += term
    return max(0.0, min(1.0, 1.0 - cum))


def project(gameweek, horizon=1):
    """Project points for every player over `horizon` gameweeks starting at `gameweek`."""
    boot, fixtures = load()
    att, dfn = team_strength(boot, fixtures)
    teams = {t["id"]: t["short_name"] for t in boot["teams"]}
    gws = list(range(gameweek, gameweek + horizon))
    fx = defaultdict(list)
    for f in fixtures:
        if f.get("event") in gws:
            fx[f["team_h"]].append((f["team_a"], True))
            fx[f["team_a"]].append((f["team_h"], False))

    rows = []
    for p in boot["elements"]:
        pos = POS[p["element_type"]]
        mins = p.get("minutes", 0) or 0
        ps = start_prob(p)
        games = fx.get(p["team"], [])
        if not games:
            continue
        per90 = max(mins / 90.0, 1e-9)
        xg90 = float(p.get("expected_goals_per_90") or 0)
        xa90 = float(p.get("expected_assists_per_90") or 0) * ASSIST_INFLATION
        saves90 = (p.get("saves", 0) or 0) / per90
        p_dc = dc_probability(p, pos, mins)
        ppg = float(p.get("points_per_game") or 0)

        if_start_total, true_total = 0.0, 0.0
        for opp, home in games:
            # --- fixture multipliers: opponent stat / league average ---
            atk_mult = 1.0 / max(dfn.get(opp, 1.0), 0.3)      # weak opp defence -> more returns
            team_xgc = 1.35 * dfn.get(p["team"], 1.0) * max(att.get(opp, 1.0), 0.3)
            team_xgc *= 0.93 if home else 1.07
            p_cs = math.exp(-team_xgc)                         # Poisson P(0 conceded)

            ep = 2.0                                           # appearance (60+)
            ep += xg90 * atk_mult * GOAL_PTS[pos]
            ep += xa90 * atk_mult * ASSIST_PTS
            if CS_PTS[pos]:
                ep += p_cs * CS_PTS[pos]
            if pos in ("GK", "DEF"):
                ep -= (team_xgc / 2.0)                         # -1 per 2 conceded
            if pos == "GK":
                ep += saves90 / 3.0
            ep += p_dc * DC_PTS                                # Defensive Contribution
            ep += (xg90 + xa90) * atk_mult * 0.9               # bonus proxy
            ep *= HOME_EDGE if home else AWAY_EDGE
            ep = 0.75 * ep + 0.25 * ppg                        # shrink toward last-season ppg
            if_start_total += ep
            true_total += ep * ps                              # <- "true total"

        rows.append({
            "id": p["id"], "name": p["web_name"], "team": teams[p["team"]],
            "pos": pos, "price": p["now_cost"] / 10.0,
            "own": float(p["selected_by_percent"]),
            "status": p["status"], "start_prob": ps,
            "p_dc": round(p_dc, 3), "n_gw": len(games),
            "if_start": round(if_start_total, 2),
            "ep": round(true_total, 2),
            "ep_per_m": round(true_total / (p["now_cost"] / 10.0), 3),
        })
    return rows, gws


if __name__ == "__main__":
    import sys
    gw = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    hz = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rows, gws = project(gw, hz)
    out = DATA / f"projections_gw{gw}_h{hz}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"GW{gws[0]}-{gws[-1]}: projected {len(rows)} players -> {out.name}")
    top = sorted(rows, key=lambda r: -r["ep"])[:15]
    print(f"\n{'EP':>6}{'ifSt':>6}{'/£m':>6}  {'PLAYER':16}{'TEAM':5}{'POS':4}{'£':>5}{'pDC':>6}{'strt':>5}")
    for r in top:
        print(f"{r['ep']:>6.1f}{r['if_start']:>6.1f}{r['ep_per_m']:>6.2f}  {r['name'][:15]:16}"
              f"{r['team']:5}{r['pos']:4}{r['price']:>5}{r['p_dc']:>6.2f}{r['start_prob']:>5.2f}")
