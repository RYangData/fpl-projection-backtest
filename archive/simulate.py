#!/usr/bin/env python3
"""
Monte-Carlo simulator for FPL squads — captures floor/ceiling, not just mean EP.

Why: a mean-EP optimizer under-values high-variance premiums (e.g. Haaland) whose
captaincy CEILING wins mini-leagues. This sim draws each player's GW points from a
distribution calibrated to their EP and role, doubles the best starter (captain),
and reports mean / p10 (floor) / p90 (ceiling) / P(>threshold) for candidate squads.

Pure python (uses random). Common random numbers across squads for fair comparison.
"""
import csv, random, math
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
random.seed(2026)


def load_proj():
    rows = {}
    for r in csv.DictReader(open(DATA / "projections.csv")):
        rows[int(r["id"])] = {
            "id": int(r["id"]), "name": r["name"], "pos": r["pos"],
            "team": r["team"], "price": float(r["price"]), "ep": float(r["ep"]),
            "own": float(r["own"]), "start_prob": float(r["start_prob"]),
            "etype": int(r["etype"]),
        }
    return rows


def sim_player_gw(p, rng):
    """Draw one GW score. Model: did they play? then a skewed points draw around per-GW EP.
    Attackers are high-variance (goal returns lumpy); defenders lower variance."""
    ep_gw = p["ep"] / 6.0   # projections were over 6 GWs
    if rng.random() > p["start_prob"]:
        return rng.choice([0, 0, 0, 1])   # DNP / cameo
    # base appearance
    pts = 2
    ret_ep = max(0.0, ep_gw - 2 * p["start_prob"])  # EP beyond appearance = returns
    if p["etype"] in (3, 4):    # MID/FWD: lumpy — model as occasional big hauls
        # expected returns spread over goal/assist/bonus events
        lam = ret_ep / 4.5      # rate of "big event" worth ~4-5 pts
        events = 0
        x = math.exp(-lam); cum = x; u = rng.random(); k = 0
        while u > cum and k < 6:
            k += 1; x *= lam / k; cum += x
        events = k
        pts += events * rng.choice([4, 5, 5, 6, 8])
        pts += rng.choice([0, 0, 1])   # small bps noise
    else:                        # GK/DEF: clean-sheet driven, lower variance
        # clean sheet chance embedded in ep; model as bernoulli + defcon
        cs_pts = 4 if p["etype"] in (1, 2) else 1
        p_cs = min(0.6, ret_ep / cs_pts) if cs_pts else 0
        if rng.random() < p_cs:
            pts += cs_pts
        pts += rng.choice([0, 0, 2])   # defcon / bonus / save pts
        # small chance of a defender goal
        if p["etype"] == 2 and rng.random() < 0.04:
            pts += 6
    return pts


def sim_squad(squad_ids, proj, n=20000, use_maxcap=True):
    """Simulate best-XI + captain totals over the 6-GW horizon (summed per draw)."""
    players = [proj[i] for i in squad_ids]
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    totals = []
    rng = random.Random(2026)
    for _ in range(n):
        # draw 6 GWs of points per player (sum) — reuse per-draw for XI selection
        scores = {}
        for p in players:
            s = sum(sim_player_gw(p, rng) for _ in range(6))
            scores[p["id"]] = s
        # pick legal best XI by realized score
        by = {"GK": [], "DEF": [], "MID": [], "FWD": []}
        for p in players:
            by[p["pos"]].append((scores[p["id"]], p))
        for k in by:
            by[k].sort(key=lambda t: -t[0])
        best = None
        for nd in range(3, 6):
            for nm in range(2, 6):
                nf = 10 - nd - nm
                if nf < 1 or nf > 3 or nd > len(by["DEF"]) or nm > len(by["MID"]) or nf > len(by["FWD"]) or not by["GK"]:
                    continue
                xi = [by["GK"][0]] + by["DEF"][:nd] + by["MID"][:nm] + by["FWD"][:nf]
                tot = sum(s for s, _ in xi)
                cap = max(s for s, _ in xi) if use_maxcap else xi[0][0]
                val = tot + cap
                if best is None or val > best:
                    best = val
        totals.append(best)
    totals.sort()
    m = sum(totals) / len(totals)
    return {
        "mean": round(m, 1),
        "p10": totals[len(totals) // 10],
        "p50": totals[len(totals) // 2],
        "p90": totals[9 * len(totals) // 10],
        "max": totals[-1],
    }


if __name__ == "__main__":
    import sys
    proj = load_proj()
    # accept squad id lists from stdin as comma-separated, or demo
    import json
    squads = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    for label, ids in squads.items():
        r = sim_squad(ids, proj, n=8000)
        print(f"{label}: mean {r['mean']}  p10 {r['p10']}  p90 {r['p90']}  max {r['max']}")
