#!/usr/bin/env python3
"""
FPL squad optimizer — pure python (no solver libs needed).

Maximizes total EP (from fpl_model projections) of the STARTING XI + captain,
subject to FPL rules: 15 players (2 GK,5 DEF,5 MID,3 FWD), £100m budget,
max 3 per team, valid starting formation (1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD).

Method: budget-aware greedy construction of a strong 15, then local-search
swaps (try every 1-for-1 replacement that improves objective & stays legal)
until no improvement. For FPL's small structure this converges to the optimum
in practice. Bench is filled with cheap, playing enablers.
"""
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

BUDGET = 100.0
QUOTA = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
TEAM_MAX = 3
FORM_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
FORM_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}


def load():
    rows = list(csv.DictReader(open(DATA / "projections.csv")))
    for r in rows:
        r["price"] = float(r["price"]); r["ep"] = float(r["ep"])
        r["own"] = float(r["own"]); r["start_prob"] = float(r["start_prob"])
    # only consider players who'll actually play
    return [r for r in rows if r["start_prob"] >= 0.3 and r["status"] == "a"]


def best_xi_value(squad, differential=False):
    """Given 15, pick the best legal starting XI + captain; return (score, xi_ids, cap_id)."""
    by = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for p in squad:
        by[p["pos"]].append(p)
    for k in by:
        by[k].sort(key=lambda r: -r["ep"])
    best = None
    for nd in range(3, 6):
        for nm in range(2, 6):
            nf = 10 - nd - nm
            if nf < 1 or nf > 3:
                continue
            if nd > len(by["DEF"]) or nm > len(by["MID"]) or nf > len(by["FWD"]) or not by["GK"]:
                continue
            xi = [by["GK"][0]] + by["DEF"][:nd] + by["MID"][:nm] + by["FWD"][:nf]
            score = sum(p["ep"] for p in xi) + max(p["ep"] for p in xi)  # captain doubles best
            if best is None or score > best[0]:
                best = (score, [p["id"] for p in xi], max(xi, key=lambda p: p["ep"])["id"])
    return best


def greedy_squad(pool, own_penalty=0.0):
    """Build a strong legal 15 greedily by ep-per-million, respecting quotas/budget/team cap."""
    # objective per player (optionally reward low ownership for differentials)
    def val(p):
        return p["ep"] + own_penalty * (1 - min(p["own"], 50) / 50.0)
    squad = []
    spent = 0.0
    tcount = Counter()
    pcount = Counter()
    # sort candidates by value per million
    cand = sorted(pool, key=lambda p: -(val(p) / p["price"]))
    # first pass: fill quotas cheaply-but-well
    for p in cand:
        pos = p["pos"]
        if pcount[pos] >= QUOTA[pos]:
            continue
        if tcount[p["team"]] >= TEAM_MAX:
            continue
        if spent + p["price"] > BUDGET:
            continue
        squad.append(p); spent += p["price"]; tcount[p["team"]] += 1; pcount[pos] += 1
        if len(squad) == 15:
            break
    return squad


def local_search(squad, pool, own_penalty=0.0, iters=4000):
    """Improve squad via 1-for-1 swaps that raise best-XI score and stay legal."""
    ids = {p["id"] for p in squad}
    def legal(sq):
        if len(sq) != 15:
            return False
        pc = Counter(p["pos"] for p in sq)
        if any(pc[k] != QUOTA[k] for k in QUOTA):
            return False
        if sum(p["price"] for p in sq) > BUDGET + 1e-9:
            return False
        tc = Counter(p["team"] for p in sq)
        if any(v > TEAM_MAX for v in tc.values()):
            return False
        return True
    def obj(sq):
        return best_xi_value(sq)[0]
    cur = obj(squad)
    improved = True
    it = 0
    while improved and it < iters:
        improved = False
        for i, out_p in enumerate(squad):
            for in_p in pool:
                if in_p["id"] in ids or in_p["pos"] != out_p["pos"]:
                    continue
                trial = squad[:i] + [in_p] + squad[i+1:]
                if not legal(trial):
                    continue
                s = obj(trial)
                if s > cur + 1e-6:
                    squad = trial
                    ids = {p["id"] for p in squad}
                    cur = s
                    improved = True
                    break
            if improved:
                break
        it += 1
    return squad, cur


def solve(pool, own_penalty=0.0):
    sq = greedy_squad(pool, own_penalty)
    sq, score = local_search(sq, pool, own_penalty)
    return sq, score


def report(label, squad):
    score, xi_ids, cap_id = best_xi_value(squad)
    xi = set(xi_ids)
    spent = sum(p["price"] for p in squad)
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    tc = Counter(p["team"] for p in squad)
    fpos = Counter(p["pos"] for p in squad if p["id"] in xi)
    print("=" * 68)
    print(f"{label}  spend £{spent:.1f}m  XI-EP+cap {score:.1f}  "
          f"formation {fpos['DEF']}-{fpos['MID']}-{fpos['FWD']}")
    print("=" * 68)
    for p in sorted(squad, key=lambda r: (order[r["pos"]], -r["ep"])):
        tag = "XI" if p["id"] in xi else "bn"
        if p["id"] == cap_id:
            tag = "C "
        print(f"  {tag} {p['pos']:3} {p['name'][:16]:17}{p['team']:4}£{p['price']:>4.1f} "
              f"EP{p['ep']:>5.1f} own{p['own']:>5.1f}%")
    print(f"  teams: {dict(tc)}")
    print()
    return squad


if __name__ == "__main__":
    pool = load()
    print(f"Optimizing over {len(pool)} playing players (start_prob>=0.3)...\n")
    a = report("A — Optimal EP (GW1-6)", solve(pool, 0.0)[0])
    b = report("B — Differential-tilted", solve(pool, 3.0)[0])
