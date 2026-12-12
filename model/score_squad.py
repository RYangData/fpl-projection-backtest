#!/usr/bin/env python3
"""
Score arbitrary candidate squads through pick_squad's OWN objective.

Why this exists: `pick_squad.py` reports "XI EP 146.6" for the squads it builds. Comparing a
hand-built wildcard against that number requires the identical objective, identical best-XI
search, identical captain tilt and identical defence-concentration penalty. Reimplementing any
of that is how LEARNINGS.md #2 happens (two code paths that silently disagree), so this module
imports the real ones and only supplies the squad.

Input: a JSON file of candidates:
  {"budget": 99.1,
   "candidates": [{"label": "Option 1", "players": ["Raya", "Gabriel", ...15 names...],
                   "captain": "Haaland"}]}

Names are matched against the projection CSV's `name` column. Ambiguity or a miss RAISES —
per LEARNINGS.md #4a, a squad scorer that silently drops a player understates that squad and
nobody notices.

Usage:
  python3 model/score_squad.py --gw 4 --candidates data/wildcard_gw4_candidates.json
  python3 model/score_squad.py --gw 4 --candidates ... --compare drafts_gw4.json
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"

# Set from --horizon in main(). The EP column of bw_projections_gw{N}_h{H}.csv is a SUM over H
# gameweeks, so every "/gw" figure printed here divides by it. This was hardcoded to 3 until
# 2026-10-01, which silently mislabelled every `--horizon 1` run as "over 3 GWs" and divided a
# one-gameweek projection by three.
HORIZON = 3

from model.pick_squad import (BUDGET, QUOTA, TEAM_MAX, BENCH_WEIGHT, CORR_PENALTY,
                              best_xi, _captain, _vice, defence_concentration_penalty)


def load_all(path):
    """Every row, UNFILTERED. pick_squad.load() drops status!='a' and start_prob<0.35; here a
    flagged player in a candidate squad must be reported, not silently vanish."""
    rows = []
    for r in csv.DictReader(open(path)):
        for k in ("price", "ep", "own", "start_prob", "p_dc", "if_start"):
            r[k] = float(r[k])
        rows.append(r)
    return rows


def resolve(names, rows):
    """Name -> row. Exact match on `name` first, then unique case-insensitive substring.

    `"Palmer|CHE"` disambiguates by club — needed because `name` is not unique in FPL data
    (two Palmers, two Hendersons; see LEARNINGS.md #4a).
    """
    by_exact = {}
    for r in rows:
        by_exact.setdefault(r["name"], []).append(r)
    out, problems = [], []
    for n in names:
        n = n.strip()
        team = None
        if "|" in n:
            n, team = (x.strip() for x in n.split("|", 1))
        hits = by_exact.get(n)
        if hits is None:
            low = n.lower()
            hits = [r for r in rows if low in r["name"].lower()]
        if hits and team:
            hits = [r for r in hits if r["team"].upper() == team.upper()]
        if not hits:
            problems.append(f"NO MATCH: {n!r}")
        elif len(hits) > 1:
            opts = ", ".join(f"{h['name']}({h['team']} {h['pos']} £{h['price']})" for h in hits)
            problems.append(f"AMBIGUOUS: {n!r} -> {opts}")
        else:
            out.append(dict(hits[0]))
    return out, problems


def objective(squad):
    """Delegate wholesale to pick_squad.best_xi.

    It returns (score, xi, bench, formation) and its `score` ALREADY includes the captain, the
    vice-absence term, slot-weighted bench EP and the defence-concentration penalty. Recomputing
    any of that here would be a second code path that drifts (LEARNINGS.md #2).
    """
    got = best_xi(squad)
    if got is None:
        return None
    score, xi, bench, formation = got
    cap = _captain(xi)
    return dict(xi=xi, bench=bench, xi_ep=sum(p["ep"] for p in xi), cap=cap,
                vice=_vice(xi, cap), dc_penalty=defence_concentration_penalty(xi),
                formation="%d-%d-%d" % formation, total=score)


def legality(squad, budget):
    """Every FPL constraint, reported rather than assumed."""
    errs = []
    if len(squad) != 15:
        errs.append(f"squad has {len(squad)} players, not 15")
    pos = Counter(p["pos"] for p in squad)
    for k, want in QUOTA.items():
        if pos.get(k, 0) != want:
            errs.append(f"{k}: {pos.get(k, 0)} not {want}")
    spend = sum(p["price"] for p in squad)
    if spend > budget + 1e-9:
        errs.append(f"spend £{spend:.1f}m exceeds budget £{budget:.1f}m")
    clubs = Counter(p["team"] for p in squad)
    for t, c in clubs.items():
        if c > TEAM_MAX:
            errs.append(f"{c} players from {t} (max {TEAM_MAX})")
    dupes = [n for n, c in Counter(p["name"] for p in squad).items() if c > 1]
    if dupes:
        errs.append(f"duplicate players: {dupes}")
    return errs, spend, clubs


def report(label, squad, budget, forced_cap=None):
    errs, spend, clubs = legality(squad, budget)
    print(f"\n{'=' * 78}\n{label}   £{spend:.1f}m of £{budget:.1f}m")
    if errs:
        print("  ILLEGAL: " + "; ".join(errs))
    o = objective(squad)
    if o is None:
        print("  no legal XI from these 15")
        return None
    cap = o["cap"]
    if forced_cap:
        fc = forced_cap.split("|")[0].strip()      # strip the |CLUB disambiguator
        want = [p for p in o["xi"] if p["name"] == fc]
        if not want:
            print(f"  NOTE: stated captain {fc!r} is not in the model's best XI — "
                  f"model would captain {cap['name']}")
        else:
            if want[0] is not cap:
                print(f"  NOTE: stated captain {fc} (EP {want[0]['ep']:.1f}) vs model's pick "
                      f"{cap['name']} (EP {cap['ep']:.1f}): {want[0]['ep'] - cap['ep']:+.1f}")
            cap = want[0]

    print(f"  formation {o['formation']}  |  XI EP {o['xi_ep']:.1f} + captain {cap['ep']:.1f}"
          + (f" - DC penalty {o['dc_penalty']:.2f}" if o["dc_penalty"] else "")
          + f" = {o['xi_ep'] + cap['ep'] - o['dc_penalty']:.1f} over {HORIZON} GW(s) "
          f"({(o['xi_ep'] + cap['ep'] - o['dc_penalty']) / HORIZON:.1f}/gw)")
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    for p in sorted(o["xi"], key=lambda x: (order[x["pos"]], -x["ep"])):
        tag = " (C)" if p is cap else (" (V)" if p is o["vice"] else "")
        warn = ""
        if p["status"] != "a":
            warn += f"  <-- STATUS '{p['status']}'"
        if p["start_prob"] < 0.35:
            warn += f"  <-- P(start) {p['start_prob']:.2f} BELOW OPTIMISER POOL FLOOR"
        elif p["start_prob"] < 0.70:
            warn += f"  <-- rotation risk, P(start) {p['start_prob']:.2f}"
        print("   XI %-4s %-16s %-4s £%5.1f  EP %5.1f  pS %.2f  own %5.1f%%%s%s"
              % (p["pos"], p["name"], p["team"], p["price"], p["ep"], p["start_prob"],
                 p["own"], tag, warn))
    for p in sorted(o["bench"], key=lambda x: (0 if x["pos"] == "GK" else 1, -x["ep"])):
        warn = f"  <-- STATUS '{p['status']}'" if p["status"] != "a" else ""
        print("   bn %-4s %-16s %-4s £%5.1f  EP %5.1f  pS %.2f%s"
              % (p["pos"], p["name"], p["team"], p["price"], p["ep"], p["start_prob"], warn))
    print(f"  pick_squad objective {o['total']:.2f} | bench EP {sum(p['ep'] for p in o['bench']):.1f} "
          f"| total ownership {sum(p['own'] for p in o['xi']):.0f}% "
          f"| clubs {dict(clubs.most_common(4))}")
    o["label"], o["spend"], o["errs"], o["squad"] = label, spend, errs, squad
    o["eff_cap"] = cap
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int, required=True)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--compare", help="drafts_gwN.json from pick_squad, to score alongside")
    a = ap.parse_args()
    global HORIZON
    HORIZON = a.horizon

    src = DATA / f"bw_projections_gw{a.gw}_h{a.horizon}.csv"
    if not src.exists():
        sys.exit(f"{src} missing — run `python3 -m bw_model.project {a.gw} {a.horizon}`")
    rows = load_all(src)

    spec = json.load(open(a.candidates))
    budget = spec.get("budget", BUDGET)

    results = []
    for c in spec["candidates"]:
        squad, problems = resolve(c["players"], rows)
        if problems:
            sys.exit(f"[{c['label']}] name resolution failed:\n  " + "\n  ".join(problems))
        r = report(c["label"], squad, budget, c.get("captain"))
        if r:
            results.append(r)

    if a.compare:
        drafts = json.load(open(DATA / a.compare if not Path(a.compare).exists() else a.compare))
        for d in (drafts if isinstance(drafts, list) else drafts.get("drafts", [])):
            names = [p["name"] for p in d["squad"]] if "squad" in d else None
            if not names:
                continue
            squad, problems = resolve(names, rows)
            if problems:
                print(f"\n[model {d.get('label')}] skipped: {problems}")
                continue
            r = report(f"MODEL {d.get('label', '?')}", squad, budget)
            if r:
                results.append(r)

    if len(results) > 1:
        print(f"\n{'=' * 78}\nRANKING (by XI EP + captain - DC penalty, over {HORIZON} GW(s))")
        best = max(results, key=lambda r: r["xi_ep"] + r["eff_cap"]["ep"] - r["dc_penalty"])
        for r in sorted(results, key=lambda r: -(r["xi_ep"] + r["eff_cap"]["ep"] - r["dc_penalty"])):
            v = r["xi_ep"] + r["eff_cap"]["ep"] - r["dc_penalty"]
            bv = best["xi_ep"] + best["eff_cap"]["ep"] - best["dc_penalty"]
            gap = v - bv
            flag = "  ILLEGAL" if r["errs"] else ""
            print("  %-34s %6.1f  (%5.1f/gw)  %+6.1f vs best%s"
                  % (r["label"], v, v / HORIZON, gap, flag))
        print("\n  Reminder (LEARNINGS.md #1): the squad backtest's MDE is ~4.7 pts/gw. A gap of "
              "\n  under ~1.5 pts/gw is NOT a demonstrated difference between squads.")


if __name__ == "__main__":
    main()
