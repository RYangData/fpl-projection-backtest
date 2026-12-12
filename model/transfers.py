#!/usr/bin/env python3
"""
Transfer recommender for a squad you actually own.

WHY THIS EXISTS AS A MODULE
---------------------------
It was hand-rolled three weeks in a row, and each time slightly differently. Worse, the first
two versions ranked transfers by the DELTA IN THE PLAYER'S OWN EP, which is wrong and
overstated bench moves badly:

    Senesi -> Van Hecke      player EP  +1.58/gw      XI EP  +0.54/gw

Senesi sits on the bench, so nearly two thirds of that "gain" was never going to be scored.
A transfer is only worth the change it makes to your STARTING ELEVEN (plus a little bench
insurance), so that is what this ranks on. `backtest/squad_backtest.py::best_single_swap` has
always done it correctly; the live advice had drifted from the backtest.

WHAT IT DOES NOT MODEL
----------------------
Stated plainly, because these are real gaps:
  - price changes / team value growth
  - banking a transfer for a two-move plan next week
  - fixture swings beyond the projection horizon
  - chip interactions (a Bench Boost makes bench EP count fully)
It evaluates transfers available NOW against a fixed horizon.

Usage:
    python3 model/transfers.py --squad "Haaland,Semenyo,..." --gw 4 --bank 0.0
    python3 model/transfers.py --squad ledger --gw 4          # squad from the ledger
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))

import pick_squad as P                     # noqa: E402
from bw_model import control as C          # noqa: E402
from bw_model import market as M           # noqa: E402

HIT = 4          # points cost of a transfer beyond your free ones


def load_pool(path):
    rows = []
    for r in csv.DictReader(open(path)):
        for k in ("price", "ep", "own", "start_prob", "p_dc", "if_start"):
            r[k] = float(r[k])
        rows.append(r)
    return rows


def squad_from_ledger(gw=None):
    d = json.load(open(ROOT / "ledger" / "season.json"))
    ents = [e for e in d["entries"] if e.get("squad") and e["squad"].get("xi")]
    # A FREE HIT IS A PARENTHESIS, NOT A SQUAD YOU OWN.
    # Bug found 2026-10-01, the moment the GW5 free hit was recorded. Free Hit gives a
    # one-week team that is DISCARDED at the next deadline - the squad reverts to the one
    # before it. Taking "the latest entry" therefore hands the next gameweek 15 players the
    # manager does not own, and every transfer suggestion is computed against a fiction.
    # It stayed invisible while GW5 was simply missing from the ledger, because the fallback
    # to GW4 was accidentally correct. Completing the ledger is what broke it.
    ents = [e for e in ents if (e.get("chip") or "").replace("_", "") != "freehit"]
    if not ents:
        raise SystemExit("no squad recorded in the ledger yet")
    e = max(ents, key=lambda x: x["gw"]) if gw is None else \
        max((x for x in ents if x["gw"] <= gw), key=lambda x: x["gw"])
    # Carry the CLUB through. `web_name` is not unique (two Palmers, two Kings), so a bare
    # name is ambiguous and resolve() will refuse it. Entries written before 2026-09-16 store
    # the bare name plus a separate `team`; newer ones store `Name|CLUB` already.
    def tag(p):
        n = p["name"]
        return n if "|" in n or not p.get("team") else f"{n}|{p['team']}"
    return [tag(p) for p in e["squad"]["xi"]] + \
           [tag(p) for p in e["squad"].get("bench", [])]


def resolve(names, pool_all):
    """Match squad names against the projection, reporting anyone missing.

    A held player can be absent from the SELECTABLE pool (injured, or P(start) below the
    filter) yet still occupy one of your 15. Those must stay in the squad for legality but
    are prime candidates to sell, so they are kept with whatever projection exists.

    Accepts `Name` or `Name|CLUB`. AMBIGUITY RAISES - see LEARNINGS 4a. This was a dict keyed
    on `name` alone until 2026-09-16, so with two Palmers in the pool (CHE MID, IPS GK) the
    later CSV row silently WON and a squad containing Cole Palmer was ranked as if it held a
    £4.0m Ipswich goalkeeper: on gw5_h3 the held XI read 43.76 EP/gw instead of 44.92, the
    real "Palmer|CHE -> Mbeumo +0.23" never appeared, and a nonsense "Palmer -> Forster"
    keeper swap did. Fifth instance of this bug class.
    """
    by = collections.defaultdict(list)
    for r in pool_all:
        by[r["name"]].append(r)
    squad, missing = [], []
    for n in names:
        club = None
        if "|" in n:
            n, club = (x.strip() for x in n.split("|", 1))
        hits = [r for r in by.get(n, []) if club is None or r["team"] == club]
        if not hits:
            missing.append(n if club is None else f"{n}|{club}")
        elif len(hits) > 1:
            raise SystemExit(
                f"AMBIGUOUS squad name {n!r} matches {len(hits)}: "
                + ", ".join(f"{h['name']}|{h['team']} ({h['pos']} £{h['price']})" for h in hits)
                + " - disambiguate as Name|CLUB")
        else:
            squad.append(hits[0])
    return squad, missing


def rank(squad, pool, bank=0.0, mover_penalty=None, free=1, max_out=2):
    """-> list of candidate transfers, best XI-EP gain first.

    `free` is how many free transfers you have; anything beyond costs HIT points, charged
    against the horizon so it is comparable with a per-gameweek gain.
    """
    n_gw = max(1, int(squad[0].get("n_gw", 1) or 1))
    base = P.best_xi(squad)
    if not base:
        raise SystemExit("held squad has no legal XI - check the names")
    base_ep = sum(p["ep"] for p in base[1]) / n_gw
    have = {p["name"] for p in squad}
    counts = collections.Counter(p["team"] for p in squad)
    xi_names = {p["name"] for p in base[1]}
    out = []
    for i, o in enumerate(squad):
        for cand in pool:
            if cand["name"] in have or cand["pos"] != o["pos"]:
                continue
            if cand["price"] > o["price"] + bank + 1e-9:
                continue
            c = collections.Counter(counts)
            c[o["team"]] -= 1
            c[cand["team"]] += 1
            if max(c.values()) > P.TEAM_MAX:
                continue
            trial = squad[:i] + [cand] + squad[i + 1:]
            b = P.best_xi(trial)
            if not b:
                continue
            gain = sum(p["ep"] for p in b[1]) / n_gw - base_ep
            out.append({
                "out": o["name"], "in": cand["name"], "pos": cand["pos"],
                "out_team": o["team"], "in_team": cand["team"],
                "out_price": o["price"], "in_price": cand["price"],
                "frees": round(o["price"] - cand["price"], 1),
                "gain": gain,
                "gain_over_horizon": gain * n_gw,
                "out_was_starting": o["name"] in xi_names,
                "in_starts": cand["name"] in {p["name"] for p in b[1]},
                "player_ep_delta": (cand["ep"] - o["ep"]) / n_gw,
            })
    out.sort(key=lambda r: -r["gain"])
    return base_ep, n_gw, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--squad", required=True,
                    help='comma-separated web_names, or "ledger"')
    ap.add_argument("--gw", type=int, required=True)
    ap.add_argument("--horizon", type=int, default=C.PLANNING_HORIZON)
    ap.add_argument("--bank", type=float, default=0.0)
    ap.add_argument("--free", type=int, default=1, help="free transfers available")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--no-mover-rule", action="store_true")
    a = ap.parse_args()

    path = DATA / f"bw_projections_gw{a.gw}_h{a.horizon}.csv"
    if not path.exists():
        raise SystemExit(f"missing {path.name} - run: python3 -m bw_model.project "
                         f"{a.gw} {a.horizon}")
    pool_all = load_pool(path)
    names = squad_from_ledger(a.gw) if a.squad == "ledger" else \
        [x.strip() for x in a.squad.split(",") if x.strip()]
    squad, missing = resolve(names, pool_all)
    if missing:
        print(f"NOT FOUND in the projection (excluded from the 15): {missing}")
    if len(squad) != 15:
        print(f"WARNING: {len(squad)} players resolved, not 15 - legality checks will be "
              f"unreliable and gains are approximate")

    pen = {}
    if not a.no_mover_rule:
        try:
            uns, required = M.unsettled_movers()
            pen = {pid: C.MOVER_UNSETTLED_PENALTY for pid in uns}
            print(f"unsettled-transfer rule ON: needs {required} starts in a row, "
                  f"{len(uns)} movers de-prioritised")
        except Exception as exc:
            print(f"(mover rule unavailable: {exc})")
    # the penalty belongs to SELECTION, so apply it by discounting candidates' ep here
    pool = [dict(r) for r in pool_all]
    if pen:
        for r in pool:
            try:
                if int(r["id"]) in pen:
                    r["ep"] -= C.MOVER_UNSETTLED_PENALTY * int(r.get("n_gw", 1) or 1)
            except (ValueError, TypeError):
                pass

    base_ep, n_gw, cands = rank(squad, pool, bank=a.bank, free=a.free)
    hit_per_gw = HIT / n_gw
    print(f"\nGW{a.gw}, horizon {n_gw}   current best XI = {base_ep:.2f} EP/gw   "
          f"bank GBP{a.bank:.1f}m   free transfers {a.free}")
    print(f"a hit costs {HIT} pts = {hit_per_gw:.2f} EP/gw over this horizon\n")
    print(f"  {'transfer':36}{'XI gain':>9}{'/horizon':>10}  frees  note")
    seen = set()
    shown = 0
    for r in cands:
        if r["out"] in seen:
            continue
        seen.add(r["out"])
        shown += 1
        note = []
        if not r["out_was_starting"]:
            note.append("selling a bench player")
        if not r["in_starts"]:
            note.append("incoming would be BENCHED")
        if abs(r["gain"]) < 0.30:
            note.append("inside model noise")
        print(f"  {r['out'] + ' -> ' + r['in']:36}{r['gain']:>+9.2f}"
              f"{r['gain_over_horizon']:>+10.2f}  {r['frees']:>+5.1f}m  {'; '.join(note)}")
        if shown >= a.top:
            break
    best = cands[0] if cands else None
    if best:
        print(f"\nBEST: {best['out']} -> {best['in']}  {best['gain']:+.2f} EP/gw "
              f"({best['gain_over_horizon']:+.2f} over {n_gw} gameweeks)")
        if best["gain"] < 0.30:
            print("  ...but that is inside the model's noise band (~0.3 EP/gw). "
                  "Doing nothing is a legitimate choice.")
        second = next((r for r in cands if r["out"] != best["out"]), None)
        if second:
            two = best["gain"] + second["gain"]
            extra = max(0, 2 - a.free) * hit_per_gw
            print(f"  two moves ({best['out']}->{best['in']} + "
                  f"{second['out']}->{second['in']}): {two:+.2f} EP/gw "
                  f"minus {extra:.2f} hit = {two - extra:+.2f} "
                  f"-> {'WORTH IT' if two - extra > best['gain'] else 'not worth the hit'}")


if __name__ == "__main__":
    main()
