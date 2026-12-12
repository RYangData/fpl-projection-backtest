#!/usr/bin/env python3
"""
Chip planner — the single largest unmodelled part of the game.

Nothing in bw_model/ or pick_squad.py knows chips exist, yet there are EIGHT of them and an
unused first-half chip is simply lost at GW19. This scans the live fixture list for the
double and blank gameweeks that make chips worth playing, and warns as the deadline nears.

Measured chip values (2025-26 data, see decisions/2026-08-22-official-rules-audit.md):
    Triple Captain  ~3.6 pts in a plain gameweek, 8-12 well timed
    Bench Boost     ~6.7 pts in a plain gameweek, 12-20 on a double with all 4 starting
Both roughly DOUBLE in a double gameweek, which is the entire argument for waiting.

Usage: python3 model/chip_watch.py [--gw N]
"""
import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Measured single-gameweek values; a double roughly doubles them.
CHIP_VALUE_PLAIN = {"3xc": 3.6, "bboost": 6.7}
NICE = {"wildcard": "Wildcard", "freehit": "Free Hit",
        "bboost": "Bench Boost", "3xc": "Triple Captain"}


def load():
    return (json.load(open(DATA / "bootstrap.json")),
            json.load(open(DATA / "fixtures.json")))


def scan_fixtures(boot, fixtures):
    """-> {gw: {"doubles": [...], "blanks": [...], "n": int}} over all scheduled gameweeks."""
    sn = {t["id"]: t["short_name"] for t in boot["teams"]}
    per = collections.defaultdict(collections.Counter)
    for x in fixtures:
        e = x.get("event")
        if not e:
            continue
        per[e][sn[x["team_h"]]] += 1
        per[e][sn[x["team_a"]]] += 1
    out = {}
    for gw, cnt in per.items():
        out[gw] = {
            "doubles": sorted(t for t, c in cnt.items() if c > 1),
            "blanks": sorted(t for t in sn.values() if cnt[t] == 0),
            "n": sum(cnt.values()) // 2,
        }
    return out


def chip_windows(boot):
    """-> [(name, start, stop)] for every chip instance."""
    return [(c["name"], c.get("start_event"), c.get("stop_event"))
            for c in boot.get("chips", [])]


def current_gw(boot):
    for e in boot["events"]:
        if e.get("is_next") or e.get("is_current"):
            return e["id"]
    return 1


def report(gw=None):
    boot, fixtures = load()
    gw = gw or current_gw(boot)
    sched = scan_fixtures(boot, fixtures)
    windows = chip_windows(boot)

    print(f"CHIP WATCH — currently at GW{gw}\n")

    # --- what is available now
    avail = sorted({n for n, s, e in windows if s <= gw <= e})
    print(f"available this gameweek: {', '.join(NICE.get(a, a) for a in avail) or 'none'}")

    # --- use-it-or-lose-it warnings
    print("\nchip windows and expiry:")
    for name, s, e in sorted(windows, key=lambda w: (w[1], w[0])):
        if e < gw:
            state = "EXPIRED"
        elif s > gw:
            state = f"opens GW{s}"
        else:
            left = e - gw
            state = f"ACTIVE, {left} gameweeks left" + ("  <-- URGENT" if left <= 3 else "")
        print(f"   {NICE.get(name, name):15} GW{s:>2}-{e:<2}  {state}")

    # --- doubles / blanks, which is what makes a chip worth playing
    fut = {g: v for g, v in sched.items() if g >= gw}
    dgw = {g: v for g, v in fut.items() if v["doubles"]}
    bgw = {g: v for g, v in fut.items() if v["blanks"]}
    print("\ndouble gameweeks scheduled from here on:")
    if dgw:
        for g in sorted(dgw):
            print(f"   GW{g}: {', '.join(dgw[g]['doubles'])}")
    else:
        print("   NONE yet. Doubles appear once cup rounds are drawn and fixtures are")
        print("   postponed - typically from around GW18. This is the argument for holding,")
        print("   balanced against losing the first-half chips at GW19.")
    print("\nblank gameweeks scheduled from here on:")
    if bgw:
        for g in sorted(bgw):
            print(f"   GW{g}: {len(bgw[g]['blanks'])} teams without a fixture")
    else:
        print("   NONE yet.")

    # --- the verdict for THIS gameweek
    this = sched.get(gw, {"doubles": [], "blanks": [], "n": 0})
    print(f"\nGW{gw}: {this['n']} fixtures, doubles={this['doubles'] or 'none'}, "
          f"blanks={this['blanks'] or 'none'}")
    if this["doubles"]:
        print("VERDICT: there IS a double here - Bench Boost and Triple Captain are worth")
        print("         roughly double their normal value. Worth serious consideration.")
    else:
        print("VERDICT: plain single gameweek. Firing a chip now returns about:")
        for k, v in CHIP_VALUE_PLAIN.items():
            print(f"           {NICE[k]:15} ~{v:.1f} pts  (vs ~{v*2:.0f} on a double)")
        print("         HOLD. Spending one now burns the upside for a below-average return.")

    # --- the honest caveat
    first_half = [(n, e) for n, s, e in windows if e <= 19 and s <= gw <= e]
    if first_half and min(e for _, e in first_half) - gw <= 6:
        print(f"\n!! {min(e for _, e in first_half) - gw} gameweeks until the first-half chips")
        print("   expire. At that point an unused one is worth ZERO, so a plain-gameweek")
        print("   play stops being wasteful and becomes the correct move.")
    return sched


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int, default=None)
    report(ap.parse_args().gw)
