#!/usr/bin/env python3
"""
One command for the whole week. `python3 weekly.py --gw 4 --squad ledger`

WHY A RUNNER AND NOT A CHECKLIST
--------------------------------
The steps were being run by hand, in varying orders, and the ORDER MATTERS. Encoded here so it
cannot drift again:

  1. refresh the feed            - everything downstream is only as current as this
  2. detect played gameweeks     - NOT the event `finished` flag; it stays False until bonus is
                                   confirmed, and on 2026-09-06 that silently dropped a whole
                                   played gameweek from every P(start) calculation
  3. market scan FIRST           - read team news BEFORE any expected-points number. A squad was
                                   recommended with Ndiaye at his old club because the projection
                                   was built from a stale feed and nothing checked transfers.
  4. re-project                  - live path (bw_model/project.py)
  5. availability audit          - the ONLY check that can catch a live-projection bug, because
                                   the backtest never reads bootstrap.json
  6. transfers                    - ranked by XI-EP delta, never by the player's own EP delta
  7. render the weekly HTML
  8. remind about the ledger      - the only feedback loop the model has

Anything that fails is reported and the run continues, so one broken step never costs you the
rest of the week's analysis.
"""
import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))

API = "https://fantasy.premierleague.com/api/"
RESULTS = []


def step(n, title):
    print(f"\n{'=' * 72}\n{n}. {title}\n{'=' * 72}")


def ok(label, good=True, detail=""):
    RESULTS.append((label, good))
    print(f"  {'OK  ' if good else 'FAIL'}  {label}{('  ' + detail) if detail else ''}")


def fetch(url, dest):
    r = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    dest.write_bytes(urllib.request.urlopen(r, timeout=30).read())


def run(cmd, label):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    ok(label, p.returncode == 0)
    out = (p.stdout or "") + (p.stderr or "")
    for line in out.strip().splitlines()[-40:]:
        print("     " + line)
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int, required=True)
    ap.add_argument("--squad", default="ledger",
                    help='comma-separated web_names, or "ledger"')
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--bank", type=float, default=0.0)
    ap.add_argument("--free", type=int, default=1)
    ap.add_argument("--no-refresh", action="store_true")
    a = ap.parse_args()

    step(1, "Refresh the live feed")
    if a.no_refresh:
        ok("skipped (--no-refresh)")
    else:
        try:
            fetch(API + "bootstrap-static/", DATA / "bootstrap.json")
            fetch(API + "fixtures/", DATA / "fixtures.json")
            ok("bootstrap + fixtures")
        except Exception as exc:
            ok("bootstrap + fixtures", False, str(exc))

    step(2, "Which gameweeks have actually been played?")
    from bw_model import availability as A
    played = []
    try:
        played = A.played_gameweeks()
        boot = json.load(open(DATA / "bootstrap.json"))
        flagged = [e["id"] for e in boot["events"] if e.get("finished")]
        ok(f"played {played}", detail=f"(event `finished` flag says {flagged})")
        if len(played) > len(flagged):
            print(f"     NOTE GW{played[-1]} is played but not yet flagged finished - the fix "
                  f"for this is why it is counted at all")
        for g in played:
            p = DATA / f"gw{g}_live.json"
            if not p.exists() and not a.no_refresh:
                try:
                    fetch(API + f"event/{g}/live/", p)
                    print(f"     fetched gw{g}_live.json")
                except Exception as exc:
                    print(f"     could not fetch gw{g}_live.json: {exc}")
    except Exception as exc:
        ok("played_gameweeks", False, str(exc))

    step(3, "Market scan — team news BEFORE any expected-points number")
    run([sys.executable, "-m", "bw_model.market", "--snapshot"], "transfers / injuries / crowd")

    step(4, "Re-project")
    for hz in sorted({1, a.horizon}):
        run([sys.executable, "-m", "bw_model.project", str(a.gw), str(hz)],
            f"projection GW{a.gw} horizon {hz}")

    step(5, "Availability audit — the only check that sees the live path")
    try:
        probs = A.audit()
        ok(f"audit: {len(probs)} problem(s)", not probs)
        for p in probs:
            print("     - " + p[:160])
    except Exception as exc:
        ok("audit", False, str(exc))

    step(6, "Transfers — ranked by XI-EP delta, not player-EP delta")
    run([sys.executable, "model/transfers.py", "--gw", str(a.gw),
         "--horizon", str(a.horizon), "--bank", str(a.bank), "--free", str(a.free),
         "--squad", a.squad], "transfer ranking")

    step(7, "Render the weekly HTML")
    cmd = [sys.executable, "model/render_weekly.py", "--gw", str(a.gw)]
    if a.squad != "ledger":
        cmd += ["--squad", a.squad]
    run(cmd, "weekly-checklist.html")

    step(8, "Ledger — the only feedback loop the model has")
    prev = [g for g in played if g < a.gw]
    print(f"  record last week's result, then confirm this week's team:")
    if prev:
        print(f"     python3 model/ledger.py score   --gw {prev[-1]} --points <your score>")
    print(f"     python3 model/ledger.py confirm --gw {a.gw} --draft custom "
          f"--model-ep <projected> \\\n"
          f"         --xi \"...\" --bench \"...\" --captain <name> --vice <name>")
    print(f"     python3 model/ledger.py report")
    print(f"  --model-ep matters: without it the projected-vs-actual loop records nothing.")

    print(f"\n{'=' * 72}")
    bad = [l for l, g in RESULTS if not g]
    print(f"{len(RESULTS) - len(bad)}/{len(RESULTS)} steps OK")
    if bad:
        print("FAILED:")
        for l in bad:
            print("  -", l)
    print("\nBefore the deadline, the one thing this cannot do for you: check the Friday press\n"
          "conferences. Conditional on a player starting, the model has little idea how many\n"
          "points he scores - availability is where the edge is.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
