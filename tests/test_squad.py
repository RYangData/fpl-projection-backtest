#!/usr/bin/env python3
"""
Squad-level regression gate — the repo's PRIMARY metric, which nothing was running.

WHY THIS FILE EXISTS
--------------------
`backtest/squad_backtest.py` is the metric that actually answers "would this change have won me
points": build a squad from pre-deadline information, carry it week to week with one transfer,
score the real XI. It is documented as the primary metric and it was in NO test file. On
2026-09-04 an unrelated change to `pick_squad.build` (a `mover_penalty` keyed with `int(p["id"])`
against a pool whose ids are player NAMES) broke it outright, and it went unnoticed for two days
because nothing ran it.

KNOW ITS RESOLUTION BEFORE QUOTING IT. Paired per-gameweek differences have sd ~10.3 points, so
the 95% CI half-width is ~3.3 pts/gw and the minimum detectable effect is ~4.7 pts/gw. It CANNOT
resolve small changes. `prec@20` in tests/test_gate.py is the sensitive metric; this one is the
relevant one. Quote both, with the asymmetry stated.

So the thresholds here are deliberately loose. This gate exists to catch a BREAK or a large
regression, not to referee a 0.5 pts/gw improvement.
"""
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))

import backtest.squad_backtest as SB          # noqa: E402
import pick_squad as P                        # noqa: E402
from tests.test_gate import SHIPPED           # noqa: E402

# Floor, not a target. Shipped configuration scored 46.82 pts/gw on 2025-26 (2026-09-06).
# Set ~8% below that: a real regression shows up, ordinary drift does not.
MIN_PTS_PER_GW = 43.0
# One transfer a week was worth +8.84 pts/gw over none. If that collapses, the transfer
# mechanism has broken even though the absolute score may still look plausible.
MIN_TRANSFER_VALUE = 4.0

PASS, FAIL = [], []


def check(cond, label):
    (PASS if cond else FAIL).append(label)
    print(f"  {'pass' if cond else 'FAIL'}  {label}")


def main():
    print("SQUAD-LEVEL GATE (build, carry, 1 transfer/gw, score the real XI)\n")

    print("the backtest must RUN at all")
    # This is the check that would have caught the 2026-09-04 break.
    per = SB.run(horizon=3, transfers_per_gw=1, cfg=dict(SHIPPED))
    check(bool(per), "squad_backtest.run() returns results")
    vals = [x[1] for x in per]
    check(len(vals) >= 30, f"it scored {len(vals)} gameweeks (expect ~38)")

    print("\npick_squad must accept BOTH pool shapes")
    # The live pool keys players by numeric element id; the squad-backtest pool uses the
    # player's NAME as its id. A change assuming one shape broke the other.
    import csv
    src = sorted((ROOT / "data").glob("bw_projections_gw*_h*.csv"),
                 key=lambda f: f.stat().st_mtime, reverse=True)
    if not src:
        print("  skip  no data/bw_projections_gw*_h*.csv (needs live FPL data: run "
              "`python3 scripts/fetch_data.py` then `python3 -m bw_model.project 4 3`)")
    else:
        pool = P.load(str(src[0]))
        check(len(P.build(pool)) == 15, "numeric-id pool builds a legal 15")
        named = [dict(p, id=p["name"]) for p in pool]
        check(len(P.build(named)) == 15, "NAME-id pool builds a legal 15")
        check(len(P.build(named, mover_penalty={named[0]["name"]: 0.75})) == 15,
              "NAME-id pool builds with a mover_penalty applied")
        check(len(P.build(pool, mover_penalty={int(pool[0]["id"]): 0.75})) == 15,
              "numeric-id pool builds with a mover_penalty applied")

    print("\nscore floor")
    mean = st.mean(vals)
    check(mean >= MIN_PTS_PER_GW,
          f"{mean:.2f} pts/gw >= floor {MIN_PTS_PER_GW} (shipped reference 46.82)")

    print("\nthe transfer mechanism must still be worth something")
    zero = [x[1] for x in SB.run(horizon=3, transfers_per_gw=0, cfg=dict(SHIPPED))]
    n = min(len(vals), len(zero))
    gain = st.mean(vals[:n]) - st.mean(zero[:n])
    check(gain >= MIN_TRANSFER_VALUE,
          f"1 transfer/gw is worth {gain:+.2f} pts/gw vs none "
          f"(>= {MIN_TRANSFER_VALUE}; reference +8.84)")

    print("\nresolution, reported so it is never quoted as if precise")
    d = [a - b for a, b in zip(vals[:n], zero[:n])]
    se = st.pstdev(d) / (len(d) ** 0.5)
    print(f"  note  paired sd {st.pstdev(d):.2f} pts, se {se:.2f}, "
          f"minimum detectable effect ~{2.80 * se:.1f} pts/gw")
    print(f"  note  this gate CANNOT referee changes smaller than that - use prec@20")

    print("\n" + "=" * 62)
    if FAIL:
        print(f"SQUAD GATE FAILED - {len(FAIL)} check(s):")
        for f in FAIL:
            print("  -", f)
        return 1
    print(f"SQUAD GATE PASSED ({len(PASS)} checks, {mean:.2f} pts/gw)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
