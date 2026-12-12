#!/usr/bin/env python3
"""
Tests for bw_model/market.py — the weekly transfer / injury / crowd scan.

These matter more than usual because market.py is the ONLY part of the system that reads
team news, and the backtest can never exercise it. Every check here corresponds to a way the
scan could go quietly wrong and report "nothing to see".
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bw_model import availability as A   # noqa: E402
from bw_model import control as C   # noqa: E402
from bw_model import market as M   # noqa: E402

PASS, FAIL = [], []


def check(cond, label):
    (PASS if cond else FAIL).append(label)
    print(f"  {'pass' if cond else 'FAIL'}  {label}")


def missing_season_state():
    """What in-season state is absent, or None if the checks can run.

    These checks read the live FPL bootstrap plus per-gameweek live files
    (data/gw<N>_live.json) that the weekly scan saves during a season, and some
    assertions name players from the 2026-27 season. A fresh clone has none of
    that, so the test skips instead of failing.
    """
    if not (M.DATA / "bootstrap.json").exists():
        return "data/bootstrap.json (run: python3 scripts/fetch_data.py)"
    if not any(M.DATA.glob("gw*_live.json")):
        return "data/gw<N>_live.json files saved by the weekly scan during a season"
    return None


def main():
    missing = missing_season_state()
    if missing:
        print(f"SKIP - test_market.py needs in-season roster state that is not present: {missing}")
        return 0
    boot = M.load_boot()

    print("\nthe club-name vocabularies must agree")
    # THE BUG THIS GUARDS. History records "Ipswich", bootstrap records "Ipswich Town", so
    # every Ipswich player was reported as having transferred - 83 moves instead of 67.
    # A club rename in a future season would do the same thing silently.
    unexplained = M.audit_club_vocab(boot)
    check(unexplained == [],
          f"every history club maps to a current club or a known departure "
          f"(unexplained: {unexplained})")
    check(M.norm_club("Ipswich") == "Ipswich Town", "the known alias resolves")
    check(M.norm_club("Man City") == "Man City", "and a normal name is untouched")

    print("\nthe club-change join must actually join")
    # Three separate bugs in this repo have been a join keyed on the wrong club vocabulary,
    # each silently yielding zero overlap. club_changes RAISES rather than reporting no moves.
    moved, matched = M.club_changes(boot)
    check(matched > 0.25 * len(boot["elements"]),
          f"{matched} of {len(boot['elements'])} players matched a history record")
    check(all(r["from"] != r["to"] for r in moved),
          "no player is reported as having moved to the club he was already at")
    check(all(r["own"] >= moved[i + 1]["own"] for i, r in enumerate(moved[:-1])),
          "moves are ordered by ownership, so the expensive mistakes come first")

    print("\nthe crowd scan must be able to see a player's OWN owners leaving")
    # Bug caught on first run: `your_dropped` filtered the GLOBAL top-15 by squad membership,
    # so it was empty for almost any real squad. It must be computed over every player.
    c = M.crowd(boot)
    check(len(c["all"]) == len(boot["elements"]),
          f"the full table covers every player ({len(c['all'])})")
    top = c["dropped"][0]
    check(top["out"] >= c["dropped"][-1]["out"], "raw drops are sorted descending")
    check(all(r["own"] >= 0.5 for r in c["dropped_by_share"]),
          "the share ranking excludes near-unowned players, where the ratio is meaningless")
    # a squad view must find its own players wherever they rank globally
    squad = [boot["elements"][0]["web_name"], boot["elements"][1]["web_name"]]
    d = M.intel(boot, squad=squad)
    check(len(d["your_dropped"]) >= 1,
          "a squad view returns rows even when nobody is in the global top 15")

    print("\nflags must be surfaced, and ordered worst-first")
    fl = M.flagged(boot)
    check(all(r["status"] != "a" or r["news"] for r in fl),
          "every flagged row is genuinely not-fully-available")
    rank = {"u": 0, "n": 1, "s": 2, "i": 3, "d": 4, "a": 5}
    check(all(rank[fl[i]["status"]] <= rank[fl[i + 1]["status"]] for i in range(len(fl) - 1)),
          "hard-out players are listed before doubtful ones")
    hard = [r for r in fl if r["status"] in ("u", "n", "s")]
    check(all(r["chance"] in (None, 0) for r in hard),
          "a hard-out player never carries a positive chance of playing")

    print("\nnew registrations must be distinguishable from benched players")
    # This is what keeps a fresh signing off the zero-minute cap. See
    # control.NEWCOMER_CURRENT_SEASON_K.
    new = M.new_to_the_game(boot)
    check(len(new) > 0, f"{len(new)} players registered after GW1 were detected")
    names = {r["name"] for r in new}
    check("Barcola" in names,
          "Barcola, who joined Liverpool mid-season, is detected as newly registered")

    print("\nthe snapshot diff must be safe on a cold start and correct on a warm one")
    with tempfile.TemporaryDirectory() as td:
        real = M.SNAPS
        try:
            M.SNAPS = Path(td) / "snaps"
            cold = M.since_last_week(boot)
            check(cold["snapshot_date"] is None and cold["moves"] == [],
                  "with no prior snapshot it reports nothing rather than erroring")
            # write a doctored snapshot: move one player and injure another
            snap = M.roster_snapshot(boot)
            ids = list(snap)
            snap[ids[0]] = dict(snap[ids[0]], team="ZZZ")
            snap[ids[1]] = dict(snap[ids[1]], status="a")
            boot_ids = {str(e["id"]): e for e in boot["elements"]}
            boot_ids[ids[1]]["status"] = "i"        # simulate a new injury
            M.SNAPS.mkdir(parents=True)
            (M.SNAPS / "2000-01-01.json").write_text(json.dumps(snap))
            warm = M.since_last_week(boot, before="2999-12-31")
            check(any(r["from"] == "ZZZ" for r in warm["moves"]),
                  "a club change against the snapshot is detected")
            check(any(r["name"] == snap[ids[1]]["name"] for r in warm["new_flags"]),
                  "a newly flagged player is detected")
            boot_ids[ids[1]]["status"] = "a"        # undo
        finally:
            M.SNAPS = real

    print("\nplayed gameweeks must not depend on the `finished` flag")
    # Bug 2026-09-06: all ten GW3 fixtures were played but the event flag was still False, so
    # P(start) blends, the zero-minute cap and start runs were all a week stale.
    import json as _json
    fixtures = _json.load(open(ROOT / "data" / "fixtures.json"))
    pg = A.played_gameweeks(boot, fixtures)
    flagged_only = [e["id"] for e in boot["events"] if e.get("finished")]
    check(len(pg) >= len(flagged_only),
          f"played_gameweeks {pg} is never behind the finished flag {flagged_only}")
    for gw in pg:
        g = [f for f in fixtures if f.get("event") == gw]
        check(all(f.get("finished") or f.get("finished_provisional") for f in g),
              f"every fixture in GW{gw} really has been played")
    partial = [gw for gw in {f.get("event") for f in fixtures if f.get("event")}
               if gw not in pg
               and any(f.get("finished") or f.get("finished_provisional")
                       for f in fixtures if f.get("event") == gw)]
    check(not partial,
          f"a partially-played gameweek is never counted as played (offenders: {partial})")

    print("\nconsecutive-start runs and the unsettled-mover rule")
    # User request 2026-09-04: de-prioritise transfers without 3 starts in a row.
    runs, reg = M.start_runs(boot)
    check(all(v >= 0 for v in runs.values()), "every run is non-negative")
    check(all(runs[k] <= reg[k] for k in runs),
          "a run can never exceed the gameweeks the player was registered for")
    # `registered` must count EVERY registered gameweek, not stop where the run broke.
    # First version stopped at the break, so Senesi (played GW1, benched GW2) reported
    # registered=1 when he was registered for both.
    # MUST use played_gameweeks, not the event `finished` flag - FPL leaves `finished` False
    # until bonus is confirmed. These two assertions failed on 2026-09-06 precisely because
    # the test still counted `finished` (2) while the code correctly saw 3 played gameweeks.
    played = len(A.played_gameweeks(boot))
    check(max(reg.values()) == played,
          f"the most-registered player is registered for all {played} played gameweeks "
          f"(got {max(reg.values())})")
    someone_broken = [k for k in runs if runs[k] == 0 and reg[k] >= 2]
    check(bool(someone_broken),
          "a player registered for 2+ gameweeks with a broken run is counted correctly")

    uns, required = M.unsettled_movers(boot)
    moved, _ = M.club_changes(boot)
    check(all(runs.get(r["id"], 0) < required for r in uns.values()),
          "every flagged mover genuinely falls short of the required run")
    settled = [r for r in moved if runs.get(r["id"], 0) >= required]
    check(all(r["id"] not in uns for r in settled),
          "a mover who HAS the required run is not flagged")
    # the cap switch must behave, because uncapped is degenerate early in a season
    capped, req_capped = M.unsettled_movers(boot, min_run=3)
    check(req_capped == 3 if not C.MOVER_CAP_RUN_TO_PLAYED
          else req_capped == min(3, played),
          f"the run requirement respects MOVER_CAP_RUN_TO_PLAYED "
          f"(={C.MOVER_CAP_RUN_TO_PLAYED}, required {req_capped}, played {played})")
    if required > played:
        check(len(uns) == len(moved),
              f"with an unreachable requirement ({required} > {played} played) EVERY mover "
              f"is flagged - the rule becomes 'own no recent transfers'")
    else:
        check(len(uns) < len(moved),
              f"with {played} gameweeks played a run of {required} is reachable, so the rule "
              f"now DISCRIMINATES: {len(uns)} of {len(moved)} movers flagged, not all of them")

    print("\nintel() must not throw on the live feed")
    d = M.intel(boot)
    for k in ("moved_club", "new_to_game", "week_diff", "flagged", "crowd", "gw"):
        check(k in d, f"intel() returns {k}")

    print("\n" + "=" * 60)
    if FAIL:
        print(f"FAILED {len(FAIL)} check(s):")
        for f in FAIL:
            print("  -", f)
        return 1
    print(f"ALL {len(PASS)} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
