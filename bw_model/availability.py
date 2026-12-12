"""
Availability pipeline — injury, rotation and market signals, in one place.

WHY THIS MODULE EXISTS
----------------------
Availability is the ONE thing this model is demonstrably good at: 61% of player-gameweeks are
zero minutes, and the fitted P(start) logistic is the single most load-bearing component
(removing it costs 0.39 prec@20, more than anything else). Yet the checks that surround it -
reading the injury flag, spotting rotation, reading the transfer market - were being done ad hoc
each week in throwaway scripts. This module makes them part of the pipeline so every future
gameweek benefits.

FOUR BUGS IN THIS AREA HAVE ALREADY SHIPPED, all invisible to the backtest because the
walk-forward harness never reads bootstrap.json:

  1. `starts / 38` as P(start)          - 22.6% of top-20 picks played ZERO minutes
  2. end-of-season rotation             - Saliba/Rice/Raya read as 52% likely to start
  3. the season-rate floor OVERRODE the injury flag - Anderson at "75% chance" still
                                          reported P(start) 0.876 (fixed 2026-08-26)
  4. season-to-date rates unshrunk      - Thiago's -3 bps from one match gave a NEGATIVE
                                          bonus estimate (fixed 2026-08-25)

So the assertions in `audit()` are not decoration. Each one corresponds to a real defect.

Usage:
    python3 -m bw_model.availability            # full report on the live squad file
    python3 -m bw_model.availability --squad ledger   # audit YOUR squad from the ledger
"""
import json
from pathlib import Path

from . import control as C

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

STATUS = {
    "a": "available", "d": "DOUBTFUL", "i": "INJURED",
    "s": "SUSPENDED", "u": "UNAVAILABLE", "n": "NOT IN SQUAD",
}
# A status that means "will not play at all", regardless of any chance figure.
HARD_OUT = ("u", "n", "s")


def load_boot():
    return json.load(open(DATA / "bootstrap.json"))


def index_by_web_name(boot):
    """web_name -> element. First occurrence wins.

    CAUTION: web_name is NOT unique. There are two Hendersons (Jordan at Sunderland, Dean at
    Crystal Palace) and this bit the audit immediately - it flagged Dean (100% fit) using
    Jordan's 75% doubt. Use `index_by_name_team` whenever a team code is available.
    """
    idx = {}
    for e in boot["elements"]:
        idx.setdefault(e["web_name"], e)
    return idx


def index_by_name_team(boot):
    """(web_name, team_short_name) -> element. Unique, unlike web_name alone."""
    short = {t["id"]: t["short_name"] for t in boot["teams"]}
    return {(e["web_name"], short[e["team"]]): e for e in boot["elements"]}


def availability(el):
    """-> dict describing what the API says about one player's availability.

    `chance` is None when FPL has published no doubt, which is NOT the same as 100% - it means
    "no news". Treating None as 1.0 is correct, but the distinction matters when reporting.
    """
    st = el["status"]
    ch = el.get("chance_of_playing_next_round")
    return {
        "status": st,
        "label": STATUS.get(st, st),
        "chance": ch,
        "multiplier": 0.0 if st in HARD_OUT else (1.0 if ch is None else ch / 100.0),
        "news": (el.get("news") or "").strip(),
        "flagged": st != "a",
    }


def market_signal(el, total_players):
    """Net transfers as a share of the player's OWN owners.

    Raw net transfers are useless for comparison: -110k out of 630k owners is a stampede,
    -110k out of 4m is noise. Normalising by ownership is the honest read, and it is how the
    Anderson knock was corroborated (-17.4% of his owners left in one gameweek).
    """
    owners = float(el["selected_by_percent"]) / 100.0 * total_players
    net = el.get("transfers_in_event", 0) - el.get("transfers_out_event", 0)
    pct = (net / owners * 100.0) if owners > 0 else 0.0
    return {
        "owners": owners,
        "net": net,
        "pct_of_owners": pct,
        # thresholds are judgement, not fitted - they flag for human attention only
        "verdict": ("MASS EXIT" if pct < -25 else "notable outflow" if pct < -12
                    else "inflow" if pct > 12 else "quiet"),
    }


def rotation_signal(el, live_stats=None):
    """Did he actually start and finish last gameweek?

    Availability is not the same as starting: Enzo was 'available' in GW1 and came off the
    bench for 25 minutes. This reads the realised minutes rather than the flag.
    """
    if not live_stats:
        return {"read": "no live data", "minutes": None, "started": None}
    m = live_stats.get("minutes", 0)
    started = bool(live_stats.get("starts", 0))
    if m == 0:
        read = "DID NOT PLAY"
    elif started and m >= 85:
        read = "started, full 90"
    elif started and m >= 60:
        read = f"started, subbed {m}'"
    elif started:
        read = f"started, off early ({m}')"
    else:
        read = f"BENCH cameo ({m}')"
    return {"read": read, "minutes": m, "started": started}


def load_live(gw):
    p = DATA / f"gw{gw}_live.json"
    if not p.exists():
        return {}
    return {e["id"]: e["stats"] for e in json.load(open(p))["elements"]}


def played_gameweeks(boot=None, fixtures=None):
    """Gameweeks whose fixtures have ALL been played, newest last.

    Do NOT use the event-level `finished` flag for this. FPL leaves `finished` False until
    bonus points are confirmed, which can be a day or more after the last whistle. Found
    2026-09-06: all ten GW3 fixtures had been played, yet `finished` was still False, so
    every code path counting finished events silently dropped a whole gameweek of evidence -
    P(start) blends, the zero-minute cap, and consecutive-start runs were all a week stale
    and Victor Munoz read as a 1-game starter when he had started two.

    A fixture counts as played when `finished` OR `finished_provisional` is set: the scores
    are in, only the bonus is pending, and nothing here depends on bonus.
    """
    boot = boot or load_boot()
    if fixtures is None:
        fixtures = json.load(open(DATA / "fixtures.json"))
    by = {}
    for f in fixtures:
        ev = f.get("event")
        if ev is None:
            continue
        by.setdefault(ev, []).append(bool(f.get("finished") or f.get("finished_provisional")))
    return sorted(gw for gw, flags in by.items() if flags and all(flags))


def audit(boot=None):
    """Assert the invariants that four shipped bugs violated. -> list of problem strings.

    Empty list means clean. This is cheap enough to run every week and it is the only check
    that can catch a live-projection bug, because the backtest never touches bootstrap.json.
    """
    boot = boot or load_boot()
    problems = []

    # (1) the injury flag must actually reduce P(start). Bug 3 above.
    from . import core, history as H
    ph = H.load_player_history()
    axis = core.build_axis("24-25", "25-26")
    nailed = {f"25-26-GW{g:02d}": {"mins": 90, "starts": 1} for g in range(1, 39)}
    clean, _ = core.p_start_fitted(nailed, axis, "25-26", 38, status="a", chance=None)
    doubt, _ = core.p_start_fitted(nailed, axis, "25-26", 38, status="d", chance=75)
    if not doubt < clean * 0.9:
        problems.append(f"injury flag not reducing P(start): 75% doubt gives {doubt:.3f} "
                        f"vs {clean:.3f} clean")
    for st in HARD_OUT:
        p, _ = core.p_start_fitted(nailed, axis, "25-26", 38, status=st)
        if p != 0.0:
            problems.append(f"status '{st}' should force P(start)=0, got {p:.3f}")

    # (2) season-to-date shrinkage must be on. Bug 4 above.
    if not getattr(C, "SEASON_TO_DATE_K", 0) > 0:
        problems.append("SEASON_TO_DATE_K missing or zero - one-match samples will be "
                        "treated as real rates")

    # (2b) mixed fixture counts in a horizon file. Harmless today (no doubles/blanks are
    # scheduled yet) but from ~GW18 a 2-fixture player will be compared against a 3-fixture
    # player on TOTAL EP. That is correct for squad planning, but any code that reads `ep` as
    # per-game quality would be wrong. Flag it so the distortion is never silent.
    import csv as _csv
    for f in sorted(DATA.glob("bw_projections_gw*_h*.csv"),
                    key=lambda x: x.stat().st_mtime, reverse=True):
        counts = {int(r["n_gw"]) for r in _csv.DictReader(open(f))}
        if len(counts) > 1:
            problems.append(f"{f.name}: MIXED fixture counts {sorted(counts)} - `ep` is a TOTAL "
                            f"over differing numbers of games. Correct for planning, wrong if "
                            f"read as per-game quality (doubles/blanks have arrived).")
        break

    # (3) no flagged player should carry a high P(start) in the shipped projections.
    # team-aware lookup: web_name alone is ambiguous (two Hendersons)
    idx_t = index_by_name_team(boot)
    import csv
    files = sorted(DATA.glob("bw_projections_gw*_h*.csv"),
                   key=lambda f: f.stat().st_mtime, reverse=True)
    for f in files:
        for r in csv.DictReader(open(f)):
            el = idx_t.get((r["name"], r["team"]))
            if not el:
                continue
            av = availability(el)
            sp = float(r["start_prob"])
            if av["status"] in HARD_OUT and sp > 0:
                problems.append(f"{f.name}: {r['name']} is {av['label']} but P(start)={sp:.2f}")
            elif av["chance"] is not None and sp > av["chance"] / 100.0 + 0.05:
                problems.append(f"{f.name}: {r['name']} at {av['chance']}% chance but "
                                f"P(start)={sp:.2f}")
        break        # one file is enough to catch a systematic fault

    # (4) THE CONVERSE of (3), and nothing was checking it. A fit player who has started
    # every gameweek so far must not read as a fringe player. Bug 2026-09-03: the newcomer
    # prior was price-only, so 89 of 171 fit players with 60+ minutes in BOTH GW1 and GW2
    # read P(start) < 0.70, most pinned at the 0.129 bottom price bracket despite 90/90.
    # Neither the backtest (no newcomer path) nor check (3) (only looks downward) could see
    # it. Threshold 0.60 is deliberately loose: the measured rate is 0.857 and real rotation
    # exists, so this fires only on a systematic blindness, not on a debatable single player.
    finished = [e["id"] for e in boot["events"] if e.get("finished")]
    if len(finished) >= 2:
        recent = [load_live(g) for g in finished[-2:]]
        nailed = {pid for pid in recent[0]
                  if all((lv.get(pid) or {}).get("minutes", 0) >= 60 for lv in recent)}
        for f in files:
            under = []
            for r in csv.DictReader(open(f)):
                el = idx_t.get((r["name"], r["team"]))
                if not el or el["id"] not in nailed:
                    continue
                if availability(el)["status"] not in HARD_OUT and float(r["start_prob"]) < 0.60:
                    under.append(f"{r['name']} {float(r['start_prob']):.2f}")
            if len(under) > 0.10 * max(len(nailed), 1):
                problems.append(
                    f"{f.name}: {len(under)}/{len(nailed)} players who started both of the "
                    f"last two gameweeks read P(start) < 0.60 - e.g. {', '.join(under[:5])}")
            break
    return problems


def report(squad=None, gw=None):
    """Print the weekly availability report. `squad` is a list of web_names, or None for all."""
    boot = load_boot()
    idx = index_by_web_name(boot)
    total = boot.get("total_players", 1)
    nxt = next((e for e in boot["events"] if e.get("is_next")), None)
    cur = next((e for e in boot["events"] if e.get("is_current")), None)
    gw = gw or (cur["id"] if cur else 1)
    live = load_live(gw)

    names = squad or [e["web_name"] for e in boot["elements"]
                      if float(e["selected_by_percent"]) > 5.0]
    if nxt:
        print(f"GW{nxt['id']} deadline {nxt['deadline_time']}\n")

    print("=== AVAILABILITY ===")
    print(f"{'player':16}{'status':13}{'chance':>7}{'mult':>6}  news")
    flagged = []
    for n in names:
        el = idx.get(n)
        if not el:
            print(f"{n:16}** not found in the API **")
            continue
        av = availability(el)
        if av["flagged"]:
            flagged.append((n, av))
        ch = "-" if av["chance"] is None else f"{av['chance']}%"
        print(f"{n:16}{av['label']:13}{ch:>7}{av['multiplier']:>6.2f}  {av['news'][:40]}")

    print(f"\n=== ROTATION (realised GW{gw} minutes) ===")
    for n in names:
        el = idx.get(n)
        if not el:
            continue
        rot = rotation_signal(el, live.get(el["id"]))
        print(f"{n:16}{rot['read']}")

    print("\n=== MARKET (net transfers as % of the player's OWN owners) ===")
    sig = []
    for n in names:
        el = idx.get(n)
        if el:
            sig.append((n, market_signal(el, total)))
    for n, m in sorted(sig, key=lambda kv: kv[1]["pct_of_owners"]):
        if m["verdict"] != "quiet":
            print(f"{n:16}{m['net']:>+9,}  {m['pct_of_owners']:>+6.1f}% of owners  {m['verdict']}")

    print("\n=== PIPELINE AUDIT ===")
    problems = audit(boot)
    if problems:
        print(f"{len(problems)} PROBLEM(S):")
        for p in problems:
            print(f"  - {p}")
    else:
        print("  clean - injury flags reduce P(start), hard-outs are zeroed, "
              "season-to-date rates are shrunk")
    return flagged, problems


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--squad", default=None,
                    help="'ledger' to audit your recorded squad, or a comma-separated list")
    ap.add_argument("--gw", type=int, default=None)
    a = ap.parse_args()
    sq = None
    if a.squad == "ledger":
        d = json.loads((ROOT / "ledger" / "season.json").read_text())
        last = d["entries"][-1]["squad"]
        sq = [p["name"] for p in last["xi"]] + [p["name"] for p in last["bench"]]
    elif a.squad:
        sq = [s.strip() for s in a.squad.split(",")]
    report(sq, a.gw)
