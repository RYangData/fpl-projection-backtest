"""
Weekly market intelligence — transfers, injuries, and what the crowd is dropping.

The three things the projection model structurally cannot tell you:

  1. WHO MOVED CLUB. A projection is built from a player's history, and that history was
     accumulated at his OLD club against his OLD team-mates. Iliman Ndiaye moved Everton ->
     Man City over the summer and the GW3 wildcard squad still listed him as EVE, because it
     was built from a bootstrap fetched before the move landed in the feed.
  2. WHO IS HURT. `status` and `news` live only in bootstrap.json, which the backtest never
     reads, so no amount of backtesting can catch a stale injury flag.
  3. WHAT THE CROWD IS DOING. `transfers_out_event` is the single best early-warning signal
     available: 200k managers dropping a player usually know something about a press
     conference that the model does not.

Everything here reads live data and nothing here is a projection. It is deliberately
separate from project.py so a bad week of team news cannot silently corrupt the maths.

Usage:
    python3 -m bw_model.market                 # print the weekly intel
    python3 -m bw_model.market --snapshot      # print, then record today's roster
"""
import collections
import csv
import datetime
import json
from pathlib import Path

from . import availability as A
from . import control as C
from . import history as H

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SNAPS = DATA / "roster_snapshots"

# status codes -> readable, matching availability.py's vocabulary
STATUS = {"a": "available", "d": "doubtful", "i": "injured",
          "s": "suspended", "u": "unavailable", "n": "on loan / not in squad"}


def load_boot():
    return json.load(open(DATA / "bootstrap.json"))


# ------------------------------------------------------------------ snapshots
def roster_snapshot(boot):
    """The state worth diffing next week: club, price, availability."""
    sn = {t["id"]: t["short_name"] for t in boot["teams"]}
    return {str(e["id"]): {"team": sn[e["team"]], "price": e["now_cost"] / 10.0,
                           "status": e["status"], "name": e["web_name"]}
            for e in boot["elements"]}


def save_snapshot(boot, when=None):
    """Record today's roster so next week can diff against it."""
    SNAPS.mkdir(parents=True, exist_ok=True)
    day = when or datetime.date.today().isoformat()
    path = SNAPS / f"{day}.json"
    path.write_text(json.dumps(roster_snapshot(boot), indent=1))
    return path


def load_prev_snapshot(before=None):
    """-> (date, snapshot) for the most recent snapshot strictly before `before`."""
    if not SNAPS.exists():
        return None, {}
    day = before or datetime.date.today().isoformat()
    files = sorted(p for p in SNAPS.glob("*.json") if p.stem < day)
    if not files:
        return None, {}
    return files[-1].stem, json.loads(files[-1].read_text())


# --------------------------------------------------- club changes (two sources)
def last_history_team(phist=None):
    """-> {player full name: last club seen in the history files}.

    History records the FULL club name ("Man City"), which matches bootstrap's `name`, NOT
    its `short_name`. Joining on the wrong one silently yields zero overlap - that exact bug
    has shipped three times in this repo (TEAM_NUDGE, the DC grid, team form), so
    `club_changes` asserts the overlap rather than trusting it.
    """
    out = {}
    for season in ("2024-25", "2025-26"):
        path = DATA / "history" / f"{season}_gw.csv"
        if not path.exists():
            continue
        for r in csv.DictReader(open(path)):
            gw = r.get("GW") or r.get("round")
            if not (gw or "").strip().isdigit():
                continue
            if r.get("team"):
                out[r["name"]] = r["team"]          # chronological, so last wins
    return out


# The history files and bootstrap disagree on exactly one club name. Left as an explicit map
# rather than fuzzy matching, because a fuzzy match here would happily equate "Man City" and
# "Man Utd". `audit_club_vocab` below re-derives the mismatch list so a future rename shows up
# as an unexplained name instead of a phantom transfer.
CLUB_ALIASES = {"Ipswich": "Ipswich Town"}
# Genuinely left the division after 2024-25 / arrived for 2026-27. Not name variants.
KNOWN_ABSENT = {"Burnley", "Leicester", "Southampton", "West Ham", "Wolves"}


def norm_club(name):
    return CLUB_ALIASES.get(name, name)


def audit_club_vocab(boot):
    """-> list of history club names that match no current club and are not known departures.

    Any entry here means every player at that club will be reported as having transferred.
    """
    hist = {norm_club(t) for t in last_history_team().values() if t}
    cur = {t["name"] for t in boot["teams"]}
    return sorted(hist - cur - KNOWN_ABSENT)


def club_changes(boot, phist=None):
    """Players whose CURRENT club differs from the last club in their history.

    This catches the summer window, which is what matters early in a season. In-season moves
    are caught by `since_last_week` below, which needs a snapshot to compare against.
    """
    phist = phist if phist is not None else H.load_player_history()
    hist_team = last_history_team()
    full = {t["id"]: t["name"] for t in boot["teams"]}
    sn = {t["id"]: t["short_name"] for t in boot["teams"]}
    unexplained = audit_club_vocab(boot)
    if unexplained:
        raise ValueError(
            f"club vocabulary drift: history clubs {unexplained} match no current club and "
            f"are not in KNOWN_ABSENT. Every player at those clubs would be reported as "
            f"transferred. Add an alias to CLUB_ALIASES or a name to KNOWN_ABSENT.")
    moved, matched = [], 0
    for e in boot["elements"]:
        name = f"{e['first_name']} {e['second_name']}".strip()
        was = hist_team.get(name)
        if was is None:
            continue
        matched += 1
        was = norm_club(was)
        if was != full[e["team"]]:
            moved.append({"name": e["web_name"], "id": e["id"],
                          "from": was, "to": full[e["team"]], "to_short": sn[e["team"]],
                          "price": e["now_cost"] / 10.0,
                          "own": float(e["selected_by_percent"]),
                          "status": e["status"], "minutes": e["minutes"]})
    # THE JOIN GUARD. If the name or club vocabularies drift, `matched` collapses and every
    # player silently looks like he never moved. Fail loudly instead.
    if matched < 0.25 * len(boot["elements"]):
        raise ValueError(
            f"club_changes join looks broken: only {matched} of {len(boot['elements'])} "
            f"players matched a history record. Check the name/team vocabularies.")
    return sorted(moved, key=lambda r: -r["own"]), matched


def new_to_the_game(boot):
    """Players registered AFTER the season started - i.e. absent from an earlier gameweek's
    element list. This is the signal that keeps a fresh signing from being read as a
    benchwarmer; see control.NEWCOMER_CURRENT_SEASON_K."""
    finished = A.played_gameweeks(boot)
    if not finished:
        return []
    first = A.load_live(finished[0])
    if not first:
        return []
    sn = {t["id"]: t["short_name"] for t in boot["teams"]}
    latest = A.load_live(finished[-1]) if len(finished) > 1 else first
    out = [{"name": e["web_name"], "team": sn[e["team"]], "price": e["now_cost"] / 10.0,
            "own": float(e["selected_by_percent"]), "minutes": e["minutes"],
            "status": e["status"],
            "in_latest_gw": e["id"] in latest}
           for e in boot["elements"] if e["id"] not in first]
    return sorted(out, key=lambda r: -r["price"])


def since_last_week(boot, before=None):
    """Diff against the most recent roster snapshot -> in-season club moves, new injuries,
    and recoveries. Returns empty lists (not an error) the first time it runs."""
    day, prev = load_prev_snapshot(before)
    if not prev:
        return {"snapshot_date": None, "moves": [], "new_flags": [], "recovered": []}
    cur = roster_snapshot(boot)
    moves, new_flags, recovered = [], [], []
    for pid, now in cur.items():
        was = prev.get(pid)
        if not was:
            continue
        if was["team"] != now["team"]:
            moves.append({"name": now["name"], "from": was["team"], "to": now["team"],
                          "price": now["price"]})
        if was["status"] == "a" and now["status"] != "a":
            new_flags.append({"name": now["name"], "team": now["team"],
                              "status": now["status"]})
        elif was["status"] != "a" and now["status"] == "a":
            recovered.append({"name": now["name"], "team": now["team"]})
    return {"snapshot_date": day, "moves": moves,
            "new_flags": new_flags, "recovered": recovered}


# -------------------------------------------------------------------- injuries
def flagged(boot, min_own=0.0):
    """Every player who is not fully available, worst first."""
    sn = {t["id"]: t["short_name"] for t in boot["teams"]}
    out = []
    for e in boot["elements"]:
        if e["status"] == "a" and not (e.get("news") or "").strip():
            continue
        own = float(e["selected_by_percent"])
        if own < min_own:
            continue
        out.append({"name": e["web_name"], "team": sn[e["team"]],
                    "pos": {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}[e["element_type"]],
                    "price": e["now_cost"] / 10.0, "own": own,
                    "status": e["status"], "label": STATUS.get(e["status"], e["status"]),
                    "chance": e.get("chance_of_playing_next_round"),
                    "news": (e.get("news") or "").strip()})
    # order: hard out first, then by ownership - the expensive mistakes are the popular ones
    rank = {"u": 0, "n": 1, "s": 2, "i": 3, "d": 4, "a": 5}
    return sorted(out, key=lambda r: (rank.get(r["status"], 9), -r["own"]))


# ---------------------------------------------------------------- crowd moves
def crowd(boot, n=15):
    """Most dropped and most bought THIS gameweek, by raw count and as a share of owners.

    Raw count is what the sites publish, but it just tracks popularity. The share of a
    player's OWN owners leaving is the sharper signal: 50k out of 80k owners is an exodus,
    50k out of 4m is noise. Both are reported.
    """
    sn = {t["id"]: t["short_name"] for t in boot["teams"]}
    total = boot.get("total_players") or 1
    rows = []
    for e in boot["elements"]:
        own_frac = float(e["selected_by_percent"]) / 100.0
        owners = max(1.0, own_frac * total)
        out_n = e.get("transfers_out_event") or 0
        in_n = e.get("transfers_in_event") or 0
        rows.append({"name": e["web_name"], "team": sn[e["team"]],
                     "pos": {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}[e["element_type"]],
                     "price": e["now_cost"] / 10.0, "own": float(e["selected_by_percent"]),
                     "out": out_n, "in": in_n, "net": in_n - out_n,
                     "out_pct": 100.0 * out_n / owners,
                     "in_pct": 100.0 * in_n / owners,
                     "status": e["status"], "news": (e.get("news") or "").strip()})
    return {
        "dropped": sorted(rows, key=lambda r: -r["out"])[:n],
        "dropped_by_share": sorted([r for r in rows if r["own"] >= 0.5],
                                   key=lambda r: -r["out_pct"])[:n],
        "bought": sorted(rows, key=lambda r: -r["in"])[:n],
        # the FULL table, so a squad-specific view can be built without being restricted to
        # the global top n - filtering a top-15 list by squad membership is nearly always empty
        "all": rows,
    }


# ------------------------------------------------------- consecutive starts
def start_runs(boot=None):
    """-> {element_id: consecutive starts ending at the most recent finished gameweek}.

    A run is broken by any gameweek the player was REGISTERED for and did not start. A
    gameweek he was not registered for (a mid-season signing) does not break the run - it is
    simply not evidence either way. See NEWCOMER_CURRENT_SEASON_K for the same distinction.
    """
    boot = boot or load_boot()
    finished = A.played_gameweeks(boot)
    lives = [(g, A.load_live(g)) for g in finished]
    runs, registered = {}, {}
    for e in boot["elements"]:
        run, reg, broken = 0, 0, False
        for g, live in reversed(lives):          # newest first
            st = live.get(e["id"])
            if st is None:
                continue                          # not in the game that week
            reg += 1                              # count EVERY registered gameweek...
            if broken:
                continue
            if (st.get("starts") or 0) > 0:
                run += 1
            else:
                broken = True                     # ...but stop extending the run
        runs[e["id"]] = run
        registered[e["id"]] = reg
    return runs, registered


def unsettled_movers(boot=None, min_run=None):
    """Players who changed club AND have not yet put together `min_run` starts in a row.

    `min_run` is capped at the number of gameweeks actually played, because early in a season
    the raw requirement is unsatisfiable - after 2 gameweeks nobody can have 3 starts in a
    row, so an uncapped rule flags every mover including the ones who have started everything.
    -> {element_id: {name, run, required, ...}}
    """
    boot = boot or load_boot()
    min_run = C.MOVER_MIN_START_RUN if min_run is None else min_run
    played = len(A.played_gameweeks(boot))
    required = max(1, min(min_run, played)) if C.MOVER_CAP_RUN_TO_PLAYED else min_run
    runs, _ = start_runs(boot)
    moved, _ = club_changes(boot)
    out = {}
    for r in moved:
        run = runs.get(r["id"], 0)
        if run < required:
            out[r["id"]] = dict(r, run=run, required=required)
    return out, required


def intel(boot=None, squad=None):
    """Everything, in one call. `squad` is a list of web_names to highlight."""
    boot = boot or load_boot()
    moved, matched = club_changes(boot)
    nxt = next((e for e in boot["events"] if e.get("is_next")), None)
    out = {
        "gw": nxt["id"] if nxt else None,
        "deadline": nxt.get("deadline_time") if nxt else None,
        "join_matched": matched,
        "moved_club": moved,
        "new_to_game": new_to_the_game(boot),
        "week_diff": since_last_week(boot),
        "flagged": flagged(boot),
        "crowd": crowd(boot),
    }
    if squad:
        s = set(squad)
        out["your_flagged"] = [r for r in out["flagged"] if r["name"] in s]
        out["your_moved"] = [r for r in out["moved_club"] if r["name"] in s]
        # over ALL players, not the global top-n - see crowd()["all"]
        out["your_dropped"] = sorted(
            [r for r in out["crowd"]["all"] if r["name"] in s],
            key=lambda r: -r["out_pct"])
    return out


def _print(d):
    print(f"GW{d['gw']} deadline {d['deadline']}")
    print(f"(club-change join matched {d['join_matched']} players)\n")
    print(f"MOVED CLUB SINCE THEIR HISTORY WAS RECORDED - {len(d['moved_club'])} players")
    print("  the projection is built on form at the OLD club")
    for r in d["moved_club"][:20]:
        print(f"    {r['name']:18}{r['from']:16}-> {r['to']:16}GBP{r['price']:>5.1f}"
              f"{r['own']:>6.1f}% own  {r['minutes']:>4} min")
    wd = d["week_diff"]
    print(f"\nSINCE LAST SNAPSHOT ({wd['snapshot_date'] or 'none yet - run --snapshot'})")
    for r in wd["moves"]:
        print(f"    MOVED  {r['name']:18}{r['from']} -> {r['to']}")
    for r in wd["new_flags"]:
        print(f"    NEW FLAG  {r['name']:18}{r['team']:5}{r['status']}")
    for r in wd["recovered"]:
        print(f"    RECOVERED {r['name']:18}{r['team']}")
    print(f"\nNEW TO THE GAME (registered after GW1) - {len(d['new_to_game'])}")
    for r in d["new_to_game"][:10]:
        print(f"    {r['name']:18}{r['team']:5}GBP{r['price']:>5.1f}{r['own']:>6.1f}% own"
              f"  {r['minutes']:>4} min")
    print(f"\nFLAGGED - {len(d['flagged'])} players")
    for r in d["flagged"][:20]:
        ch = "" if r["chance"] is None else f" {r['chance']}%"
        print(f"    {r['name']:18}{r['team']:5}{r['label']:12}{ch:>5}{r['own']:>6.1f}% own"
              f"  {r['news'][:44]}")
    print("\nMOST DROPPED THIS GAMEWEEK (raw)")
    for r in d["crowd"]["dropped"][:12]:
        print(f"    {r['name']:18}{r['team']:5}{r['out']:>8,} out  net {r['net']:>+9,}"
              f"{r['own']:>6.1f}% own  {r['news'][:30]}")
    print("\nMOST DROPPED AS A SHARE OF THEIR OWN OWNERS  <- the sharper signal")
    for r in d["crowd"]["dropped_by_share"][:12]:
        print(f"    {r['name']:18}{r['team']:5}{r['out_pct']:>6.1f}% of owners left"
              f"  ({r['out']:>7,} of {r['own']:.1f}% own)  {r['news'][:30]}")
    print("\nMOST BOUGHT THIS GAMEWEEK")
    for r in d["crowd"]["bought"][:12]:
        print(f"    {r['name']:18}{r['team']:5}{r['in']:>8,} in   net {r['net']:>+9,}"
              f"{r['own']:>6.1f}% own")


if __name__ == "__main__":
    import sys
    b = load_boot()
    _print(intel(b))
    if "--snapshot" in sys.argv:
        print(f"\nrecorded {save_snapshot(b).relative_to(ROOT)}")
