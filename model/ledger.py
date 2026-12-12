#!/usr/bin/env python3
"""
Season ledger — record the team ACTUALLY played each gameweek, and its real score.

Why this exists: the model proposes several drafts per week. Unless we record which one
was really entered and what it scored, we can never measure whether the model is any
good. Proposals are free; realised points are the only feedback signal.

Typical flow
------------
  # after entering a team (records the squad from the draft file)
  python3 model/ledger.py confirm --gw 1 --draft A

  # or if the team was hand-edited, capture it from a screenshot/manual list
  python3 model/ledger.py confirm --gw 1 --draft custom \
      --xi "Verbruggen,Senesi,...,Haaland" --captain Haaland --vice Thiago

  # once the gameweek finishes, pull the real score straight from FPL
  python3 model/ledger.py score --gw 1 --entry-id 1234567
  # ...or enter it by hand
  python3 model/ledger.py score --gw 1 --points 63 --rank 1850000

  python3 model/ledger.py status        # what is missing / needs chasing
  python3 model/ledger.py report        # season table + model accuracy
"""
import argparse, collections, csv, json, urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "ledger" / "season.json"
DATA = ROOT / "data"


# --------------------------------------------------------- name resolution
def _projection_pool(gw):
    """Every projection row for `gw`, newest horizon first. -> [] if none exists."""
    for path in sorted(DATA.glob(f"bw_projections_gw{gw}_h*.csv")) + \
            sorted(DATA.glob(f"projections_gw{gw}_h*.csv")):
        return list(csv.DictReader(open(path)))
    return []


def resolve_names(names, gw):
    """Attach pos/team/price to hand-entered names. -> [{name, pos, team, price}]

    THE LEDGER MUST STORE THE CLUB. `web_name` is NOT unique - there are two Palmers in the
    2026-27 pool (Cole, CHE MID and a GBP 4.0m IPS goalkeeper) and two Kings - and this is the
    file every later reader treats as the truth about what was played. Stored bare, the GW4
    squad could not be re-ranked at all: `transfers.resolve` rightly refused it as ambiguous.
    See LEARNINGS 4a; this is the same bug class, in the DATA rather than in a dict.

    Accepts `Name` or `Name|CLUB`. An ambiguous bare name RAISES rather than picking one.
    """
    pool = _projection_pool(gw)
    if not pool:
        print(f"WARNING: no projection for GW{gw}, so clubs cannot be resolved - names are "
              f"being stored bare. Re-run `confirm` after projecting, or pass Name|CLUB.")
        return [{"name": n} for n in names]
    by = collections.defaultdict(list)
    for r in pool:
        by[r["name"]].append(r)
    out = []
    for raw in names:
        n, club = (raw.split("|", 1) + [None])[:2] if "|" in raw else (raw, None)
        n = n.strip()
        club = club.strip() if club else None
        hits = [r for r in by.get(n, []) if club is None or r["team"] == club]
        if not hits:
            print(f"WARNING: {raw!r} is not in the GW{gw} projection - stored bare")
            out.append({"name": raw})
            continue
        if len(hits) > 1:
            raise SystemExit(
                f"AMBIGUOUS name {n!r} matches {len(hits)}: "
                + ", ".join(f"{h['name']}|{h['team']} ({h['pos']} £{h['price']})" for h in hits)
                + " - disambiguate as Name|CLUB")
        h = hits[0]
        out.append({"name": f"{h['name']}|{h['team']}", "pos": h["pos"],
                    "team": h["team"], "price": float(h["price"])})
    return out


def load():
    return json.load(open(LEDGER)) if LEDGER.exists() else {"season": "2026-27", "entries": []}


def save(d):
    LEDGER.parent.mkdir(exist_ok=True)
    json.dump(d, open(LEDGER, "w"), indent=1, ensure_ascii=False)


def get(d, gw):
    for e in d["entries"]:
        if e["gw"] == gw:
            return e
    return None


def upsert(d, entry):
    for i, e in enumerate(d["entries"]):
        if e["gw"] == entry["gw"]:
            d["entries"][i] = {**e, **entry}
            return d["entries"][i]
    d["entries"].append(entry)
    d["entries"].sort(key=lambda e: e["gw"])
    return entry


# ----------------------------------------------------------------- confirm
def cmd_confirm(a):
    d = load()
    squad, model_ep = None, None

    if a.draft and a.draft.upper() in "ABCDEFGH" and len(a.draft) == 1:
        # pull the squad out of whichever drafts file exists for this gw
        cands = [DATA / f"drafts_gw{a.gw}_bw.json", DATA / f"drafts_gw{a.gw}.json"]
        src = next((c for c in cands if c.exists()), None)
        if not src:
            raise SystemExit(f"no drafts file for GW{a.gw} (looked for {[c.name for c in cands]})")
        drafts = json.load(open(src))
        idx = "ABCDEFGH".index(a.draft.upper())
        if idx >= len(drafts):
            raise SystemExit(f"draft {a.draft} not in {src.name} ({len(drafts)} available)")
        dr = drafts[idx]
        # STORE Name|CLUB, not the bare web_name - see resolve_names for why
        armband = {p["name"]: f"{p['name']}|{p['team']}" for p in dr["xi"]}
        squad = {
            "xi": [{"name": f"{p['name']}|{p['team']}", "pos": p["pos"], "team": p["team"],
                    "price": p["price"], "role": p.get("role", "XI")} for p in dr["xi"]],
            "bench": [{"name": f"{p['name']}|{p['team']}", "pos": p["pos"], "team": p["team"],
                       "price": p["price"]} for p in dr["bench"]],
            "captain": armband.get(dr["captain"], dr["captain"]),
            "vice": armband.get(dr["vice"], dr["vice"]),
            "formation": dr["formation"], "spend": dr["spend"],
        }
        model_ep = dr.get("xi_ep")
        label = dr.get("label", a.draft)
    else:
        label = a.draft or "custom"
        if a.xi:
            xi = resolve_names([n.strip() for n in a.xi.split(",") if n.strip()], a.gw)
            bench = resolve_names([n.strip() for n in (a.bench or "").split(",") if n.strip()],
                                  a.gw)
            # the armband names must match the stored squad names, club suffix included
            byname = {p["name"].split("|")[0]: p["name"] for p in xi}
            squad = {
                "xi": xi, "bench": bench,
                "captain": byname.get((a.captain or "").split("|")[0], a.captain),
                "vice": byname.get((a.vice or "").split("|")[0], a.vice),
                "formation": a.formation, "spend": a.spend,
            }

    if getattr(a, "model_ep", None) is not None:
        model_ep = a.model_ep          # explicit value wins over a drafts-file lookup
    entry = {
        "gw": a.gw, "draft_used": label, "status": "confirmed",
        "confirmed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "squad": squad, "model_ep": model_ep,
        "transfers": [{"out": o.strip(), "in": i.strip()} for o, i in
                      (t.split(">") for t in (a.transfers or "").split(",") if ">" in t)],
        "hit": a.hit, "chip": a.chip, "points": None, "rank": None,
        "bank": a.bank if a.bank is not None else (
            round(100.0 - squad["spend"], 1) if squad and squad.get("spend") else None),
        "transfer_blocked": bool(a.blocked),
        "notes": a.notes or "",
    }
    e = upsert(d, entry)
    save(d)
    print(f"GW{a.gw} confirmed: draft '{label}'"
          + (f", captain {squad['captain']}" if squad and squad.get("captain") else ""))
    if model_ep:
        print(f"  model projected XI EP: {model_ep}")
    if e.get("squad") and e["squad"].get("xi"):
        print("  XI: " + ", ".join(p["name"].split("|")[0] for p in e["squad"]["xi"]))


# ------------------------------------------------------------------- score
def fetch_entry_history(entry_id):
    url = f"https://fantasy.premierleague.com/api/entry/{entry_id}/history/"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


def cmd_score(a):
    d = load()
    e = get(d, a.gw)
    if not e:
        raise SystemExit(f"GW{a.gw} has no entry yet - run `confirm` first")

    pts, rank, bench_pts, hit = a.points, a.rank, None, None
    if a.entry_id:
        hist = fetch_entry_history(a.entry_id)
        row = next((r for r in hist.get("current", []) if r["event"] == a.gw), None)
        if not row:
            raise SystemExit(f"FPL has no scored data for GW{a.gw} yet")
        pts = row["points"]
        rank = row.get("overall_rank")
        bench_pts = row.get("points_on_bench")
        hit = row.get("event_transfers_cost")
        d["entry_id"] = a.entry_id

    e.update({"status": "scored", "points": pts, "rank": rank})
    if bench_pts is not None:
        e["points_on_bench"] = bench_pts
    if hit is not None:
        e["hit"] = hit
    save(d)
    print(f"GW{a.gw} scored: {pts} pts" + (f", overall rank {rank:,}" if rank else ""))
    if e.get("model_ep"):
        diff = pts - e["model_ep"]
        print(f"  model projected {e['model_ep']:.1f} -> actual {pts} ({diff:+.1f})")
    if bench_pts:
        print(f"  left {bench_pts} pts on the bench")


# ------------------------------------------------------------------ status
def cmd_status(a):
    d = load()
    boot = json.load(open(DATA / "bootstrap.json")) if (DATA / "bootstrap.json").exists() else None
    cur_gw = None
    if boot:
        fin = [e["id"] for e in boot["events"] if e.get("finished")]
        cur_gw = max(fin) if fin else 0

    print(f"Season {d['season']} - {len(d['entries'])} gameweek(s) on record")
    if cur_gw:
        print(f"Latest FINISHED gameweek per FPL: GW{cur_gw}")
    missing_confirm, missing_score = [], []
    for gw in range(1, (cur_gw or 0) + 1):
        e = get(d, gw)
        if not e or e["status"] == "proposed":
            missing_confirm.append(gw)
        elif e["status"] == "confirmed":
            missing_score.append(gw)
    if missing_confirm:
        print(f"\n⚠️  NOT RECORDED - which team did you actually play? GW {missing_confirm}")
        print("    -> python3 model/ledger.py confirm --gw <n> --draft <A|B|C|D|custom>")
        print("    -> or send a screenshot of your team and I'll transcribe it")
    if missing_score:
        print(f"\n⚠️  AWAITING SCORE: GW {missing_score}")
        print("    -> python3 model/ledger.py score --gw <n> --entry-id <your FPL id>")
        print("    -> or: score --gw <n> --points <p> --rank <r>")
    if not missing_confirm and not missing_score:
        print("\n✅ ledger is up to date")


# ------------------------------------------------------------------ report
def cmd_report(a):
    d = load()
    scored = [e for e in d["entries"] if e["status"] == "scored" and e["points"] is not None]
    print(f"Season {d['season']}\n")
    print(f"{'GW':>3}{'DRAFT':>10}{'CAPTAIN':>16}{'CHIP':>9}{'HIT':>5}{'BANK':>6}{'PTS':>6}{'BENCH':>7}{'MODEL':>7}{'DIFF':>7}{'RANK':>11}")
    print("-" * 94)
    tot = 0
    diffs = []
    for e in d["entries"]:
        sq = e.get("squad") or {}
        cap = (sq.get("captain") or "-")[:15]
        pts = e["points"] if e["points"] is not None else None
        mep = e.get("model_ep")
        diff = (pts - mep) if (pts is not None and mep) else None
        if pts is not None:
            tot += pts
        if diff is not None:
            diffs.append(diff)
        print(f"{e['gw']:>3}{str(e['draft_used'])[:9]:>10}{cap:>16}"
              f"{(e.get('chip') or '-'):>9}{(e.get('hit') or 0):>5}"
              f"{(f"{e['bank']:.1f}" if e.get('bank') is not None else '-'):>6}"
              f"{(pts if pts is not None else '-'):>6}"
              f"{(e.get('points_on_bench') if e.get('points_on_bench') is not None else '-'):>7}"
              f"{(f'{mep:.1f}' if mep else '-'):>7}"
              f"{(f'{diff:+.1f}' if diff is not None else '-'):>7}"
              f"{(f'{e['rank']:,}' if e.get('rank') else '-'):>11}")
    print("-" * 94)
    print(f"{'TOTAL':>3}{'':10}{'':16}{'':9}{'':5}{'':6}{tot:>6}")
    if scored:
        print(f"\naverage: {tot/len(scored):.1f} pts/gw over {len(scored)} gameweek(s)")
    if diffs:
        mae = sum(abs(x) for x in diffs) / len(diffs)
        bias = sum(diffs) / len(diffs)
        print(f"MODEL ACCURACY: MAE {mae:.1f} pts/gw, bias {bias:+.1f} "
              f"({'under' if bias > 0 else 'over'}-projecting)")
    # did the bank buffer ever matter?
    banks = [e["bank"] for e in d["entries"] if e.get("bank") is not None]
    blocked = [e["gw"] for e in d["entries"] if e.get("transfer_blocked")]
    if banks:
        print(f"bank: mean £{sum(banks)/len(banks):.2f}m held, "
              f"range £{min(banks):.1f}-{max(banks):.1f}m")
        if blocked:
            print(f"  ⚠️  a price rise BLOCKED a wanted transfer in GW {blocked} "
                  f"-> hold a larger buffer")
        else:
            print("  no transfer was ever blocked by funds"
                  + (" - the buffer may be larger than needed"
                     if banks and min(banks) > 0.6 else ""))
    # which drafts have been favoured
    used = {}
    for e in d["entries"]:
        used[e["draft_used"]] = used.get(e["draft_used"], 0) + 1
    if used:
        print("drafts used: " + ", ".join(f"{k} x{v}" for k, v in used.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("confirm", help="record the team actually entered")
    c.add_argument("--gw", type=int, required=True)
    c.add_argument("--draft", help="A/B/C/D to copy from the drafts file, or 'custom'")
    c.add_argument("--xi"); c.add_argument("--bench")
    c.add_argument("--captain"); c.add_argument("--vice")
    c.add_argument("--formation"); c.add_argument("--spend", type=float)
    c.add_argument("--transfers", help='comma list of "OUT>IN"')
    c.add_argument("--hit", type=int, default=0)
    c.add_argument("--bank", type=float, default=None,
                   help="money left unspent (itb). Tracked so we can see whether the "
                        "buffer ever actually rescues a transfer.")
    c.add_argument("--blocked", action="store_true",
                   help="flag if a price rise BLOCKED the transfer you wanted this week")
    c.add_argument("--chip"); c.add_argument("--notes")
    # model_ep is otherwise only available when the squad came from a drafts file. Every real
    # entry so far has been "custom" (the user plays a hand-adjusted team), so without this
    # the projected-vs-actual accuracy loop - the only feedback the model gets - was never
    # populated. Added 2026-09-04.
    c.add_argument("--model-ep", type=float, default=None,
                   help="projected points for the team as entered, INCLUDING captain/chip")
    c.set_defaults(func=cmd_confirm)

    s = sub.add_parser("score", help="record the realised score")
    s.add_argument("--gw", type=int, required=True)
    s.add_argument("--entry-id", type=int, help="your FPL entry id (auto-fetches)")
    s.add_argument("--points", type=int); s.add_argument("--rank", type=int)
    s.set_defaults(func=cmd_score)

    st = sub.add_parser("status", help="what is missing")
    st.set_defaults(func=cmd_status)

    r = sub.add_parser("report", help="season table + model accuracy")
    r.set_defaults(func=cmd_report)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
