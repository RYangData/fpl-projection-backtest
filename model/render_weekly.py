#!/usr/bin/env python3
"""
Render the weekly operating routine for a gameweek as a standalone HTML checklist.

One file per gameweek under season/gwNN/weekly-checklist.html, so the season builds into an
auditable record of what was checked and decided each week.

The deadline, fixtures and chip windows are read LIVE from data/bootstrap.json and
data/fixtures.json, and the double/blank-gameweek detection is computed, not typed. So the
chip guidance on the page reflects the actual schedule for that gameweek.

Usage: python3 model/render_weekly.py --gw 2
"""
import argparse
import collections
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
from bw_model import market as MKT      # noqa: E402  (needs ROOT on the path first)


def load():
    boot = json.load(open(DATA / "bootstrap.json"))
    fixtures = json.load(open(DATA / "fixtures.json"))
    return boot, fixtures


def gw_context(boot, fixtures, gw):
    """Everything the checklist needs to be specific about THIS gameweek."""
    sn = {t["id"]: t["short_name"] for t in boot["teams"]}
    ev = next((e for e in boot["events"] if e["id"] == gw), None)
    cnt = collections.Counter()
    fx = []
    for x in fixtures:
        if x.get("event") == gw:
            cnt[sn[x["team_h"]]] += 1
            cnt[sn[x["team_a"]]] += 1
            fx.append((sn[x["team_h"]], sn[x["team_a"]],
                       x.get("team_h_difficulty"), x.get("team_a_difficulty"),
                       x.get("kickoff_time")))
    doubles = sorted(t for t, c in cnt.items() if c > 1)
    blanks = sorted(t for t in sn.values() if cnt[t] == 0)
    chips = [c for c in boot.get("chips", [])
             if c.get("start_event", 99) <= gw <= c.get("stop_event", 0)]
    return {
        "deadline": ev.get("deadline_time") if ev else None,
        "fixtures": sorted(fx, key=lambda r: r[4] or ""),
        "doubles": doubles, "blanks": blanks,
        "chips_available": sorted({c["name"] for c in chips}),
    }


CSS = """
:root{--bg:#0b0e14;--card:#141821;--line:#242a36;--tx:#e8ebf0;--dim:#93a0b4;
--good:#4ade80;--bad:#f87171;--warn:#fbbf24;--acc:#4c8dff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);
font:15px/1.68 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:940px;margin:0 auto;padding:40px 24px 100px}
h1{font-size:30px;margin:0 0 4px;letter-spacing:-.5px}
h2{font-size:20px;margin:44px 0 4px;padding-bottom:8px;border-bottom:1px solid var(--line)}
h2 .when{font-size:12px;color:var(--dim);font-weight:400;letter-spacing:.4px;
text-transform:uppercase;display:block;margin-top:5px}
h3{font-size:15px;margin:22px 0 7px;color:#cdd5e2}
.sub{color:var(--dim);margin:0 0 22px;font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:18px 21px;margin:15px 0}
.dl{background:#1a1024;border:1px solid #4a2d63;border-left:3px solid #a855f7;
border-radius:0 10px 10px 0;padding:14px 18px;margin:16px 0}
.dl b{color:#e9d5ff}
.step{display:flex;gap:13px;padding:11px 0;border-bottom:1px solid #1c222d}
.step:last-child{border-bottom:none}
.step .n{flex:0 0 26px;height:26px;border-radius:50%;background:#1e2938;color:#8fb4e8;
font-size:12px;font-weight:700;display:flex;align-items:center;justify-content:center}
.step .b{flex:1}
.step .t{font-weight:650;font-size:14px;margin-bottom:2px}
.step .d{color:var(--dim);font-size:13px;line-height:1.6}
code{background:#1a2029;padding:2px 6px;border-radius:4px;font-size:12.5px;
font-family:ui-monospace,Menlo,monospace;color:#d6e4f7}
.cmd{background:#0d1420;border:1px solid #1e2c44;border-left:3px solid var(--acc);
border-radius:0 8px 8px 0;padding:10px 14px;margin:9px 0;
font-family:ui-monospace,Menlo,monospace;font-size:12.5px;color:#cfe3ff;
overflow-x:auto;white-space:pre}
table{width:100%;border-collapse:collapse;font-size:13px;margin:10px 0}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.5px}
td.num,th.num{text-align:right;font-family:ui-monospace,Menlo,monospace}
tr:last-child td{border-bottom:none}
.good{color:var(--good)}.bad{color:var(--bad)}.warn{color:var(--warn)}.dim{color:var(--dim)}
blockquote{margin:14px 0;padding:12px 16px;border-left:3px solid var(--warn);
background:#1c1a12;color:#f0e2c2;border-radius:0 9px 9px 0;font-size:13.5px}
blockquote.b{border-color:var(--bad);background:#1d1414;color:#f2d5d3}
blockquote.ok{border-color:var(--good);background:#101d15;color:#cdeed8}
ul{padding-left:20px;margin:7px 0}li{margin:6px 0}
.chip{display:inline-block;font-size:11.5px;padding:3px 10px;border-radius:20px;
border:1px solid var(--line);color:var(--dim);margin:2px 4px 2px 0}
.chip.on{border-color:#1e5c38;color:var(--good)}
.chip.no{border-color:#5c2320;color:var(--bad)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}
.foot{margin-top:52px;padding-top:18px;border-top:1px solid var(--line);
color:var(--dim);font-size:12.5px}
label.cb{display:flex;gap:9px;align-items:flex-start;padding:7px 0;cursor:pointer}
label.cb input{margin-top:4px;flex:0 0 auto}
"""


def _esc(t):
    return (t or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def intel_section(squad=None):
    """Transfers, injuries and the crowd — the three things the projection cannot see.

    Added 2026-09-03. Iliman Ndiaye moved Everton -> Man City over the summer and a
    recommended squad still listed him as EVE, because the squad was built from a bootstrap
    fetched before the move landed. There was no weekly check that would ever have caught it.
    """
    try:
        d = MKT.intel(squad=squad)
    except Exception as exc:                     # never let intel break the checklist
        return (f'<h2>Transfers, injuries &amp; the crowd</h2><blockquote class="bad">'
                f'<b>Market intel unavailable:</b> {_esc(str(exc))}</blockquote>')

    def tbl(head, rows, empty="nothing to report"):
        if not rows:
            return f'<p class="dim">{empty}</p>'
        h = "".join(f'<th class="num">{c[1:]}</th>' if c.startswith("#") else f"<th>{c}</th>"
                    for c in head)
        return f"<table><tr>{h}</tr>{''.join(rows)}</table>"

    # ---- your squad first: this is the part that changes a decision this week
    own = ""
    if squad:
        mv = "".join(
            f'<tr><td><b>{_esc(r["name"])}</b></td><td class="dim">{_esc(r["from"])}</td>'
            f'<td>{_esc(r["to"])}</td><td class="num">{r["minutes"]}</td></tr>'
            for r in d.get("your_moved", []))
        fl = "".join(
            f'<tr><td><b>{_esc(r["name"])}</b></td>'
            f'<td class="{"bad" if r["status"] in "uns" else "warn"}">{r["label"]}'
            f'{"" if r["chance"] is None else f" &middot; {r['chance']}%"}</td>'
            f'<td class="dim">{_esc(r["news"])[:90]}</td></tr>'
            for r in d.get("your_flagged", []))
        dr = "".join(
            f'<tr><td><b>{_esc(r["name"])}</b></td>'
            f'<td class="num {"bad" if r["out_pct"] > 15 else ""}">{r["out_pct"]:.1f}%</td>'
            f'<td class="num">{r["out"]:,}</td><td class="num">{r["net"]:+,}</td>'
            f'<td class="num dim">{r["own"]:.1f}%</td></tr>'
            for r in d.get("your_dropped", [])[:8])
        own = f'''<h2>Your squad &mdash; anything changed? <span class="when">check this first</span></h2>
<div class="card">
<h3>Moved club</h3>
<p class="dim">The model already uses the <b>new</b> club for team strength, clean-sheet
odds and fixtures &mdash; only the player&rsquo;s own per-90 rates (xG, xA, defensive
contributions, BPS) still come from his history at the old club. So the risk is a changed
<b>role</b>, not a wrong opponent. Minutes at the new club is the fastest read on that.</p>
{tbl(["player", "from", "to", "#min at new club"], mv, "nobody in your squad has moved club")}
<h3>Flagged</h3>
{tbl(["player", "status", "news"], fl, "no injury or availability flags &mdash; all 15 clear")}
<h3>Being dropped by their own owners</h3>
<p class="dim">Share of a player&rsquo;s OWN owners leaving, not the raw count. 50k out of 80k
owners is an exodus; 50k out of 4m is noise. Above 15% usually means team news the model
cannot see.</p>
{tbl(["player", "#% owners left", "#out", "#net", "#owned"], dr)}
</div>'''

    try:
        runs, _reg = MKT.start_runs()
        uns, required = MKT.unsettled_movers()
    except Exception:
        runs, uns, required = {}, {}, None
    played = sum(1 for e in json.load(open(DATA / "bootstrap.json"))["events"]
                 if e.get("finished"))
    moved = "".join(
        f'<tr><td><b>{_esc(r["name"])}</b></td><td class="dim">{_esc(r["from"])}</td>'
        f'<td>{_esc(r["to"])}</td><td class="num">&pound;{r["price"]:.1f}</td>'
        f'<td class="num">{r["own"]:.1f}%</td><td class="num">{r["minutes"]}</td>'
        f'<td class="num">{runs.get(r["id"], 0)}</td>'
        f'<td class="{"bad" if r["id"] in uns else "good"}">'
        f'{"de-prioritised" if r["id"] in uns else "settled"}</td></tr>'
        for r in d["moved_club"][:15])
    rule = (f'<blockquote class="warn"><b>Unsettled-transfer rule is ON.</b> A player who has '
            f'changed club and does not yet have <b>{required}</b> starts in a row is '
            f'de-prioritised by <b>{MKT.C.MOVER_UNSETTLED_PENALTY:.2f} EP/gw</b> when the squad '
            f'is built. It is applied in the optimiser only, so published EP stays a calibrated '
            f'expectation.<br><br>'
            f'<b>Only {played} gameweeks have been played, so a run of {required} is not yet '
            f'reachable</b> &mdash; every one of the {len(d["moved_club"])} movers is flagged by '
            f'construction, and the rule currently means &ldquo;own no recent transfers at '
            f'all&rdquo;. It starts discriminating from GW{required + 1}. Set '
            f'<code>MOVER_CAP_RUN_TO_PLAYED = True</code> in control.py to require '
            f'{min(required or 3, played)} of {played} instead.<br><br>'
            f'<b>The measured evidence does not support this as a correction.</b> On 2025-26, an '
            f'unsettled mover started <b>73.1%</b> of the time against <b>69.6%</b> for a '
            f'comparable non-mover, and early in the season <b>90.4%</b> vs <b>78.7%</b> while '
            f'scoring 3.63 vs 2.87. It is a risk preference about unproven roles, not a '
            f'projection fix &mdash; which is exactly why it lives outside the maths.'
            f'</blockquote>') if required else ""
    wd = d["week_diff"]
    wk = "".join(
        [f'<tr><td><b>{_esc(r["name"])}</b></td><td>moved</td>'
         f'<td class="dim">{_esc(r["from"])} &rarr; {_esc(r["to"])}</td></tr>'
         for r in wd["moves"]]
        + [f'<tr><td><b>{_esc(r["name"])}</b></td><td class="bad">new flag</td>'
           f'<td class="dim">{r["team"]} &middot; {MKT.STATUS.get(r["status"], r["status"])}</td></tr>'
           for r in wd["new_flags"]]
        + [f'<tr><td><b>{_esc(r["name"])}</b></td><td class="good">recovered</td>'
           f'<td class="dim">{r["team"]}</td></tr>' for r in wd["recovered"]])
    hurt = "".join(
        f'<tr><td><b>{_esc(r["name"])}</b></td><td class="dim">{r["team"]} {r["pos"]}</td>'
        f'<td class="{"bad" if r["status"] in "uns" else "warn"}">{r["label"]}'
        f'{"" if r["chance"] is None else f" &middot; {r['chance']}%"}</td>'
        f'<td class="num">{r["own"]:.1f}%</td>'
        f'<td class="dim">{_esc(r["news"])[:80]}</td></tr>'
        for r in d["flagged"] if r["own"] >= 1.0)
    drop = "".join(
        f'<tr><td><b>{_esc(r["name"])}</b></td><td class="dim">{r["team"]}</td>'
        f'<td class="num">{r["out"]:,}</td><td class="num">{r["net"]:+,}</td>'
        f'<td class="num dim">{r["own"]:.1f}%</td>'
        f'<td class="dim">{_esc(r["news"])[:52]}</td></tr>'
        for r in d["crowd"]["dropped"][:15])
    dshare = "".join(
        f'<tr><td><b>{_esc(r["name"])}</b></td><td class="dim">{r["team"]}</td>'
        f'<td class="num bad">{r["out_pct"]:.1f}%</td><td class="num">{r["out"]:,}</td>'
        f'<td class="num dim">{r["own"]:.1f}%</td>'
        f'<td class="dim">{_esc(r["news"])[:52]}</td></tr>'
        for r in d["crowd"]["dropped_by_share"][:15])
    buy = "".join(
        f'<tr><td><b>{_esc(r["name"])}</b></td><td class="dim">{r["team"]}</td>'
        f'<td class="num">{r["in"]:,}</td><td class="num">{r["net"]:+,}</td>'
        f'<td class="num dim">{r["own"]:.1f}%</td></tr>'
        for r in d["crowd"]["bought"][:15])
    newp = "".join(
        f'<tr><td><b>{_esc(r["name"])}</b></td><td class="dim">{r["team"]}</td>'
        f'<td class="num">&pound;{r["price"]:.1f}</td><td class="num">{r["minutes"]}</td>'
        f'<td class="num dim">{r["own"]:.1f}%</td></tr>'
        for r in d["new_to_game"][:12])

    return f'''{own}
<h2>Transfers, injuries &amp; the crowd <span class="when">read live from the API</span></h2>
<blockquote class="b">These are the three things the projection <b>structurally cannot see</b>.
A player&rsquo;s own scoring rates are carried over from his old club, so a changed role is
invisible; <code>status</code> and <code>news</code> exist only in <code>bootstrap.json</code>,
which the backtest never reads, so no amount of backtesting catches a stale injury flag; and
the crowd&rsquo;s transfers out are the earliest public signal that a press conference has gone
badly.</blockquote>

<h3>Changed clubs since their history was recorded <span class="when">{len(d["moved_club"])} players</span></h3>
<p class="dim">Team strength, clean-sheet odds and fixtures already come from the NEW club
(verified: Ndiaye projects against Coventry, Man Utd and Sunderland on Man City&rsquo;s xGC).
What is still stale is the player&rsquo;s own per-90 output, carried over from his old side, so
the exposure is a changed role. Minutes at the new club is the check &mdash; 180 means the role
survived, single figures means it may not have.
(Club-name join matched {d["join_matched"]} players; a broken join raises rather than reporting
zero moves.)</p>
{rule}
{tbl(["player", "from", "to", "#£m", "#owned", "#min", "#run", "rule"], moved)}

<h3>Changed since last week&rsquo;s snapshot</h3>
{tbl(["player", "what", "detail"], wk,
     f"no prior snapshot to compare against (last: {wd['snapshot_date'] or 'none'}). "
     f"Run <code>python3 -m bw_model.market --snapshot</code> to start the record.")}

<h3>Injured, suspended or unavailable <span class="when">owned by 1%+</span></h3>
{tbl(["player", "team", "status", "#owned", "news"], hurt)}

<h3>Most dropped this gameweek <span class="when">raw count</span></h3>
{tbl(["player", "team", "#out", "#net", "#owned", "news"], drop)}

<h3>Most dropped as a share of their own owners <span class="when">the sharper signal</span></h3>
<p class="dim">Raw counts just track popularity. The share of a player&rsquo;s own owners
leaving is what identifies a genuine exodus.</p>
{tbl(["player", "team", "#% left", "#out", "#owned", "news"], dshare)}

<h3>Most bought this gameweek</h3>
{tbl(["player", "team", "#in", "#net", "#owned"], buy)}

<h3>New to the game <span class="when">registered after GW1</span></h3>
<p class="dim">These have no Premier League history, so they run on the newcomer prior.
Zero minutes here is <b>not</b> evidence of being benched &mdash; they were not registered.</p>
{tbl(["player", "team", "#£m", "#min", "#owned"], newp)}
'''


def step(n, title, detail):
    return (f'<div class="step"><div class="n">{n}</div><div class="b">'
            f'<div class="t">{title}</div><div class="d">{detail}</div></div></div>')


def render(gw, squad=None):
    boot, fixtures = load()
    ctx = gw_context(boot, fixtures, gw)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    dl = ctx["deadline"] or "unknown"
    dgw = ctx["doubles"]
    blk = ctx["blanks"]

    fx_rows = "".join(
        f'<tr><td>{h} v {a}</td><td class="num">{hd}</td><td class="num">{ad}</td>'
        f'<td class="dim">{(k or "")[:16].replace("T"," ")}</td></tr>'
        for h, a, hd, ad, k in ctx["fixtures"])

    chips_html = "".join(
        f'<span class="chip on">{c}</span>' for c in ctx["chips_available"]) or \
        '<span class="chip no">none available</span>'

    # chip guidance is CONDITIONAL on the schedule, not boilerplate
    if dgw:
        chip_verdict = (f'<blockquote class="ok"><b>There IS a double gameweek here</b> '
                        f'({", ".join(dgw)}). This is the situation chips are saved for — '
                        f'Bench Boost and Triple Captain are worth roughly double their '
                        f'normal value when your players have two fixtures. Worth serious '
                        f'consideration.</blockquote>')
    else:
        chip_verdict = (
            '<blockquote class="b"><b>No double gameweek, no blanks — every team plays '
            'exactly once.</b> Measured from last season\'s data, firing a chip in a plain '
            'single gameweek is worth about <b>7 points</b>:'
            '<ul><li><b>Triple Captain</b> — gains one extra copy of your captain. Mean '
            'started score is 3.6 pts, so an average week gains ~3.6; the best single score '
            'in a typical gameweek is ~17, so a well-timed one gains 8–12.</li>'
            '<li><b>Bench Boost</b> — a 4-man bench of squad-fillers averages ~6.7 pts '
            '(1.67 each, blanks included). On a double gameweek with all four starting, '
            '12–20.</li></ul>'
            'Both roughly <b>double</b> in a double gameweek. Spending either now is '
            'burning the upside for a below-average return.</blockquote>')

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GW{gw} — weekly routine</title><style>{CSS}</style></head><body><div class="wrap">

<h1>Gameweek {gw} — weekly routine</h1>
<p class="sub">Generated {ts} · deadline and fixtures read live from the FPL API</p>

<div class="dl"><b>⏰ Deadline: {dl}</b><br>
<span class="dim">Everything below has to be done before this. The single highest-value item
is step 6 (team news) — it is the one input this model does not have.</span></div>

{intel_section(squad)}

<h2>The week at a glance <span class="when">what to do, and when</span></h2>
<table>
 <tr><th>when</th><th>what</th><th>why it matters</th></tr>
 <tr><td><b>Sat–Sun</b><br><span class="dim">after your matches</span></td>
  <td>Record actual score + rank</td>
  <td>Feeds model-accuracy tracking. Without it there is no way to know if the model is
   working.</td></tr>
 <tr><td><b>Mon–Tue</b></td><td>Refresh data, <b>scan transfers + injuries</b>, re-project</td>
  <td>Injury news and transfers break early in the week, and prices move daily. Scan BEFORE
   projecting, or you will read expected points for a player who has left.</td></tr>
 <tr><td><b>Wed–Thu</b></td><td>Decide transfers; check price rises</td>
  <td>Buy before a rise, sell before a fall. Team value compounds.</td></tr>
 <tr><td class="warn"><b>Fri (deadline day)</b></td>
  <td class="warn"><b>Press conferences → confirm XI, captain, bench order</b></td>
  <td class="warn">Managers confirm line-ups Thu/Fri. This is where the real edge is.</td></tr>
</table>

<h2>1 · Post-match: record what happened <span class="when">Saturday / Sunday</span></h2>
<div class="card">
{step(1,"Log your actual score and rank",
 "The ledger compares what the model projected against what you really scored. That "
 "comparison is the only feedback loop in the system — skip it and the model can never be "
 "corrected.")}
<div class="cmd">python3 model/ledger.py score --gw {gw} --entry-id &lt;your FPL id&gt;
python3 model/ledger.py report      # model accuracy so far</div>
{step(2,"Confirm which draft you actually used",
 "If you deviated from the model (which is often correct), record that too — otherwise the "
 "accuracy figures are measuring a team you never fielded.")}
<div class="cmd">python3 model/ledger.py confirm --gw {gw} --draft A</div>
</div>

<h2>2 · Refresh and re-project <span class="when">Monday / Tuesday</span></h2>
<div class="card">
{step(3,"Pull fresh data from the FPL API",
 "Prices, injuries, availability flags and ownership all change daily. Everything downstream "
 "is only as current as this step.")}
<div class="cmd">python3 -c "import urllib.request as u;open('data/bootstrap.json','wb').write(u.urlopen(u.Request('https://fantasy.premierleague.com/api/bootstrap-static/',headers={{'User-Agent':'Mozilla/5.0'}})).read())"
python3 -c "import urllib.request as u;open('data/fixtures.json','wb').write(u.urlopen(u.Request('https://fantasy.premierleague.com/api/fixtures/',headers={{'User-Agent':'Mozilla/5.0'}})).read())"</div>
{step(4,"Scan transfers, injuries and what the crowd is dropping",
 "The three inputs the projection cannot derive for itself. Run this straight after the data "
 "pull, BEFORE re-projecting, so a player who has changed club or picked up a knock is known "
 "before you look at any expected-points number. --snapshot records today's roster so next "
 "week can diff against it and report in-season moves.")}
<div class="cmd">python3 -m bw_model.market --snapshot          # transfers, flags, most dropped</div>
{step(5,f"Re-project GW{gw} and rebuild candidate squads",
 "Produces several drafts so you can compare a balanced team against a differential one "
 "rather than being handed a single answer.")}
<div class="cmd">python3 -m bw_model.project {gw} 1
python3 model/pick_squad.py --gw {gw} --src bw_projections_gw{gw}_h1.csv
python3 model/render_html.py --gw {gw} --src drafts_gw{gw}.json</div>
{step(6,"Check a longer horizon before transferring",
 "A transfer is a multi-week commitment. Projecting 4 gameweeks ahead stops you buying "
 "someone for one good fixture followed by three bad ones.")}
<div class="cmd">python3 -m bw_model.project {gw} 4     # 4-gameweek horizon</div>
</div>

<h2>3 · Team news — the part that actually wins points <span class="when">Thursday / Friday</span></h2>
<blockquote><b>Why this section matters more than the rest.</b> This model's only
demonstrated skill is predicting <i>who plays</i>. Conditional on a player starting it has
<b>no useful idea</b> how many points he'll score (R² is negative on starters). So the
highest-value thing you can do is feed it better availability information — which is exactly
what these skills do.</blockquote>
<div class="card">
{step(7,"Injuries and suspensions","Who is out, who is back, and is a returning player fit "
 "enough to actually start rather than be an hour off the bench?")}
<div class="cmd">python3 -m bw_model.availability --squad ledger    # injuries, rotation, market
Run skill:  fpl-injury-watch                      # web sources the API misses</div>
{step(8,"Rotation and starter risk",
 "An available player is not necessarily a starting player. Midweek European or cup fixtures "
 "are the usual cause.")}
<div class="cmd">Run skill:  fpl-starter-check</div>
{step(9,"Combined pre-deadline pass (do this last)",
 "Cross-checks availability against predicted line-ups after the Friday press conferences. "
 "This is your final gate before the deadline.")}
<div class="cmd">Run skill:  fpl-lineup-check</div>
{step(10,"Price moves","Rises and falls are small per week but compound into team value, which "
 "is future flexibility. Buy ahead of a rise where you were going to buy anyway.")}
<div class="cmd">Run skill:  fpl-price-watch</div>
</div>

<h2>4 · Transfers <span class="when">Wednesday → deadline</span></h2>
<div class="card">
<h3>The decision rule</h3>
<ul>
<li><b>A hit must clear −4 over the horizon, not just this week.</b> Compare the EP gain
across the next 3–4 gameweeks against the 4 points you pay.</li>
<li><b>Free transfers bank up to 5</b> (1 + 4 extra). A saved transfer has real option value —
roughly 1.5–2 points by common solver convention — so rolling is often better than a
marginal move.</li>
<li><b>Never transfer on EP alone.</b> The model's EP <i>ordering</i> is informative; the
<i>values</i> are rough. A 0.3 EP difference is noise, not a reason to act.</li>
<li><b>Selling loses you money.</b> You sell at purchase price plus half of any rise
(<code>transfers_sell_on_fee 0.5</code>), so churn quietly erodes team value.</li>
</ul>
<h3>Red flags that justify a hit</h3>
<ul>
<li>A player is injured, suspended, or flagged and will not play</li>
<li>A starter has clearly lost his place (not one rested week — check the trend)</li>
<li>A price fall is imminent on someone you were selling anyway</li>
</ul>
</div>

<h2>5 · Chips <span class="when">assess every week, fire rarely</span></h2>
<div class="card">
<p>Available in this gameweek: {chips_html}</p>
<div class="cmd">python3 model/chip_watch.py --gw {gw}    # scans for doubles/blanks + expiry warnings</div>
<p class="dim">Eight chips this season — two of each type, one usable in GW1–19 and one in
GW20–38. The split means an unused first-half chip is <b>lost</b>, so they cannot be hoarded
indefinitely.</p>
{chip_verdict}
<h3>When each chip is actually worth playing</h3>
<table>
 <tr><th>chip</th><th>fire it when</th><th>not when</th></tr>
 <tr><td><b>Bench Boost</b></td>
  <td>A double gameweek where all 15 players have 2 fixtures and are fit</td>
  <td>Any week your bench has rotation risks or blanks</td></tr>
 <tr><td><b>Triple Captain</b></td>
  <td>A premium attacker with two fixtures, ideally both at home to weak defences</td>
  <td>A single gameweek — you are spending a chip for ~3.6 expected points</td></tr>
 <tr><td><b>Free Hit</b></td>
  <td>A big blank gameweek where you cannot field 11 players</td>
  <td>As a substitute for planning; it reverts your squad next week</td></tr>
 <tr><td><b>Wildcard</b></td>
  <td>Your squad structure is broken (4+ transfers needed), or ahead of a
   known good fixture swing</td>
  <td>Early, in a panic, over one or two bad results</td></tr>
</table>
<blockquote>Double gameweeks are not yet scheduled — they appear once cup rounds are drawn
and fixtures are postponed, typically from around GW18 onward. That is the argument for
patience with the first-half chips, balanced against losing them at GW19.</blockquote>
</div>

<h2>6 · Final XI, captain and bench order <span class="when">deadline day</span></h2>
<div class="card">
{step(11,"Pick the starting XI",
 "Prefer high P(start) over marginally higher EP. A 0.2 EP edge is worthless if the player "
 "has a 60% chance of starting.")}
{step(12,"Choose the captain on ceiling, not floor",
 "The model ranks by expected points, which rewards a high floor — it will happily suggest a "
 "defender. Captaincy is about upside, which this model cannot see. Prefer a premium "
 "attacker with a good fixture, and require a high P(start): a captain who does not play is "
 "a double-weighted zero.")}
{step(13,"Set the vice-captain deliberately",
 "The VC is doubled only if the captain does not play at all. Pick someone in a DIFFERENT "
 "match to your captain where possible, so one postponement or benching does not take out "
 "both.")}
{step(14,"Order the bench",
 "Autosubs fire in bench order. Put the player most likely to start first. Your backup "
 "goalkeeper only ever substitutes for your goalkeeper, so his position in the order is "
 "irrelevant.")}
</div>

<h2>7 · This gameweek's fixtures</h2>
<div class="card">
<p class="dim">Difficulty is FPL's own 1–5 rating (lower is easier). Doubles:
<b>{", ".join(dgw) if dgw else "none"}</b> · Blanks: <b>{", ".join(blk) if blk else "none"}</b></p>
<table><tr><th>fixture</th><th class="num">home diff</th><th class="num">away diff</th>
<th>kick-off</th></tr>{fx_rows}</table>
</div>

<h2>8 · Record the decision</h2>
<div class="card">
<label class="cb"><input type="checkbox"> Score and rank logged for the previous gameweek</label>
<label class="cb"><input type="checkbox"> Data refreshed (bootstrap + fixtures)</label>
<label class="cb"><input type="checkbox"> Projections and drafts rebuilt</label>
<label class="cb"><input type="checkbox"> Injuries checked (<code>fpl-injury-watch</code>)</label>
<label class="cb"><input type="checkbox"> Rotation checked (<code>fpl-starter-check</code>)</label>
<label class="cb"><input type="checkbox"> Line-ups checked after press conferences
 (<code>fpl-lineup-check</code>)</label>
<label class="cb"><input type="checkbox"> Transfer decided (or deliberately rolled)</label>
<label class="cb"><input type="checkbox"> Chip decision made and recorded</label>
<label class="cb"><input type="checkbox"> XI, captain, vice and bench order set</label>
<label class="cb"><input type="checkbox"> Final team confirmed in the ledger</label>
</div>

<div class="foot">
<b>One command for all of this:</b> <code>python3 weekly.py --gw {gw} --squad ledger</code> &mdash;
runs the steps in the order that matters (market scan BEFORE projecting) and cannot drift.<br>
<b>Before changing the model, read <code>LEARNINGS.md</code></b> &mdash; metric resolutions, the
backtest-vs-live split, and the four recurring bug classes. Run
<code>tests/test_core.py</code>, <code>test_gate.py</code>, <code>test_market.py</code> and
<code>test_squad.py</code> after any change.<br><br>
Generated by <code>model/render_weekly.py --gw {gw}</code> · deadline, fixtures and chip
windows read live from <code>data/bootstrap.json</code><br>
Artefacts for this gameweek live in <code>season/gw{gw:02d}/</code> ·
model explainer: <code>reports/model-maths.html</code>
</div>
</div></body></html>"""
    out_dir = ROOT / "season" / f"gw{gw:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "weekly-checklist.html"
    out.write_text(html)
    print(f"wrote {out.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int, required=True)
    ap.add_argument("--squad", default=None,
                    help="comma-separated web_names to audit against the market intel")
    a = ap.parse_args()
    render(a.gw, [x.strip() for x in a.squad.split(",")] if a.squad else None)
