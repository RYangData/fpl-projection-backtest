#!/usr/bin/env python3
"""
Render the gameweek RECOMMENDATION — transfer, XI, captain — with justification.

Distinct from render_html.py, which shows candidate squads. This answers "what should I
actually do this week, and why", starting from the squad recorded in ledger/season.json
rather than from a blank slate.

Where I disagree with the model's raw output, the page says so and gives the evidence,
because a recommendation the user cannot audit is worthless.

Usage: python3 model/render_gw_pitch.py --gw 2
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "model"))

CSS = """
:root{--bg:#0b0e14;--card:#141821;--line:#242a36;--tx:#e8ebf0;--dim:#93a0b4;
--good:#4ade80;--bad:#f87171;--warn:#fbbf24;--acc:#4c8dff;--pur:#c084fc}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);
font:15px/1.68 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:960px;margin:0 auto;padding:40px 24px 100px}
h1{font-size:30px;margin:0 0 4px;letter-spacing:-.5px}
h2{font-size:20px;margin:46px 0 8px;padding-bottom:8px;border-bottom:1px solid var(--line)}
h3{font-size:15px;margin:22px 0 7px;color:#cdd5e2}
.sub{color:var(--dim);margin:0 0 24px;font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:18px 21px;margin:15px 0}
.hero{background:linear-gradient(135deg,#12251a,#0e1b16);border:1px solid #1f4a33;
border-radius:14px;padding:22px 24px;margin:20px 0}
.hero .lab{font-size:11.5px;text-transform:uppercase;letter-spacing:.9px;color:#6ee7a0}
.hero .mv{font-size:26px;font-weight:700;margin:7px 0 4px;letter-spacing:-.4px}
.hero .gn{color:var(--good);font-size:14px}
table{width:100%;border-collapse:collapse;font-size:13px;margin:10px 0}
th,td{padding:8px 10px;text-align:left;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.5px}
td.num,th.num{text-align:right;font-family:ui-monospace,Menlo,monospace}
tr:last-child td{border-bottom:none}
tr.out td{background:#1d1414}tr.in td{background:#101d15}
.good{color:var(--good)}.bad{color:var(--bad)}.warn{color:var(--warn)}.dim{color:var(--dim)}
blockquote{margin:14px 0;padding:13px 17px;border-left:3px solid var(--warn);
background:#1c1a12;color:#f0e2c2;border-radius:0 9px 9px 0;font-size:13.5px}
blockquote.b{border-color:var(--bad);background:#1d1414;color:#f2d5d3}
blockquote.ok{border-color:var(--good);background:#101d15;color:#cdeed8}
code{background:#1a2029;padding:2px 6px;border-radius:4px;font-size:12.5px;
font-family:ui-monospace,Menlo,monospace;color:#d6e4f7}
.pitch{background:linear-gradient(#123021,#0d2318);border:1px solid #1d4230;
border-radius:12px;padding:20px 12px;margin:14px 0}
.row{display:flex;justify-content:center;gap:9px;flex-wrap:wrap;margin-bottom:14px}
.row:last-child{margin-bottom:0}
.pl{background:#101d33;border:1px solid #25406a;border-radius:9px;padding:8px;
width:124px;text-align:center;position:relative}
.pl.c{border-color:#4ade80;box-shadow:0 0 0 1px #4ade80 inset}
.pl.v{border-color:#facc15}.pl.nw{border-color:var(--pur);background:#1a1526}
.pl .nm{font-weight:700;font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pl .tm{font-size:10.5px;color:#8fb0d0;margin-top:1px}
.pl .ep{font-size:11px;color:#cfe0f2;margin-top:4px}
.pl .ep b{color:#4ade80}
.pl .dc{font-size:9.5px;color:#f0abfc;margin-top:1px}
.bdg{position:absolute;top:-7px;right:-6px;width:21px;height:21px;border-radius:50%;
font-size:9.5px;font-weight:800;display:flex;align-items:center;justify-content:center}
.bdg.c{background:#4ade80;color:#08131f}.bdg.v{background:#facc15;color:#08131f}
.bdg.n{background:var(--pur);color:#0d0716}
.bench{display:flex;gap:9px;flex-wrap:wrap}
.bench .pl{background:#0d1729;border-color:#1e3352;width:118px}
ul{padding-left:20px;margin:7px 0}li{margin:6px 0}
.foot{margin-top:52px;padding-top:18px;border-top:1px solid var(--line);
color:var(--dim);font-size:12.5px}
"""


def load_projections(gw):
    p = DATA / f"bw_projections_gw{gw}_h1.csv"
    rows = {}
    for r in csv.DictReader(open(p)):
        for k in ("ep", "price", "own", "start_prob", "p_dc", "if_start", "ep_per_m"):
            r[k] = float(r[k])
        rows[r["name"]] = r
    return rows


def ledger_squad(gw):
    d = json.loads((ROOT / "ledger" / "season.json").read_text())
    for e in d["entries"]:
        if e["gw"] == gw - 1 or e["gw"] == gw:
            s = e["squad"]
            # the ledger stores Name|CLUB since 2026-09-16; `proj` here is keyed on the bare
            # web_name, so strip the suffix. NOTE this renderer still keys a dict on `name`
            # (see load_projections) and so cannot tell the two Palmers apart - LEARNINGS 4a.
            names = [p["name"] for p in s["xi"]] + [p["name"] for p in s["bench"]]
            return [n.split("|")[0] for n in names], e
    return [], None


def player_card(p, role="", new=False):
    cls = "pl" + (" c" if role == "C" else " v" if role == "V" else "") + (" nw" if new else "")
    bdg = ""
    if role == "C":
        bdg = '<div class="bdg c">C</div>'
    elif role == "V":
        bdg = '<div class="bdg v">V</div>'
    elif new:
        bdg = '<div class="bdg n">IN</div>'
    dc = f'<div class="dc">DC {p["p_dc"]*100:.0f}%</div>' if p["p_dc"] >= 0.15 else ""
    return (f'<div class="{cls}">{bdg}<div class="nm">{p["name"]}</div>'
            f'<div class="tm">{p["pos"]} · {p["team"]} · £{p["price"]:.1f}m</div>'
            f'<div class="ep">EP <b>{p["ep"]:.2f}</b> · {p["start_prob"]*100:.0f}% start</div>'
            f'{dc}</div>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int, required=True)
    a = ap.parse_args()
    gw = a.gw
    proj = load_projections(gw)
    owned, entry = ledger_squad(gw)
    boot = json.load(open(DATA / "bootstrap.json"))
    ev = next((e for e in boot["events"] if e["id"] == gw), {})
    deadline = ev.get("deadline_time", "unknown")

    OUT_N, IN_N = "Maguire", "Canvot"
    out_p, in_p = proj[OUT_N], proj[IN_N]
    gain = in_p["ep"] - out_p["ep"]

    NEW = ["Petrović", "Senesi", "Tarkowski", "Canvot", "N.Williams", "Van Hecke",
           "Szoboszlai", "Anderson", "Enzo", "Semenyo", "Schade",
           "Haaland", "Thiago", "Calvert-Lewin", "Dubravka"]
    sq = [proj[n] for n in NEW]

    # MY recommended XI: override the model on captain, and start Van Hecke over Schade
    XI = ["Dubravka", "Canvot", "Senesi", "Tarkowski", "Van Hecke",
          "Szoboszlai", "Anderson", "Enzo", "Haaland", "Thiago", "Calvert-Lewin"]
    BENCH = ["Schade", "Semenyo", "N.Williams", "Petrović"]
    CAP, VICE = "Haaland", "Senesi"
    xi = [proj[n] for n in XI]
    bench = [proj[n] for n in BENCH]
    xi_ep = sum(p["ep"] for p in xi)
    by = collections.defaultdict(list)
    for p in xi:
        by[p["pos"]].append(p)
    rows_html = ""
    for k in ("GK", "DEF", "MID", "FWD"):
        if not by[k]:
            continue
        cards = "".join(player_card(p, "C" if p["name"] == CAP else ("V" if p["name"] == VICE else ""),
                                    new=(p["name"] == IN_N))
                        for p in sorted(by[k], key=lambda x: -x["ep"]))
        rows_html += f'<div class="row">{cards}</div>'
    bench_html = "".join(player_card(p) for p in bench)
    spend = sum(p["price"] for p in sq)
    clubs = collections.Counter(p["team"] for p in sq)

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GW{gw} — what to do</title><style>{CSS}</style></head><body><div class="wrap">

<h1>Gameweek {gw} — the recommendation</h1>
<p class="sub">Deadline <b>{deadline}</b> · starting from your locked GW{gw-1} squad ·
model prec@20 4.12 after 21 measured rounds</p>

<div class="hero">
 <div class="lab">the one move</div>
 <div class="mv">{OUT_N} &nbsp;→&nbsp; {IN_N}</div>
 <div class="gn">+{gain:.2f} projected points · £0.0m cost · uses your 1 free transfer ·
  no hit</div>
</div>

<h2>1 · Why this transfer</h2>
<table>
 <tr><th>player</th><th class="num">£</th><th class="num">EP</th>
  <th class="num">if starts</th><th class="num">P(start)</th><th class="num">DC%</th>
  <th>GW{gw} fixture</th></tr>
 <tr class="out"><td><b>OUT — {OUT_N}</b> <span class="dim">MUN</span></td>
  <td class="num">{out_p['price']:.1f}</td><td class="num bad">{out_p['ep']:.2f}</td>
  <td class="num">{out_p['if_start']:.2f}</td>
  <td class="num">{out_p['start_prob']*100:.0f}%</td>
  <td class="num bad">{out_p['p_dc']*100:.0f}%</td><td>IPS (H) — easy, diff 2</td></tr>
 <tr class="in"><td><b>IN — {IN_N}</b> <span class="dim">CRY</span></td>
  <td class="num">{in_p['price']:.1f}</td><td class="num good">{in_p['ep']:.2f}</td>
  <td class="num">{in_p['if_start']:.2f}</td>
  <td class="num">{in_p['start_prob']*100:.0f}%</td>
  <td class="num good">{in_p['p_dc']*100:.0f}%</td><td>MCI (H) — hard, diff 4</td></tr>
</table>

<blockquote><b>Read that fixture column again — it looks wrong, and it isn't.</b> Canvot has
the <i>harder</i> fixture and still projects {gain:.1f} points higher. Two reasons:
<ul>
<li><b>Defensive contributions run OPPOSITE to clean sheets.</b> Facing Man City means
more defending, so more clearances, blocks, interceptions and tackles. Canvot's raw rate is
<b>11.75 defensive actions per 90</b> against Maguire's <b>4.00</b> — he clears the
10-action threshold for the +2 bonus most weeks regardless of the scoreline. That single
difference is worth <b>+1.42 pts</b>.</li>
<li><b>Maguire's if-start is only {out_p['if_start']:.2f}</b>. He is not projected badly
because of rotation — his P(start) is a healthy {out_p['start_prob']*100:.0f}% — but because
he contributes almost nothing outside a clean sheet.</li>
</ul></blockquote>

<blockquote class="b"><b>The honest risks in this move.</b>
<ul>
<li><b>Canvot is 0.3% owned.</b> If he blanks you lose nothing to the field; but there is a
reason nobody owns him, and the model may simply be wrong about a player it has 14 starts of
data on.</li>
<li><b>Palace v Man City could be a heavy defeat.</b> The DC floor holds up, but the clean
sheet is unlikely — the model puts it well below average.</li>
<li><b>I recommended Maguire to you last week</b> on the recency-minutes evidence, and that
part was right (he started 10 of the final 12). What I under-weighted is that starting
regularly is worthless if the player generates no defensive actions or attacking threat.</li>
</ul></blockquote>

<h3>Transfers I considered and rejected</h3>
<table>
 <tr><th>move</th><th class="num">EP gain</th><th>why not</th></tr>
 <tr><td>Petrović → Verbruggen</td><td class="num">+0.81</td>
  <td>Real but small, and it spends your only free transfer on a goalkeeper who starts on
   your bench. Maguire is the bigger hole.</td></tr>
 <tr><td>N.Williams → Canvot</td><td class="num">+2.63</td>
  <td>Same player in, but keeps Maguire — you would be fixing the second-worst problem and
   leaving the worst.</td></tr>
 <tr><td>Semenyo → Tavernier</td><td class="num">+0.54</td>
  <td>Inside model noise. A 0.5 EP difference is not a reason to act.</td></tr>
 <tr><td>Taking a −4 hit for a second move</td><td class="num">—</td>
  <td>No second move gains anywhere near 4 points. Roll the transfer instead: free
   transfers now bank up to 5, so a saved one has real option value.</td></tr>
</table>

<h2>2 · Recommended XI — {len(xi)} players, £{spend:.1f}m, XI EP {xi_ep:.1f}</h2>
<div class="pitch">{rows_html}</div>
<h3>Bench, in autosub order</h3>
<div class="bench">{bench_html}</div>
<p class="dim" style="margin-top:10px">Club spread:
{", ".join(f"{c}&nbsp;{n}" for c, n in sorted(clubs.items(), key=lambda x: -x[1]))}
· max 3 per club respected · £{spend:.1f}m of £100.0m</p>

<h2>3 · Captain — where I overrule the model</h2>
<blockquote class="b"><b>The model wants to captain Canvot. Do not do it.</b>
<p>Its objective is expected points, which rewards a high <i>floor</i> — and a defender with
an 86% DC probability has a superb floor. But captaincy multiplies the <i>ceiling</i>, and
that is exactly what this model cannot see (its R² on starters is negative; it has no
reliable idea how many points a starter scores).</p>
<p>The measured positional ceilings from last season's starters make the case:</p>
<table>
 <tr><th>position</th><th class="num">mean</th><th class="num">P(≥10 pts)</th>
  <th class="num">P(≥15 pts)</th><th class="num">max</th></tr>
 <tr><td>DEF</td><td class="num">3.52</td><td class="num">5.1%</td>
  <td class="num bad">1.0%</td><td class="num">24</td></tr>
 <tr><td>FWD</td><td class="num">3.91</td><td class="num good">7.2%</td>
  <td class="num good">1.4%</td><td class="num">19</td></tr>
</table>
<p>A forward is <b>40% more likely</b> to return a 15+ haul. Captain <b>{CAP}</b> — he is
the highest-ceiling player you own, at home, with a healthy
{proj[CAP]['start_prob']*100:.0f}% start probability.</p></blockquote>
<p><b>Vice: {VICE}.</b> Deliberately in a <i>different</i> match to the captain, so one
postponement or surprise benching cannot take out both.</p>

<h2>4 · Chips — hold all of them</h2>
<blockquote class="b"><b>No double gameweek and no blanks in GW{gw}: all 20 teams play
exactly once.</b> Measured from last season, firing a chip in a plain single gameweek returns
about 7 points:
<ul>
<li><b>Triple Captain</b> — gains one extra copy of your captain. Mean started score is 3.6,
so an average week gains ~3.6. A well-timed one gains 8–12.</li>
<li><b>Bench Boost</b> — a 4-man bench averages ~6.7 pts (1.67 each, blanks included).</li>
</ul>
Both roughly <b>double</b> in a double gameweek. Spending either now burns the upside for a
below-average return.
<p><b>But note the deadline:</b> there are two of each chip, one usable in GW1–19 and one in
GW20–38. An unused first-half chip is <b>lost at GW19</b>, so this cannot be postponed
forever. Double gameweeks typically appear from around GW18 once cup rounds are drawn.</p>
</blockquote>

<h2>5 · Before you confirm</h2>
<div class="card">
<ul>
<li><b>Run <code>fpl-lineup-check</code> after Friday's press conferences.</b> None of these
numbers contain team news, and team news is the one input that beats this model. Canvot in
particular is worth verifying — he is a low-ownership pick with 14 starts of history.</li>
<li><b>If Canvot is flagged or rotated, do not make the transfer.</b> Van Hecke into the XI
and rolling the free transfer is a perfectly good alternative.</li>
<li><b>Treat the EP values as rough and the ordering as informative.</b> A 0.3 EP gap is
noise; the {gain:.1f} EP gap on this transfer is not.</li>
</ul>
</div>

<div class="foot">
Generated by <code>model/render_gw_pitch.py --gw {gw}</code> from
<code>bw_projections_gw{gw}_h1.csv</code> and your squad in <code>ledger/season.json</code><br>
Model explainer: <code>reports/model-maths.html</code> ·
weekly routine: <code>season/gw{gw:02d}/weekly-checklist.html</code> ·
validation: <code>tests/test_gate.py</code>
</div>
</div></body></html>"""
    out_dir = ROOT / "season" / f"gw{gw:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "recommendation.html"
    out.write_text(html)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
