#!/usr/bin/env python3
"""
Render a matchweek team sheet as standalone HTML.

Scalable by design: one file per gameweek (`teams/gw01.html`, `gw02.html`, ...), and
each file holds MULTIPLE DRAFTS as tabs, so a single matchweek can carry several
candidate teams (A/B/C/D) that you flip between.

Usage:
    python3 model/render_html.py --gw 1
Reads  data/drafts_gw<N>.json   (written by pick_squad.py)
Writes teams/gw<NN>.html        (+ refreshes teams/index.html)
"""
import argparse, json, datetime, re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "teams"

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font:14px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
 background:#0b1220;color:#e6edf5;padding:24px}
.wrap{max-width:1180px;margin:0 auto}
h1{font-size:23px;letter-spacing:-.2px}
.sub{color:#7d9ec4;margin:4px 0 18px;font-size:13px}
.bar{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:20px}
.bar div{background:#14243c;border:1px solid #22375a;border-radius:8px;padding:7px 13px;font-size:12px}
.bar b{color:#4ade80}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:16px}
.tab{background:#14243c;border:1px solid #22375a;color:#a9c4e0;border-radius:8px 8px 0 0;
 padding:9px 15px;cursor:pointer;font-size:13px;font-weight:600}
.tab.on{background:#1d3557;color:#fff;border-color:#3b6ea5}
.tab .m{display:block;font-size:11px;font-weight:400;color:#7d9ec4;margin-top:2px}
.tab.on .m{color:#bcd6ee}
.panel{display:none}.panel.on{display:block}
.meta{display:flex;gap:9px;flex-wrap:wrap;margin-bottom:16px;font-size:12px}
.meta span{background:#0f1c30;border:1px solid #1e3352;border-radius:6px;padding:5px 11px}
.pitch{background:linear-gradient(#123021,#0d2318);border:1px solid #1d4230;
 border-radius:12px;padding:22px 14px;margin-bottom:18px}
.row{display:flex;justify-content:center;gap:10px;flex-wrap:wrap;margin-bottom:16px}
.row:last-child{margin-bottom:0}
.card{background:#101d33;border:1px solid #25406a;border-radius:9px;padding:9px;
 width:132px;position:relative;text-align:center}
.card.c{border-color:#4ade80;box-shadow:0 0 0 1px #4ade80 inset}
.card.v{border-color:#facc15}
.nm{font-weight:700;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tm{font-size:11px;color:#8fb0d0;margin-top:1px}
.st{font-size:11px;color:#cfe0f2;margin-top:5px}
.st b{color:#4ade80}
.dc{font-size:10px;color:#f0abfc;margin-top:2px}
.badge{position:absolute;top:-7px;right:-6px;width:22px;height:22px;border-radius:50%;
 font-size:10px;font-weight:800;display:flex;align-items:center;justify-content:center}
.badge.c{background:#4ade80;color:#08131f}.badge.v{background:#facc15;color:#08131f}
h3{font-size:12px;text-transform:uppercase;letter-spacing:.9px;color:#7d9ec4;margin:16px 0 9px}
.bench{display:flex;gap:10px;flex-wrap:wrap}
.bench .card{background:#0d1729;border-color:#1e3352;width:124px}
table{width:100%;border-collapse:collapse;font-size:12px;margin-top:6px}
table.why th{text-align:left;color:#7d9ec4;font-size:11px;text-transform:uppercase;
 letter-spacing:.6px;padding:6px 9px;border-bottom:1px solid #22375a}
table.why td{padding:9px;border-bottom:1px solid #16273f;vertical-align:top}
table.why td.num{text-align:right;font-variant-numeric:tabular-nums;color:#cfe0f2;width:52px}
table.why td.rs{color:#b8cde4;line-height:1.55}
table.why td.rs b{color:#4ade80}
table.why .warn{color:#fbbf24}
table.why .pp{display:block;font-size:11px;color:#7d9ec4;font-weight:400;margin-top:2px}
.caveat{background:#241a10;border:1px solid #5c4420;border-left:3px solid #fbbf24;
 border-radius:0 9px 9px 0;padding:13px 16px;margin-bottom:18px;font-size:12.5px;
 line-height:1.65;color:#f0dfc0}
.caveat b{color:#fcd34d}
.caveat code{background:#3a2c14;padding:1px 5px;border-radius:4px;font-size:11.5px}
th,td{text-align:left;padding:6px 9px;border-bottom:1px solid #1a2c47}
th{color:#7d9ec4;font-weight:600;font-size:11px;text-transform:uppercase}
.ok{color:#4ade80;font-weight:700}.bad{color:#f87171;font-weight:700}
.note{background:#131f36;border-left:3px solid #3b6ea5;padding:11px 14px;border-radius:0 7px 7px 0;
 font-size:12px;color:#b9d0e6;margin-top:16px}
.note b{color:#e6edf5}
a{color:#7dd3fc}
"""

JS = """
function pick(i){
 document.querySelectorAll('.tab').forEach((t,j)=>t.classList.toggle('on',i===j));
 document.querySelectorAll('.panel').forEach((p,j)=>p.classList.toggle('on',i===j));
}
"""


def justify(p):
    """Why this player is here, derived from the model's own numbers.

    Deliberately mechanical: each clause is triggered by a threshold on a field the model
    actually computed, so the reasoning is traceable rather than narrated. If the numbers
    change, the justification changes with them.
    """
    bits = []
    ep, price, own = float(p["ep"]), float(p["price"]), float(p["own"])
    pdc, sp = float(p.get("p_dc", 0)), float(p.get("start_prob", 0))
    epm = ep / price if price else 0

    if sp >= 0.85:
        bits.append(f"<b>nailed</b> — P(start) {sp*100:.0f}%")
    elif sp >= 0.70:
        bits.append(f"likely starter — P(start) {sp*100:.0f}%")
    else:
        bits.append(f"<span class='warn'>rotation risk — P(start) only {sp*100:.0f}%</span>")

    if pdc >= 0.55:
        bits.append(f"<b>defensive-contribution machine</b> — {pdc*100:.0f}% chance of the "
                    f"+2 DC bonus, which pays whether or not the team keeps a clean sheet")
    elif pdc >= 0.30:
        bits.append(f"useful DC floor — {pdc*100:.0f}% chance of +2")

    if epm >= 0.90:
        bits.append(f"<b>best-value band</b> — {epm:.2f} EP per £m")
    elif epm >= 0.75:
        bits.append(f"good value — {epm:.2f} EP per £m")
    elif price >= 9.0:
        bits.append(f"<span class='warn'>premium price — only {epm:.2f} EP per £m; the model "
                    f"does not think the ceiling justifies the cost</span>")

    if own <= 3.0:
        bits.append(f"differential — {own:.1f}% owned, so a return gains rank on the field")
    elif own >= 40.0:
        bits.append(f"heavily owned ({own:.0f}%) — captaincy here protects rank rather than "
                    f"gaining it")

    if p.get("role") == "C":
        bits.append("<b>captain</b>: highest EP × P(start) in the XI — the weighting matters "
                    "because a captain who does not start is a double-weighted zero")
    elif p.get("role") == "V":
        bits.append("<b>vice</b>: second on EP × P(start)")
    return " · ".join(bits)


def card(p, bench=False):
    role = p.get("role", "")
    cls = "card" + (" c" if role == "C" else " v" if role == "V" else "")
    badge = ""
    if role == "C":
        badge = '<div class="badge c">C</div>'
    elif role == "V":
        badge = '<div class="badge v">V</div>'
    dc = f'<div class="dc">DC {p["p_dc"]*100:.0f}%</div>' if float(p.get("p_dc", 0)) >= 0.15 else ""
    return (f'<div class="{cls}">{badge}<div class="nm">{p["name"]}</div>'
            f'<div class="tm">{p["pos"]} · {p["team"]} · £{p["price"]:.1f}m</div>'
            f'<div class="st">EP <b>{p["ep"]:.1f}</b> · own {p["own"]:.0f}%</div>{dc}</div>')


def panel(d, i):
    by = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for p in d["xi"]:
        by[p["pos"]].append(p)
    rows = "".join(
        f'<div class="row">{"".join(card(p) for p in by[k])}</div>'
        for k in ("GK", "DEF", "MID", "FWD") if by[k])
    chk = d.get("checks", {})
    chk_rows = "".join(
        f'<tr><td>{k}</td><td class="{"ok" if v else "bad"}">{"PASS" if v else "FAIL"}</td></tr>'
        for k, v in chk.items())
    clubs = ", ".join(f"{c}&nbsp;{n}" for c, n in sorted(d["clubs"].items(), key=lambda x: -x[1]))
    return f"""<div class="panel{' on' if i==0 else ''}">
 <div class="meta">
  <span>Formation <b>{d['formation']}</b></span><span>Spend <b>£{d['spend']}m</b></span>
  <span>XI EP <b>{d['xi_ep']}</b></span><span>Captain <b>{d['captain']}</b></span>
  <span>Vice <b>{d['vice']}</b></span><span>Total ownership <b>{d['own_sum']}%</b></span>
 </div>
 <div class="pitch">{rows}</div>
 <h3>Bench (autosub order)</h3>
 <div class="bench">{''.join(card(p, True) for p in d['bench'])}</div>
 <h3>Why each pick — generated from the model's own numbers</h3>
 <table class="why">
  <tr><th>Player</th><th>£</th><th>EP</th><th>Reasoning</th></tr>
  {''.join(f'<tr><td><b>{p["name"]}</b><span class="pp">{p["pos"]} {p["team"]}</span></td>'
           f'<td class="num">{p["price"]:.1f}</td><td class="num">{p["ep"]:.2f}</td>'
           f'<td class="rs">{justify(p)}</td></tr>' for p in d["xi"])}
 </table>
 <h3>Constraint check</h3>
 <table>{chk_rows}</table>
 <h3>Club spread</h3><div class="meta"><span>{clubs}</span></div>
</div>"""


SRC = None
TAG = None


def render(gw):
    src = DATA / (SRC or f"drafts_gw{gw}.json")
    drafts = json.load(open(src))
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tabs = "".join(
        f'<div class="tab{" on" if i==0 else ""}" onclick="pick({i})">{d["label"]}'
        f'<span class="m">XI EP {d["xi_ep"]} · £{d["spend"]}m · {d["formation"]}</span></div>'
        for i, d in enumerate(drafts))
    panels = "".join(panel(d, i) for i, d in enumerate(drafts))
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FPL GW{gw} — Team Sheet</title><style>{CSS}</style></head><body><div class="wrap">
<h1>⚽ FPL 2026/27 — Gameweek {gw}</h1>
<div class="sub">{len(drafts)} candidate drafts · generated {ts} · deadline Fri 21 Aug 2026 17:30 UTC</div>
<div class="bar">
 <div>Fitted P(start) <b>logistic</b></div><div>Budget <b>£100.0m</b></div>
 <div>prec@20 <b>4.04</b></div><div>DC <b>NB (MID/FWD)</b></div>
 <div>Validated <b>walk-forward</b></div>
</div>
<div class="caveat">
<b>Read this before acting on the squad above.</b> The model was rebuilt and re-validated on
21 Aug 2026 (11-agent review, 10 measured iterations). Its honest standing:
<br>&bull; <b>Almost all of its measured skill is in predicting who PLAYS</b>, not how many points
a starter scores. Scored on starters only it returns <b>R&sup2; &minus;0.233</b> — worse than
predicting the mean. Treat the EP <i>ordering</i> as useful and the EP <i>values</i> as rough.
<br>&bull; It <b>does not beat</b> <code>minutes &times; points-per-game</code> by a statistically
significant margin, and FPL's own published <code>xP</code> outscores it (6.98 vs 4.30 prec@20).
FPL has team news and lineup intelligence this model does not.
<br>&bull; <b>No team news is in these numbers.</b> Run the <code>fpl-lineup-check</code> skill
before the deadline — that is where the real edge is, not in the maths.
<br>&bull; The <b>premium-price verdict is a hypothesis, not a finding</b>: EP per £m falls
monotonically with price here, so the optimiser avoids £9m+ players and leaves money unspent.
The model has no way to value a rare 15-point haul, which is exactly what premiums are bought for.
</div>
<div class="tabs">{tabs}</div>
{panels}
<div class="note"><b>How to read this.</b> <b>EP</b> = expected points for the gameweek — the
model's <i>true total</i>, i.e. already multiplied by P(start) plus a bench-appearance term.
<b>DC%</b> = probability of the +2 Defensive Contribution bonus. Green ring = captain, yellow = vice.
<br><br><b>The model.</b> A faithful re-implementation of the FPL Benchwarmers 26/27 methodology,
reverse-engineered from the published workbook and rebuilt in Python:
<br>&bull; <b>Clean sheets</b> — Poisson at k=0: <code>P(CS)=e^-&lambda;</code>; two-or-more conceded via the
tail <code>1-e^-&lambda;(1+&lambda;)</code>, with &lambda; = team xGC/90 scaled to minutes-per-start.
<br>&bull; <b>Defensive Contribution</b> — threshold 10 (DEF) / 12 (MID,FWD) on real per-90
defensive actions. <b>Negative binomial</b> for MID/FWD (counts are overdispersed, so a Poisson
tail understates threshold-clearing: MID actual 0.214 vs Poisson 0.179), <b>Poisson</b> for DEF,
which per-player out-of-sample calibration showed fits defenders better. The DC fixture term runs
<b>opposite</b> to clean sheets — a hard opponent means more defending (DEF 7.72 DC vs strong
attacks, 7.19 vs weak) while clean sheets collapse (0.201 vs 0.342).
<br>&bull; <b>Understat repair</b> — <code>corrected = r&times;(0.8182+0.0909r)</code>, a quadratic that
compresses the tails because Understat overstates weak attacks and understates strong defences.
<br>&bull; <b>Cross-season rolling window</b> — one continuous 76-gameweek axis over two seasons, so a
"last 6 gameweeks" window at the August boundary uses real data instead of resetting to empty.
<br>&bull; <b>Fixture multipliers</b> — opponent stat vs league average (the opponent-attack term is
reflected as <code>1+(1-ratio)</code>); &plusmn;5% home/away; assists inflated <b>39%</b> for FPL
"fantasy assists"; team nudges and the 1.1 goals boost applied before the Understat repair.
<br><br><b>Where we deliberately differ.</b> The original has verified defects we did not copy: the
team nudge is dropped from its bonus term, home/away is applied twice to substitutes, and red cards
are disabled. We also gate the bench-appearance route on P(start), without which unavailable
players accrue phantom points.
<br><br><b>Caveats.</b> Projections rest on 2024-25 and 2025-26 rates — no 2026/27 form exists yet.
Goals and assists are modelled as <code>rate&times;points</code> rather than <code>P(&ge;1)</code>,
which mildly over-counts high-xG forwards (a bias shared with the original). Predicted lineups are
<i>not</i> confirmed teamsheets — those land ~1h before kickoff, after the deadline.</div>
</div><script>{JS}</script></body></html>"""
    OUT.mkdir(exist_ok=True)
    p = OUT / (f"gw{gw:02d}" + (TAG or "") + ".html")
    p.write_text(html)
    return p


def index():
    files = sorted(OUT.glob("gw*.html"))
    def _label(f):
        m = re.match(r"gw(\d+)(?:-(.*))?$", f.stem)
        if not m:
            return f.stem
        gw = int(m.group(1))
        variant = (m.group(2) or "").replace("-", " ").strip()
        return f"Gameweek {gw}" + (f" &mdash; {variant}" if variant else "")
    links = "".join(f'<li><a href="{f.name}">{_label(f)}</a></li>' for f in files)
    (OUT / "index.html").write_text(
        f"""<!doctype html><html><head><meta charset="utf-8"><title>FPL Team Sheets</title>
<style>{CSS}</style></head><body><div class="wrap"><h1>⚽ FPL 2026/27 — Team Sheets</h1>
<div class="sub">One page per gameweek, each with multiple candidate drafts.</div>
<ul style="line-height:2">{links}</ul></div></body></html>""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--gw", type=int, default=1)
    ap.add_argument("--src", default=None); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    globals()["SRC"] = a.src; globals()["TAG"] = a.tag
    p = render(a.gw); index()
    print(f"wrote {p.relative_to(ROOT)}  and teams/index.html")
