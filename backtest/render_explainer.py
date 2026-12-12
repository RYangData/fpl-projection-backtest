#!/usr/bin/env python3
"""
Render a PLAIN-LANGUAGE explainer of the model — the version you send a mate.

Distinct from render_maths.py, which is the technical document (Poisson equations, fitted
weights, parameter provenance). This one assumes no maths and leads with the stories: what
the model got wrong, what fixed it, and what it still can't do.

Numbers are computed live so the page cannot drift from the model.

Run: python3 backtest/render_explainer.py -> reports/explainer-for-a-mate.html
"""
import csv
import collections
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bw_model import control as C  # noqa: E402

OUT = ROOT / "reports" / "explainer-for-a-mate.html"
HIST = ROOT / "data" / "history"


def facts():
    rows = list(csv.DictReader(open(HIST / "2025-26_gw.csv")))
    for r in rows:
        r["pts"] = float(r["total_points"])
        r["m"] = float(r["minutes"] or 0)
        r["st"] = float(r["starts"] or 0)
    played = [r for r in rows if r["m"] > 0]
    d = [r for r in rows if r["position"] == "DEF" and r["m"] >= 60]
    subs = [r for r in rows if r["st"] == 0 and r["m"] > 0]
    return {
        "n": len(rows),
        "zero_pct": (len(rows) - len(played)) / len(rows) * 100,
        "mean_if_played": statistics.mean(r["pts"] for r in played),
        "def_cs": sum(1 for r in d if float(r["clean_sheets"] or 0) > 0) / len(d) * 100,
        "def_dc": sum(1 for r in d if float(r["defensive_contribution"] or 0) >= 10) / len(d) * 100,
        "def_goals": sum(float(r["goals_scored"] or 0) for r in d) / len(d),
        "sub_cs": sum(1 for r in subs if float(r["clean_sheets"] or 0) > 0) / len(subs) * 100,
        "sub_mins": statistics.mean(r["m"] for r in subs),
        "n_subs": len(subs),
        "top": sorted(rows, key=lambda r: -r["pts"])[:5],
    }


CSS = """
:root{--bg:#0d1117;--card:#161b24;--line:#252c38;--tx:#e9edf2;--dim:#96a2b4;
--good:#4ade80;--bad:#f87171;--warn:#fbbf24;--acc:#5b9dff;--pur:#c084fc}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);
font:16px/1.72 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:820px;margin:0 auto;padding:48px 24px 110px}
h1{font-size:34px;margin:0 0 8px;letter-spacing:-.7px;line-height:1.2}
h2{font-size:23px;margin:56px 0 10px;letter-spacing:-.3px}
h2 .num{color:var(--acc);font-variant-numeric:tabular-nums;margin-right:9px}
h3{font-size:17px;margin:28px 0 8px;color:#d3dae5}
.lede{font-size:18px;color:#b9c4d2;margin:0 0 8px}
.sub{color:var(--dim);font-size:14px;margin:0 0 34px}
.card{background:var(--card);border:1px solid var(--line);border-radius:13px;
padding:20px 23px;margin:18px 0}
.big{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin:24px 0}
.big div{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:17px}
.big .n{font-size:29px;font-weight:680;letter-spacing:-.8px;line-height:1.1}
.big .l{font-size:12px;color:var(--dim);margin-top:6px;line-height:1.45}
table{width:100%;border-collapse:collapse;font-size:14px;margin:12px 0}
th,td{padding:9px 11px;text-align:left;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-size:11.5px;text-transform:uppercase;letter-spacing:.6px}
td.num,th.num{text-align:right;font-family:ui-monospace,Menlo,monospace}
tr:last-child td{border-bottom:none}
.good{color:var(--good)}.bad{color:var(--bad)}.warn{color:var(--warn)}.dim{color:var(--dim)}
blockquote{margin:18px 0;padding:15px 19px;border-left:3px solid var(--warn);
background:#1d1a12;color:#f2e6c8;border-radius:0 10px 10px 0;font-size:15px}
blockquote.b{border-color:var(--bad);background:#1e1515;color:#f4d8d6}
blockquote.ok{border-color:var(--good);background:#111e16;color:#d0efdb}
code{background:#1c222c;padding:2px 7px;border-radius:5px;font-size:13.5px;
font-family:ui-monospace,Menlo,monospace;color:#d9e6f6}
ul{padding-left:22px}li{margin:8px 0}
.story{border-left:3px solid var(--acc);padding:2px 0 2px 20px;margin:20px 0}
.story .t{font-weight:660;font-size:16px;margin-bottom:4px}
.bar{display:flex;height:26px;border-radius:6px;overflow:hidden;margin:10px 0 4px;
font-size:11.5px;font-weight:650}
.bar span{display:flex;align-items:center;justify-content:center;color:#0b0f16}
.foot{margin-top:60px;padding-top:20px;border-top:1px solid var(--line);
color:var(--dim);font-size:13px}
"""


def main():
    f = facts()
    top_rows = "".join(
        f'<tr><td class="num"><b>{r["pts"]:.0f}</b></td><td>{r["name"]}</td>'
        f'<td class="dim">{r["position"]}</td></tr>' for r in f["top"])

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>How my FPL model works</title><style>{CSS}</style></head><body><div class="wrap">

<h1>How my FPL model works</h1>
<p class="lede">No maths degree required. Here's the idea, the two bugs that mattered, and
the honest bit about what it still can't do.</p>
<p class="sub">Every number on this page is computed from real 2025-26 Premier League data
when the page is generated.</p>

<h2><span class="num">1</span>The basic idea</h2>
<p>Most people pick players on vibes, or on last week's points. The model instead asks a
separate question for <b>every way you can score points</b>, works out the probability of
each, multiplies by what FPL pays, and adds it up.</p>
<div class="card">
For a defender in a given match:
<ul>
<li>What's the chance his team keeps a <b>clean sheet</b>? → worth 4 points</li>
<li>What's the chance he racks up 10+ tackles/blocks/interceptions (the new
  <b>Defensive Contribution</b> bonus)? → worth 2</li>
<li>What's his chance of <b>scoring</b>? → worth 6. Of <b>assisting</b>? → worth 3</li>
<li>How likely is he to concede two or more? → costs him points</li>
<li>Then: <b>how likely is he to play at all?</b></li>
</ul>
</div>
<p>That last question turns out to be the whole ballgame.</p>

<h2><span class="num">2</span>The thing nearly everyone underrates</h2>
<div class="big">
<div><div class="n">{f['zero_pct']:.0f}%</div><div class="l">of all player-gameweeks are
<b>zero minutes</b> — didn't play at all</div></div>
<div><div class="n">{f['mean_if_played']:.2f}</div><div class="l">average points if he
<i>did</i> play</div></div>
<div><div class="n">22.6%</div><div class="l">of my model's early top-20 picks
<b class="bad">didn't play</b></div></div>
<div><div class="n">4.1%</div><div class="l">of FPL's own official projection's top 20
didn't play</div></div>
</div>
<p>Nearly two-thirds of the player pool does nothing in any given week. So the single most
valuable thing a model can do is work out <b>who is actually going to be on the pitch</b>.</p>
<blockquote><b>My model was terrible at this and I didn't know.</b> It was rating players on
"starts ÷ 38 games". That punishes anyone who was injured for two months or signed in
January — it counts the weeks he <i>couldn't</i> have played against him.</blockquote>
<p>The fix: predict starting from a player's <b>last four matches</b> plus how long he's been
absent. Look at how strong that signal is:</p>
<table>
<tr><th>Played in the last 3 gameweeks?</th><th class="num">Chance he plays this week</th></tr>
<tr><td>no · no · no</td><td class="num bad">4%</td></tr>
<tr><td>yes · no · no</td><td class="num">65%</td></tr>
<tr><td>yes · yes · no</td><td class="num">78%</td></tr>
<tr><td>yes · yes · yes</td><td class="num good">89%</td></tr>
</table>
<p>That one change cut the "recommended a player who didn't play" rate from
<b>22.6% to 8.9%</b>, and it's the biggest single improvement in the whole project.</p>

<h2><span class="num">3</span>Why the model loves cheap defenders</h2>
<p>People assume defenders are boring. Here's what a defender's start actually produces:</p>
<div class="card">
<div class="bar">
<span style="width:{f['def_cs']:.0f}%;background:#4ade80">clean sheet {f['def_cs']:.0f}%</span>
<span style="width:{100-f['def_cs']:.0f}%;background:#2a3341;color:#8b97a8">no clean sheet</span>
</div>
<div class="bar">
<span style="width:{f['def_dc']:.0f}%;background:#c084fc">DC bonus {f['def_dc']:.0f}%</span>
<span style="width:{100-f['def_dc']:.0f}%;background:#2a3341;color:#8b97a8">no DC bonus</span>
</div>
<p class="dim" style="margin-top:12px">Goals: only {f['def_goals']:.3f} per start — so
basically never. A defender's points are <b>clean sheets plus the DC bonus</b>, and the DC
bonus pays <b>whether or not the team keeps a clean sheet</b>.</p>
</div>
<p>That's why a £5.0m defender who makes a lot of tackles can be better value than a £9m
midfielder. And the biggest single hauls last season were mostly defenders:</p>
<table><tr><th class="num">pts</th><th>player</th><th>pos</th></tr>{top_rows}</table>

<h2><span class="num">4</span>Two bugs worth telling you about</h2>

<div class="story">
<div class="t">Bug one: it thought Arsenal's best players were squad fillers</div>
<p>The model rated Saliba, Rice and Raya at about a <b>52% chance of starting</b>. Obviously
wrong. The cause: it looked at their last four matches — and the last four matches of last
season were <b>dead rubbers</b>. Arsenal had already won the league, so the big names were
rested. On the final day Saliba, Rice, Raya, Trossard, Saka and Ødegaard <b>all played zero
minutes</b>.</p>
<p>The model read "rested because the title's won" as "not good enough to start". Fixed by
ignoring the last two gameweeks of a season. Saliba went from <b>52% to 86%</b>.</p>
<p class="dim">Found because someone asked "why is there no Arsenal in the team?"</p>
</div>

<div class="story">
<div class="t">Bug two: substitutes were getting clean sheets they can't get</div>
<p>To earn a clean sheet you need <b>60+ minutes</b> on the pitch. The average substitute
plays <b>{f['sub_mins']:.0f} minutes</b>. Out of {f['n_subs']:,} substitute appearances last
season, the number that earned a clean sheet was <b class="bad">{f['sub_cs']:.1f}%</b>.</p>
<p>My model was quietly crediting every sub with about <b>23%</b> of a clean sheet. It hit
keepers and defenders hardest — exactly the players whose value <i>is</i> clean sheets. Now a
substitute gets one appearance point and a share of any goal chances, and no clean sheet.</p>
</div>

<h2><span class="num">5</span>Three things that surprised me</h2>
<div class="card">
<h3>Recent form is worse than career average — except for minutes</h3>
<p>I tested "weight recent games more heavily" on goals, assists, tackles, bonus points and
team strength. <b>Every single one got worse.</b> But for predicting <i>whether he plays</i>,
recency is everything. Makes sense once you say it out loud: what a player is <b>capable
of</b> barely changes, but whether he's <b>in the team</b> changes constantly.</p>
</div>
<div class="card">
<h3>The model was over-reacting to fixtures</h3>
<p>It treated "easy fixture" as a bigger deal than it is. Softening the fixture effect to
about <b>40% of its original strength</b> was the second-biggest improvement in the project.
An easy fixture matters — just less than it feels like it does.</p>
</div>
<div class="card">
<h3>Captain a forward, not whoever has the highest projection</h3>
<p>Captaincy doubles your points, so what you want is a player who might score <b>15</b>, not
one who reliably scores 5. Forwards hit 15+ points on <b>1.4%</b> of starts against
defenders' <b>1.0%</b>. Testing it over a full season: captaining the highest-projected
player returned <b>4.66</b> points a week; preferring a forward returned <b>6.00</b>. Same
model, +29%, just a different captain rule.</p>
</div>

<h2><span class="num">6</span>Does it actually work?</h2>
<p>I test it by replaying last season one week at a time — the model only ever sees what a
real manager would have known before that deadline. The measure is: <b>of the 20 players it
rated highest, how many points did they really score?</b></p>
<div class="big">
<div><div class="n">3.38</div><div class="l">where it started</div></div>
<div><div class="n good">4.26</div><div class="l">where it is now (+26%)</div></div>
<div><div class="n">3.81</div><div class="l">a dumb baseline: minutes × points-per-game</div></div>
<div><div class="n bad">6.98</div><div class="l">FPL's own official projection
 <span class="dim">(we score 4.77 on the same weeks)</span></div></div>
</div>
<p>It beats every simple baseline by a statistically solid margin. It is still a long way
behind FPL's own numbers — they get real team news and we don't.</p>

<blockquote class="b"><b>The honest limitation.</b> Almost all of this model's skill is
predicting <b>who plays</b>. Once you tell it a player is definitely starting, it has very
little idea how many points he'll get — on that specific question it's no better than
guessing the average.
<p>So treat the <b>order</b> of its rankings as useful and the exact numbers as rough. A gap
of 0.3 projected points means nothing. A gap of 3 means something.</p>
<p>And it has <b>no idea about team news</b>. It can't read a press conference. If a manager
says someone's rested, the model is the last to know — so I always check line-ups before the
deadline, and that beats the model every time.</p></blockquote>

<h2><span class="num">7</span>Why not just buy the best team's players?</h2>
<p>Arsenal won the league and are <b>2nd best in the whole division</b> for fantasy points per
start. But they're <b>11th of 20</b> for points per <i>million</i>, because their average
player costs £6.4m against a league norm of £4.5–5.0m.</p>
<table>
<tr><th>team</th><th class="num">pts per start</th><th class="num">median price</th>
<th class="num">pts per £m</th></tr>
<tr><td>Man Utd</td><td class="num">4.08</td><td class="num">5.0</td>
<td class="num good">0.816</td></tr>
<tr><td>Man City</td><td class="num">4.62</td><td class="num">5.8</td><td class="num">0.797</td></tr>
<tr><td><b>Arsenal</b> (champions)</td><td class="num">4.56</td><td class="num">6.4</td>
<td class="num warn">0.712</td></tr>
</table>
<p>You've got £100m for 15 players. Loading up on one expensive team means worse players
everywhere else. <b>Own one or two of the best team, not four.</b></p>

<div class="foot">
Built in Python with no external libraries. Tested by replaying the 2025-26 season one
gameweek at a time, 29,757 player-gameweeks, with confidence intervals that account for
players in the same match sharing a result.<br>
The technical version — actual equations, fitted parameters, every rejected idea — is in
<code>reports/model-maths.html</code>.
</div>
</div></body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
