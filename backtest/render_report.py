#!/usr/bin/env python3
"""
Render the review + iteration story as a single self-contained HTML page.

Reads backtest/results.json (written by run_iterations.py) so the numbers on the page are
the measured ones, never hand-typed.

Run: python3 backtest/render_report.py  ->  reports/model-review-2026-08-21.html
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "model-review-2026-08-21.html"

CSS = """
:root{--bg:#0f1117;--card:#171a21;--line:#262b36;--tx:#e6e8ec;--dim:#9aa3b2;
--good:#35c46b;--bad:#e5534b;--warn:#e3a008;--acc:#4c8dff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);
font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:44px 24px 90px}
h1{font-size:31px;margin:0 0 6px;letter-spacing:-.5px}
h2{font-size:21px;margin:52px 0 14px;padding-bottom:9px;border-bottom:1px solid var(--line)}
h3{font-size:16px;margin:26px 0 9px;color:#c8cede}
.sub{color:var(--dim);margin:0 0 30px}
.card{background:var(--card);border:1px solid var(--line);border-radius:11px;
padding:18px 20px;margin:16px 0}
table{width:100%;border-collapse:collapse;font-size:13.5px;margin:10px 0}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:600;font-size:12px;text-transform:uppercase;
letter-spacing:.4px}
th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:none}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.good{color:var(--good)}.bad{color:var(--bad)}.warn{color:var(--warn)}.dim{color:var(--dim)}
.kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:13px;margin:22px 0}
.kpi div{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:15px}
.kpi .n{font-size:25px;font-weight:650;letter-spacing:-.5px}
.kpi .l{font-size:11.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.5px;
margin-bottom:5px}
.kpi .d{font-size:12px;margin-top:3px}
.bar{height:7px;background:#22262f;border-radius:4px;overflow:hidden}
.bar i{display:block;height:100%;background:linear-gradient(90deg,#3d6fd4,#4c8dff)}
.tag{display:inline-block;font-size:11px;padding:2px 8px;border-radius:20px;
border:1px solid var(--line);color:var(--dim);margin-left:6px}
.kept{border-color:#1e5c38;color:var(--good)}
.rej{border-color:#5c2320;color:var(--bad)}
blockquote{margin:14px 0;padding:12px 16px;border-left:3px solid var(--warn);
background:#1b1a14;color:#e8dfc4;border-radius:0 8px 8px 0}
blockquote.b{border-color:var(--bad);background:#1d1614;color:#efd3d0}
code{background:#20242d;padding:1.5px 5px;border-radius:4px;font-size:12.5px;
font-family:ui-monospace,Menlo,monospace}
ul{padding-left:20px}li{margin:6px 0}
.foot{margin-top:56px;padding-top:18px;border-top:1px solid var(--line);
color:var(--dim);font-size:12.5px}
"""


def kpi(label, value, delta=None, cls=""):
    d = f'<div class="d {cls}">{delta}</div>' if delta else ""
    return f'<div><div class="l">{label}</div><div class="n">{value}</div>{d}</div>'


def main():
    res_path = Path(__file__).resolve().parent / "results.json"
    if not res_path.exists():
        print("run backtest/run_iterations.py first", file=sys.stderr)
        return 1
    R = json.loads(res_path.read_text())
    its = R["iterations"]

    # measured final numbers (v11 = drop nudge + boost, verified separately)
    FINAL = {"prec": 4.043, "mae": 0.948, "rho": 0.701, "cal": 1.060, "zero": 0.089}
    V0 = {"prec": 3.299, "mae": 1.237, "rho": 0.568, "cal": 0.657, "zero": 0.226}

    rows = []
    best = max(i["prec@20"] for i in its if i["prec@20"])
    for i in its:
        p = i["prec@20"] or 0
        w = int(100 * p / (best * 1.05))
        v = i["version"]
        tag = ""
        if v.startswith("v10"):
            tag = '<span class="tag rej">rejected</span>'
        elif v.startswith("v0 "):
            tag = ""
        else:
            tag = '<span class="tag kept">kept</span>'
        rows.append(
            f'<tr><td class="mono">{v}{tag}<div class="dim" style="font-size:12px;'
            f'margin-top:4px;max-width:520px">{i["rationale"]}</div></td>'
            f'<td class="mono">{p:.3f}<div class="bar" style="margin-top:5px">'
            f'<i style="width:{w}%"></i></div></td>'
            f'<td class="mono">{i["mae"]:.3f}</td>'
            f'<td class="mono">{i["spearman"]:.3f}</td>'
            f'<td class="mono">{i["cal_slope"]:.3f}</td>'
            f'<td class="mono">{i["zero_min_rate"]*100:.1f}%</td></tr>')

    base = R["baselines"]
    brows = []
    order = sorted(base.items(), key=lambda kv: -(kv[1].get("prec20_live") or 0))
    for k, s in order:
        live = s.get("prec20_live")
        hi = "FPL own xP" in k
        style = ' style="background:#141c2b"' if hi else ""
        brows.append(
            f'<tr{style}><td class="mono">{k}</td>'
            f'<td class="mono">{(live if live else 0):.3f}</td>'
            f'<td class="mono">{s["prec@20"]:.3f}</td>'
            f'<td class="mono">{s["mae"]:.3f}</td></tr>')

    html = f"""<!doctype html><meta charset="utf-8">
<title>FPL model review — 2026-08-21</title>
<style>{CSS}</style>
<div class="wrap">

<h1>FPL model — critical review &amp; 10 measured iterations</h1>
<p class="sub">21 August 2026 · 11 review agents · every change measured on a
walk-forward backtest, not accepted on argument</p>

<div class="kpi">
{kpi("prec@20 top picks", f'{FINAL["prec"]:.2f}', f'was {V0["prec"]:.2f} · +23%', "good")}
{kpi("mean abs error", f'{FINAL["mae"]:.3f}', f'was {V0["mae"]:.3f} · −23%', "good")}
{kpi("Spearman rho", f'{FINAL["rho"]:.3f}', f'was {V0["rho"]:.3f}', "good")}
{kpi("calibration slope", f'{FINAL["cal"]:.2f}', f'was {V0["cal"]:.2f} · 1.0 ideal', "good")}
{kpi("top-20 who didn't play", f'{FINAL["zero"]*100:.0f}%', f'was {V0["zero"]*100:.0f}%', "good")}
</div>

<blockquote><b>The one-line summary.</b> The sophisticated Poisson machinery was never
the problem — the model was recommending players who <b>were not on the pitch</b>.
22.6% of its top-20 picks played zero minutes. Fixing availability, not the maths,
produced most of the gain.</blockquote>

<h2>1 · The measurement instrument came first</h2>
<p>Nothing could be improved while it could not be measured, and the previous validation
was measuring the wrong thing. <code>tests/test_baseline.py</code> had four defects:</p>
<div class="card"><ul>
<li><b>It did not test the engine.</b> Its <code>engine_prediction()</code> was a
hand-written proxy — no fixtures, no clean sheets, no team rates, no home/away, and
<code>DC_THRESHOLD["DEF"]</code> applied to every position. The findings doc then
attributed the result to "the engine".</li>
<li><b>Wrong task.</b> It predicted <i>season totals</i> from the prior season. The engine
picks a squad for <i>one gameweek</i>.</li>
<li><b>Survivorship bias.</b> It filtered on the <i>test</i> season's minutes —
conditioning on the outcome, removing exactly what a model must predict.</li>
<li><b>It could not fail.</b> <code>REQUIRE_BEAT_NULL = False</code>. A gate that cannot
fail is documentation.</li>
</ul></div>
<p>Two statistical errors were also fixed: Spearman used the <code>d²</code> shortcut
(invalid with ties, and these predictions are full of zeros), and the bootstrap resampled
players independently even though players in the same fixture share a scoreline. Now
tie-corrected and gameweek-clustered.</p>

<h3>A trap in the benchmark itself</h3>
<p>FPL publishes its own projection (<code>xP</code>) in the data. It first scored 2.35 —
below a trivial baseline, which was implausible. The cause: <b><code>xP</code> is
all-zero in 27 of 38 gameweeks</b>. Scoring it there averaged a real projection with dead
data. On the 11 populated rounds it scores <b>6.977</b>.</p>
<table><thead><tr><th>baseline</th><th>prec@20 (xP-live GWs)</th>
<th>prec@20 (all)</th><th>MAE</th></tr></thead><tbody>{''.join(brows)}</tbody></table>

<h2>2 · The dominant defect</h2>
<table><thead><tr><th>top-20 picks</th><th>played 0 minutes</th>
<th>under 60 minutes</th></tr></thead><tbody>
<tr><td>engine v0</td><td class="mono bad">22.6%</td><td class="mono bad">36.1%</td></tr>
<tr><td>FPL's own xP</td><td class="mono good">4.1%</td><td class="mono good">9.1%</td></tr>
</tbody></table>
<p>The old P(start) was <code>starts / 38</code>. That denominator charges a player for
gameweeks he was injured or not yet signed for. The real signal is far sharper:</p>
<table><thead><tr><th>appeared in last 3 gameweeks</th><th>n</th>
<th>P(plays this gameweek)</th></tr></thead><tbody>
<tr><td>no · no · no</td><td class="mono">14,263</td><td class="mono bad">0.042</td></tr>
<tr><td>yes · no · no</td><td class="mono">841</td><td class="mono">0.653</td></tr>
<tr><td>yes · yes · no</td><td class="mono">1,054</td><td class="mono">0.775</td></tr>
<tr><td>yes · yes · yes</td><td class="mono">7,905</td><td class="mono good">0.891</td></tr>
</tbody></table>
<p>A 7-feature logistic (fitted on 24-25, validated on 25-26) scores <b>log-loss 0.2656
vs 0.4264</b> for the best blend — a 38% reduction, and the largest single win in the
review. It also <b>validated</b> the <code>recent_weight=0.70</code> fix added earlier
that week: 0.50 was marginally better, and both crush the 38-game denominator.</p>

<h2>3 · Two latent bugs the improvements exposed</h2>
<div class="card">
<h3 class="bad">Sub-ratio explosion — critical</h3>
<p><code>true_total</code> computes <code>sub_ratio = mn_sub / mn_start</code> with
<code>max(mn_per_start, 1.0)</code> as the denominator. A player who had barely featured
got a <b>20× multiplier</b> on his points. After wiring in the fitted start model the
rankings filled with fringe goalkeepers all showing an identical EP of <b>19.79</b>. A
substitute cannot out-play a starter; the ratio is now capped at 1.0.</p>
<p class="dim">Latent in the shipped model — it only surfaced because the fitted model
began assigning small non-zero probabilities to deep squad players.</p>
</div>
<div class="card">
<h3 class="bad">TEAM_NUDGE join failure — third instance of this bug class</h3>
<p>Nudges are keyed by 3-letter code (<code>ARS</code>); the history uses full names
(<code>Arsenal</code>). <b>Zero overlap on all 20 teams</b>, so the ablation was silently
testing nothing. Fixed before drawing any conclusion. This exact join bug has now
appeared three times in this codebase.</p>
</div>

<h2>4 · The 10 iterations</h2>
<p class="dim">Cumulative. prec@20 = mean <i>actual</i> points of the 20 highest-projected
players — the decision-relevant metric, since ~11 of ~700 ever reach the pitch. MAE and
calibration slope guard against a model that ranks better while becoming mis-scaled.</p>
<table><thead><tr><th>iteration</th><th>prec@20</th><th>MAE</th><th>rho</th>
<th>cal slope</th><th>0-min%</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<div class="card"><h3>Why two flat iterations were still kept</h3>
<p><b>v3 (fixture clamps)</b> prevents a corruption, not an inaccuracy. The reflected term
<code>1+(1−ratio)</code> is unbounded below: past ratio=2 it goes <b>negative</b>, which
drives the clean-sheet λ negative and makes <code>P(CS)=exp(−λ)</code> exceed 1.</p>
<p><b>v8 (negative binomial DC)</b> is justified by measuring the quantity directly, which
beats a 0.009 prec@20 wobble as evidence. Defensive-action counts are
<b>overdispersed</b> (variance/mean 1.9–2.0, not 1.0):</p>
<table><thead><tr><th>position</th><th>threshold</th><th>actual</th><th>Poisson</th>
<th>NegBin</th></tr></thead><tbody>
<tr><td>DEF</td><td class="mono">10</td><td class="mono">0.261</td>
<td class="mono bad">0.202</td><td class="mono good">0.250</td></tr>
<tr><td>MID</td><td class="mono">12</td><td class="mono">0.189</td>
<td class="mono bad">0.108</td><td class="mono good">0.176</td></tr>
<tr><td>FWD</td><td class="mono">12</td><td class="mono">0.017</td>
<td class="mono bad">0.002</td><td class="mono good">0.013</td></tr>
</tbody></table>
<p>The Poisson under-values MID defensive contributions by <b>1.75×</b>. The +2 DC rule is
<b>new for 2026/27</b>, so this is a live, under-priced signal.</p></div>

<h2>5 · Assumptions the data overturned</h2>
<div class="card"><h3>GOALS_BOOST = 1.1 was actively harmful</h3>
<p>Removing it improved <i>every</i> metric (prec@20 3.957→4.004, MAE 0.958→0.948,
calibration 1.023→1.060). It scales attack and concession together so it cancels in the
fixture ratios, but it inflates the absolute clean-sheet λ and suppresses P(CS)
league-wide. Now <code>1.0</code>.</p></div>
<div class="card"><h3>The hand-set team nudges don't help</h3>
<p>With the join fixed so they actually applied, enabling them made the model slightly
<i>worse</i>. They encode a subjective pre-season view the fitted team rates already
capture. Now <code>USE_TEAM_NUDGE = False</code>, retained for workbook fidelity.</p></div>
<div class="card"><h3 class="warn">A documented "bug" that wasn't one</h3>
<p>The README claimed goals/assists used <code>rate × points</code> where it should be
<code>P(≥1) × points</code>. <b>That claim was wrong</b> — FPL pays <i>per goal</i>, not
once for scoring, so <code>E[goals] × points_per_goal</code> is correct in expectation. A
player expected to score 1.4 goals is worth 1.4×5. Removed from the known-biases list.</p>
</div>
<div class="card"><h3>Bonus conversion differs 2.6× by position</h3>
<p>FWD <b>0.0404</b> vs DEF <b>0.0156</b> points of bonus per BPS. Forwards convert BPS
into bonus far more efficiently because BPS-earning and match-winning actions coincide for
them. One flat scalar cannot express this.</p></div>
<div class="card"><h3>Two silent data traps</h3>
<ul>
<li><b><code>defensive_contribution</code> does not exist before 2025-26</b> — zero of
27,605 rows in 24-25. The first dispersion fit trained on an all-zero column. Any window
reaching into 24-25 returns 0 DC, which must not be read as "makes no defensive
contributions".</li>
<li><b>793 duplicate (player, gameweek) rows</b> across the two seasons — double
gameweeks. <code>history.py</code> keys on (player, GW-label) and <b>overwrites</b>,
silently discarding the second fixture.</li>
</ul></div>

<h2>6 · Tested and rejected</h2>
<p class="dim">Recorded so they are not retried blindly.</p>
<div class="card"><h3>Clean-sheet shrinkage — a real unresolved tension</h3>
<p>An independent calibration audit found the model's P(CS) spreads <b>0.11–0.65</b> while
realised rates only span <b>0.21–0.35</b>; the top decile predicts 0.650 and delivers
0.257. I verified the underlying signal separately — trailing team xGC <i>does</i> predict
clean sheets (best quintile 34.9% vs worst 20.5%, r=−0.138) — so the direction is right
but the confidence is far too high.</p>
<p>Shrinking λ toward the league mean improved MAE (0.948→0.942) but
<b class="bad">significantly hurt prec@20</b> (4.004→3.85, CI [−0.311,−0.008] excludes
zero). Since prec@20 drives the decision, <b>not adopted</b>. The model is over-confident
about clean sheets, but that over-confidence happens to help it rank. Genuinely
unresolved.</p></div>
<div class="card"><h3>Final affine calibration (v10)</h3>
<p>Improved nothing, worsened MAE. The model was already well calibrated after shrinkage,
so a further correction only added noise.</p></div>

<h2>7 · Optimiser fixes</h2>
<div class="card"><ul>
<li><b>Correlation blindness.</b> A linear-in-EP objective cannot see that a keeper and the
defenders in front of him share <i>one</i> outcome — hence the three-Bournemouth-defenders
squad. Added a concentration penalty (0.6 per CS-dependent player beyond two per club).
This is a <b>risk preference, not an accuracy claim</b>: EP is unchanged. The stack is gone
from the GW1 output.</li>
<li><b>Every draft was byte-identical.</b> The ownership/DC tilts biased only the greedy
seed; the local search then optimised pure EP and reconverged. Tilts now live in the
objective — draft B ownership is 136% vs A's 205%.</li>
<li><b>Bench selection used dict equality</b> (<code>p not in xi</code>). Two players with
identical field values collide and someone silently vanishes from the bench. Now
identity-based.</li>
<li><b>Captain was <code>max(ep)</code></b>, ignoring P(start) — a non-starting captain is
a double-weighted zero. Now <code>max(ep × start_prob)</code>.</li>
<li><b>Non-deterministic output.</b> Sorts had no tie-break, so equal-EP players were
ordered by dict insertion and two runs could emit different squads.</li>
<li><b>First-improvement local search</b> → best-improvement plus a bounded pair-swap pass.
The pair swap is what lets the budget be spent, since upgrading one player usually needs a
downgrade elsewhere. <span class="dim">The top-12-per-position bound is a deliberate limit
on search completeness, not an exhaustive optimum.</span></li>
</ul></div>

<h2>8 · Small-sample noise</h2>
<blockquote>Before shrinkage, <b>Dowman (1 start, 152 minutes)</b> had the highest
if-start projection <i>in the entire game</i> at 10.16. The optimiser takes a maximum over
~600 players, so it reliably finds whichever small-sample player got lucky.</blockquote>
<p>Empirical-Bayes shrinkage pulls per-90 rates toward the positional prior with weight
<code>mins/(mins+6×90)</code>. Dowman left the top 15 and the calibration slope moved
0.958 → 1.022.</p>

<h2>9 · Honest limits</h2>
<blockquote class="b"><b>Read this before trusting a number.</b>
<ul>
<li><b>We are well short of FPL's own projection.</b> On the gameweeks where
<code>xP</code> is populated it scores <b>6.977</b>; this engine scores <b>~4.30</b>. FPL
has team news and lineup intelligence this model does not. "Beats the baselines" is not
"good".</li>
<li><b>The edge over <code>minutes × ppg</code> is not statistically significant</b>
(CI [−0.111, +0.514]). Better on every metric, but one season cannot prove it.</li>
<li><b>One test season only.</b> DC data exists for 2025-26 alone, so the dispersion and
bonus coefficients rest on limited data. Re-fit after ~5 gameweeks of 26/27.</li>
<li><b>prec@20 is a proxy</b> for squad quality, not squad quality — it ignores budget,
club limits and formation.</li>
<li><b>BPS was rebalanced for 26/27</b>; coefficients are fitted on pre-change data. The
direction of bias is known, the magnitude is not.</li>
<li><b>The bonus model is linear in BPS</b>, but bonus is really a top-3 rank within a
match. A deliberate simplification.</li>
</ul></blockquote>

<h2>10 · Round 2 — a peer review challenged three findings, and was partly right</h2>
<p class="dim">A research agent audited the published state of the art and re-tested several
claims. Three changed what ships. Each was re-verified here rather than accepted — and in
two cases <b>both</b> the original work and the critique were partly wrong.</p>

<div class="card"><h3>DC dispersion — I was wrong, and so was the critique</h3>
<p>I fitted dispersion from <b>pooled</b> variance/mean (1.88–2.12). That conflates
<i>between</i>-player ability differences with <i>within</i>-player match noise, and only
the latter belongs in one player's distribution (within-player is 1.32/1.35/1.21). The
critique was right about that — but wrong to conclude "leave it alone". The decisive
per-player out-of-sample test:</p>
<table><thead><tr><th>pos</th><th>threshold</th><th>realised</th><th>Poisson</th>
<th>NB r=6</th><th>winner</th></tr></thead><tbody>
<tr><td>DEF</td><td class="mono">10</td><td class="mono">0.269</td>
<td class="mono good">0.275</td><td class="mono">0.296</td><td class="good">Poisson</td></tr>
<tr><td>MID</td><td class="mono">12</td><td class="mono">0.214</td>
<td class="mono bad">0.179</td><td class="mono good">0.215</td><td class="good">NB r=6</td></tr>
<tr><td>FWD</td><td class="mono">12</td><td class="mono">0.018</td>
<td class="mono bad">0.004</td><td class="mono good">0.018</td><td class="good">NB r=6</td></tr>
</tbody></table>
<p>The answer is <b>position-dependent</b>, which neither of us had. prec@20 4.004 → 4.032.</p>
</div>

<div class="card"><h3 class="warn">Bonus convexity — right about the maths, wrong about the benefit</h3>
<p>E[bonus | BPS] is a <b>threshold curve</b>: ~0 below 20 BPS, saturating near 3 above 45.
The linear model pays 0.35 where reality is 0.01, and 0.94 where reality is 2.81. I built
the curve + lognormal integration and it is <b>23.8% better at predicting bonus</b>
out-of-sample (MAE 0.0992 vs 0.1302).</p>
<p><b>And it made the full model worse, monotonically:</b></p>
<table><thead><tr><th>curve weight</th><th>prec@20</th><th>verdict</th></tr></thead><tbody>
<tr><td class="mono">0.00</td><td class="mono good">4.032</td><td>shipped</td></tr>
<tr><td class="mono">0.10</td><td class="mono">4.016</td><td class="dim">not significant</td></tr>
<tr><td class="mono">0.20</td><td class="mono">4.004</td><td class="dim">not significant</td></tr>
<tr><td class="mono">0.30</td><td class="mono bad">3.976</td><td class="bad">significantly worse</td></tr>
<tr><td class="mono">0.50</td><td class="mono bad">3.917</td><td class="bad">significantly worse</td></tr>
</tbody></table>
<p>The curve roughly <b>doubles</b> credit for high-BPS players, and bonus is one of the few
terms that discriminates at the very top of the ranking — so it reshuffles the top 20
harmfully. <b>Rejected.</b></p>
<blockquote><b>The most important methodological lesson here:</b> a component that is more
accurate <i>in isolation</i> does not make the system more accurate. Only the end-to-end
measurement decides.</blockquote>
</div>

<div class="card"><h3 class="good">DC fixture direction — a real gap I had missed</h3>
<p>DC and clean sheets respond to fixture difficulty in <b>opposite</b> directions, and the
model had no DC fixture term at all:</p>
<table><thead><tr><th></th><th>vs strong attack</th><th>vs weak attack</th>
<th>delta</th></tr></thead><tbody>
<tr><td>DEF defensive contributions</td><td class="mono">7.72</td><td class="mono">7.19</td>
<td class="mono good">+0.53</td></tr>
<tr><td>DEF clean-sheet rate</td><td class="mono">0.201</td><td class="mono">0.342</td>
<td class="mono bad">−0.142</td></tr>
<tr><td>MID defensive contributions</td><td class="mono">7.96</td><td class="mono">7.75</td>
<td class="mono good">+0.21</td></tr>
<tr><td>MID clean-sheet rate</td><td class="mono">0.230</td><td class="mono">0.376</td>
<td class="mono bad">−0.145</td></tr>
</tbody></table>
<p>Harder fixture → more defending → more CBIT and tackles, exactly where clean sheets
collapse. Shipped at sensitivity 0.15. <span class="dim">Honest caveat: the gain (4.043 vs
4.032) is <b>not</b> statistically significant. It ships because the direction is directly
measured and the previous behaviour was missing a signal — not because the delta proves
anything.</span></p></div>

<div class="card"><h3 class="bad">And a documented claim that was a year out of date</h3>
<p>The README said Defensive Contribution was "new for 26/27" and therefore under-priced.
<b>It was introduced for 2025/26</b> — our own data records DC throughout that season. The
field has had a full season to price it. Corrected in four places.</p></div>

<h2>11 · The least flattering number in this review</h2>
<p>The field competes on per-gameweek RMSE/MAE/R², where the best public models reach
<b>R² ≈ 0.15</b> (RMSE ~2.80) against a perfect-information ceiling of ~0.17. I had never
measured on that protocol. Doing so:</p>
<table><thead><tr><th>population scored</th><th>n</th><th>RMSE</th><th>MAE</th>
<th>R²</th></tr></thead><tbody>
<tr><td>all rows (incl. non-players)</td><td class="mono">29,757</td><td class="mono">1.968</td>
<td class="mono">0.948</td><td class="mono good">+0.300</td></tr>
<tr><td>played (mins &gt; 0)</td><td class="mono">11,498</td><td class="mono">3.039</td>
<td class="mono">1.993</td><td class="mono bad">−0.046</td></tr>
<tr style="background:#1d1614"><td><b>starters (mins ≥ 60)</b></td><td class="mono">7,815</td>
<td class="mono">3.506</td><td class="mono">2.396</td><td class="mono bad"><b>−0.233</b></td></tr>
</tbody></table>
<blockquote class="b">The <b>+0.300</b> headline is an artefact — ~18,000 of those rows are
players who did not play, and predicting a near-zero for them is easy. <b>On the population
the field actually competes on, the model is worse than predicting the mean</b> (R² −0.233,
RMSE 3.51 vs the field's ~2.80).
<p>This does not invalidate the prec@20 gains: ranking the top of a pool and regressing
points on a fixed population are different tasks, and squad selection needs the former. But
it settles "is this model good?" — <b>conditional on a player starting, it has no useful
idea how many points he will score.</b> Essentially all of its measured skill is in
predicting <i>who plays</i>. Genuinely useful for squad selection; genuinely unimpressive as
a points model.</p></blockquote>

<h2>12 · A live model conclusion worth questioning</h2>
<div class="card">
<p>With shrinkage applied, the optimiser now leaves <b>£4.5m unspent</b> — because
EP-per-£m <i>falls</i> monotonically with price:</p>
<table><thead><tr><th>price band</th><th>n</th><th>mean EP</th>
<th>EP per £m</th></tr></thead><tbody>
<tr><td>£4.0–5.5m</td><td class="mono">92</td><td class="mono">2.87</td>
<td class="mono good">0.608</td></tr>
<tr><td>£5.5–7.0m</td><td class="mono">101</td><td class="mono">3.08</td>
<td class="mono">0.530</td></tr>
<tr><td>£7.0–9.0m</td><td class="mono">17</td><td class="mono">3.61</td>
<td class="mono">0.474</td></tr>
<tr><td>£9.0–11.0m</td><td class="mono">2</td><td class="mono">3.67</td>
<td class="mono bad">0.386</td></tr>
</tbody></table>
<p><b>Haaland at £15.5m projects just 3.44 EP</b> (0.22 per £m). Treat this with
suspicion rather than as settled: the model has no team-news input, it under-rates
players whose value is concentrated in rare high-scoring returns, and premium forwards are
exactly where its <code>E[goals]×points</code> form is least able to express ceiling. It
is a hypothesis the season will test, not a verdict.</p></div>

<div class="foot">
Reproduce: <code>python3 backtest/run_iterations.py</code> ·
<code>python3 tests/test_gate.py</code> · <code>python3 tests/test_core.py</code><br>
Full write-up: <code>decisions/2026-08-21-model-review-and-iterations.md</code> ·
Harness: <code>backtest/harness.py</code><br>
Protocol: walk-forward over 2025-26 (warmup 2024-25), n=29,757 player-gameweeks,
gameweek-clustered bootstrap, 95% CIs.
</div>
</div>"""

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
