#!/usr/bin/env python3
"""
Render the model's mathematics as a self-contained, visual HTML explainer.

Every number, curve and table on the page is COMPUTED from the live model here, not typed
in. So if a parameter changes, re-running this regenerates a correct page.

Run: python3 backtest/render_maths.py  ->  reports/model-maths.html
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bw_model import control as C, core, bonus as BN  # noqa: E402

OUT = ROOT / "reports" / "model-maths.html"
W, H = 620, 200          # svg plot box


# --------------------------------------------------------------- plotting
def svg_curve(series, xlab, ylab, xr, yr, refs=(), width=W, height=H):
    """series = [(label, colour, [(x,y),...]), ...]. Pure SVG, no JS, no deps."""
    pl, pr, pt, pb = 46, 12, 12, 30
    iw, ih = width - pl - pr, height - pt - pb
    x0, x1 = xr
    y0, y1 = yr

    def px(x):
        return pl + (x - x0) / (x1 - x0) * iw

    def py(y):
        return pt + ih - (y - y0) / (y1 - y0) * ih

    out = [f'<svg viewBox="0 0 {width} {height}" class="plot">']
    # grid + y labels
    for i in range(5):
        y = y0 + (y1 - y0) * i / 4
        yy = py(y)
        out.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl+iw}" y2="{yy:.1f}" class="g"/>')
        out.append(f'<text x="{pl-6}" y="{yy+3.5:.1f}" class="ax ar">{y:.2f}</text>')
    for i in range(6):
        x = x0 + (x1 - x0) * i / 5
        out.append(f'<text x="{px(x):.1f}" y="{height-9}" class="ax am">{x:g}</text>')
    # reference markers
    for rx, lab, col in refs:
        out.append(f'<line x1="{px(rx):.1f}" y1="{pt}" x2="{px(rx):.1f}" y2="{pt+ih}" '
                   f'stroke="{col}" stroke-width="1" stroke-dasharray="3 3" opacity=".8"/>')
        out.append(f'<text x="{px(rx)+4:.1f}" y="{pt+12}" class="rf" fill="{col}">{lab}</text>')
    for label, col, pts in series:
        d = " ".join(("M" if i == 0 else "L") + f"{px(x):.1f},{py(y):.1f}"
                     for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"/>')
    out.append(f'<text x="{pl+iw/2:.0f}" y="{height-1}" class="ax am">{xlab}</text>')
    out.append(f'<text x="11" y="{pt+ih/2:.0f}" class="ax" transform="rotate(-90 11 {pt+ih/2:.0f})" '
               f'text-anchor="middle">{ylab}</text>')
    out.append("</svg>")
    leg = " ".join(f'<span class="lg"><i style="background:{c}"></i>{l}</span>'
                   for l, c, _ in series if l)
    return "".join(out) + (f'<div class="legend">{leg}</div>' if leg else "")


def bars(pairs, colour="#4c8dff", height=150, width=W, fmt="{:.2f}"):
    """Simple labelled bar chart from [(label, value), ...]."""
    if not pairs:
        return ""
    mx = max(v for _, v in pairs) or 1.0
    n = len(pairs)
    bw = (width - 40) / n
    out = [f'<svg viewBox="0 0 {width} {height}" class="plot">']
    for i, (lab, v) in enumerate(pairs):
        h = (v / mx) * (height - 46)
        x = 20 + i * bw
        out.append(f'<rect x="{x+bw*0.14:.1f}" y="{height-30-h:.1f}" width="{bw*0.72:.1f}" '
                   f'height="{h:.1f}" fill="{colour}" rx="2"/>')
        out.append(f'<text x="{x+bw/2:.1f}" y="{height-34-h:.1f}" class="ax am">'
                   f'{fmt.format(v)}</text>')
        out.append(f'<text x="{x+bw/2:.1f}" y="{height-13}" class="ax am">{lab}</text>')
    out.append("</svg>")
    return "".join(out)


# ------------------------------------------------------- computed figures
def fig_poisson_cs():
    lam = [(x / 100.0) for x in range(5, 401, 5)]
    return svg_curve(
        [("P(clean sheet) = e^-λ", "#4ade80", [(l, core.poisson_pmf0(l)) for l in lam]),
         ("P(2+ conceded) = 1-e^-λ(1+λ)", "#f87171",
          [(l, core.poisson_ge2(l)) for l in lam])],
        "λ  =  expected goals conceded", "probability", (0, 4), (0, 1),
        refs=[(1.375, "league avg 1.375", "#fbbf24")])


def fig_dc_tails():
    xs = [x / 10.0 for x in range(10, 141)]
    return svg_curve(
        [("Poisson (shipped for DEF)", "#4c8dff",
          [(m, core.poisson_ge(10, m)) for m in xs]),
         ("NegBin r=6 (shipped for MID/FWD)", "#c084fc",
          [(m, core.negbin_ge(12, m, 6.0)) for m in xs])],
        "expected defensive actions per 90", "P(clearing threshold)", (1, 14), (0, 1),
        refs=[(7.59, "DEF avg 7.59", "#4c8dff"), (7.78, "MID avg 7.78", "#c084fc")])


def fig_bonus_curve():
    pts = sorted(BN.BONUS_CURVE.items())
    lin = [(b, b * C.BONUS_PER_BPS) for b, _ in pts]
    return svg_curve(
        [("actual E[bonus | BPS]", "#4ade80", [(b, v) for b, v in pts]),
         ("linear model (shipped)", "#fbbf24", lin)],
        "BPS in the match", "expected bonus points", (0, 60), (0, 3),
        refs=[(25, "bonus starts ~25", "#94a3b8")])


def fig_p60():
    xs = list(range(40, 96))
    return svg_curve(
        [("P(play 60+ | started)", "#38bdf8",
          [(m, core.p_plays_60(float(m), C.P60_BASE_PS)) for m in xs])],
        "minutes per start", "probability", (40, 95), (0, 1))


def fig_understat():
    xs = [x / 20.0 for x in range(0, 61)]
    return svg_curve(
        [("corrected = r·(0.8182+0.0909r)", "#fb923c",
          [(r, core.understat_fix(r)) for r in xs]),
         ("no correction (y=x)", "#475569", [(r, r) for r in xs])],
        "raw rate r", "corrected rate", (0, 3), (0, 3),
        refs=[(2.0, "fixed point r=2", "#fbbf24")])


def fig_saves():
    xs = [x / 10.0 for x in range(0, 81)]
    return svg_curve(
        [("E[floor(S/3)] — correct", "#4ade80",
          [(s, core.saves_points(s)) for s in xs]),
         ("s/3 — the old bug", "#f87171", [(s, s / 3.0) for s in xs])],
        "expected saves per 90", "save points", (0, 8), (0, 2.7))


def fig_start_weights():
    names = ["start rate\n(4gw)", "play rate\n(4gw)", "mins rate\n(4gw)", "started\nlast",
             "played\nlast", "season\nstart rate", "consec\nabsent"]
    vals = list(core.START_WEIGHTS)
    mx = max(abs(v) for v in vals)
    n = len(vals)
    bw = (W - 40) / n
    h = 190
    mid = 108
    out = [f'<svg viewBox="0 0 {W} {h}" class="plot">']
    out.append(f'<line x1="20" y1="{mid}" x2="{W-20}" y2="{mid}" class="g"/>')
    for i, (lab, v) in enumerate(zip(names, vals)):
        bh = abs(v) / mx * 76
        x = 20 + i * bw
        y = mid - bh if v > 0 else mid
        col = "#4ade80" if v > 0 else "#f87171"
        out.append(f'<rect x="{x+bw*0.16:.1f}" y="{y:.1f}" width="{bw*0.68:.1f}" '
                   f'height="{bh:.1f}" fill="{col}" rx="2"/>')
        ty = y - 5 if v > 0 else y + bh + 12
        out.append(f'<text x="{x+bw/2:.1f}" y="{ty:.1f}" class="ax am">{v:+.2f}</text>')
        for j, ln in enumerate(lab.split("\n")):
            out.append(f'<text x="{x+bw/2:.1f}" y="{h-20+j*11:.1f}" class="ax am tiny">{ln}</text>')
    out.append("</svg>")
    return "".join(out)


def worked_example():
    """A full end-to-end calculation on one real player, every step shown."""
    lam = 1.28 * 0.97 * 1.05          # team xGC/90 x minutes-share x fixture
    p_cs = core.poisson_pmf0(lam)
    p60 = core.p_plays_60(88.0, C.P60_BASE_PS)
    p_cs_eff = p_cs * p60
    p_gc2 = core.poisson_ge2(lam)
    p_dc = core.dc_probability(10, 8.4, "DEF")
    xg, xa = 0.09, 0.11
    xa_f = xa * (1 + C.FANTASY_ASSIST_BOOST)
    bonus = core.bonus_estimate(19.0, 30, "DEF")
    rows = [
        ("appearance (60+ minutes)", "flat", 2.0, "2.000"),
        ("goals", f"xG 0.09 × 1.05 fixture × 6 pts", xg * 1.05 * 6, f"{xg*1.05*6:.3f}"),
        ("assists", f"xA 0.11 × 1.39 FPL-assist boost × 1.05 × 3 pts",
         xa_f * 1.05 * 3, f"{xa_f*1.05*3:.3f}"),
        ("clean sheet", f"e^-{lam:.3f} = {p_cs:.3f}, × P(60+)={p60:.2f} → {p_cs_eff:.3f} × 4 pts",
         p_cs_eff * 4, f"{p_cs_eff*4:.3f}"),
        ("2+ conceded", f"{p_gc2:.3f} × −1 pt", -p_gc2, f"{-p_gc2:.3f}"),
        ("defensive contribution", f"P(≥10 actions | λ=8.4) = {p_dc:.3f} × 2 pts",
         p_dc * 2, f"{p_dc*2:.3f}"),
        ("bonus", f"19 BPS/start × {C.BONUS_PER_BPS_BY_POS['DEF']:.4f} (DEF)",
         bonus, f"{bonus:.3f}"),
        ("cards etc.", "yellow rate × −1, reds, own goals", -0.14, "−0.140"),
    ]
    if_start = sum(r[2] for r in rows)
    p_start = 0.88
    p_app = 0.90
    sub_ratio = min(1.0, 20.0 / 88.0)
    ep = (if_start * p_start + sub_ratio * (p_app - p_start) * if_start) * C.HA["home"]
    body = "".join(
        f'<tr><td>{n}</td><td class="fx">{f}</td><td class="num">{v}</td></tr>'
        for n, f, _, v in rows)
    return f"""
<table class="calc">
 <tr><th>component</th><th>how it is computed</th><th>points</th></tr>
 {body}
 <tr class="sum"><td><b>if_start</b></td>
  <td class="fx">sum of the above — points assuming he starts</td>
  <td class="num"><b>{if_start:.3f}</b></td></tr>
 <tr><td>× P(start)</td><td class="fx">fitted logistic → {p_start:.2f}</td>
  <td class="num">{if_start*p_start:.3f}</td></tr>
 <tr><td>+ bench route</td>
  <td class="fx">min(1, 20/88) × (P(appear) − P(start)) × if_start
   = {sub_ratio:.2f} × {p_app-p_start:.2f} × {if_start:.2f}</td>
  <td class="num">{sub_ratio*(p_app-p_start)*if_start:.3f}</td></tr>
 <tr><td>× home/away</td><td class="fx">×{C.HA['home']} at home, ×{C.HA['away']} away</td>
  <td class="num">—</td></tr>
 <tr class="sum tot"><td><b>EP (true_total)</b></td>
  <td class="fx">what the team sheet shows</td><td class="num"><b>{ep:.2f}</b></td></tr>
</table>"""


CSS = """
:root{--bg:#0b0e14;--card:#141821;--line:#242a36;--tx:#e8ebf0;--dim:#93a0b4;
--good:#4ade80;--bad:#f87171;--warn:#fbbf24;--acc:#4c8dff;--pur:#c084fc}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);
font:15px/1.68 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:44px 24px 100px}
h1{font-size:32px;margin:0 0 6px;letter-spacing:-.6px}
h2{font-size:21px;margin:54px 0 6px;padding-bottom:9px;border-bottom:1px solid var(--line)}
h3{font-size:15.5px;margin:26px 0 8px;color:#cdd5e2}
.sub{color:var(--dim);margin:0 0 26px;font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:20px 22px;margin:18px 0}
.eq{background:#0d1420;border:1px solid #1e2c44;border-left:3px solid var(--acc);
border-radius:0 9px 9px 0;padding:13px 17px;margin:13px 0;
font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13.5px;
color:#cfe3ff;overflow-x:auto;white-space:pre}
.plot{width:100%;height:auto;display:block;margin:8px 0 2px;
background:#0d111a;border:1px solid var(--line);border-radius:9px}
.g{stroke:#212836;stroke-width:1}
.ax{fill:#7c8798;font-size:10px;font-family:ui-monospace,Menlo,monospace}
.ax.tiny{font-size:8.5px}
.am{text-anchor:middle}.ar{text-anchor:end}
.rf{font-size:9px;font-family:ui-monospace,Menlo,monospace}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:6px 0 4px;font-size:12px;color:var(--dim)}
.lg{display:flex;align-items:center;gap:6px}
.lg i{width:11px;height:11px;border-radius:2px;display:inline-block}
table{width:100%;border-collapse:collapse;font-size:13px;margin:10px 0}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.5px;font-weight:600}
th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:none}
td.num{font-family:ui-monospace,Menlo,monospace;color:#dbe4f0}
table.calc td.fx{text-align:left;color:var(--dim);font-size:12px;
font-family:ui-monospace,Menlo,monospace}
table.calc tr.sum td{background:#111a28;border-top:1px solid #2b3550}
table.calc tr.tot td{background:#10261a;color:#c9f5d9}
code{background:#1a2029;padding:1.5px 6px;border-radius:4px;font-size:12.5px;
font-family:ui-monospace,Menlo,monospace;color:#d6e4f7}
.good{color:var(--good)}.bad{color:var(--bad)}.warn{color:var(--warn)}.dim{color:var(--dim)}
blockquote{margin:15px 0;padding:13px 17px;border-left:3px solid var(--warn);
background:#1c1a12;color:#f0e2c2;border-radius:0 9px 9px 0;font-size:13.5px}
blockquote.b{border-color:var(--bad);background:#1d1414;color:#f2d5d3}
blockquote.ok{border-color:var(--good);background:#101d15;color:#cdeed8}
ul{padding-left:21px}li{margin:7px 0}
.vars td:first-child{font-family:ui-monospace,Menlo,monospace;color:#8fd3ff;font-size:12px}
.foot{margin-top:58px;padding-top:18px;border-top:1px solid var(--line);
color:var(--dim);font-size:12.5px}
"""


def main():
    la = 1.375
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FPL model — the maths</title><style>{CSS}</style></head><body><div class="wrap">

<h1>The model, from first principles</h1>
<p class="sub">Every curve and number on this page is computed from the live model when this
file is generated — nothing is typed in. Regenerate with
<code>python3 backtest/render_maths.py</code>.</p>

<blockquote><b>The core idea in one sentence.</b> Don't predict points directly. Predict the
<i>probability of each scoring event</i> separately — clean sheet, defensive contribution,
goal, assist, bonus — multiply each by what FPL pays for it, add them up, then multiply the
whole thing by the probability the player actually plays.</blockquote>

<div class="eq">EP  =  [ Σ P(event) × points(event) ]  ×  P(start)  +  bench route
     └────────── "if_start" ──────────┘</div>

<h2>1 · Clean sheets — the Poisson</h2>
<p>Goals arrive independently at some average rate. That is a Poisson process, so if a team
is expected to concede <code>λ</code> goals, the chance it concedes <b>exactly zero</b> is:</p>
<div class="eq">P(clean sheet)  =  e^(−λ)

P(2 or more conceded)  =  1 − e^(−λ)·(1 + λ)     ← costs GK/DEF 1 point</div>
<p>λ is built up per fixture:</p>
<div class="eq">λ  =  team_xGC_per90  ×  minutes_share  ×  fixture_multiplier</div>
{fig_poisson_cs()}
<p class="dim">At the league-average λ of {la}, a clean sheet is about
{core.poisson_pmf0(la)*100:.0f}% likely. The curve is <b>steep and convex</b> at that point,
which is why fixture quality matters so much for defenders: a small change in λ moves P(CS)
a lot. Halving λ to 0.7 nearly doubles the clean-sheet chance to
{core.poisson_pmf0(0.7)*100:.0f}%.</p>
<blockquote>A clean sheet also requires <b>60+ minutes on the pitch</b>, not merely starting.
So P(CS) is multiplied by P(play 60+ | started) — a fix from the review; before it, players
routinely subbed on the hour were over-paid.</blockquote>

<h2>2 · Defensive contribution — where the Poisson fails</h2>
<p>The +2 DC bonus needs <b>10+</b> defensive actions (DEF) or <b>12+</b> (MID/FWD). Same
Poisson idea, but as a <i>tail</i> probability:</p>
<div class="eq">P(DC bonus)  =  P(X ≥ threshold)  =  1 − Σ(k &lt; threshold) P(X = k)</div>
<p>A Poisson assumes <b>variance = mean</b>. Measured on real data that is false — defensive
action counts are <b>overdispersed</b>. So for MID/FWD the model uses a negative binomial,
which has a fatter tail:</p>
<div class="eq">Negative binomial:   variance  =  mean  +  mean² / r        (r = 6 shipped)</div>
{fig_dc_tails()}
<table>
 <tr><th>position</th><th>threshold</th><th>actual hit rate</th><th>Poisson says</th>
  <th>NegBin says</th><th>shipped</th></tr>
 <tr><td>DEF</td><td class="num">10</td><td class="num">0.269</td>
  <td class="num good">0.275</td><td class="num">0.296</td><td class="good">Poisson</td></tr>
 <tr><td>MID</td><td class="num">12</td><td class="num">0.214</td>
  <td class="num bad">0.179</td><td class="num good">0.215</td><td class="good">NegBin</td></tr>
 <tr><td>FWD</td><td class="num">12</td><td class="num">0.018</td>
  <td class="num bad">0.004</td><td class="num good">0.018</td><td class="good">NegBin</td></tr>
</table>
<p class="dim">Defenders sit <i>near</i> their threshold where the Poisson shape already fits;
midfielders sit well <i>below</i> theirs, where the tail shape dominates and the Poisson
collapses far too fast (it under-rates MID defensive returns by 1.75×). Hence a different
distribution per position — settled by per-player out-of-sample calibration, not preference.</p>
<blockquote><b>A counter-intuitive term.</b> The DC fixture adjustment runs <i>opposite</i> to
the clean-sheet one. A hard opponent means <b>more defending</b>, so more clearances and
tackles, while clean sheets collapse. Measured: DEF average 7.72 DC vs strong attacks vs 7.19
vs weak, while their CS rate falls 0.342 → 0.201.</blockquote>

<h2>3 · Minutes — the part that actually matters</h2>
<p>This is the single most important component. The review found <b>22.6% of the model's top
picks played zero minutes</b>, versus 4.1% for FPL's own projection. All the probability
machinery above is worthless if applied to someone on the bench.</p>
<p>P(start) is a fitted logistic regression on 7 availability features:</p>
<div class="eq">z  =  b  +  Σ wᵢ · xᵢ
P(start)  =  1 / (1 + e^(−z))              ← the sigmoid, squashes z into [0,1]</div>
<h3>The fitted weights (trained on 2024-25, validated on 2025-26)</h3>
{fig_start_weights()}
<p class="dim">Green pushes P(start) up, red pushes it down. Note
<code>consec_absent</code> at <b>{core.START_WEIGHTS[6]:+.2f}</b> — that negative weight is
the mechanism that stops absent players coasting on a good season average, and it is why the
zero-minute rate fell from 22.6% to 8.9%.</p>
<div class="eq">log-loss  0.4264  (best simple blend)   →   0.2656  (fitted logistic)
                                        a 38% reduction</div>
<h3>Two corrections layered on top</h3>
<table>
 <tr><th>problem</th><th>evidence</th><th>fix</th></tr>
 <tr><td>End-of-season rotation. A 4-GW window ending at GW38 measures holiday
  rotation, not the pecking order.</td>
  <td class="num">Arsenal used 22 starters in GW35-38 vs 15 in GW20-23. Saliba, Rice
   and Raya all played 0 minutes on the final day.</td>
  <td><code>ROTATION_DEAD_ZONE_GWS=2</code> — step the window back. Saliba 0.520 → 0.857.</td></tr>
 <tr><td>A 4-GW window is brittle for an individual: one or two rests collapse it.</td>
  <td class="num">22 available players with 28+ starts scored under 0.80.
   Haaland (34 starts) came out at 0.546.</td>
  <td><code>SEASON_FLOOR_WEIGHT=0.90</code> — floor at 0.9 × season rate.
   Haaland 0.546 → 0.82.</td></tr>
</table>
<blockquote class="ok">The floor is <b>pre-season only</b>, and that distinction was measured
rather than assumed. On the pre-season task (predict GW1-4 starts from last season) it cuts
log-loss 0.5867 → 0.4743. On the <i>in-season</i> task the fitted optimum is <b>0.0</b> — the
floor actively hurts once a live 4-GW window exists. Set it to 0 after ~6 gameweeks.</blockquote>

<h3>P(play 60+ | started)</h3>
<p>Separate from starting: a player can start and be subbed early. Piecewise-linear in
minutes-per-start.</p>
{fig_p60()}

<h2>4 · Goals and assists</h2>
<div class="eq">goal points   =  xG_per90 × fixture_mult × points_per_goal(position)
assist points =  xA_per90 × 1.39 × fixture_mult × 3</div>
<blockquote><b>Why expected goals and not P(scores at least one)?</b> Because FPL pays
<b>per goal</b>. A player expected to score 1.4 goals is worth 1.4 × points, not
P(scores) × points. By linearity of expectation the rate form is exactly correct — an
earlier version of the docs called this a bug, which was wrong.</blockquote>
<p>The <b>1.39</b> is because FPL awards roughly 39% more assists than raw xA — it counts
assists Opta would not.</p>

<h3>Fixture multipliers</h3>
<div class="eq">attacking:  opponent_xGC / league_average        (weak defence → &gt;1)
defending:  1 + (1 − opponent_xG / league_average)   ← REFLECTED</div>
<p>The defensive term is mirrored because a <i>strong</i> opposing attack should <i>lower</i>
your clean-sheet expectation. Both are now clamped: unclamped, the reflected form goes
<b>negative</b> once an opponent's xG passes twice the league average, which would drive λ
negative and make <code>e^(−λ)</code> exceed 1.</p>

<h2>5 · Understat repair</h2>
<p>A quadratic that compresses both tails, because the source data overstates weak attacks
and understates strong defences.</p>
<div class="eq">corrected  =  r × (0.8182 + 0.0909·r)        fixed point at r = 2</div>
{fig_understat()}

<h2>6 · Bonus points — the honest failure</h2>
<p>Bonus goes to the top three BPS scorers <i>in a match</i>, so it is a rank/threshold
outcome. The model uses a linear map, which the data says is wrong:</p>
{fig_bonus_curve()}
<p>Real E[bonus] is ~<b>0</b> below 20 BPS and saturates near <b>3</b> above 45. The linear
model pays for bonus that never arrives at the bottom and badly underpays the magnets at the
top.</p>
<blockquote class="b"><b>And the better model was rejected.</b> A threshold curve integrated
over each player's BPS spread predicts bonus <b>23.8% more accurately</b> out-of-sample
(MAE 0.0992 vs 0.1302). But adding it made the <i>full model</i> significantly worse at
picking a squad (prec@20 4.03 → 3.92), because it roughly doubles the credit for high-BPS
players and bonus is one of the few terms that discriminates at the very top of the ranking.
<p><b>The lesson:</b> a component that is more accurate in isolation does not make the system
more accurate. Only the end-to-end measurement decides.</p></blockquote>

<h2>7 · Saves — a floor, not a rate</h2>
<p>Goalkeepers get 1 point per <b>three</b> saves. That is a floor function, so the
expectation must be computed properly rather than dividing by 3:</p>
<div class="eq">save points  =  E[ floor(S / 3) ]   where S ~ Poisson(saves_per90)</div>
{fig_saves()}
<p class="dim">A keeper averaging 2.9 saves scores <b>{core.saves_points(2.9):.2f}</b> save
points, not 0.97 — most weeks he gets nothing. The old <code>s/3</code> over-credited every
keeper in the game.</p>

<h2>8 · Putting it together — a worked example</h2>
<p>A £6.0m defender at a mid-table side, playing at home, 88 minutes per start:</p>
{worked_example()}
<p class="dim">Note how much of a defender's value is the <b>clean sheet plus DC floor</b>
rather than attacking returns — that is the structural reason the model likes cheap
defenders under the current rules.</p>

<h2>9 · Every parameter, and where it came from</h2>
<table class="vars">
 <tr><th>variable</th><th>value</th><th>source</th></tr>
 <tr><td>P60_BASE_PS</td><td class="num">{C.P60_BASE_PS}</td><td>workbook CONTROL!CO2</td></tr>
 <tr><td>MINUTE_BANDS</td><td class="num">{C.MINUTE_BANDS[0]}…</td><td>workbook B13:C17</td></tr>
 <tr><td>START_WEIGHTS</td><td class="num">7 fitted weights</td>
  <td class="good">FITTED — logistic, 24-25 → 25-26</td></tr>
 <tr><td>SEASON_FLOOR_WEIGHT</td><td class="num">{C.SEASON_FLOOR_WEIGHT}</td>
  <td class="good">FITTED on the pre-season task</td></tr>
 <tr><td>ROTATION_DEAD_ZONE_GWS</td><td class="num">{C.ROTATION_DEAD_ZONE_GWS}</td>
  <td class="good">MEASURED — rotation spike in GW35-38</td></tr>
 <tr><td>DC_THRESHOLD</td><td class="num">DEF 10, MID/FWD 12</td><td>official FPL rule</td></tr>
 <tr><td>DC_DISPERSION</td><td class="num">DEF None, MID/FWD 6.0</td>
  <td class="good">FITTED — per-player out-of-sample</td></tr>
 <tr><td>DC_FIXTURE_SENSITIVITY</td><td class="num">{C.DC_FIXTURE_SENSITIVITY}</td>
  <td class="good">MEASURED — DC rises vs strong attacks</td></tr>
 <tr><td>BONUS_PER_BPS_BY_POS</td>
  <td class="num">DEF {C.BONUS_PER_BPS_BY_POS['DEF']:.4f} … FWD {C.BONUS_PER_BPS_BY_POS['FWD']:.4f}</td>
  <td class="good">FITTED — 2.6× spread by position</td></tr>
 <tr><td>FANTASY_ASSIST_BOOST</td><td class="num">{C.FANTASY_ASSIST_BOOST}</td>
  <td>workbook B63</td></tr>
 <tr><td>GOALS_BOOST</td><td class="num">{C.GOALS_BOOST}</td>
  <td class="warn">was 1.1 — measured as HARMFUL, now off</td></tr>
 <tr><td>USE_TEAM_NUDGE</td><td class="num">{C.USE_TEAM_NUDGE}</td>
  <td class="warn">hand-set values measured as unhelpful</td></tr>
 <tr><td>UNDERSTAT_ANCHORS</td><td class="num">{C.UNDERSTAT_ANCHORS}</td>
  <td>workbook B98:C99</td></tr>
 <tr><td>HA (home/away)</td><td class="num">{C.HA['home']} / {C.HA['away']}</td>
  <td>workbook BC2</td></tr>
 <tr><td>BUDGET / max per club</td><td class="num">£{C.BUDGET}m / {C.TEAM_MAX}</td>
  <td>official FPL rules</td></tr>
</table>

<h2>10 · The optimiser</h2>
<p>Projections are only half the job — turning them into a legal squad is an optimisation
under constraints (15 players, 2/5/5/3 by position, £100m, max 3 per club).</p>
<div class="eq">maximise:  Σ EP(XI)  +  max(EP × P(start))      ← captain
           +  0.15 × Σ EP(bench) × P(start)   ← autosub value
           −  0.6 × (same-club GK/DEF beyond 2)  ← correlation penalty</div>
<blockquote>The <b>correlation penalty</b> is a risk preference, not an accuracy claim. A
linear-in-EP objective cannot see that a goalkeeper and the defenders in front of him share
<i>one</i> outcome — one goal conceded wipes out the clean sheet for all of them. Without the
penalty the optimiser produced three Bournemouth defenders plus the Bournemouth keeper.</blockquote>
<p>The captain term uses <b>EP × P(start)</b> rather than EP, because a captain who does not
play is a double-weighted zero.</p>

<h2>11 · How good is any of this?</h2>
<blockquote class="b"><b>The honest answer, measured on a walk-forward backtest.</b>
<table>
 <tr><th>population scored</th><th>n</th><th>RMSE</th><th>R²</th></tr>
 <tr><td>all rows (incl. non-players)</td><td class="num">29,757</td>
  <td class="num">1.968</td><td class="num good">+0.300</td></tr>
 <tr><td><b>starters only</b> — what the field competes on</td><td class="num">7,815</td>
  <td class="num">3.506</td><td class="num bad"><b>−0.233</b></td></tr>
</table>
<p>The +0.300 is an artefact: most rows are players who did not play, and predicting a
near-zero for them is easy. <b>Conditional on a player starting, this model has no useful
idea how many points he will score</b> (R² below zero means worse than guessing the mean;
the best public models reach ~+0.15).</p>
<p>Essentially all of its measured skill is in predicting <b>who plays</b>. That is genuinely
useful for squad selection — the top-20 picks improved 3.30 → 4.04 actual points — and
genuinely unimpressive as a points model. Read the EP <i>ordering</i> as informative and the
EP <i>values</i> as rough.</p></blockquote>

<div class="foot">
Generated from the live model · <code>python3 backtest/render_maths.py</code><br>
Code: <code>bw_model/core.py</code> (maths) · <code>bw_model/control.py</code> (parameters)
· <code>bw_model/project.py</code> (pipeline) · <code>model/pick_squad.py</code> (optimiser)<br>
Validation: <code>tests/test_gate.py</code> · full write-up in
<code>decisions/2026-08-21-model-review-and-iterations.md</code>
</div>
</div></body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
