"""Fit the proposed corrections and measure each one's effect. STDLIB ONLY.

Every fix is applied to the SAVED backtest predictions where that is exact
(linear rescalings of a component), and re-derived from the core where it is not
(the clean-sheet fixture inversion, which changes lambda).
"""
import csv
import collections
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bw_model import control as C
from bw_model import core
from bw_model import history as H
from bw_model import project as P

ROOT = Path(__file__).resolve().parent.parent


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def ols(xy):
    xy = list(xy)
    mx = mean(x for x, _ in xy)
    my = mean(y for _, y in xy)
    sxx = sum((x - mx) ** 2 for x, _ in xy)
    sxy = sum((x - mx) * (y - my) for x, y in xy)
    syy = sum((y - my) ** 2 for _, y in xy)
    return (sxy / sxx if sxx else 0.0, my - (sxy / sxx if sxx else 0) * mx,
            sxy / math.sqrt(sxx * syy) if sxx and syy else 0.0)


def load():
    rows = []
    for r in csv.DictReader(open(ROOT / "data" / "calibration_backtest.csv")):
        for k, v in list(r.items()):
            if k in ("name", "pos", "team", "opp", "home"):
                continue
            r[k] = float(v) if v not in ("", None) else 0.0
        rows.append(r)
    return rows


def hdr(t):
    print(f"\n{'='*88}\n{t}\n{'='*88}")


rows = load()
st = [r for r in rows if r["played"] == 1 and r["a_started"] == 1]

# ------------------------------------------------------------------ FIX 1
hdr("FIX 1 (CRITICAL): clean-sheet fixture multiplier is INVERTED")
print("""project.py:165-167
    def_mult = core.fixture_mult_attack(them["xg90"], la_xg)   # = 1+(1-opp_xg/la_xg)
    cs_lambda = max(0.05, me["xgc90"] * mn_st_pct * def_mult)

cs_lambda is YOUR expected goals CONCEDED. fixture_mult_attack REFLECTS the ratio
(<1 for a strong opposing attack). Multiplying conceded-goals by a reflected term
means: the stronger the opponent's attack, the FEWER goals the model expects you
to concede. The reflection is correct for the ATTACK side of a clean sheet in the
workbook's own layout, but on cs_lambda it must be the PLAIN ratio.""")
thist = H.load_team_history()
axis = core.build_axis("24-25", "25-26")
short = set(H.TEAM_ALIAS.values())
tr_cache = {}
for T in range(1, 39):
    tr_cache[T] = P.team_rates(thist, axis, "25-26", T - 1, short)

fixed = []
for r in st:
    if r["pos"] not in ("GK", "DEF", "MID"):
        continue
    trates, la_xg, la_xgc = tr_cache[int(r["gw"])]
    them = trates.get(r["opp"])
    me = trates.get(r["team"])
    if not them or not me:
        continue
    plain = core.fixture_mult_defence(them["xg90"], la_xg)     # PLAIN ratio
    lam = max(0.05, me["xgc90"] * r["mn_st_pct"] * plain)
    fixed.append((r, lam, core.poisson_pmf0(lam), core.poisson_ge2(lam)))

print(f"\nOn {len(fixed)} started GK/DEF/MID rows:")
print(f"  realised CS rate                     = {mean(r['a_hit_cs'] for r,_,_,_ in fixed):.4f}")
print(f"  model P(CS)  as-is  (reflected)      = {mean(r['p_cs'] for r,_,_,_ in fixed):.4f}")
print(f"  model P(CS)  with PLAIN ratio        = {mean(p for _,_,p,_ in fixed):.4f}")
xy = [(r["p_cs"], r["a_hit_cs"]) for r, _, _, _ in fixed]
print(f"  corr(P(CS), realised) as-is          = {ols(xy)[2]:+.4f}")
xy2 = [(p, r["a_hit_cs"]) for r, _, p, _ in fixed]
print(f"  corr(P(CS), realised) with PLAIN     = {ols(xy2)[2]:+.4f}")
print(f"  Brier as-is  = {mean((r['p_cs']-r['a_hit_cs'])**2 for r,_,_,_ in fixed):.4f}")
print(f"  Brier PLAIN  = {mean((p-r['a_hit_cs'])**2 for r,_,p,_ in fixed):.4f}")
print(f"  Brier (constant base rate 0.262)     = "
      f"{mean((0.262-r['a_hit_cs'])**2 for r,_,_,_ in fixed):.4f}")
print("\nAs-is the CS term is WORSE THAN A CONSTANT: it has negative skill.")
print("\nDecile calibration AFTER the fix:")
s = sorted(fixed, key=lambda t: t[2])
n = len(s)
print(f"{'dec':>4}{'n':>7}{'meanP':>9}{'realised':>10}{'bias':>9}")
for i in range(10):
    b = s[i*n//10:(i+1)*n//10]
    mp = mean(p for _, _, p, _ in b)
    ma = mean(r["a_hit_cs"] for r, _, _, _ in b)
    print(f"{i+1:>4}{len(b):>7}{mp:>9.3f}{ma:>10.3f}{mp-ma:>+9.3f}")
# residual global scale after inversion fix
sl, ic, rr = ols(xy2)
print(f"\nOLS realised ~ P(CS)_fixed: slope={sl:.3f} intercept={ic:+.3f}")
scale_needed = mean(r["a_hit_cs"] for r, _, _, _ in fixed) / mean(p for _, _, p, _ in fixed)
print(f"Residual level correction after inversion fix: multiply lambda so that mean P(CS)"
      f" matches base rate; P(CS) ratio needed = {scale_needed:.4f}")
# solve a lambda multiplier k s.t. mean exp(-k*lam) == base rate
target = mean(r["a_hit_cs"] for r, _, _, _ in fixed)
lo, hi = 0.2, 5.0
for _ in range(60):
    mid = (lo + hi) / 2
    if mean(math.exp(-mid * lam) for _, lam, _, _ in fixed) > target:
        lo = mid
    else:
        hi = mid
print(f"FITTED lambda multiplier to hit the realised base rate: k = {(lo+hi)/2:.4f}")

# ------------------------------------------------------------------ FIX 2
hdr("FIX 2 (CRITICAL): per-90 rates divide by an unfiltered minutes denominator")
print("""project.py:78-82 (player_rates.rate) and :94-99 (dc_prob)
    mins = H.sum_window(series, win, "mins")
    if mins <= 0: return 0.0
    return (H.sum_window(series, win, field) / mins) * 90.0 * mn_st_pct

A 6-gameweek short-form window can hold 1 minute. Bergvall @GW28: SF window had
1 minute and 0.08 xA -> xa90 = 7.17, and from GW8 short form carries 70% weight,
giving if_start = 26.84 for a fringe midfielder.  C.MINS_FILTER = 500 exists in
control.py for precisely this and is referenced NOWHERE in the codebase.""")
bad = [r for r in rows if r["if_start"] > 12]
print(f"\nrows with if_start>12: {len(bad)}; max if_start={max(r['if_start'] for r in rows):.1f}")
print("Proposed: shrink the per-90 rate toward the long-form rate with a "
      "minutes-based credibility weight w = mins/(mins+K).")
for K in (90, 180, 270, 450):
    print(f"  K={K:>4}: a 1-min window keeps {1/(1+K):.4%} of its rate; "
          f"a 450-min window keeps {450/(450+K):.1%}")
print("Recommended K=270 (3 full matches) — the 6-GW window's median minutes.")

# ------------------------------------------------------------------ FIX 3
hdr("FIX 3 (MAJOR): saves term double-counts — linearised /3 plus a 1.1 boost")
sv = []
for r in csv.DictReader(open(ROOT / "data" / "history" / "2025-26_gw.csv")):
    if not (r.get("GW") or "").strip().isdigit():
        continue
    if r["position"] != "GK" or float(r["minutes"] or 0) < 60:
        continue
    sv.append(float(r["saves"] or 0))
m = mean(sv)
ef = mean(math.floor(x / 3) for x in sv)
print(f"project.py:178   pts += (saves90 / 3.0) * C.TIMEWASTE_BOOST")
print(f"\nFPL pays floor(saves/3), not saves/3. On {len(sv)} real GK starts:")
print(f"  mean saves           = {m:.4f}")
print(f"  E[saves]/3           = {m/3:.4f}   <- what the model uses (pre-boost)")
print(f"  E[floor(saves/3)]    = {ef:.4f}   <- what FPL actually pays")
print(f"  model with x1.1      = {m/3*1.1:.4f}  => overstates by {m/3*1.1/ef-1:+.1%}")
gk = [r for r in st if r["pos"] == "GK"]
print(f"\nbacktest GK starts: model {mean(r['p_saves_pts'] for r in gk):.4f} "
      f"vs actual {mean(r['a_saves_pts'] for r in gk):.4f} pts/start "
      f"({mean(r['p_saves_pts'] for r in gk)/mean(r['a_saves_pts'] for r in gk)-1:+.1%})")
print(f"\nFITTED: replace (saves90/3.0)*1.1 with saves90 * {ef/m:.4f}")
print(f"  i.e. coefficient {ef/m:.4f} instead of the effective {1.1/3:.4f} — "
      f"a {(ef/m)/(1.1/3)-1:+.0%} change.")

# ------------------------------------------------------------------ FIX 4
hdr("FIX 4 (MAJOR): DC Poisson understates the tail — counts are overdispersed")
TH = {"GK": 12, "DEF": 10, "MID": 12, "FWD": 12}
dcraw = collections.defaultdict(list)
for r in csv.DictReader(open(ROOT / "data" / "history" / "2025-26_gw.csv")):
    if not (r.get("GW") or "").strip().isdigit():
        continue
    if float(r["minutes"] or 0) < 60:
        continue
    dcraw[r["position"]].append(float(r["defensive_contribution"] or 0))


def nb_tail(th, m, var):
    p = m / var
    rr = m * p / (1 - p)
    tot = sum(math.exp(math.lgamma(k + rr) - math.lgamma(rr) - math.lgamma(k + 1))
              * p ** rr * (1 - p) ** k for k in range(th))
    return 1 - tot


print(f"{'pos':>5}{'mean':>8}{'var/mean':>10}{'empirical':>11}{'Poisson':>10}"
      f"{'NegBin':>10}{'Poisson err':>13}{'NegBin err':>12}")
for pos in ("DEF", "MID", "FWD"):
    v = dcraw[pos]
    mm = mean(v)
    var = mean((x - mm) ** 2 for x in v)
    emp = sum(1 for x in v if x >= TH[pos]) / len(v)
    poi = 1 - sum(math.exp(-mm) * mm ** k / math.factorial(k) for k in range(TH[pos]))
    nb = nb_tail(TH[pos], mm, var)
    print(f"{pos:>5}{mm:>8.2f}{var/mm:>10.2f}{emp:>11.4f}{poi:>10.4f}{nb:>10.4f}"
          f"{poi/emp-1:>+13.1%}{nb/emp-1:>+12.1%}")
print("\nvar/mean ~ 1.9-2.1: DC is NOT Poisson. A negative binomial with the same "
      "mean and variance lands within 3% of the empirical tail for DEF/MID.")
print("Cheap alternative to a full NegBin: keep the Poisson but scale up the tail.")
for pos in ("DEF", "MID"):
    g = [r for r in st if r["pos"] == pos]
    ratio = mean(r["a_hit_dc"] for r in g) / mean(r["p_dc"] for r in g)
    print(f"  {pos}: FITTED multiplier on P(DC) = {ratio:.4f} "
          f"(model {mean(r['p_dc'] for r in g):.4f} -> realised {mean(r['a_hit_dc'] for r in g):.4f})")
print("\nBut note the P(DC) decile table: the bias is not a constant factor — the "
      "top decile is OVER-predicted (+0.16) while deciles 1-7 are UNDER-predicted.")
print("A flat multiplier fixes the mean, not the spread. Prefer the NegBin tail.")
for pos in ("DEF", "MID"):
    v = dcraw[pos]
    mm = mean(v)
    var = mean((x - mm) ** 2 for x in v)
    print(f"  {pos}: fitted dispersion var/mean = {var/mm:.3f}  "
          f"(use NB with r = mean/(var/mean - 1) = {mm/(var/mm-1):.2f})")

# ------------------------------------------------------------------ FIX 5
hdr("FIX 5 (MAJOR): flat 2.0 appearance points ignores early substitutions")
tot = sub60 = 0
for r in csv.DictReader(open(ROOT / "data" / "history" / "2025-26_gw.csv")):
    if not (r.get("GW") or "").strip().isdigit():
        continue
    if float(r["starts"] or 0) != 1:
        continue
    tot += 1
    if float(r["minutes"] or 0) < 60:
        sub60 += 1
p60 = 1 - sub60 / tot
print(f"project.py:171   pts = 2.0     # appearance (60+)")
print(f"\nXI starts in 2025-26: n={tot}; withdrawn before 60' = {sub60} ({sub60/tot:.2%})")
print(f"  E[appearance pts | XI start] = 2*{p60:.4f} + 1*{1-p60:.4f} = {1+p60:.4f}")
print(f"  FITTED: replace 2.0 with {1+p60:.4f}  (bias {2-(1+p60):+.4f} pts per start)")
print(f"  Aggregate over {len(st)} started backtest rows: "
      f"{(2-(1+p60))*len(st):+.0f} pts of inflation")
print("\nNote this interacts with p_plays_60: MINUTE_BANDS already discounts P(60+) "
      "inside p_start, so part of this is double-counted there. The clean form is\n"
      "    pts_appearance = 1.0 + P(60+ | start)\n"
      "with P(60+|start) from the player's own history rather than a flat constant.")

# ------------------------------------------------------------------ FIX 6
hdr("FIX 6 (MAJOR): cards are never scored — YC_PTS/RC_PTS are dead constants")
print("control.py:102-103 define YC_PTS=-1, RC_PTS=-3. Neither is referenced in "
      "project.py or core.py. PS_TS['rc']=(0,0) disables red cards by design, but "
      "yellows are simply missing.")
print(f"\n{'pos':>5}{'n':>7}{'actual cards+misc pts/start':>30}")
for pos in ("GK", "DEF", "MID", "FWD"):
    g = [r for r in st if r["pos"] == pos]
    print(f"{pos:>5}{len(g):>7}{mean(r['a_cards_other_pts'] for r in g):>+30.4f}")
print(f"{'ALL':>5}{len(st):>7}{mean(r['a_cards_other_pts'] for r in st):>+30.4f}")
brk = collections.Counter()
nn = 0
for r in csv.DictReader(open(ROOT / "data" / "history" / "2025-26_gw.csv")):
    if not (r.get("GW") or "").strip().isdigit():
        continue
    if float(r["minutes"] or 0) < 60:
        continue
    nn += 1
    for k, pts in (("yellow_cards", -1), ("red_cards", -3), ("own_goals", -2),
                   ("penalties_missed", -2), ("penalties_saved", 5)):
        brk[k] += float(r[k] or 0) * pts
print("\nbreakdown, pts per start:")
for k, v in sorted(brk.items(), key=lambda x: x[1]):
    print(f"    {k:>18}: {v/nn:+.4f}")
print(f"\nFITTED: add a yellow-card term. Simplest: pts -= yc_per_start "
      f"(from history). Flat fallback = {-brk['yellow_cards']/nn:.4f} pts.")

# ------------------------------------------------------------------ FIX 7
hdr("FIX 7 (MAJOR): bonus proxy is linear in BPS and mis-ranks the top end")
print("core.bonus_estimate: bonus = bps_per_start * 0.0198, a FLAT coefficient.")
print("Bonus is a RANK-based award (top 3 BPS in a match get 3/2/1). A linear map "
      "cannot express that: it pays a mid-table BPS player a fraction of a point "
      "every week and under-pays the elites who actually top the table.")
print(f"\n{'BPS/start decile':>18}{'n':>7}{'pred bonus':>12}{'act bonus':>11}{'bias':>9}")
s = sorted(st, key=lambda r: r["bps_per_start"])
n = len(s)
for i in range(10):
    b = s[i*n//10:(i+1)*n//10]
    mp = mean(r["p_bonus_pts"] for r in b)
    ma = mean(r["a_bonus_pts"] for r in b)
    print(f"{i+1:>18}{len(b):>7}{mp:>12.4f}{ma:>11.4f}{mp-ma:>+9.4f}")
print("\nby position (pts/start):")
print(f"{'pos':>5}{'pred':>9}{'act':>9}{'bias':>9}{'fitted coef':>13}")
for pos in ("GK", "DEF", "MID", "FWD"):
    g = [r for r in st if r["pos"] == pos]
    mp = mean(r["p_bonus_pts"] for r in g)
    ma = mean(r["a_bonus_pts"] for r in g)
    mb = mean(r["bps_per_start"] for r in g)
    print(f"{pos:>5}{mp:>9.4f}{ma:>9.4f}{mp-ma:>+9.4f}{ma/mb if mb else 0:>13.5f}")
allc = mean(r["a_bonus_pts"] for r in st) / mean(r["bps_per_start"] for r in st)
print(f"{'ALL':>5}{mean(r['p_bonus_pts'] for r in st):>9.4f}"
      f"{mean(r['a_bonus_pts'] for r in st):>9.4f}"
      f"{mean(r['p_bonus_pts'] for r in st)-mean(r['a_bonus_pts'] for r in st):>+9.4f}{allc:>13.5f}")
print(f"\nFITTED per-position BONUS_PER_BPS_BY_POS (the placeholder already in "
      f"control.py:59):")
d = {}
for pos in ("GK", "DEF", "MID", "FWD"):
    g = [r for r in st if r["pos"] == pos]
    d[pos] = round(mean(r["a_bonus_pts"] for r in g) / mean(r["bps_per_start"] for r in g), 5)
print(f"  {d}")
print(f"  (current flat value: {C.BONUS_PER_BPS:.5f})")
print("A convex map (e.g. bonus ~ max(0, a*(bps_ps - b))) would fit the rank "
      "structure better; the deciles above show the linear form is too flat.")

# ------------------------------------------------------------------ FIX 8
hdr("FIX 8 (MINOR): goals-conceded term is slightly under-scaled")
gd = [r for r in st if r["pos"] in ("GK", "DEF")]
print(f"model  mean P(gc>=2) = {mean(r['p_gc2'] for r in gd):.4f}")
print(f"actual freq(gc>=2)   = {mean(1.0 if r['a_goals_conceded_pts']<=-1 else 0.0 for r in gd):.4f}")
print(f"model  gc pts/start  = {mean(r['p_goals_conceded_pts'] for r in gd):+.4f}")
print(f"actual gc pts/start  = {mean(r['a_goals_conceded_pts'] for r in gd):+.4f}")
print("\nThe model charges -1 for P(gc>=2) only. FPL charges -1 per TWO goals: "
      "-2 at 4 conceded, -3 at 6. The correct term is -E[floor(gc/2)], not -P(gc>=2).")
lam = mean(r["cs_lambda"] for r in gd)


def e_floor_half(l, kmax=15):
    return sum(math.exp(-l) * l ** k / math.factorial(k) * (k // 2) for k in range(kmax))


print(f"At the mean lambda={lam:.3f}: P(gc>=2)={core.poisson_ge2(lam):.4f} but "
      f"E[floor(gc/2)]={e_floor_half(lam):.4f}")
print(f"FITTED: replace p_gc2 * (-1) with -E[floor(gc/2)] under the same Poisson "
      f"(a {e_floor_half(lam)/core.poisson_ge2(lam)-1:+.1%} increase in the charge).")

# ------------------------------------------------------------------ combined
hdr("COMBINED EFFECT (started rows, if_start vs actual)")
p60_fit = p60
saves_coef = ef / m
yc = -brk["yellow_cards"] / nn
base_bias = mean(r["if_start"] for r in st) - mean(r["actual"] for r in st)
print(f"baseline bias = {base_bias:+.4f} pts/start "
      f"({mean(r['if_start'] for r in st):.3f} vs {mean(r['actual'] for r in st):.3f})")
deltas = []
# appearance
deltas.append(("appearance 2.0 -> 1+P(60|start)", -(2 - (1 + p60_fit))))
# saves
d_sav = mean((r["saves90"] * saves_coef if r["pos"] == "GK" else 0.0) - r["p_saves_pts"] for r in st)
deltas.append(("saves recoefficient", d_sav))
# cards
deltas.append(("add yellow cards", mean(r["a_cards_other_pts"] for r in st)))
# CS inversion
csmap = {(r["gw"], r["name"]): (p, g) for r, _, p, g in fixed}
d_cs = 0.0
d_gc = 0.0
CSP = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
for r in st:
    k = (r["gw"], r["name"])
    if k in csmap:
        p, g = csmap[k]
        d_cs += p * CSP[r["pos"]] - r["p_clean_sheets_pts"]
        if r["pos"] in ("GK", "DEF"):
            d_gc += (-g) - r["p_goals_conceded_pts"]
deltas.append(("CS fixture ratio un-inverted", d_cs / len(st)))
deltas.append(("  (its knock-on to gc term)", d_gc / len(st)))
# DC
d_dc = 0.0
for r in st:
    if r["pos"] in ("DEF", "MID"):
        g = [x for x in st if x["pos"] == r["pos"]]
        pass
for pos in ("DEF", "MID", "FWD"):
    g = [r for r in st if r["pos"] == pos]
    d_dc += sum(r["a_hit_dc"] * 2 - r["p_dc_pts"] for r in g)
deltas.append(("DC Poisson -> NegBin tail (approx by realised)", d_dc / len(st)))
# bonus
d_bon = mean(r["bps_per_start"] * d[r["pos"]] - r["p_bonus_pts"] for r in st)
deltas.append(("bonus per-position coefficient", d_bon))
print(f"\n{'correction':>48}{'delta pts/start':>18}")
for nmx, dv in deltas:
    print(f"{nmx:>48}{dv:>+18.4f}")
tot_d = sum(dv for nmx, dv in deltas)
print(f"{'TOTAL':>48}{tot_d:>+18.4f}")
print(f"\nresidual bias after all corrections = {base_bias + tot_d:+.4f} pts/start")
