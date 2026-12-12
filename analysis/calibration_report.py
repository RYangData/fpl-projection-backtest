"""Calibration + bias analysis over data/calibration_backtest.csv. STDLIB ONLY."""
import csv
import collections
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMPS = ["appearance", "goals", "assists", "clean_sheets", "goals_conceded",
         "dc", "saves", "bonus", "cards_other"]


def load():
    rows = []
    for r in csv.DictReader(open(ROOT / "data" / "calibration_backtest.csv")):
        for k, v in list(r.items()):
            if k in ("name", "pos", "team", "opp", "home"):
                continue
            r[k] = float(v) if v not in ("", None) else 0.0
        rows.append(r)
    return rows


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def ols(xy):
    xy = list(xy)
    n = len(xy)
    if n < 3:
        return 0.0, 0.0, 0.0
    mx = mean(x for x, _ in xy)
    my = mean(y for _, y in xy)
    sxx = sum((x - mx) ** 2 for x, _ in xy)
    sxy = sum((x - mx) * (y - my) for x, y in xy)
    syy = sum((y - my) ** 2 for _, y in xy)
    slope = sxy / sxx if sxx else 0.0
    r = sxy / math.sqrt(sxx * syy) if sxx and syy else 0.0
    return slope, my - slope * mx, r


def deciles(rows, key, nb=10):
    s = sorted(rows, key=lambda r: r[key])
    n = len(s)
    return [s[i * n // nb:(i + 1) * n // nb] for i in range(nb)]


def hdr(t):
    print(f"\n{'='*88}\n{t}\n{'='*88}")


def main():
    rows = load()
    played = [r for r in rows if r["played"] == 1]
    started = [r for r in played if r["a_started"] == 1]
    print(f"backtest rows: {len(rows)}  played: {len(played)}  started(60+): {len(started)}")
    print(f"gameweeks: {int(min(r['gw'] for r in rows))}-{int(max(r['gw'] for r in rows))}")

    # ---------------------------------------------------------------- (1)
    hdr("1. OVERALL CALIBRATION — EP deciles (all rows, non-play scores 0)")
    print(f"{'dec':>4}{'n':>7}{'mean pred':>11}{'mean act':>10}{'bias':>9}"
          f"{'ratio':>8}{'mean xP':>9}{'xP bias':>9}{'played%':>9}")
    for i, b in enumerate(deciles(rows, "ep"), 1):
        mp, ma = mean(r["ep"] for r in b), mean(r["actual"] for r in b)
        mx = mean(r["xP_fpl"] for r in b)
        pl = mean(r["played"] for r in b)
        print(f"{i:>4}{len(b):>7}{mp:>11.3f}{ma:>10.3f}{mp-ma:>+9.3f}"
              f"{(mp/ma if ma else float('nan')):>8.2f}{mx:>9.3f}{mx-ma:>+9.3f}{pl:>9.1%}")
    for label, pop, pk in (("ALL rows", rows, "ep"),
                           ("played only", played, "ep"),
                           ("started only (if_start vs actual)", started, "if_start")):
        sl, ic, r = ols((x[pk], x["actual"]) for x in pop)
        mp, ma = mean(x[pk] for x in pop), mean(x["actual"] for x in pop)
        rmse = math.sqrt(mean((x[pk] - x["actual"]) ** 2 for x in pop))
        print(f"\n{label}: n={len(pop)} mean_pred={mp:.3f} mean_act={ma:.3f} "
              f"bias={mp-ma:+.3f} ({(mp-ma)/ma:+.1%})")
        print(f"   OLS actual~pred: slope={sl:.3f} intercept={ic:+.3f} r={r:.3f} rmse={rmse:.3f}")
    sl, ic, r = ols((x["xP_fpl"], x["actual"]) for x in rows)
    mp = mean(x["xP_fpl"] for x in rows)
    ma = mean(x["actual"] for x in rows)
    print(f"\nFPL's own xP (benchmark, all rows): mean={mp:.3f} vs act={ma:.3f} "
          f"bias={mp-ma:+.3f}; slope={sl:.3f} int={ic:+.3f} r={r:.3f}")

    # ---------------------------------------------------------------- (2)
    hdr("2. CALIBRATION BY POSITION")
    print(f"{'pos':>5}{'n':>7}{'meanEP':>9}{'meanAct':>9}{'bias':>8}{'%err':>8}"
          f"{'slope':>8}{'int':>8}{'r':>7}{'rmse':>7}  | started-only if_start")
    for pos in ("GK", "DEF", "MID", "FWD"):
        pr = [x for x in rows if x["pos"] == pos]
        sl, ic, rr = ols((x["ep"], x["actual"]) for x in pr)
        mp, ma = mean(x["ep"] for x in pr), mean(x["actual"] for x in pr)
        rmse = math.sqrt(mean((x["ep"] - x["actual"]) ** 2 for x in pr))
        st = [x for x in pr if x["a_started"] == 1]
        smp, sma = mean(x["if_start"] for x in st), mean(x["actual"] for x in st)
        print(f"{pos:>5}{len(pr):>7}{mp:>9.3f}{ma:>9.3f}{mp-ma:>+8.3f}"
              f"{(mp-ma)/ma:>+8.1%}{sl:>8.3f}{ic:>+8.3f}{rr:>7.3f}{rmse:>7.3f}"
              f"  | n={len(st)} pred={smp:.2f} act={sma:.2f} bias={smp-sma:+.2f} ({(smp-sma)/sma:+.0%})")

    # ---------------------------------------------------------------- (3)
    hdr("3. COMPONENT BIAS DECOMPOSITION")
    print("(a) STARTED-ONLY (60+ mins): model 'if_start' terms vs realised points.\n"
          "    This isolates the SCORING CORE from the minutes model.")
    print(f"\n{'component':>16}{'pred total':>12}{'act total':>12}{'bias':>11}"
          f"{'% err':>9}{'pred/start':>12}{'act/start':>11}")
    n = len(started)
    tot_p = tot_a = 0.0
    for c in COMPS:
        p = sum(x[f"p_{c}_pts"] for x in started)
        a = sum(x[f"a_{c}_pts"] for x in started)
        tot_p += p
        tot_a += a
        pe = (p - a) / abs(a) if a else float("nan")
        print(f"{c:>16}{p:>12.0f}{a:>12.0f}{p-a:>+11.0f}{pe:>+9.1%}{p/n:>12.3f}{a/n:>11.3f}")
    print(f"{'TOTAL':>16}{tot_p:>12.0f}{tot_a:>12.0f}{tot_p-tot_a:>+11.0f}"
          f"{(tot_p-tot_a)/tot_a:>+9.1%}{tot_p/n:>12.3f}{tot_a/n:>11.3f}")

    print("\n(b) STARTED-ONLY, BY POSITION (bias in points per start)")
    print(f"{'component':>16}" + "".join(f"{p:>12}" for p in ("GK", "DEF", "MID", "FWD")))
    for c in COMPS:
        line = f"{c:>16}"
        for pos in ("GK", "DEF", "MID", "FWD"):
            g = [x for x in started if x["pos"] == pos]
            b = mean(x[f"p_{c}_pts"] for x in g) - mean(x[f"a_{c}_pts"] for x in g)
            line += f"{b:>+12.3f}"
        print(line)
    line = f"{'TOTAL':>16}"
    for pos in ("GK", "DEF", "MID", "FWD"):
        g = [x for x in started if x["pos"] == pos]
        b = mean(x["if_start"] for x in g) - mean(x["actual"] for x in g)
        line += f"{b:>+12.3f}"
    print(line)

    print("\n(c) ALL ROWS: model EP contribution (component x scale) vs realised.\n"
          "    scale = ep/if_start, i.e. the minutes+H/A discount the model applies.")
    print(f"{'component':>16}{'pred total':>12}{'act total':>12}{'bias':>11}{'% err':>9}")
    tp = ta = 0.0
    for c in COMPS:
        p = sum(x[f"p_{c}_pts"] * x["scale"] for x in rows)
        a = sum(x[f"a_{c}_pts"] for x in rows)
        tp += p
        ta += a
        pe = (p - a) / abs(a) if a else float("nan")
        print(f"{c:>16}{p:>12.0f}{a:>12.0f}{p-a:>+11.0f}{pe:>+9.1%}")
    print(f"{'TOTAL':>16}{tp:>12.0f}{ta:>12.0f}{tp-ta:>+11.0f}{(tp-ta)/ta:>+9.1%}")

    # ---------------------------------------------------------------- (4)
    hdr("4. THE FLAT 2.0 APPEARANCE POINTS")
    pl = played
    a60 = [x for x in pl if x["mins_actual"] >= 60]
    u60 = [x for x in pl if x["mins_actual"] < 60]
    print(f"played rows: {len(pl)}")
    print(f"  mins>=60 (2 pts): {len(a60):>6} = {len(a60)/len(pl):.1%}")
    print(f"  mins 1-59 (1 pt): {len(u60):>6} = {len(u60)/len(pl):.1%}")
    print(f"  mean actual appearance pts | played = {mean(x['a_appearance_pts'] for x in pl):.4f}")
    strt = [x for x in pl if x["mins_actual"] >= 60]
    print("\nAmong rows the DATA calls a start (`starts`==1 in CSV is not loaded here;\n"
          "using mins>=60 as the harness definition), appearance pts are 2 by rule.")
    print("The real question: conditional on being NAMED IN THE XI, what fraction reach 60?")
    # use csv `starts` column via re-read
    st_rows = []
    for r in csv.DictReader(open(ROOT / "data" / "history" / "2025-26_gw.csv")):
        if not (r.get("GW") or "").strip().isdigit():
            continue
        m = float(r["minutes"] or 0)
        if float(r["starts"] or 0) == 1:
            st_rows.append(m)
    if st_rows:
        p2 = sum(1 for m in st_rows if m >= 60) / len(st_rows)
        print(f"  true XI starts (starts==1): n={len(st_rows)}  reach 60+: {p2:.2%}  "
              f"sub'd before 60: {1-p2:.2%}")
        print(f"  => E[appearance pts | XI start] = {2*p2 + 1*(1-p2):.4f} (model uses 2.0000)")
        print(f"  => appearance bias per start = {2.0 - (2*p2+1*(1-p2)):+.4f} pts")
    # subs
    sub_rows = [r for r in csv.DictReader(open(ROOT/"data"/"history"/"2025-26_gw.csv"))
                if (r.get("GW") or "").strip().isdigit()
                and float(r["starts"] or 0) == 0 and float(r["minutes"] or 0) > 0]
    if sub_rows:
        s60 = sum(1 for r in sub_rows if float(r["minutes"]) >= 60)
        print(f"  bench appearances: n={len(sub_rows)} reaching 60+: {s60} ({s60/len(sub_rows):.1%})"
              f"  E[app pts|sub]={mean(2.0 if float(r['minutes'])>=60 else 1.0 for r in sub_rows):.4f}")

    # ---------------------------------------------------------------- (5)
    hdr("5. CLEAN-SHEET CALIBRATION")
    cs_pop = [x for x in started if x["pos"] in ("GK", "DEF", "MID")]
    print(f"model mean P(CS) over started GK/DEF/MID rows: "
          f"{mean(x['p_cs'] for x in cs_pop):.4f}")
    print(f"realised CS frequency on the same rows:        "
          f"{mean(x['a_hit_cs'] for x in cs_pop):.4f}")
    print("\ncs_lambda distribution (started rows):")
    lams = sorted(x["cs_lambda"] for x in started)
    for q in (0, 5, 25, 50, 75, 95, 100):
        i = min(len(lams) - 1, q * len(lams) // 100)
        print(f"   p{q:<3} lambda={lams[i]:.3f}  -> P(CS)=exp(-l)={math.exp(-lams[i]):.3f}")
    print(f"   mean lambda={mean(lams):.3f}")
    print("\nTrue team-level CS rate from the data (one row per team-fixture):")
    seen = {}
    for r in csv.DictReader(open(ROOT / "data" / "history" / "2025-26_gw.csv")):
        if not (r.get("GW") or "").strip().isdigit():
            continue
        seen[(r["GW"], r["fixture"], r["team"])] = float(r["goals_conceded"] or 0)
    # goals_conceded on a 0-min row is 0, so take max over rows per team-fixture
    gcmax = collections.defaultdict(float)
    csany = collections.defaultdict(float)
    for r in csv.DictReader(open(ROOT / "data" / "history" / "2025-26_gw.csv")):
        if not (r.get("GW") or "").strip().isdigit():
            continue
        if float(r["minutes"] or 0) < 90:
            continue
        k = (r["GW"], r["fixture"], r["team"])
        gcmax[k] = max(gcmax[k], float(r["goals_conceded"] or 0))
        csany[k] = max(csany[k], float(r["clean_sheets"] or 0))
    n_tf = len(gcmax)
    print(f"   team-fixtures with a 90-min player: {n_tf}")
    print(f"   league-wide clean-sheet rate: {mean(csany.values()):.4f}")
    print(f"   mean goals conceded per team-fixture: {mean(gcmax.values()):.4f}")
    print("\nP(CS) decile calibration (started GK/DEF/MID):")
    print(f"{'dec':>4}{'n':>7}{'mean P(CS)':>12}{'realised':>10}{'bias':>9}{'lambda':>9}")
    for i, b in enumerate(deciles(cs_pop, "p_cs"), 1):
        mp, ma = mean(x["p_cs"] for x in b), mean(x["a_hit_cs"] for x in b)
        print(f"{i:>4}{len(b):>7}{mp:>12.3f}{ma:>10.3f}{mp-ma:>+9.3f}"
              f"{mean(x['cs_lambda'] for x in b):>9.3f}")
    print("\nby position (started):")
    for pos in ("GK", "DEF", "MID", "FWD"):
        g = [x for x in started if x["pos"] == pos]
        print(f"   {pos}: n={len(g):>5} mean P(CS)={mean(x['p_cs'] for x in g):.3f} "
              f"realised={mean(x['a_hit_cs'] for x in g):.3f} "
              f"mean lambda={mean(x['cs_lambda'] for x in g):.3f} "
              f"mean mn_st_pct={mean(x['mn_st_pct'] for x in g):.3f}")
    print("\nP(2+ conceded) check (started GK/DEF):")
    gd = [x for x in started if x["pos"] in ("GK", "DEF")]
    print(f"   model mean P(gc>=2)={mean(x['p_gc2'] for x in gd):.4f}")
    a_gc2 = mean(1.0 if x["a_goals_conceded_pts"] <= -1 else 0.0 for x in gd)
    print(f"   realised freq(gc>=2)={a_gc2:.4f}")
    print(f"   model mean gc-points={mean(x['p_goals_conceded_pts'] for x in gd):+.4f} "
          f"vs realised {mean(x['a_goals_conceded_pts'] for x in gd):+.4f}")

    # ---------------------------------------------------------------- (6)
    hdr("6. DEFENSIVE CONTRIBUTION CALIBRATION")
    print(f"{'pos':>5}{'n':>7}{'mean P(DC)':>12}{'realised':>10}{'bias':>9}"
          f"{'ratio':>8}{'thresh':>8}{'mean DC':>9}")
    dcraw = collections.defaultdict(list)
    for r in csv.DictReader(open(ROOT / "data" / "history" / "2025-26_gw.csv")):
        if not (r.get("GW") or "").strip().isdigit():
            continue
        if float(r["minutes"] or 0) < 60:
            continue
        dcraw[r["position"]].append(float(r["defensive_contribution"] or 0))
    TH = {"GK": 12, "DEF": 10, "MID": 12, "FWD": 12}
    for pos in ("GK", "DEF", "MID", "FWD"):
        g = [x for x in started if x["pos"] == pos]
        mp, ma = mean(x["p_dc"] for x in g), mean(x["a_hit_dc"] for x in g)
        print(f"{pos:>5}{len(g):>7}{mp:>12.4f}{ma:>10.4f}{mp-ma:>+9.4f}"
              f"{(mp/ma if ma else float('nan')):>8.2f}{TH[pos]:>8}"
              f"{mean(dcraw[pos]):>9.2f}")
    print("\nP(DC) decile calibration, DEF only:")
    dd = [x for x in started if x["pos"] == "DEF"]
    print(f"{'dec':>4}{'n':>7}{'mean P(DC)':>12}{'realised':>10}{'bias':>9}")
    for i, b in enumerate(deciles(dd, "p_dc"), 1):
        print(f"{i:>4}{len(b):>7}{mean(x['p_dc'] for x in b):>12.3f}"
              f"{mean(x['a_hit_dc'] for x in b):>10.3f}"
              f"{mean(x['p_dc'] for x in b)-mean(x['a_hit_dc'] for x in b):>+9.3f}")
    print("\nP(DC) decile calibration, MID only:")
    dm = [x for x in started if x["pos"] == "MID"]
    for i, b in enumerate(deciles(dm, "p_dc"), 1):
        print(f"{i:>4}{len(b):>7}{mean(x['p_dc'] for x in b):>12.3f}"
              f"{mean(x['a_hit_dc'] for x in b):>10.3f}"
              f"{mean(x['p_dc'] for x in b)-mean(x['a_hit_dc'] for x in b):>+9.3f}")
    print("\nPoisson-vs-empirical: is DC count Poisson? (started rows, by pos)")
    for pos in ("DEF", "MID", "FWD"):
        v = dcraw[pos]
        m = mean(v)
        var = mean((x - m) ** 2 for x in v)
        emp = sum(1 for x in v if x >= TH[pos]) / len(v)
        poi = 1 - sum(math.exp(-m) * m ** k / math.factorial(k) for k in range(TH[pos]))
        print(f"   {pos}: mean={m:.2f} var={var:.2f} var/mean={var/m:.2f}  "
              f"empirical P(>=th)={emp:.4f}  Poisson(mean) P(>=th)={poi:.4f}")

    # ---------------------------------------------------------------- (7)
    hdr("7. EXTREME VALUES / SANITY")
    eps = [x["ep"] for x in rows]
    ifs = [x["if_start"] for x in rows]
    print(f"EP:       min={min(eps):.3f} max={max(eps):.3f} mean={mean(eps):.3f}")
    print(f"if_start: min={min(ifs):.3f} max={max(ifs):.3f} mean={mean(ifs):.3f}")
    print(f"NaN/inf EP: {sum(1 for e in eps if e != e or abs(e)==float('inf'))}")
    print(f"negative EP rows: {sum(1 for e in eps if e < 0)}")
    print(f"negative if_start rows: {sum(1 for i in ifs if i < 0)}")
    print(f"EP > 15 (single GW): {sum(1 for e in eps if e > 15)}")
    print(f"EP > 10: {sum(1 for e in eps if e > 10)}   EP > 8: {sum(1 for e in eps if e > 8)}")
    print(f"EP == 0 exactly: {sum(1 for e in eps if e == 0)}")
    print("\nTop 12 EP rows:")
    for x in sorted(rows, key=lambda r: -r["ep"])[:12]:
        print(f"   GW{int(x['gw']):>2} {x['name'][:24]:24} {x['pos']:4} ep={x['ep']:>6.2f} "
              f"ifst={x['if_start']:>6.2f} act={x['actual']:>5.0f} "
              f"pstart={x['p_start']:.2f} bonus={x['p_bonus_pts']:.2f} "
              f"g={x['p_goals_pts']:.2f} a={x['p_assists_pts']:.2f}")
    print("\nLargest if_start values (scoring core, pre-minutes):")
    for x in sorted(rows, key=lambda r: -r["if_start"])[:6]:
        print(f"   {x['name'][:24]:24} {x['pos']:4} ifst={x['if_start']:>6.2f} "
              f"g={x['p_goals_pts']:.2f} a={x['p_assists_pts']:.2f} "
              f"cs={x['p_clean_sheets_pts']:.2f} dc={x['p_dc_pts']:.2f} "
              f"sv={x['p_saves_pts']:.2f} bon={x['p_bonus_pts']:.2f}")
    print("\nP(start) distribution:")
    ps = sorted(x["p_start"] for x in rows)
    for q in (0, 10, 25, 50, 75, 90, 100):
        print(f"   p{q:<3}={ps[min(len(ps)-1, q*len(ps)//100)]:.3f}", end="")
    print(f"\n   at cap 0.95: {sum(1 for p in ps if p >= 0.9499)} rows "
          f"({sum(1 for p in ps if p>=0.9499)/len(ps):.1%})")
    print(f"   model mean P(start)={mean(ps):.4f} vs realised start(60+) rate="
          f"{mean(x['a_started'] if x['played'] else 0.0 for x in rows):.4f}")
    print(f"   model mean P(appear)={mean(x['p_app'] for x in rows):.4f} vs realised played rate="
          f"{mean(x['played'] for x in rows):.4f}")
    print(f"   mean scale (ep/if_start)={mean(x['scale'] for x in rows if x['if_start']):.4f}")


if __name__ == "__main__":
    main()
