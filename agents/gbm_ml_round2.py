#!/usr/bin/env python3
"""
gbm_ml_round2.py -- VALIDATION BENCHMARK for the five FPL methods.

Answers the orchestrator's round-2 brief:
  T1  the least-contaminated predictive test obtainable from ONE season, + null baselines
      that tell us whether ANY reported rho is a skill number at all.
  T2  rank the five methods' player sets under that honest model, with a Monte-Carlo
      noise floor so we know if the ranking is real.
  T3  availability: chance_of_playing_next_round as a multiplier + news return-date parsing
      vs the 21 Aug 2026 GW1 deadline.
  T4  Defensive-Contribution proxy (the DC fields are all zero) + squad sensitivity at
      DC = 0 / +1 / +2 per match.

Pure Python 3 stdlib only. Reuses the from-scratch GBM in gbm_ml.py.
Run: python3 agents/gbm_ml_round2.py
"""

from pathlib import Path
import json
import math
import csv
import re
import random
from collections import defaultdict

import gbm_ml as G  # from-scratch GBM, tree builder, CV, optimiser

DATA = str(Path(__file__).resolve().parent.parent / "data")
SEED = 20262027

# --------------------------------------------------------------------------- #
# stats helpers
# --------------------------------------------------------------------------- #


def rank_avg(v):
    s = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
            j += 1
        a = (i + j) / 2.0
        for k in range(i, j + 1):
            r[s[k]] = a
        i = j + 1
    return r


def spearman(x, y):
    a, b = rank_avg(x), rank_avg(y)
    n = len(x)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    den = math.sqrt(sum((t - ma) ** 2 for t in a) * sum((t - mb) ** 2 for t in b))
    return num / den if den else 0.0


def rmse(y, p):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, p)) / len(y))


def r2(y, p):
    m = sum(y) / len(y)
    st = sum((a - m) ** 2 for a in y)
    return 1 - sum((a - b) ** 2 for a, b in zip(y, p)) / st if st else 0.0


def spearman_ci(x, y, n_boot=2000, seed=SEED):
    """Bootstrap 95% CI for Spearman rho -- tells us if two rhos are distinguishable."""
    rng = random.Random(seed)
    n = len(x)
    out = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        out.append(spearman([x[i] for i in idx], [y[i] for i in idx]))
    out.sort()
    return out[int(0.025 * n_boot)], out[int(0.975 * n_boot)]


# --------------------------------------------------------------------------- #
# T1a. NULL BASELINES -- is rho=0.899 a skill number?
# --------------------------------------------------------------------------- #


def fnum(v, d=0.0):
    return G.fnum(v, d)


def null_baselines(boot):
    els = boot["elements"]
    coh = [e for e in els if e["status"] == "a" and e["minutes"] >= 900]
    tp = [fnum(e["total_points"]) for e in coh]
    base = {int(r["id"]): float(r["ep"]) for r in csv.DictReader(open(f"{DATA}/projections.csv"))}

    cands = [
        ("minutes x points_per_game", lambda e: e["minutes"] * fnum(e["points_per_game"])),
        ("bps (season total)", lambda e: fnum(e["bps"])),
        ("minutes ALONE", lambda e: e["minutes"]),
        ("points_per_game ALONE", lambda e: fnum(e["points_per_game"])),
        ("starts ALONE", lambda e: fnum(e["starts"])),
        ("ict_index ALONE", lambda e: fnum(e["ict_index"])),
        ("bonus ALONE", lambda e: fnum(e["bonus"])),
        ("selected_by_pct ALONE", lambda e: fnum(e["selected_by_percent"])),
        ("FPL's own ep_next", lambda e: fnum(e["ep_next"])),
        ("xGI (season total)", lambda e: fnum(e["expected_goal_involvements"])),
        ("now_cost ALONE", lambda e: e["now_cost"]),
    ]
    print("=" * 92)
    print("T1a. NULL BASELINES -- rho vs actual total_points, cohort = status 'a' & mins>=900")
    print(f"     n = {len(coh)}.  ALL of these are IN-SAMPLE, exactly like the 0.899.")
    print("=" * 92)
    print(f"  {'predictor':<28}{'rho':>8}   {'95% CI':>16}")
    sub = [e for e in coh if e["id"] in base]
    bx = [base[e["id"]] for e in sub]
    by = [fnum(e["total_points"]) for e in sub]
    rb = spearman(bx, by)
    rows = [(n, spearman([g(e) for e in coh], tp), [g(e) for e in coh]) for n, g in cands]
    rows.append(("*** BASELINE EP (yours)", rb, None))
    for name, r, vec in sorted(rows, key=lambda z: -z[1]):
        if vec is not None:
            lo, hi = spearman_ci(vec, tp, 600)
        else:
            lo, hi = spearman_ci(bx, by, 600)
        print(f"  {name:<28}{r:>8.3f}   [{lo:.3f}, {hi:.3f}]")
    return coh


# --------------------------------------------------------------------------- #
# T1b. THE HONEST TEST -- leakage-banned features + out-of-sample splits
# --------------------------------------------------------------------------- #

# Causally UPSTREAM of FPL points: match-event volumes that generate points.
CLEAN = ["xg90", "xa90", "xgc90", "gc90", "cs90", "saves90", "price",
         "is_gk", "is_def", "is_mid", "is_fwd", "str_home", "str_away", "selected_pct"]
# BANNED as leakage: bps90 (computed from the same match events as points), and the
# ICT block (influence is literally a points-adjacent construct), bonus, ppg, ep_next.
BANNED = ["bps90", "influence90", "creativity90", "threat90", "ict90"]


def subset(rows, feats, mask_vol=True):
    ix = [G.FEATURES.index(f) for f in feats]
    X = []
    for r in rows:
        x = G.mask_volume(r["x"]) if mask_vol else r["x"]
        X.append([x[j] for j in ix])
    return X


def fit_gbm(Xtr, ytr, Xte, depth=2, lr=0.08, n=150, min_leaf=8):
    g = G.GBM(n_trees=n, lr=lr, max_depth=depth, min_leaf=min_leaf)
    g.fit(Xtr, ytr)
    return g, g.predict(Xte)


def test_lowmin_to_highmin(rows):
    """Hardest split: fit on players who barely played, predict the regulars.
    Test players contribute ZERO rows to training. Target = pp90."""
    tr = [r for r in rows if 300 <= r["mins"] < 1200]
    te = [r for r in rows if r["mins"] >= 1800]
    ytr = [r["tp"] / (r["mins"] / 90.0) for r in tr]
    yte = [r["tp"] / (r["mins"] / 90.0) for r in te]
    out = {}
    for label, feats in [("CLEAN (no bps/ICT)", CLEAN), ("+bps+ICT (leaky)", CLEAN + BANNED)]:
        _, p = fit_gbm(subset(tr, feats), ytr, subset(te, feats))
        out[label] = (spearman(p, yte), rmse(yte, p), r2(yte, p), len(tr), len(te), p, yte)
    return out


def test_clubwise(rows, min_mins=900, k=5):
    """Group CV by CLUB: no club appears in both train and test, so club-level
    confounders (schedule, style, defensive solidity) cannot leak."""
    pool = [r for r in rows if r["mins"] >= min_mins]
    clubs = sorted({r["team"] for r in pool})
    random.Random(SEED).shuffle(clubs)
    folds = [set(clubs[i::k]) for i in range(k)]
    y = [r["tp"] / (r["mins"] / 90.0) for r in pool]
    out = {}
    for label, feats in [("CLEAN (no bps/ICT)", CLEAN), ("+bps+ICT (leaky)", CLEAN + BANNED)]:
        X = subset(pool, feats)
        oof = [0.0] * len(pool)
        for f in folds:
            tri = [i for i, r in enumerate(pool) if r["team"] not in f]
            tei = [i for i, r in enumerate(pool) if r["team"] in f]
            if not tei:
                continue
            _, p = fit_gbm([X[i] for i in tri], [y[i] for i in tri], [X[i] for i in tei])
            for i, v in zip(tei, p):
                oof[i] = v
        out[label] = (spearman(oof, y), rmse(y, oof), r2(y, oof), len(pool), oof, y)
    return out, pool


def test_random_oos(rows, min_mins=900, k=5):
    """Plain grouped-by-nothing 5-fold on the same cohort, for comparability."""
    pool = [r for r in rows if r["mins"] >= min_mins]
    y = [r["tp"] / (r["mins"] / 90.0) for r in pool]
    folds = G.kfold(len(pool), k)
    out = {}
    for label, feats in [("CLEAN (no bps/ICT)", CLEAN), ("+bps+ICT (leaky)", CLEAN + BANNED)]:
        X = subset(pool, feats)
        oof = [0.0] * len(pool)
        for f in folds:
            fs = set(f)
            tri = [i for i in range(len(pool)) if i not in fs]
            _, p = fit_gbm([X[i] for i in tri], [y[i] for i in tri], [X[i] for i in f])
            for i, v in zip(f, p):
                oof[i] = v
        out[label] = (spearman(oof, y), rmse(y, oof), r2(y, oof), len(pool), oof, y)
    return out, pool


# --------------------------------------------------------------------------- #
# T3. availability: chance_of_playing + news return dates
# --------------------------------------------------------------------------- #

DEADLINE_DAY = 21  # 21 Aug 2026
MONTHS = {m: i + 1 for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}
# approximate GW dates 2026/27: GW1 21 Aug, then ~7 days apart
GW_DATE = {g: (8, 21 + 7 * (g - 1)) for g in range(1, 7)}


def parse_return(news):
    """'Expected back 21 Aug' / '22 Aug' -> (month, day) or None."""
    if not news:
        return None
    m = re.search(r"(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", news)
    if m:
        return (MONTHS[m.group(2)], int(m.group(1)))
    return None


def as_ord(md):
    """crude day-of-year within Aug/Sep/Oct for comparison"""
    mo, d = md
    return (mo - 8) * 31 + d if mo >= 8 else -999


def gws_available(row):
    """How many of GW1-6 the player is expected to be back for, from news date."""
    ret = parse_return(row["news"])
    if ret is None:
        return 6
    ro = as_ord(ret)
    n = 0
    for g in range(1, 7):
        gmo, gd = GW_DATE[g]
        gd_adj = gd
        gmo_adj = gmo
        while gd_adj > 31:
            gd_adj -= 31
            gmo_adj += 1
        if as_ord((gmo_adj, gd_adj)) >= ro:
            n += 1
    return n


def availability_v2(row):
    """Multiplier in [0,1]: chance_of_playing as a soft factor (never a hard zero
    unless the club/API says out), scaled by the share of GW1-6 they're back for."""
    st = row["status"]
    ch = row["chance"]
    if st == "u":            # unavailable / left the club
        return 0.0
    frac = gws_available(row) / 6.0
    if ch is not None:
        base = max(0.0, min(1.0, ch / 100.0))
    elif st == "a":
        base = 1.0
    elif st in ("i", "s"):
        base = 0.0
    else:
        base = 0.6
    if st in ("i", "s") and frac > 0:
        # injured but with a dated return inside GW1-6: value the games they DO play
        base = max(base, 0.75)
    return base * frac


# --------------------------------------------------------------------------- #
# T4. Defensive Contribution proxy
# --------------------------------------------------------------------------- #


def dc_proxy(row, teams_def):
    """P(hit the DC threshold in a given match), from signals that DO exist.

    DEF need CBIT>=10; MID/FWD need CBIT+tackles>=12 (much harder).
    Observable proxies for defensive volume, since CBIT/tackles/recoveries are all 0:
      - position (CBs clear/block/intercept far more than FBs or attackers)
      - club defensive workload: xGC90 (more shots faced -> more blocks/clearances)
      - low threat90 / low xg90 => a stay-back defensive role rather than a raider
      - starts share (DC needs a full match)
    Calibrated to public 2025/26 base rates: CB ~0.55, FB ~0.35, DM ~0.30,
    attacking MID ~0.06, FWD ~0.03.
    """
    et = row["etype"]
    F = G.FEATURES
    thr = row["x"][F.index("threat90")]
    xg = row["x"][F.index("xg90")]
    xgc = row["x"][F.index("xgc90")]
    if et == 1:
        return 0.0                       # GK cannot earn DC
    load = max(0.7, min(1.3, xgc / 1.35))  # busier defence -> more CBIT chances
    if et == 2:
        # separate CB-ish from FB-ish by attacking output: raiders create/threaten more
        cb_ness = 1.0 / (1.0 + math.exp((thr - 22.0) / 8.0))   # low threat -> CB-like
        p = (0.30 + 0.28 * cb_ness) * load
    elif et == 3:
        dm_ness = 1.0 / (1.0 + math.exp((thr - 15.0) / 6.0))    # low threat -> holding
        p = (0.05 + 0.26 * dm_ness) * load
    else:
        p = 0.03 * load
    return max(0.0, min(0.85, p))


# --------------------------------------------------------------------------- #
# squad scoring / optimisation under a given EP field
# --------------------------------------------------------------------------- #

NAME_FIX = {
    "Guehi": "Guéhi", "F.Kadioglu": "F.Kadıoğlu", "Joao Pedro": "João Pedro",
    "O'Reilly": "O'Reilly", "Kadioglu": "F.Kadıoğlu",
}


def resolve(rows, names):
    by = defaultdict(list)
    for r in rows:
        by[r["name"]].append(r)
    out, miss = [], []
    for nm in names:
        key = NAME_FIX.get(nm, nm)
        c = by.get(key)
        if not c:
            # fuzzy: strip accents-ish / substring
            c = [r for r in rows if key.lower().replace("'", "") in r["name"].lower().replace("'", "")]
        if not c:
            miss.append(nm)
            continue
        out.append(max(c, key=lambda r: r["mins"]))
    return out, miss


def squad_ep(squad, key="ep6"):
    for p in squad:
        p["ep6"] = p[key]
    tot, xi, shape = G.best_xi(squad)
    ids = {p["id"] for p in xi}
    bench = sum(p["ep6"] for p in squad if p["id"] not in ids)
    return tot, bench, shape, xi


def prune(rows, per_pos=32):
    """Keep, per position, the top-N by EP, by EP/£m, and the cheapest few (bench fodder).
    Bounds the local search without excluding anything that could plausibly be optimal."""
    keep = {}
    for et in (1, 2, 3, 4):
        grp = [r for r in rows if r["etype"] == et and r["ep6"] > 0]
        for r in sorted(grp, key=lambda p: -p["ep6"])[:per_pos]:
            keep[r["id"]] = r
        for r in sorted(grp, key=lambda p: -p["ep_per_m"])[:per_pos]:
            keep[r["id"]] = r
        for r in sorted(grp, key=lambda p: (p["price"], -p["ep6"]))[:6]:
            keep[r["id"]] = r
    return list(keep.values())


def optimise(rows, key="ep6"):
    for r in rows:
        r["ep6"] = r[key]
        r["ep_per_m"] = r["ep6"] / r["price"] if r["price"] else 0.0
    pool = prune([r for r in rows if r["ep6"] > 0])
    seeds = [G.greedy_seed(pool, key=lambda p: p["ep_per_m"]),
             G.greedy_seed(pool, key=lambda p: p["ep6"]),
             G.greedy_seed(pool, key=lambda p: p["ep6"] + 3.0 * p["ep_per_m"])]
    best, bs = None, -1
    for sd in seeds:
        if len(sd) != 15 or not G.legal(sd):
            continue
        sq, s = G.local_search(sd, pool)
        if s > bs:
            best, bs = sq, s
    return best, bs


def restart_spread(rows, key="ep6", n_restarts=20, seed=SEED):
    """Finding 4: random-restart spread of the final objective."""
    for r in rows:
        r["ep6"] = r[key]
        r["ep_per_m"] = r["ep6"] / r["price"] if r["price"] else 0.0
    pool = prune([r for r in rows if r["ep6"] > 0], 24)
    rng = random.Random(seed)
    vals, squads = [], []
    for _ in range(n_restarts):
        sd = G.greedy_seed(pool, key=lambda p: p["ep_per_m"] * (1 + rng.uniform(-0.35, 0.35)))
        if len(sd) != 15 or not G.legal(sd):
            continue
        sq, s = G.local_search(sd, pool, iters=40)
        vals.append(s)
        squads.append(sq)
    return vals, squads


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

SQUADS = {
    "BASELINE(orch)": ["Raya", "Verbruggen", "Gabriel", "Guehi", "O'Reilly", "Virgil", "Thiaw",
                       "B.Fernandes", "Mbeumo", "Schade", "Sarr", "Gomez", "Joao Pedro",
                       "Calvert-Lewin", "Mateta"],
    "GBM(mine)": ["Raya", "Dubravka", "Guehi", "Virgil", "Van Hecke", "Mitchell", "F.Kadioglu",
                  "B.Fernandes", "Semenyo", "Gibbs-White", "Enzo", "Anderson", "Thiago",
                  "Joao Pedro", "Richarlison"],
    "NSGA2": ["Roefs", "Leno", "Guehi", "Virgil", "Tarkowski", "Bogle", "Bassey", "B.Fernandes",
              "Enzo", "Gibbs-White", "Mbeumo", "Schade", "Thiago", "Watkins", "Evanilson"],
    "GAME-THEORY": ["Dubravka", "Leno", "Gabriel", "O'Reilly", "Thiaw", "N.Williams", "F.Kadioglu",
                    "Mbeumo", "Enzo", "Sarr", "Schade", "Tavernier", "Haaland", "Joao Pedro",
                    "Calvert-Lewin"],
    "BAYESIAN": ["Raya", "Verbruggen", "Gabriel", "Virgil", "Guehi", "Shaw", "Thiaw", "Semenyo",
                 "Rogers", "Enzo", "Gakpo", "Schade", "Thiago", "Watkins", "Joao Pedro"],
    "SYNTHESIS(orch)": ["Raya", "Pope", "Guehi", "Virgil", "Thiaw", "Collins", "N.Williams",
                        "B.Fernandes", "Mbeumo", "Enzo", "Schade", "Joao Pedro", "Thiago",
                        "Calvert-Lewin", "Sarr"],
}


def main():
    boot, fixtures = G.load()
    rows = G.build_rows(boot)

    # ---------------- T1a null baselines ----------------
    null_baselines(boot)

    # ---------------- T1b honest tests ----------------
    print("\n" + "=" * 92)
    print("T1b. HONEST OUT-OF-SAMPLE TESTS  (target = points_per_90, i.e. minutes NOT")
    print("     allowed to do the work; CLEAN bans bps/influence/creativity/threat/ict)")
    print("=" * 92)

    lm = test_lowmin_to_highmin(rows)
    print("\n  TEST A -- train on 300-1199 min players, predict >=1800 min players")
    print("           (zero overlap of players; the strictest split one season allows)")
    for lab, (rh, rm, rr, ntr, nte, _, _) in lm.items():
        print(f"    {lab:<22} n_tr={ntr:>3} n_te={nte:>3}  rho={rh:>6.3f}  RMSE={rm:.3f}  R2={rr:>6.3f}")
    a_clean = lm["CLEAN (no bps/ICT)"]
    lo, hi = spearman_ci(a_clean[5], a_clean[6], 2000)
    print(f"    CLEAN rho 95% CI = [{lo:.3f}, {hi:.3f}]")

    cw, poolcw = test_clubwise(rows)
    print("\n  TEST B -- club-grouped 5-fold CV (mins>=900); no club in both train & test")
    for lab, (rh, rm, rr, n, _, _) in cw.items():
        print(f"    {lab:<22} n={n:>3}         rho={rh:>6.3f}  RMSE={rm:.3f}  R2={rr:>6.3f}")
    b_clean = cw["CLEAN (no bps/ICT)"]
    lo, hi = spearman_ci(b_clean[4], b_clean[5], 2000)
    print(f"    CLEAN rho 95% CI = [{lo:.3f}, {hi:.3f}]")

    ro, poolro = test_random_oos(rows)
    print("\n  TEST C -- plain random 5-fold CV, same cohort (for comparison)")
    for lab, (rh, rm, rr, n, _, _) in ro.items():
        print(f"    {lab:<22} n={n:>3}         rho={rh:>6.3f}  RMSE={rm:.3f}  R2={rr:>6.3f}")

    # sd of the target for scale
    ycw = cw["CLEAN (no bps/ICT)"][5]
    print(f"\n  scale: sd(points_per_90) over the mins>=900 cohort = {G._sd(ycw):.3f}")

    # ---------------- honest model, refit on everything ----------------
    tb = [r for r in rows if r["mins"] >= 450]
    ytb = [r["tp"] / (r["mins"] / 90.0) for r in tb]
    honest, _ = fit_gbm(subset(tb, CLEAN), ytb, subset(tb, CLEAN))
    leaky, _ = fit_gbm(subset(tb, CLEAN + BANNED), ytb, subset(tb, CLEAN + BANNED))
    print("\n  [honest CLEAN model importances]")
    imp = honest.importances()
    for j in sorted(range(len(CLEAN)), key=lambda j: -imp[j]):
        if imp[j] > 0.005:
            print(f"    {CLEAN[j]:<14}{imp[j]*100:>6.1f}%")

    # ---------------- T3 availability ----------------
    print("\n" + "=" * 92)
    print("T3. AVAILABILITY -- chance_of_playing_next_round + news return dates")
    print("=" * 92)
    watch = ["Wharton", "Šeško", "Sesko", "J.Timber", "Timber", "Garner"]
    print(f"  {'player':<14}{'club':<5}{'pts':>5}{'st':>4}{'chance':>7}  {'avail_v1':>8}{'avail_v2':>9}"
          f"{'GWs':>5}  news")
    flagged = []
    for r in rows:
        if any(w.lower() in r["name"].lower() for w in watch) or (
                r["status"] != "a" and r["tp"] >= 90):
            v1 = G.availability(r)
            v2 = availability_v2(r)
            print(f"  {r['name']:<14}{r['club']:<5}{r['tp']:>5.0f}{r['status']:>4}"
                  f"{str(r['chance']):>7}  {v1:>8.2f}{v2:>9.2f}{gws_available(r):>5}  {r['news'][:44]}")
            flagged.append(r)

    fx = G.fixture_multipliers(fixtures)

    def build_ep(rows, model, feats, avail_fn, dc_pts=0.0):
        pred = model.predict(subset(rows, feats))
        for r, p in zip(rows, pred):
            pp90 = max(0.0, p)
            mult, nfix, fdr = fx.get(r["team"], (1.0, 6, 3.0))
            mpg = G.projected_minutes_per_gw(r)
            av = avail_fn(r)
            base = pp90 * (mpg * nfix / 90.0) * mult * av
            dc = dc_pts * dc_proxy(r, None) * nfix * (mpg / 90.0) * av if dc_pts else 0.0
            r["_ep"] = base + dc
            r["_dc"] = dc
            r["_av"] = av
            r["_mpg"] = mpg
            r["_pp90"] = pp90
        return rows

    # honest EP field with fixed availability, DC = 0
    build_ep(rows, honest, CLEAN, availability_v2, 0.0)
    for r in rows:
        r["ep_honest"] = r["_ep"]

    # ---------------- T2 score the five squads ----------------
    print("\n" + "=" * 92)
    print("T2. THE FIVE SQUADS SCORED UNDER THE HONEST (CLEAN, leakage-banned) MODEL")
    print("=" * 92)
    results = []
    for name, names in SQUADS.items():
        sq, miss = resolve(rows, names)
        if miss:
            print(f"  !! {name}: unresolved {miss}")
        if len(sq) != 15:
            print(f"  !! {name}: resolved {len(sq)}/15 -- skipped")
            continue
        tot, bench, shape, xi = squad_ep(sq, "ep_honest")
        spend = sum(p["price"] for p in sq)
        clubs = defaultdict(int)
        pos = defaultdict(int)
        for p in sq:
            clubs[p["club"]] += 1
            pos[p["etype"]] += 1
        cap = max(xi, key=lambda p: p["ep_honest"])
        # realised last-season check: what these 15 ACTUALLY scored per 90 x proj mins
        real = sum(p["tp"] / (p["mins"] / 90.0) * (G.projected_minutes_per_gw(p) * 6 / 90.0)
                   for p in sq if p["mins"] >= 450)
        legal_ok = (len(sq) == 15 and (pos[1], pos[2], pos[3], pos[4]) == (2, 5, 5, 3)
                    and spend <= 100.0 + 1e-9 and max(clubs.values()) <= 3)
        results.append((name, tot, bench, tot + 0.12 * bench, spend, shape, cap["name"],
                        real, legal_ok, sq))
    results.sort(key=lambda z: -z[3])
    print(f"  {'method':<17}{'XI EP':>7}{'bench':>7}{'obj':>8}{'spend':>7}{'formation':>11}"
          f"{'realised':>9}  {'legal':>6} captain")
    for name, tot, bench, obj, spend, shape, cap, real, ok, _ in results:
        print(f"  {name:<17}{tot:>7.1f}{bench:>7.1f}{obj:>8.1f}{spend:>7.1f}"
              f"{'1-%d-%d-%d'%shape:>11}{real:>9.1f}  {'OK' if ok else 'ILLEGAL':>6} {cap}")

    # my own optimum under the honest model, for reference
    opt, objopt = optimise(rows, "ep_honest")
    tot_o, bench_o, shape_o, xi_o = squad_ep(opt, "ep_honest")
    print(f"\n  [ceiling] re-optimised under the SAME honest model: XI EP={tot_o:.1f} "
          f"obj={tot_o+0.12*bench_o:.1f} spend={sum(p['price'] for p in opt):.1f}")

    # ---------------- Monte-Carlo noise floor ----------------
    print("\n  MONTE-CARLO NOISE FLOOR (is the ranking real?)")
    sig = b_clean[1]  # honest CV RMSE on pp90
    print(f"  perturb every player's true pp90 ~ N(pred, {sig:.3f}) = the honest model's own")
    print("  CV RMSE, re-score all squads, 2000 draws:")
    rng = random.Random(SEED)
    wins = defaultdict(int)
    tops = defaultdict(list)
    N = 2000
    sqs = [(nm, r[9]) for nm, r in zip([x[0] for x in results], results)]
    for _ in range(N):
        noise = {}
        scores = []
        for nm, sq in sqs:
            s = 0.0
            # XI chosen on the noisy field, same rule for everyone
            for p in sq:
                if p["id"] not in noise:
                    noise[p["id"]] = rng.gauss(0.0, sig)
                mult, nfix, _ = fx.get(p["team"], (1.0, 6, 3.0))
                p["_n"] = max(0.0, p["_pp90"] + noise[p["id"]]) * (p["_mpg"] * nfix / 90.0) \
                    * mult * p["_av"]
            t, xi, _ = None, None, None
            for p in sq:
                p["ep6"] = p["_n"]
            t, xi, shp = G.best_xi(sq)
            scores.append((t, nm))
        scores.sort(reverse=True)
        wins[scores[0][1]] += 1
        for rank, (v, nm) in enumerate(scores):
            tops[nm].append(rank + 1)
    print(f"  {'method':<17}{'P(best)':>9}{'mean rank':>11}")
    for nm in sorted(wins, key=lambda n: -wins[n]):
        print(f"  {nm:<17}{wins[nm]/N*100:>8.1f}%{sum(tops[nm])/len(tops[nm]):>11.2f}")
    for nm in [x[0] for x in results]:
        if nm not in wins:
            print(f"  {nm:<17}{0.0:>8.1f}%{sum(tops[nm])/len(tops[nm]):>11.2f}")
    xi_eps = [r[1] for r in results]
    print(f"\n  spread of XI EP across the five+1 squads: {min(xi_eps):.1f} .. {max(xi_eps):.1f}"
          f" = {max(xi_eps)-min(xi_eps):.1f} pts over 6 GWs")
    print(f"  1-sigma uncertainty on ONE XI's total = sqrt(11)*{sig:.3f}*"
          f"(avg mins/90*6) ~= {math.sqrt(11)*sig*(78*6/90):.1f} pts")

    # ---------------- T4 DC sensitivity ----------------
    print("\n" + "=" * 92)
    print("T4. DEFENSIVE-CONTRIBUTION SENSITIVITY (DC fields are all zero in the feed)")
    print("=" * 92)
    print("  proxy P(DC per match) by position, top of each group:")
    for et, lab in [(2, "DEF"), (3, "MID"), (4, "FWD")]:
        grp = sorted([r for r in rows if r["etype"] == et and r["mins"] >= 900],
                     key=lambda r: -dc_proxy(r, None))[:4]
        print(f"    {lab}: " + ", ".join(f"{r['name']}={dc_proxy(r,None):.2f}" for r in grp))

    dc_squads = {}
    for dcv in (0.0, 1.0, 2.0):
        build_ep(rows, honest, CLEAN, availability_v2, dcv)
        for r in rows:
            r[f"ep_dc{dcv}"] = r["_ep"]
        sq, obj = optimise(rows, f"ep_dc{dcv}")
        tot, bench, shape, xi = squad_ep(sq, f"ep_dc{dcv}")
        dc_squads[dcv] = (sq, tot, bench, shape, obj)
        cnt = defaultdict(int)
        for p in sq:
            cnt[p["etype"]] += 1
        ndef_xi = sum(1 for p in xi if p["etype"] == 2)
        print(f"\n  DC=+{dcv:.0f}/match  XI EP={tot:.1f}  obj={obj:.1f}  "
              f"spend={sum(p['price'] for p in sq):.1f}  formation=1-{shape[0]}-{shape[1]}-{shape[2]}"
              f"  DEF in XI={ndef_xi}  DEF spend=£{sum(p['price'] for p in sq if p['etype']==2):.1f}m")
        print("    " + ", ".join(f"{p['name']}({p['pos']})" for p in
                                 sorted(sq, key=lambda p: (p["etype"], -p[f"ep_dc{dcv}"]))))
    s0 = {p["id"] for p in dc_squads[0.0][0]}
    for dcv in (1.0, 2.0):
        s = {p["id"] for p in dc_squads[dcv][0]}
        nm = {p["id"]: f"{p['name']}({p['pos']})" for p in dc_squads[dcv][0] + dc_squads[0.0][0]}
        print(f"\n  diff DC=0 -> DC=+{dcv:.0f}:  IN  " +
              (", ".join(nm[i] for i in s - s0) or "(none)"))
        print(f"                          OUT " + (", ".join(nm[i] for i in s0 - s) or "(none)"))

    # ---------------- Finding 4: restart spread ----------------
    print("\n" + "=" * 92)
    print("F4. RESTART SPREAD (20 randomised greedy seeds + local search, honest EP, DC=0)")
    print("=" * 92)
    vals, sqs2 = restart_spread(rows, "ep_dc0.0", 20)
    vals_s = sorted(vals, reverse=True)
    print(f"  n={len(vals)}  best={vals_s[0]:.2f}  median={vals_s[len(vals_s)//2]:.2f}  "
          f"worst={vals_s[-1]:.2f}  spread={vals_s[0]-vals_s[-1]:.2f}  sd={G._sd(vals):.2f}")
    print(f"  spread as %% of best = {(vals_s[0]-vals_s[-1])/vals_s[0]*100:.1f}%")

    # ---------------- REVISED SQUAD ----------------
    print("\n" + "=" * 92)
    print("REVISED SQUAD (honest CLEAN model + availability_v2 + DC=+2 the true 2026/27 rule)")
    print("=" * 92)
    build_ep(rows, honest, CLEAN, availability_v2, 2.0)
    for r in rows:
        r["ep_final"] = r["_ep"]
    # take the best of the deterministic optimum and the 20 restarts
    fin, objf = optimise(rows, "ep_final")
    vals3, sqs3 = restart_spread(rows, "ep_final", 20)
    for v, s in zip(vals3, sqs3):
        if v > objf:
            fin, objf = s, v
    tot, bench, shape, xi = squad_ep(fin, "ep_final")
    xi_ids = {p["id"] for p in xi}
    benchp = sorted([p for p in fin if p["id"] not in xi_ids], key=lambda p: -p["ep_final"])
    border = [p for p in benchp if p["etype"] == 1] + [p for p in benchp if p["etype"] != 1]
    cap = max(xi, key=lambda p: p["ep_final"])
    vice = max([p for p in xi if p["id"] != cap["id"]], key=lambda p: p["ep_final"])
    print(f"{'pos':<4}{'name':<16}{'club':<5}{'£':>5}{'EP6':>7}{'of which DC':>12}{'pp90':>6}"
          f"{'mpg':>5}{'avail':>7}  role")
    op = {1: 0, 2: 1, 3: 2, 4: 3}
    for p in sorted(fin, key=lambda p: (op[p["etype"]], -p["ep_final"])):
        role = "XI" if p["id"] in xi_ids else f"B{border.index(p)+1}"
        if p["id"] == cap["id"]:
            role += " (C)"
        elif p["id"] == vice["id"]:
            role += " (V)"
        print(f"{p['pos']:<4}{p['name']:<16}{p['club']:<5}{p['price']:>5.1f}{p['ep_final']:>7.1f}"
              f"{p['_dc']:>12.1f}{p['_pp90']:>6.2f}{p['_mpg']:>5.0f}{p['_av']:>7.2f}  {role}")
    spend = sum(p["price"] for p in fin)
    clubs = defaultdict(int)
    cnt = defaultdict(int)
    for p in fin:
        clubs[p["club"]] += 1
        cnt[p["etype"]] += 1
    print(f"\nspend £{spend:.1f}m   XI EP6={tot:.1f}   obj={objf:.2f}")
    print("clubs: " + ", ".join(f"{k}:{v}" for k, v in sorted(clubs.items(), key=lambda kv: -kv[1])))
    checks = [
        ("15 players", len(fin) == 15, str(len(fin))),
        ("2/5/5/3", (cnt[1], cnt[2], cnt[3], cnt[4]) == (2, 5, 5, 3),
         f"{cnt[1]}/{cnt[2]}/{cnt[3]}/{cnt[4]}"),
        ("spend <= 100.0", spend <= 100.0 + 1e-9, f"£{spend:.1f}m"),
        ("<=3 per club", max(clubs.values()) <= 3, f"max {max(clubs.values())}"),
        ("XI = 11", len(xi) == 11, str(len(xi))),
        ("XI 1 GK", sum(1 for p in xi if p["etype"] == 1) == 1, "1"),
        ("XI 3-5 DEF", 3 <= shape[0] <= 5, str(shape[0])),
        ("XI 2-5 MID", 2 <= shape[1] <= 5, str(shape[1])),
        ("XI 1-3 FWD", 1 <= shape[2] <= 3, str(shape[2])),
        ("unique players", len({p["id"] for p in fin}) == 15, "15"),
        ("captain/vice in XI", cap["id"] in xi_ids and vice["id"] in xi_ids,
         f"{cap['name']}/{vice['name']}"),
        ("availability >0 all", all(p["_av"] > 0 for p in fin),
         f"min {min(p['_av'] for p in fin):.2f}"),
    ]
    print("\nCONSTRAINT SELF-CHECK (revised)")
    for n, ok, d in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {n:<22}{d}")
    print(f"OVERALL: {'PASS' if all(c[1] for c in checks) else 'FAIL'}")

    prev = set(SQUADS["GBM(mine)"])
    prevr, _ = resolve(rows, SQUADS["GBM(mine)"])
    pids = {p["id"] for p in prevr}
    fids = {p["id"] for p in fin}
    nmap = {p["id"]: f"{p['name']}({p['pos']},£{p['price']:.1f})" for p in prevr + fin}
    print(f"\nDIFF vs round-1 GBM squad:\n  IN : " + ", ".join(nmap[i] for i in fids - pids))
    print(f"  OUT: " + ", ".join(nmap[i] for i in pids - fids))
    print(f"  kept {len(fids & pids)}/15")


if __name__ == "__main__":
    main()
