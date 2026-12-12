#!/usr/bin/env python3
"""
gbm_ml.py -- FPL 2026/27 squad selection via gradient-boosted regression trees
built from scratch in pure Python (stdlib only: json, csv, math, random, itertools).

Pipeline
--------
1. TRAINING SET from last season's realised numbers in bootstrap.json.
   Features per player: minutes, starts, per-90 underlying stats (xG90, xA90, xGC90,
   saves90, CS90, GC90), per-90 ICT components (influence/creativity/threat/ict),
   bps90, price, position one-hot, club strength (home/away/mean), CBIT / tackles /
   recoveries (per 90), selected_by_percent.
   Two targets:
     Model A: total_points   (minutes included as a feature -> shows how much of FPL
                              scoring is simply "be on the pitch")
     Model B: points_per_90  (volume removed -> a per-minute *rate* model, this is the
                              one used for valuation)
2. GRADIENT BOOSTING, from scratch:
   - regression tree learner, greedy splits on variance reduction (equivalently
     squared-error gain SL^2/nL + SR^2/nR - S^2/n), histogram-binned candidate
     thresholds, max_depth 2-4, min_samples_leaf.
   - boosting loop on squared loss: F0 = mean(y), then fit each tree to the residuals
     and add lr * tree.
3. K-FOLD CROSS-VALIDATION (5-fold, shuffled, fixed seed) to report out-of-sample
   RMSE / R^2 and to pick (depth, lr, n_trees) on the CV curve, not on train error.
4. FEATURE IMPORTANCES = total squared-error gain attributed to each feature,
   normalised to 1.0.
5. VALUATION: pred_pp90 (out-of-fold-calibrated model, refit on all data)
      -> x projected minutes for GW1-6
      -> x GW1-6 fixture-difficulty multiplier from fixtures.json
      -> x availability / minutes-risk factor
   then greedy + local-search selection of the optimal legal 15.

No numpy/scipy/sklearn anywhere. Run: python3 agents/gbm_ml.py
"""

from pathlib import Path
import json
import math
import random
from collections import defaultdict

DATA = str(Path(__file__).resolve().parent.parent / "data")
SEED = 20262027

# ----------------------------------------------------------------------------- #
# 0. data loading
# ----------------------------------------------------------------------------- #


def fnum(v, default=0.0):
    """Coerce the FPL API's string-or-number-or-None fields to float."""
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load():
    with open(f"{DATA}/bootstrap.json") as fh:
        boot = json.load(fh)
    with open(f"{DATA}/fixtures.json") as fh:
        fixtures = json.load(fh)
    return boot, fixtures


# ----------------------------------------------------------------------------- #
# 1. feature engineering
# ----------------------------------------------------------------------------- #

POS_NAME = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# Feature order is fixed and shared by both models; Model B masks out the two
# volume features (minutes, starts) so it learns a pure per-minute rate.
FEATURES = [
    "minutes",
    "starts",
    "xg90",
    "xa90",
    "xgc90",
    "gc90",
    "cs90",
    "saves90",
    "influence90",
    "creativity90",
    "threat90",
    "ict90",
    "bps90",
    "price",
    "is_gk",
    "is_def",
    "is_mid",
    "is_fwd",
    "str_home",
    "str_away",
    "str_mean",
    "cbit90",
    "tackles90",
    "recoveries90",
    "selected_pct",
]
VOLUME_FEATS = {"minutes", "starts"}


def build_rows(boot):
    """One feature row per player who played last season (minutes > 0)."""
    teams = {t["id"]: t for t in boot["teams"]}
    rows = []
    for e in boot["elements"]:
        mins = fnum(e.get("minutes"))
        if mins <= 0:
            continue  # no realised data -> cannot be a training example
        p90 = mins / 90.0
        t = teams[e["team"]]
        sh, sa = fnum(t.get("strength_overall_home"), 3), fnum(
            t.get("strength_overall_away"), 3
        )
        et = e["element_type"]
        f = {
            "minutes": mins,
            "starts": fnum(e.get("starts")),
            "xg90": fnum(e.get("expected_goals_per_90")),
            "xa90": fnum(e.get("expected_assists_per_90")),
            "xgc90": fnum(e.get("expected_goals_conceded_per_90")),
            "gc90": fnum(e.get("goals_conceded_per_90")),
            "cs90": fnum(e.get("clean_sheets_per_90")),
            "saves90": fnum(e.get("saves_per_90")),
            "influence90": fnum(e.get("influence")) / p90,
            "creativity90": fnum(e.get("creativity")) / p90,
            "threat90": fnum(e.get("threat")) / p90,
            "ict90": fnum(e.get("ict_index")) / p90,
            "bps90": fnum(e.get("bps")) / p90,
            "price": e["now_cost"] / 10.0,
            "is_gk": 1.0 if et == 1 else 0.0,
            "is_def": 1.0 if et == 2 else 0.0,
            "is_mid": 1.0 if et == 3 else 0.0,
            "is_fwd": 1.0 if et == 4 else 0.0,
            "str_home": sh,
            "str_away": sa,
            "str_mean": (sh + sa) / 2.0,
            "cbit90": fnum(e.get("clearances_blocks_interceptions")) / p90,
            "tackles90": fnum(e.get("tackles")) / p90,
            "recoveries90": fnum(e.get("recoveries")) / p90,
            "selected_pct": fnum(e.get("selected_by_percent")),
        }
        rows.append(
            {
                "id": e["id"],
                "name": e["web_name"],
                "team": e["team"],
                "club": t["short_name"],
                "etype": et,
                "pos": POS_NAME[et],
                "price": e["now_cost"] / 10.0,
                "status": e.get("status", "a"),
                "chance": e.get("chance_of_playing_next_round"),
                "news": e.get("news", "") or "",
                "own": fnum(e.get("selected_by_percent")),
                "mins": mins,
                "starts": fnum(e.get("starts")),
                "tp": fnum(e.get("total_points")),
                "ppg": fnum(e.get("points_per_game")),
                "x": [f[k] for k in FEATURES],
            }
        )
    return rows


def mask_volume(x):
    """Zero out minutes/starts for the rate model."""
    out = list(x)
    for i, k in enumerate(FEATURES):
        if k in VOLUME_FEATS:
            out[i] = 0.0
    return out


# ----------------------------------------------------------------------------- #
# 2. regression tree + gradient boosting, from scratch
# ----------------------------------------------------------------------------- #


def make_bins(X, n_bins=32):
    """Quantile bin edges per feature -> candidate split thresholds."""
    n, m = len(X), len(X[0])
    edges = []
    for j in range(m):
        vals = sorted({X[i][j] for i in range(n)})
        if len(vals) <= 1:
            edges.append([])
            continue
        if len(vals) <= n_bins:
            cuts = vals[:-1]
        else:
            step = len(vals) / float(n_bins)
            cuts = sorted({vals[min(len(vals) - 2, int(k * step))] for k in range(1, n_bins)})
        edges.append(cuts)
    return edges


def bin_matrix(X, edges):
    """binned[i][j] = bin index of sample i on feature j.

    MUST use bisect_LEFT so that `B[i][j] <= b`  <=>  `X[i][j] <= cuts[b]`, which is
    exactly the test Tree.predict_one applies. bisect_right sends a value EQUAL to a
    cut point right during training but left at inference: with tied features (the
    one-hot columns, or any binary/low-cardinality feature) that train/predict
    mismatch makes the boosting loop diverge.
    """
    import bisect

    n, m = len(X), len(X[0])
    B = [[0] * m for _ in range(n)]
    for j in range(m):
        cuts = edges[j]
        if not cuts:
            continue
        for i in range(n):
            B[i][j] = bisect.bisect_left(cuts, X[i][j])
    return B


class Tree:
    __slots__ = ("feat", "thr", "left", "right", "value")

    def __init__(self):
        self.feat = None
        self.thr = None
        self.left = None
        self.right = None
        self.value = 0.0

    def predict_one(self, x):
        node = self
        while node.feat is not None:
            node = node.left if x[node.feat] <= node.thr else node.right
        return node.value


def build_tree(idx, resid, B, edges, depth, max_depth, min_leaf, min_gain, gains):
    """Greedy variance-reduction tree on the residuals. `gains` accumulates importance."""
    node = Tree()
    s = sum(resid[i] for i in idx)
    n = len(idx)
    node.value = s / n if n else 0.0
    if depth >= max_depth or n < 2 * min_leaf:
        return node

    parent = s * s / n
    best = (0.0, None, None, None)  # gain, feat, bin_cut, thr
    n_feat = len(edges)
    for j in range(n_feat):
        cuts = edges[j]
        nb = len(cuts) + 1
        if nb < 2:
            continue
        bs = [0.0] * nb
        bc = [0] * nb
        for i in idx:
            b = B[i][j]
            bs[b] += resid[i]
            bc[b] += 1
        cs = 0.0
        cc = 0
        for b in range(nb - 1):
            cs += bs[b]
            cc += bc[b]
            if cc < min_leaf or n - cc < min_leaf:
                continue
            g = cs * cs / cc + (s - cs) * (s - cs) / (n - cc) - parent
            if g > best[0]:
                best = (g, j, b, cuts[b])
    if best[1] is None or best[0] <= min_gain:
        return node

    g, j, b, thr = best
    gains[j] += g
    left = [i for i in idx if B[i][j] <= b]
    right = [i for i in idx if B[i][j] > b]
    node.feat, node.thr = j, thr
    node.left = build_tree(left, resid, B, edges, depth + 1, max_depth, min_leaf, min_gain, gains)
    node.right = build_tree(right, resid, B, edges, depth + 1, max_depth, min_leaf, min_gain, gains)
    return node


class GBM:
    """Squared-loss gradient boosting with regression trees."""

    def __init__(self, n_trees=200, lr=0.08, max_depth=3, min_leaf=8, min_gain=1e-9, n_bins=32):
        self.n_trees = n_trees
        self.lr = lr
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.min_gain = min_gain
        self.n_bins = n_bins
        self.trees = []
        self.base = 0.0
        self.gains = []
        self.edges = None

    def fit(self, X, y, staged_eval=None):
        """staged_eval = (Xv, yv) -> returns list of validation RMSE after each tree."""
        n = len(X)
        self.edges = make_bins(X, self.n_bins)
        B = bin_matrix(X, self.edges)
        self.base = sum(y) / n
        F = [self.base] * n
        self.gains = [0.0] * len(X[0])
        self.trees = []
        curve = []
        if staged_eval:
            Xv, yv = staged_eval
            Fv = [self.base] * len(Xv)
        allidx = list(range(n))
        for _ in range(self.n_trees):
            resid = [y[i] - F[i] for i in range(n)]
            t = build_tree(
                allidx, resid, B, self.edges, 0, self.max_depth,
                self.min_leaf, self.min_gain, self.gains,
            )
            self.trees.append(t)
            for i in range(n):
                F[i] += self.lr * t.predict_one(X[i])
            if staged_eval:
                for i in range(len(Xv)):
                    Fv[i] += self.lr * t.predict_one(Xv[i])
                curve.append(math.sqrt(sum((yv[i] - Fv[i]) ** 2 for i in range(len(Xv))) / len(Xv)))
        return curve

    def predict(self, X):
        out = []
        for x in X:
            v = self.base
            for t in self.trees:
                v += self.lr * t.predict_one(x)
            out.append(v)
        return out

    def importances(self):
        tot = sum(self.gains) or 1.0
        return [g / tot for g in self.gains]


# ----------------------------------------------------------------------------- #
# 3. cross-validation
# ----------------------------------------------------------------------------- #


def kfold(n, k, seed=SEED):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return [idx[i::k] for i in range(k)]


def rmse(y, p):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, p)) / len(y))


def r2(y, p):
    m = sum(y) / len(y)
    ss_t = sum((a - m) ** 2 for a in y)
    ss_r = sum((a - b) ** 2 for a, b in zip(y, p))
    return 1.0 - ss_r / ss_t if ss_t else 0.0


def cv_curves(X, y, folds, depth, lr, n_trees, min_leaf):
    """Return per-round mean CV RMSE (length n_trees) + out-of-fold predictions at
    every round, so one pass gives us the whole rounds dimension of the grid."""
    n = len(X)
    curves = []
    oof = [[0.0] * n for _ in range(n_trees)]
    for f in folds:
        tr = [i for i in range(n) if i not in set(f)]
        Xtr = [X[i] for i in tr]
        ytr = [y[i] for i in tr]
        Xv = [X[i] for i in f]
        yv = [y[i] for i in f]
        g = GBM(n_trees=n_trees, lr=lr, max_depth=depth, min_leaf=min_leaf)
        # manual staged loop so we can capture OOF preds at each round
        g.edges = make_bins(Xtr, g.n_bins)
        B = bin_matrix(Xtr, g.edges)
        g.base = sum(ytr) / len(ytr)
        F = [g.base] * len(Xtr)
        Fv = [g.base] * len(Xv)
        g.gains = [0.0] * len(X[0])
        allidx = list(range(len(Xtr)))
        fc = []
        for r in range(n_trees):
            resid = [ytr[i] - F[i] for i in range(len(Xtr))]
            t = build_tree(allidx, resid, B, g.edges, 0, g.max_depth, g.min_leaf, g.min_gain, g.gains)
            for i in range(len(Xtr)):
                F[i] += g.lr * t.predict_one(Xtr[i])
            for i in range(len(Xv)):
                Fv[i] += g.lr * t.predict_one(Xv[i])
                oof[r][f[i]] = Fv[i]
            fc.append(rmse(yv, Fv))
        curves.append(fc)
    mean_curve = [sum(c[r] for c in curves) / len(curves) for r in range(n_trees)]
    return mean_curve, oof


def ablate(rows_b, yB, drop_sets, depth, lr, n_trees, k=5):
    """Refit + re-CV with feature groups zeroed out, to test how much of the signal
    is 'honest' underlying stats vs. near-tautological aggregates (bps, ICT)."""
    out = []
    for label, drop in drop_sets:
        di = {FEATURES.index(f) for f in drop}
        X = []
        for r in rows_b:
            x = mask_volume(r["x"])
            for j in di:
                x[j] = 0.0
            X.append(x)
        folds = kfold(len(X), k)
        curve, oof = cv_curves(X, yB, folds, depth, lr, n_trees, 8)
        out.append((label, curve[-1], r2(yB, oof[-1])))
    return out


def tune(X, y, label, depths=(2, 3, 4), lrs=(0.05, 0.10), max_rounds=300,
         min_leaf=8, k=5, round_grid=(50, 100, 150, 200, 300)):
    folds = kfold(len(X), k)
    best = None
    table = []
    for d in depths:
        for lr in lrs:
            curve, oof = cv_curves(X, y, folds, d, lr, max_rounds, min_leaf)
            for r in round_grid:
                sc = curve[r - 1]
                table.append((label, d, lr, r, sc, r2(y, oof[r - 1])))
                if best is None or sc < best[0]:
                    best = (sc, d, lr, r, oof[r - 1])
    return best, table, folds


# ----------------------------------------------------------------------------- #
# 4. fixtures, minutes risk, valuation
# ----------------------------------------------------------------------------- #

# FDR (1 easy .. 5 hard) -> multiplicative points swing. Calibrated so an all-FDR-2
# run is ~ +12% and an all-FDR-5 run ~ -18% vs a neutral FDR-3 schedule.
FDR_MULT = {1: 1.22, 2: 1.12, 3: 1.00, 4: 0.90, 5: 0.82}
HOME_ADJ = 1.05
AWAY_ADJ = 0.95


def fixture_multipliers(fixtures, gw_from=1, gw_to=6):
    per_team = defaultdict(list)
    for f in fixtures:
        ev = f.get("event")
        if ev is None or ev < gw_from or ev > gw_to:
            continue
        per_team[f["team_h"]].append((int(f["team_h_difficulty"]), True))
        per_team[f["team_a"]].append((int(f["team_a_difficulty"]), False))
    out = {}
    for t, fx in per_team.items():
        m = sum(FDR_MULT.get(d, 1.0) * (HOME_ADJ if h else AWAY_ADJ) for d, h in fx) / len(fx)
        out[t] = (m, len(fx), sum(d for d, _ in fx) / len(fx))
    return out


def availability(row):
    """Minutes-risk factor from status + chance_of_playing_next_round."""
    st = row["status"]
    ch = row["chance"]
    if st in ("i", "u", "s", "n"):
        return 0.0
    if ch is not None:
        return max(0.0, min(1.0, ch / 100.0))
    return 1.0 if st == "a" else 0.6


def projected_minutes_per_gw(row):
    """Expected minutes per GW next season, shrunk toward the positional prior."""
    mins, st = row["mins"], row["starts"]
    mpg = mins / 38.0
    # shrink start rate: pseudo-count of 4 games at a 40% start prior
    start_rate = (st + 4 * 0.40) / (38.0 + 4.0)
    # blended estimate: realised mpg and the start-rate implied mpg
    implied = start_rate * 80.0 + (1 - start_rate) * 12.0
    return max(0.0, 0.6 * mpg + 0.4 * implied)


def value_players(rows, model_rate, fx):
    """EP over GW1-6 = pp90_hat * (proj_mins*6/90) * fixture_mult * availability."""
    Xr = [mask_volume(r["x"]) for r in rows]
    pred = model_rate.predict(Xr)
    for r, p in zip(rows, pred):
        pp90 = max(0.0, p)
        mult, nfix, fdr = fx.get(r["team"], (1.0, 6, 3.0))
        mpg = projected_minutes_per_gw(r)
        avail = availability(r)
        r["pp90_hat"] = pp90
        r["proj_mpg"] = mpg
        r["fdr_mult"] = mult
        r["fdr_avg"] = fdr
        r["avail"] = avail
        r["nfix"] = nfix
        r["ep6"] = pp90 * (mpg * nfix / 90.0) * mult * avail
        r["ep_per_m"] = r["ep6"] / r["price"] if r["price"] else 0.0
    return rows


# ----------------------------------------------------------------------------- #
# 5. squad optimisation (greedy + local search)
# ----------------------------------------------------------------------------- #

QUOTA = {1: 2, 2: 5, 3: 5, 4: 3}
BUDGET = 100.0
MAX_PER_CLUB = 3
BENCH_W = 0.12  # bench points are worth a fraction of XI points


def best_xi(squad):
    """Max EP legal XI: 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD, total 11."""
    by = {t: sorted([p for p in squad if p["etype"] == t], key=lambda p: -p["ep6"]) for t in QUOTA}
    best = (-1.0, None)
    for nd in range(3, 6):
        for nm in range(2, 6):
            for nf in range(1, 4):
                if 1 + nd + nm + nf != 11:
                    continue
                if nd > len(by[2]) or nm > len(by[3]) or nf > len(by[4]) or len(by[1]) < 1:
                    continue
                xi = by[1][:1] + by[2][:nd] + by[3][:nm] + by[4][:nf]
                tot = sum(p["ep6"] for p in xi)
                if tot > best[0]:
                    best = (tot, xi, (nd, nm, nf))
    return best


def squad_score(squad):
    tot, xi, _ = best_xi(squad)
    ids = {p["id"] for p in xi}
    bench = sum(p["ep6"] for p in squad if p["id"] not in ids)
    return tot + BENCH_W * bench


def legal(squad):
    if len(squad) != 15:
        return False
    cnt = defaultdict(int)
    for p in squad:
        cnt[p["etype"]] += 1
    if any(cnt[t] != QUOTA[t] for t in QUOTA):
        return False
    if sum(p["price"] for p in squad) > BUDGET + 1e-9:
        return False
    club = defaultdict(int)
    for p in squad:
        club[p["team"]] += 1
        if club[p["team"]] > MAX_PER_CLUB:
            return False
    return True


def greedy_seed(pool, key):
    squad, cnt, club, spend = [], defaultdict(int), defaultdict(int), 0.0
    for p in sorted(pool, key=key, reverse=True):
        t = p["etype"]
        if cnt[t] >= QUOTA[t] or club[p["team"]] >= MAX_PER_CLUB:
            continue
        # keep enough money to fill remaining slots with the cheapest options
        remaining = {tt: QUOTA[tt] - cnt[tt] for tt in QUOTA}
        remaining[t] -= 1
        need = 0.0
        for tt, k in remaining.items():
            if k <= 0:
                continue
            cheap = sorted(q["price"] for q in pool if q["etype"] == tt and q["id"] != p["id"])[:k]
            need += sum(cheap)
        if spend + p["price"] + need > BUDGET + 1e-9:
            continue
        squad.append(p)
        cnt[t] += 1
        club[p["team"]] += 1
        spend += p["price"]
        if len(squad) == 15:
            break
    return squad


def local_search(squad, pool, iters=60):
    cur = list(squad)
    cur_s = squad_score(cur)
    by_pos = defaultdict(list)
    for p in pool:
        by_pos[p["etype"]].append(p)
    for _ in range(iters):
        improved = False
        # 1-for-1 swaps
        for i in range(len(cur)):
            out = cur[i]
            for cand in by_pos[out["etype"]]:
                if any(p["id"] == cand["id"] for p in cur):
                    continue
                trial = cur[:i] + [cand] + cur[i + 1:]
                if not legal(trial):
                    continue
                s = squad_score(trial)
                if s > cur_s + 1e-9:
                    cur, cur_s, improved = trial, s, True
                    break
            if improved:
                break
        if improved:
            continue
        # 2-for-2 swaps (funds a premium by downgrading elsewhere)
        done = False
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                a, b = cur[i], cur[j]
                for ca in by_pos[a["etype"]]:
                    if any(p["id"] == ca["id"] for p in cur):
                        continue
                    for cb in by_pos[b["etype"]]:
                        if cb["id"] == ca["id"] or any(p["id"] == cb["id"] for p in cur):
                            continue
                        trial = [ca if k == i else cb if k == j else cur[k] for k in range(len(cur))]
                        if not legal(trial):
                            continue
                        s = squad_score(trial)
                        if s > cur_s + 1e-6:
                            cur, cur_s, done = trial, s, True
                            break
                    if done:
                        break
                if done:
                    break
            if done:
                break
        if not done:
            break
    return cur, cur_s


# ----------------------------------------------------------------------------- #
# main
# ----------------------------------------------------------------------------- #


def main():
    boot, fixtures = load()
    rows = build_rows(boot)
    print(f"[data] {len(boot['elements'])} players in feed; "
          f"{len(rows)} with minutes>0 -> training rows")

    # ---------- Model A: total_points (volume included) ----------
    XA = [r["x"] for r in rows]
    yA = [r["tp"] for r in rows]
    bestA, tabA, _ = tune(XA, yA, "A:total_points")
    print("\n[Model A: target = total_points]")
    print(f"  best CV: depth={bestA[1]} lr={bestA[2]} trees={bestA[3]} "
          f"RMSE={bestA[0]:.3f} R2={r2(yA, bestA[4]):.3f}  (sd(y)={_sd(yA):.2f})")
    for t in sorted(tabA, key=lambda z: z[4])[:5]:
        print(f"    d={t[1]} lr={t[2]:.2f} n={t[3]:>3} RMSE={t[4]:.3f} R2={t[5]:.3f}")
    mA = GBM(n_trees=bestA[3], lr=bestA[2], max_depth=bestA[1])
    mA.fit(XA, yA)
    impA = mA.importances()

    # ---------- Model B: points_per_90 (rate model, used for valuation) ----------
    # restrict training to players with a meaningful minutes sample: per-90 rates
    # from < 450 minutes are pure noise and would poison the target.
    train_b = [r for r in rows if r["mins"] >= 450]
    XB = [mask_volume(r["x"]) for r in train_b]
    yB = [r["tp"] / (r["mins"] / 90.0) for r in train_b]
    print(f"\n[Model B: target = points_per_90, n={len(XB)} (minutes>=450)]")
    bestB, tabB, _ = tune(XB, yB, "B:pp90")
    print(f"  best CV: depth={bestB[1]} lr={bestB[2]} trees={bestB[3]} "
          f"RMSE={bestB[0]:.3f} R2={r2(yB, bestB[4]):.3f}  (sd(y)={_sd(yB):.2f})")
    for t in sorted(tabB, key=lambda z: z[4])[:5]:
        print(f"    d={t[1]} lr={t[2]:.2f} n={t[3]:>3} RMSE={t[4]:.3f} R2={t[5]:.3f}")
    mB = GBM(n_trees=bestB[3], lr=bestB[2], max_depth=bestB[1])
    mB.fit(XB, yB)
    impB = mB.importances()

    print("\n[feature importances]  (share of total squared-error gain)")
    print(f"  {'feature':<15}{'ModelA tp':>11}{'ModelB pp90':>13}")
    order = sorted(range(len(FEATURES)), key=lambda j: -(impA[j] + impB[j]))
    for j in order:
        if impA[j] < 0.002 and impB[j] < 0.002:
            continue
        print(f"  {FEATURES[j]:<15}{impA[j]*100:>10.1f}%{impB[j]*100:>12.1f}%")
    dead = [FEATURES[j] for j in range(len(FEATURES)) if impA[j] == 0 and impB[j] == 0]
    print(f"  zero-gain features: {', '.join(dead) if dead else 'none'}")

    print("\n[ablation on Model B]  how much signal survives removing near-tautological feats")
    for label, rm, rr in ablate(
        train_b, yB,
        [("full",                    []),
         ("-bps90",                  ["bps90"]),
         ("-ICT block",              ["influence90", "creativity90", "threat90", "ict90"]),
         ("-bps -ICT (xG/xA/CS only)", ["bps90", "influence90", "creativity90",
                                        "threat90", "ict90"])],
        bestB[1], bestB[2], bestB[3],
    ):
        print(f"  {label:<28} CV RMSE={rm:.3f}  R2={rr:.3f}")

    # ---------- valuation ----------
    fx = fixture_multipliers(fixtures)
    rows = value_players(rows, mB, fx)

    print("\n[GW1-6 schedule] easiest / hardest by mean FDR")
    tm = {t["id"]: t["short_name"] for t in boot["teams"]}
    sched = sorted(fx.items(), key=lambda kv: kv[1][2])
    for t, (m, n, d) in sched[:5]:
        print(f"  easy  {tm[t]:<4} FDR {d:.2f}  mult {m:.3f}  ({n} fix)")
    for t, (m, n, d) in sched[-5:]:
        print(f"  hard  {tm[t]:<4} FDR {d:.2f}  mult {m:.3f}  ({n} fix)")

    print("\n[top 20 by predicted GW1-6 EP]")
    for r in sorted(rows, key=lambda r: -r["ep6"])[:20]:
        print(f"  {r['pos']:<3} {r['name']:<16}{r['club']:<5}£{r['price']:>4.1f} "
              f"pp90={r['pp90_hat']:.2f} mpg={r['proj_mpg']:.0f} fdr={r['fdr_mult']:.2f} "
              f"EP6={r['ep6']:.1f}")

    # ---------- selection ----------
    pool = [r for r in rows if r["avail"] > 0.0 and r["ep6"] > 0.0]
    # always keep the cheapest few per position available as bench fillers
    print(f"\n[optimiser] pool={len(pool)}")
    seeds = [
        greedy_seed(pool, key=lambda p: p["ep_per_m"]),
        greedy_seed(pool, key=lambda p: p["ep6"]),
        greedy_seed(pool, key=lambda p: p["ep6"] + 3.0 * p["ep_per_m"]),
    ]
    best_squad, best_s = None, -1.0
    for sd in seeds:
        if len(sd) != 15 or not legal(sd):
            continue
        sq, s = local_search(sd, pool)
        if s > best_s:
            best_squad, best_s = sq, s
    if best_squad is None:
        raise SystemExit("no legal squad found")

    tot, xi, shape = best_xi(best_squad)
    xi_ids = {p["id"] for p in xi}
    bench = sorted([p for p in best_squad if p["id"] not in xi_ids], key=lambda p: -p["ep6"])
    gk_b = [p for p in bench if p["etype"] == 1]
    out_b = [p for p in bench if p["etype"] != 1]
    bench_order = gk_b + out_b
    cap = max(xi, key=lambda p: p["ep6"])
    vice = max([p for p in xi if p["id"] != cap["id"]], key=lambda p: p["ep6"])

    print("\n" + "=" * 96)
    print("FINAL SQUAD  (formation " + f"1-{shape[0]}-{shape[1]}-{shape[2]}" + ")")
    print("=" * 96)
    print(f"{'pos':<4}{'name':<17}{'club':<6}{'£':>5}{'EP6':>7}{'EP/£m':>7}{'pp90':>6}"
          f"{'mpg':>5}{'fdr':>6}{'own%':>6}  role")
    order_pos = {1: 0, 2: 1, 3: 2, 4: 3}
    for p in sorted(best_squad, key=lambda p: (order_pos[p["etype"]], -p["ep6"])):
        role = "XI" if p["id"] in xi_ids else f"B{bench_order.index(p)+1}"
        if p["id"] == cap["id"]:
            role += " (C)"
        elif p["id"] == vice["id"]:
            role += " (V)"
        print(f"{p['pos']:<4}{p['name']:<17}{p['club']:<6}{p['price']:>5.1f}{p['ep6']:>7.1f}"
              f"{p['ep_per_m']:>7.2f}{p['pp90_hat']:>6.2f}{p['proj_mpg']:>5.0f}"
              f"{p['fdr_avg']:>6.2f}{p['own']:>6.1f}  {role}")
    spend = sum(p["price"] for p in best_squad)
    clubs = defaultdict(int)
    for p in best_squad:
        clubs[p["club"]] += 1
    print(f"\nspend £{spend:.1f}m  (bank £{100.0-spend:.1f}m)   XI EP6={tot:.1f}   "
          f"squad EP6={sum(p['ep6'] for p in best_squad):.1f}   objective={best_s:.2f}")
    print("clubs: " + ", ".join(f"{k}:{v}" for k, v in sorted(clubs.items(), key=lambda kv: -kv[1])))

    # ---------- constraint self-check ----------
    cnt = defaultdict(int)
    for p in best_squad:
        cnt[p["etype"]] += 1
    checks = [
        ("15 players", len(best_squad) == 15, f"{len(best_squad)}"),
        ("2 GK / 5 DEF / 5 MID / 3 FWD",
         (cnt[1], cnt[2], cnt[3], cnt[4]) == (2, 5, 5, 3),
         f"{cnt[1]}/{cnt[2]}/{cnt[3]}/{cnt[4]}"),
        ("spend <= 100.0", spend <= 100.0 + 1e-9, f"£{spend:.1f}m"),
        ("<= 3 per club", max(clubs.values()) <= 3, f"max {max(clubs.values())}"),
        ("XI = 11", len(xi) == 11, f"{len(xi)}"),
        ("XI 1 GK", sum(1 for p in xi if p["etype"] == 1) == 1, "ok"),
        ("XI 3-5 DEF", 3 <= shape[0] <= 5, str(shape[0])),
        ("XI 2-5 MID", 2 <= shape[1] <= 5, str(shape[1])),
        ("XI 1-3 FWD", 1 <= shape[2] <= 3, str(shape[2])),
        ("all status a/available", all(p["status"] == "a" for p in best_squad),
         ",".join(sorted({p["status"] for p in best_squad}))),
        ("captain in XI", cap["id"] in xi_ids, cap["name"]),
        ("vice in XI", vice["id"] in xi_ids, vice["name"]),
    ]
    print("\nCONSTRAINT SELF-CHECK")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<30} {detail}")
    print(f"\nOVERALL: {'PASS' if all(c[1] for c in checks) else 'FAIL'}")
    print(f"Captain: {cap['name']} ({cap['club']}, EP6 {cap['ep6']:.1f})   "
          f"Vice: {vice['name']} ({vice['club']}, EP6 {vice['ep6']:.1f})")


def _sd(y):
    m = sum(y) / len(y)
    return math.sqrt(sum((a - m) ** 2 for a in y) / (len(y) - 1))


if __name__ == "__main__":
    main()
