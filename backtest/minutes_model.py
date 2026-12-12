"""
Availability model — fitted, not asserted.

WHY THIS IS THE MAIN EVENT
--------------------------
Measured on the walk-forward harness, 22.6% of the v0 engine's top-20 picks played ZERO
minutes, against 4.1% for FPL's own projection. Nothing else in the model comes close to
that as a source of lost points: the Poisson clean-sheet and DC machinery is sound, but
it is being applied to players who are not on the pitch.

v0's P(start) is `starts / 38 * P(60|start)`. The 38 denominator is the flaw. A player
injured for ten weeks, or signed in January, is scored against a full season he was never
available for. The empirical signal is far sharper than that: conditioning only on
whether a player appeared in the last three gameweeks moves P(play) from 0.042 to 0.891.

This module fits a start model on 2024-25 and validates on 2025-26, so the parameters are
estimated rather than guessed. Log-loss and Brier are used because this is a probability
forecast, not a point estimate.

STDLIB ONLY.
"""
import collections
import math


def features(hist, window=6):
    """Availability features from a player's chronological history (pre-gameweek only)."""
    if not hist:
        return None
    seg = hist[-window:]
    n = len(seg)
    return {
        "n_obs": n,
        "start_rate_w": sum(1 for r in seg if r["starts"] >= 1) / n,
        "play_rate_w": sum(1 for r in seg if r["minutes"] > 0) / n,
        "mins_rate_w": sum(r["minutes"] for r in seg) / (90.0 * n),
        "started_last": 1.0 if seg[-1]["starts"] >= 1 else 0.0,
        "played_last": 1.0 if seg[-1]["minutes"] > 0 else 0.0,
        "start_rate_season": sum(1 for r in hist if r["starts"] >= 1) / len(hist),
        "consec_absent": _consec_absent(hist),
    }


def _consec_absent(hist):
    n = 0
    for r in reversed(hist):
        if r["minutes"] > 0:
            break
        n += 1
    return min(n, 6)


# ---------------------------------------------------------- logistic regression
def fit_logistic(X, y, lr=0.3, epochs=400, l2=1e-4, seed=7):
    """Plain batch gradient descent — no sklearn available.

    Deterministic (no shuffling, fixed init) so the fitted weights are reproducible.
    """
    d = len(X[0])
    w = [0.0] * d
    b = 0.0
    n = len(X)
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for i in range(n):
            z = b + sum(w[j] * X[i][j] for j in range(d))
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            e = p - y[i]
            gb += e
            for j in range(d):
                gw[j] += e * X[i][j]
        b -= lr * gb / n
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j])
    return w, b


def predict_logistic(w, b, x):
    z = b + sum(w[j] * x[j] for j in range(len(w)))
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


FEATURE_ORDER = ("start_rate_w", "play_rate_w", "mins_rate_w", "started_last",
                 "played_last", "start_rate_season", "consec_absent")


def to_vec(f):
    return [f[k] for k in FEATURE_ORDER]


# ------------------------------------------------------------------- metrics
def log_loss(ps, ys):
    eps = 1e-12
    return -sum(y * math.log(max(p, eps)) + (1 - y) * math.log(max(1 - p, eps))
                for p, y in zip(ps, ys)) / len(ps)


def brier(ps, ys):
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps)


def build_dataset(rows, window=6, min_obs=3, target="start"):
    """-> (X, y, meta). Target is 'start' (starts>=1) or 'play' (minutes>0).

    Strictly causal: features for gameweek t use only rows with gameweek < t.
    """
    byp = collections.defaultdict(list)
    for r in sorted(rows, key=lambda x: x["gw"]):
        byp[r["name"]].append(r)
    X, y, meta = [], [], []
    for name, h in byp.items():
        for i in range(len(h)):
            if i < min_obs:
                continue
            f = features(h[:i], window)
            if not f:
                continue
            X.append(to_vec(f))
            y.append(1.0 if (h[i]["starts"] >= 1 if target == "start" else h[i]["minutes"] > 0) else 0.0)
            meta.append((name, h[i]["gw"]))
    return X, y, meta


def sweep_windows(train_rows, test_rows, windows=(3, 4, 5, 6, 8, 10, 12, 16, 20)):
    """Which trailing window predicts starting best? Fitted on train, scored on test."""
    res = []
    for w in windows:
        Xtr, ytr, _ = build_dataset(train_rows, window=w)
        Xte, yte, _ = build_dataset(test_rows, window=w)
        wt, b = fit_logistic(Xtr, ytr)
        ps = [predict_logistic(wt, b, x) for x in Xte]
        res.append((w, log_loss(ps, yte), brier(ps, yte), wt, b))
    return sorted(res, key=lambda r: r[1])


def blend_sweep(train_rows, test_rows, window=6):
    """Baseline comparison: simple blends of recent vs season start rate.

    Establishes whether the fitted logistic is actually worth its complexity over the
    `recent_weight` blend already in bw_model/core.py.
    """
    Xte, yte, _ = build_dataset(test_rows, window=window)
    idx = {k: i for i, k in enumerate(FEATURE_ORDER)}
    out = []
    for wgt in (0.0, 0.25, 0.5, 0.7, 0.85, 1.0):
        ps = [max(1e-6, min(1 - 1e-6,
                            wgt * x[idx["start_rate_w"]] + (1 - wgt) * x[idx["start_rate_season"]]))
              for x in Xte]
        out.append((wgt, log_loss(ps, yte), brier(ps, yte)))
    return out
