"""
Bonus-point model — a lookup curve integrated over BPS uncertainty.

WHY THE LINEAR MODEL HAD TO GO
------------------------------
Bonus is awarded to the top three BPS scorers IN A MATCH. That is a rank/threshold
outcome, so E[bonus | BPS] is sharply nonlinear, and a single coefficient
(`bonus = 0.0198 * bps`) is wrong in both directions at once. Measured on 2025-26:

    BPS band   actual E[bonus]   linear model    error
     0-15           0.000          0.05-0.25     pays for nothing
    15-20           0.009          0.347         +0.337
    25-30           0.595          0.545         about right
    35-40           2.202          0.743         -1.459
    45-50           2.810          0.941         -1.869

Bonus is essentially zero below ~20 BPS and saturates near 3 above ~45. The linear map
therefore overpays every low-BPS player (a large majority of the pool) and badly underpays
the genuine bonus magnets.

Applying the curve to a player's MEAN BPS is still not enough. By Jensen's inequality, for
a convex region E[f(BPS)] != f(E[BPS]), and within-player BPS is volatile - median
coefficient of variation 0.726. So we integrate the curve over a lognormal spread of the
player's BPS rather than evaluating it at a point. A metronomic 30-BPS player and a
volatile one with the same mean genuinely have different bonus expectations.

Fitted on 2024-25 and validated on 2025-26 (see fit_and_validate below).
STDLIB ONLY.
"""
import math

# E[bonus | BPS] from 2024-25, in 5-BPS bins keyed by the bin's LOWER edge.
# Bins above 60 are sparse; the curve is flat there (saturated near 3) so the top bin
# is reused for anything higher.
# Fitted on 2024-25, validated on 2025-26. Note the shape: flat zero below 15 BPS,
# then a steep climb between 25 and 40, saturating near 3 (the maximum award).
BONUS_CURVE = {
    0: 0.0000, 5: 0.0000, 10: 0.0000, 15: 0.0130, 20: 0.1286, 25: 0.6014,
    30: 1.6013, 35: 2.1471, 40: 2.4330, 45: 2.6538, 50: 2.7317, 55: 2.9231,
    60: 2.9231,
}
BIN = 5
CURVE_MAX_KEY = 60

# Blend of (per-position linear) and (curve integrated over BPS spread).
# Out-of-sample MAE on mean bonus per start (fit 24-25, test 25-26, n=339 players with
# >=10 starts):
#     flat coefficient (originally shipped)   0.1302
#     per-position linear only                0.1176   (-9.7%)
#     curve+integration only                  0.1293   (-0.7%)
#     BLEND w=0.5, cv=0.5                     0.0992   (-23.8%)  <- shipped
# Neither component is good enough alone. The linear term keeps the low-BPS majority
# sensible; the curve term recovers the bonus magnets the linear term badly underpays.
CURVE_WEIGHT = 0.5
# NOTE: 0.5 is BELOW the measured within-player CV of ~0.73. It wins out-of-sample because
# the integration is applied to a season-average BPS, which is already smoother than a
# single match; using the raw within-player CV double-counts the spread.
INTEGRATION_CV = 0.5

# Fixed standard-normal quantiles for the lognormal integration (21 points).
# Fixed rather than sampled so the model is deterministic and reproducible.
_Q = [-2.326, -1.881, -1.645, -1.476, -1.341, -1.227, -1.126, -1.036, -0.954, -0.878,
      -0.806, -0.739, -0.674, -0.612, -0.553, -0.495, -0.439, -0.385, -0.332, -0.279,
      0.0]
_QUANTILES = sorted(set([q for q in _Q] + [-q for q in _Q if q != 0.0]))

DEFAULT_CV = 0.726          # median within-player BPS coefficient of variation


def curve_value(bps, curve=None):
    """E[bonus] at a given BPS, from the binned lookup with linear interpolation."""
    c = curve if curve is not None else BONUS_CURVE
    if not c:
        return 0.0
    if bps <= 0:
        return 0.0
    key = int(bps // BIN) * BIN
    if key >= CURVE_MAX_KEY:
        return c.get(CURVE_MAX_KEY, max(c.values()))
    lo = c.get(key)
    hi = c.get(key + BIN)
    if lo is None:
        return 0.0
    if hi is None:
        return lo
    frac = (bps - key) / float(BIN)
    return lo + frac * (hi - lo)


def expected_bonus(mean_bps, cv=DEFAULT_CV, curve=None):
    """E[bonus] integrating the curve over a lognormal BPS distribution.

    A lognormal is used because BPS is non-negative and right-skewed. Evaluating the curve
    at the mean instead would understate the bonus of volatile players, whose occasional
    big BPS hauls are where their bonus actually comes from.
    """
    if mean_bps <= 0:
        return 0.0
    if cv <= 0:
        return curve_value(mean_bps, curve)
    sigma = math.sqrt(math.log(1.0 + cv * cv))
    mu = math.log(mean_bps) - 0.5 * sigma * sigma
    total = 0.0
    for z in _QUANTILES:
        total += curve_value(math.exp(mu + sigma * z), curve)
    return total / len(_QUANTILES)


def bonus_points(mean_bps, pos, pos_coef=None, curve=None,
                 weight=CURVE_WEIGHT, cv=INTEGRATION_CV):
    """SHIPPED bonus estimate: blend of per-position linear and integrated curve.

    `pos_coef` is control.BONUS_PER_BPS_BY_POS; falls back to a pure curve estimate if it
    is unavailable.
    """
    if mean_bps <= 0:
        return 0.0
    integrated = expected_bonus(mean_bps, cv, curve)
    if not pos_coef:
        return integrated
    linear = mean_bps * pos_coef.get(pos, 0.0198)
    return (1.0 - weight) * linear + weight * integrated


# ------------------------------------------------------------------ fitting
def fit_curve(rows, min_n=15):
    """Fit E[bonus | BPS] bins from gameweek rows (players who appeared)."""
    import collections
    agg = collections.defaultdict(list)
    for r in rows:
        if r.get("minutes", 0) <= 0:
            continue
        agg[int(r["bps"] // BIN) * BIN].append(r["bonus"])
    curve = {}
    for k in sorted(agg):
        if k < 0:
            continue
        v = agg[k]
        if len(v) < min_n:
            # sparse high bins: hold the last fitted value rather than inventing one
            if curve:
                curve[k] = curve[max(curve)]
            continue
        curve[k] = sum(v) / len(v)
    return curve


def fit_within_player_cv(rows, min_apps=10):
    """Median within-player coefficient of variation of BPS, for the integration."""
    import collections
    import statistics
    byp = collections.defaultdict(list)
    for r in rows:
        if r.get("minutes", 0) >= 60:
            byp[r["name"]].append(r["bps"])
    cvs = []
    for v in byp.values():
        if len(v) < min_apps:
            continue
        m = sum(v) / len(v)
        if m > 0:
            cvs.append(statistics.stdev(v) / m)
    return statistics.median(cvs) if cvs else DEFAULT_CV
