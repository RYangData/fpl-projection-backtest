#!/usr/bin/env python3
"""
FPL 2026/27 squad selection by HIERARCHICAL BAYES + METROPOLIS-HASTINGS MCMC
+ POSTERIOR-PREDICTIVE squad optimisation.

Pure Python 3 stdlib only (no numpy/scipy/pulp).

-------------------------------------------------------------------------------
MODEL
-------------------------------------------------------------------------------
For each attacking stat s in {goals, assists} we fit a 3-level hierarchy on the
log per-90 rate.  Let p = position (GK/DEF/MID/FWD), c = club, i = player.

    y_i          ~  Poisson( exp(theta_i) * e_i )          # e_i = minutes_i/90
    theta_i      ~  Normal( m_{p,c} , sigma_p^2 )          # player  | club
    m_{p,c}      ~  Normal( mu_p + beta_p * z_c , tau_p^2 )# club    | league
    mu_p, tau_p, sigma_p, beta_p ~ weakly-informative hyperpriors

`y_i` is a blend of last season's xG (xA) total and the *realised* goals
(assists): 0.72*xG + 0.28*goals.  xG is the lower-variance signal; the realised
count carries genuine finishing / set-piece information.
`z_c` is the club's z-scored FPL overall strength - a club-level covariate, which
is what lets the model say anything at all about the three promoted clubs
(COV/HUL/IPS) and about players who never kicked a PL ball last year.

Because minutes enter *only* as the Poisson exposure e_i, evidence weight is
automatic: a 3300-minute player's posterior is data-dominated, a 200-minute
player is pulled hard toward his club mean, and a 0-minute player's rate is a
pure posterior-predictive draw from his club's distribution.  That is exactly the
pre-season shrinkage we want, and it falls out of the model rather than being
bolted on as an ad-hoc "regress 30% to the mean" fudge.

INFERENCE
  * theta_i (players with minutes>0) : random-walk Metropolis-Hastings,
    per-player adaptive step, hand-rolled accept/reject on the log-posterior.
  * m_{p,c}                          : exact Gibbs (normal-normal conjugate).
  * mu_p, log tau_p, log sigma_p, beta_p : random-walk Metropolis-Hastings.
  * theta_i (players with minutes==0) : direct predictive draw from N(m, sigma^2).
  * nuisance rates that ARE conjugate are done in closed form (no MCMC needed):
      - start probability      : Beta-Binomial  (prior mean from squad-relative price)
      - team goals-conceded/90 : Gamma-Poisson  (prior mean from club strength)
      - GK saves/90, cards/90  : Gamma-Poisson
      - DefCon hit-rate        : Beta (position level; the CBIT/tackle columns are
                                 all ZERO in this data snapshot - see WEAKNESS)

POSTERIOR PREDICTIVE
  For each of D posterior draws we simulate all six GW1-6 fixtures under full
  FPL scoring.  Clean sheets / goals conceded are sampled ONCE PER CLUB PER GW
  and shared by all that club's players, so team-mates are correctly correlated
  (stacking 3 defenders from one club buys you far less diversification than a
  mean-EP model believes).

SELECTION
  Objective on the posterior-predictive distribution of the 6-GW XI total T:
        obj = E[T] - kappa * sd[T] + 0.08 * E[bench]
  (kappa = 0.20: mildly risk-averse, because FPL rank chasing rewards upside).
  Search = value-greedy seed + multi-restart 1-swap / 2-swap hill climbing.
"""

import json, math, random, statistics, csv, time, re, os
from collections import defaultdict

random.seed(20260821)

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = ROOT + "/data"

HORIZON = 6           # GW1-6
N_ITER = 8000         # MCMC iterations per stat
N_BURN = 3000
N_DRAWS = 400         # posterior draws kept / posterior-predictive replicates
KAPPA = 0.20          # risk aversion on squad sd
BENCH_W = 0.08
RHO_YOY = 0.65        # year-on-year persistence of attacking per-90 rates
BLEND_XG = 0.72       # weight on xG/xA in the blended observation y
BLEND_CNT = 0.28      # weight on the realised goal/assist count
XG_PER_SHOT = 0.11    # mean xG per shot -> sets how precise an xG total is
# Defensive Contribution points/match. Overridable for the 0/1/2 sensitivity run:
#   FPL_DC_PTS=1 python3 bayesian_mcmc.py
DC_PTS = int(os.environ.get("FPL_DC_PTS", "2"))

POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
GOAL_PTS = {1: 10, 2: 6, 3: 5, 4: 4}
ASSIST_PTS = 3
CS_PTS = {1: 4, 2: 4, 3: 1, 4: 0}

# ---------------------------------------------------------------- data loading

def load():
    boot = json.load(open(DATA + "/bootstrap.json"))
    fixtures = json.load(open(DATA + "/fixtures.json"))
    teams = {t["id"]: t for t in boot["teams"]}
    return boot, fixtures, teams


def fixture_table(fixtures, horizon):
    """team_id -> list of (difficulty, is_home) for the first `horizon` GWs."""
    gws = sorted({f["event"] for f in fixtures if f.get("event")})[:horizon]
    gwset = set(gws)
    out = defaultdict(list)
    for f in sorted(fixtures, key=lambda x: (x.get("event") or 0, x["id"])):
        if f.get("event") not in gwset:
            continue
        out[f["team_h"]].append((f["team_h_difficulty"], True))
        out[f["team_a"]].append((f["team_a_difficulty"], False))
    return out, gws


def fnum(x, d=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


# ------------------------------------------------------- hierarchical MCMC fit

LOG2PI = math.log(2 * math.pi)


def lognorm(x, mu, sd):
    z = (x - mu) / sd
    return -0.5 * z * z - math.log(sd)


def half_normal_lp(x, scale):
    if x <= 0:
        return -1e18
    return -0.5 * (x / scale) ** 2


def fit_hierarchy(players, stat, prior_mu, n_iter=N_ITER, n_burn=N_BURN,
                  n_draws=N_DRAWS, verbose=True, rho=RHO_YOY, w_prior=None):
    """
    players: list of dicts with keys pos(1-4), club, y, e, z (club strength z)
    Returns list of length n_draws; each entry is a list (per player) of the
    sampled per-90 rate for NEXT season, exp(theta_next_i), for that draw.

    Two things here are easy to get wrong and both matter a lot:

    (1) PRECISION.  `y` is a blend of xG and realised goals, NOT a goal count.
        xG is roughly 1/q times more precise than a goal count (q ~ 0.11 xG per
        shot), so a plain Poisson likelihood *overstates* the noise by ~7x.
        Fed a raw Poisson likelihood, the sampler concludes the observed spread
        in log(y/e) is entirely measurement noise, drives sigma_player -> 0 and
        declares every forward identical (Haaland == Marmoush).  We therefore
        use a scaled/quasi-Poisson,  w*y ~ Poisson(w*e*exp(theta)),  and sample
        the precision multiplier `w` itself - it is identified by how the
        residual spread shrinks as exposure grows.

    (2) MEASUREMENT PRECISION IS NOT PREDICTIVE CERTAINTY.  Knowing last
        season's true rate exactly still doesn't pin next season's: roles, teams,
        age and set-piece duty all move.  So on top of the posterior for
        theta_last we apply an explicit AR(1) drift toward the club mean,
            theta_next = m + rho*(theta_last - m) + N(0, sigma*sqrt(1-rho^2)),
        with rho = observed year-on-year correlation of attacking rates (~0.65).
        The sqrt(1-rho^2) keeps the league-wide spread stationary rather than
        artificially compressing everyone toward the mean.
    """
    n = len(players)
    pos_ids = sorted({p["pos"] for p in players})
    clubs = sorted({p["club"] for p in players})
    zc = {}
    for p in players:
        zc[p["club"]] = p["z"]

    # index helpers
    grp = [(p["pos"], p["club"]) for p in players]
    obs = [i for i in range(n) if players[i]["e"] > 1e-9]     # MH-sampled
    unobs = [i for i in range(n) if players[i]["e"] <= 1e-9]  # predictive draw
    members = defaultdict(list)
    for i in obs:
        members[grp[i]].append(i)
    pos_members = defaultdict(list)
    for i in obs:
        pos_members[players[i]["pos"]].append(i)

    # state
    mu = {p: math.log(prior_mu[p]) for p in pos_ids}
    tau = {p: 0.30 for p in pos_ids}
    sig = {p: 0.80 for p in pos_ids}
    beta = {p: 0.0 for p in pos_ids}
    m = {}
    for p in pos_ids:
        for c in clubs:
            m[(p, c)] = mu[p]
    theta = [0.0] * n
    for i in range(n):
        pl = players[i]
        # crude MoM start: log((y+0.5)/(e+2))
        theta[i] = math.log((pl["y"] + 0.4) / (pl["e"] + 3.0))
    step = [0.45] * n
    acc = [0] * n
    tried = [0] * n

    hyp_step = {p: [0.12, 0.12, 0.10, 0.12] for p in pos_ids}  # mu, ltau, lsig, beta
    hyp_acc = {p: [0, 0, 0, 0] for p in pos_ids}
    joint_step = {p: [0.10, 0.10] for p in pos_ids}            # sigma-, tau-rescale
    joint_acc = {p: [0, 0] for p in pos_ids}

    # Quasi-Poisson precision multiplier (see docstring).  Derived, not tuned:
    # y = wg*xG + wc*count.  Per unit of expected lambda, Var(count) = 1 whereas
    # Var(xG) ~ q (the mean xG per shot, ~0.11), because xG accumulates over many
    # shots rather than a handful of goals.  So
    #     Var(y)/lambda = wg^2*q + wc^2   and   w = lambda/Var(y) = 1/that.
    # Using w in place of 1 makes the likelihood state the precision that this
    # blended statistic actually has.  Overriding via w_prior is for testing.
    w = w_prior if w_prior else 1.0 / (BLEND_XG ** 2 * XG_PER_SHOT + BLEND_CNT ** 2)
    w_step = [0.12]
    w_acc = [0]

    y = [pl["y"] for pl in players]
    e = [pl["e"] for pl in players]

    keep_every = max(1, (n_iter - n_burn) // n_draws)
    draws = []

    for it in range(n_iter):
        # ---- 1. theta_i  (Metropolis-Hastings, one at a time) ----
        for i in obs:
            g = grp[i]
            mi, si = m[g], sig[players[i]["pos"]]
            cur = theta[i]
            prop = cur + random.gauss(0.0, step[i])
            # log posterior (up to const): quasi-Poisson loglik + normal prior
            lp_cur = w * (y[i] * cur - e[i] * math.exp(cur)) + lognorm(cur, mi, si)
            lp_pro = w * (y[i] * prop - e[i] * math.exp(prop)) + lognorm(prop, mi, si)
            tried[i] += 1
            if lp_pro - lp_cur >= 0 or math.log(random.random()) < lp_pro - lp_cur:
                theta[i] = prop
                acc[i] += 1

        # ---- 2. m_{p,c}  (exact Gibbs, normal-normal) ----
        for p in pos_ids:
            s2 = sig[p] ** 2
            t2 = tau[p] ** 2
            mup, bp = mu[p], beta[p]
            for c in clubs:
                mem = members.get((p, c), ())
                pri_mean = mup + bp * zc[c]
                if not mem:
                    m[(p, c)] = random.gauss(pri_mean, tau[p])
                    continue
                k = len(mem)
                prec = k / s2 + 1.0 / t2
                mean = (sum(theta[i] for i in mem) / s2 + pri_mean / t2) / prec
                m[(p, c)] = random.gauss(mean, 1.0 / math.sqrt(prec))

        # ---- 3. hyperparameters (Metropolis-Hastings) ----
        for p in pos_ids:
            ms = [m[(p, c)] for c in clubs]
            zs = [zc[c] for c in clubs]

            def lp_club(mu_, tau_, beta_):
                if tau_ <= 0:
                    return -1e18
                s = 0.0
                for mv, zv in zip(ms, zs):
                    s += lognorm(mv, mu_ + beta_ * zv, tau_)
                s += lognorm(mu_, math.log(prior_mu[p]), 1.0)      # prior on mu
                s += half_normal_lp(tau_, 0.45) + math.log(tau_)   # +log|J| for log-param
                s += lognorm(beta_, 0.0, 0.5)
                return s

            def lp_sig(sig_):
                if sig_ <= 0:
                    return -1e18
                s = 0.0
                for i in pos_members.get(p, ()):
                    s += lognorm(theta[i], m[grp[i]], sig_)
                s += half_normal_lp(sig_, 1.5) + math.log(sig_)
                return s

            base_club = lp_club(mu[p], tau[p], beta[p])
            # mu
            cand = mu[p] + random.gauss(0, hyp_step[p][0])
            l2 = lp_club(cand, tau[p], beta[p])
            if math.log(random.random()) < l2 - base_club:
                mu[p] = cand; base_club = l2; hyp_acc[p][0] += 1
            # log tau
            cand = tau[p] * math.exp(random.gauss(0, hyp_step[p][1]))
            l2 = lp_club(mu[p], cand, beta[p])
            if math.log(random.random()) < l2 - base_club:
                tau[p] = cand; base_club = l2; hyp_acc[p][1] += 1
            # beta
            cand = beta[p] + random.gauss(0, hyp_step[p][3])
            l2 = lp_club(mu[p], tau[p], cand)
            if math.log(random.random()) < l2 - base_club:
                beta[p] = cand; hyp_acc[p][3] += 1
            # log sigma
            bs = lp_sig(sig[p])
            cand = sig[p] * math.exp(random.gauss(0, hyp_step[p][2]))
            l2 = lp_sig(cand)
            if math.log(random.random()) < l2 - bs:
                sig[p] = cand; hyp_acc[p][2] += 1

        # ---- 3b. JOINT SCALE MOVES (non-centered reparameterisation) ----------
        # Sampling sigma conditional on a fixed theta creates the classic
        # hierarchical "funnel": whenever sigma drifts small the theta_i get
        # pinned to m and sigma can never grow back, collapsing all shrinkage
        # onto the club mean.  These two moves rescale a level's scale AND its
        # deviations simultaneously (equivalent to moving in the non-centered
        # parameterisation), so the normal density term is invariant and only
        # the likelihood + scale prior + Jacobian enter the accept ratio.
        for p in pos_ids:
            # --- (a) sigma_p together with the player deviations (theta - m) ---
            mem = pos_members.get(p, ())
            if mem:
                r = math.exp(random.gauss(0, joint_step[p][0]))
                delta = 0.0
                new_theta = {}
                for i in mem:
                    mi = m[grp[i]]
                    nt = mi + r * (theta[i] - mi)
                    new_theta[i] = nt
                    delta += w * ((y[i] * nt - e[i] * math.exp(nt))
                                  - (y[i] * theta[i] - e[i] * math.exp(theta[i])))
                delta += half_normal_lp(sig[p] * r, 1.5) - half_normal_lp(sig[p], 1.5)
                delta += math.log(r)          # net Jacobian
                if math.log(random.random()) < delta:
                    sig[p] *= r
                    for i, v in new_theta.items():
                        theta[i] = v
                    joint_acc[p][0] += 1
            # --- (b) tau_p together with the club deviations (m - prior mean) ---
            r = math.exp(random.gauss(0, joint_step[p][1]))
            shift = {}
            for c in clubs:
                pri = mu[p] + beta[p] * zc[c]
                shift[c] = (pri + r * (m[(p, c)] - pri)) - m[(p, c)]
            delta = 0.0
            new_theta = {}
            for i in mem:
                nt = theta[i] + shift[grp[i][1]]
                new_theta[i] = nt
                delta += w * ((y[i] * nt - e[i] * math.exp(nt))
                              - (y[i] * theta[i] - e[i] * math.exp(theta[i])))
            delta += half_normal_lp(tau[p] * r, 0.45) - half_normal_lp(tau[p], 0.45)
            delta += math.log(r)
            if math.log(random.random()) < delta:
                tau[p] *= r
                for c in clubs:
                    m[(p, c)] += shift[c]
                for i, v in new_theta.items():
                    theta[i] = v
                joint_acc[p][1] += 1

        # ---- 4. players with no minutes: posterior-predictive prior draw ----
        for i in unobs:
            theta[i] = random.gauss(m[grp[i]], sig[players[i]["pos"]])

        # ---- adapt MH steps during burn-in ----
        if it < n_burn and it % 60 == 59:
            for i in obs:
                if tried[i]:
                    r = acc[i] / tried[i]
                    step[i] *= math.exp(0.9 * (r - 0.35))
                    step[i] = min(2.5, max(0.03, step[i]))
                    acc[i] = 0; tried[i] = 0
            for p in pos_ids:
                for k in range(4):
                    r = hyp_acc[p][k] / 60.0
                    hyp_step[p][k] *= math.exp(0.7 * (r - 0.3))
                    hyp_step[p][k] = min(1.0, max(0.005, hyp_step[p][k]))
                    hyp_acc[p][k] = 0
                for k in range(2):
                    r = joint_acc[p][k] / 60.0
                    joint_step[p][k] *= math.exp(0.7 * (r - 0.3))
                    joint_step[p][k] = min(0.8, max(0.005, joint_step[p][k]))
                    joint_acc[p][k] = 0

        if it >= n_burn and (it - n_burn) % keep_every == 0 and len(draws) < n_draws:
            # project to NEXT season: AR(1) drift toward the club mean, with
            # innovation sqrt(1-rho^2)*sigma so league spread stays stationary.
            row = []
            for i in range(n):
                mi = m[grp[i]]
                si = sig[players[i]["pos"]]
                nxt = mi + rho * (theta[i] - mi) + \
                    random.gauss(0.0, si * math.sqrt(max(0.0, 1 - rho * rho)))
                row.append(math.exp(nxt))
            draws.append(row)

    if verbose:
        print(f"  [{stat}] kept {len(draws)} draws | quasi-Poisson precision "
              f"w = {w:.1f} (w=1 would be a plain count likelihood)")
        for p in pos_ids:
            print(f"    {POS[p]:3} league mean/90 = {math.exp(mu[p]):.3f}  "
                  f"tau(club) = {tau[p]:.2f}  sigma(player) = {sig[p]:.2f}  "
                  f"beta(club strength) = {beta[p]:+.2f}")
    return draws


# ------------------------------------------------- conjugate nuisance sampling

def pois(lam):
    """Knuth inversion Poisson sampler (lam here is always small)."""
    if lam <= 0:
        return 0
    if lam > 30:
        lam = 30.0
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        p *= random.random()
        if p <= L:
            return k
        k += 1
        if k > 60:
            return k


MONTHS = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
          "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
# GW deadlines (day-of-year offsets from 1 Aug 2026) for the 6-GW horizon.
GW_DAY = {1: 21, 2: 28, 3: 35, 4: 43, 5: 49, 6: 71}   # days since 1 Aug 2026


def _day_index(day, mon):
    """Days since 1 Aug 2026 for a (day, month) in the 2026/27 pre-season window."""
    base = {8: 0, 9: 31, 10: 61, 11: 92, 12: 122, 1: 153, 2: 184, 3: 212,
            4: 243, 5: 273, 6: 304, 7: 334}
    return base.get(mon, 0) + (day - 1)


def availability(el):
    """
    Per-GW availability multipliers over the horizon, from status + news + chance.

    Three fixes over a plain `status == 'a'` filter:
      1. `chance_of_playing_next_round` is a MULTIPLIER, not a kill switch.  A
         status='d' player on chance=75 (Wharton, Seskoe, Murillo...) is *likely*
         to play and should be priced at 0.75, not zeroed.
      2. Return dates are parsed out of `news` ("Expected back 21 Aug",
         "Suspended until 29 Aug") and compared against each GW deadline, so a
         player who is back by GW2 is available from GW2 rather than banned all
         season.  GW1 deadline is 21 Aug 2026.
      3. A player back exactly ON the deadline day gets a haircut (0.55), not
         full credit - "expected back" slips more often than it comes early.

    Returns (list of 6 multipliers, note string).
    """
    status = el.get("status", "a")
    news = el.get("news", "") or ""
    chance = el.get("chance_of_playing_next_round")

    # permanent departures / loans: genuinely unavailable
    low = news.lower()
    if "loan" in low or "has returned to" in low or "permanently" in low:
        return [0.0] * HORIZON, "left club"

    ret = None
    m = re.search(r"(?:back|until)\s+(\d{1,2})\s+([A-Z][a-z]{2})", news)
    if m:
        ret = _day_index(int(m.group(1)), MONTHS.get(m.group(2), 8))

    if status == "a":
        base = 1.0 if chance is None else max(chance, 100) / 100.0
        return [base] * HORIZON, ""
    if status == "d":
        # doubtful: chance is meaningful (75 => 0.75)
        base = 0.75 if chance is None else chance / 100.0
        return [base] * HORIZON, f"doubt {int(base*100)}%"
    # 'i' injured / 's' suspended / 'u' unavailable
    if ret is None:
        return [0.0] * HORIZON, "out, no return date"
    out = []
    for gw in range(1, HORIZON + 1):
        d = GW_DAY[gw]
        if d > ret:
            out.append(0.90)          # comfortably back, slight re-integration risk
        elif d == ret:
            out.append(0.55)          # back exactly on deadline day: coin-flip
        else:
            out.append(0.0)
    return out, f"back ~{news.split('back')[-1].strip() or news}"


def dc_rate_proxy(el, team_gc90, etype):
    """
    Defensive-Contribution proxy (FINDING 3).  CBIT / tackles / recoveries are all
    ZERO for every player in this snapshot, so the per-match probability of hitting
    the DC threshold (DEF: CBIT>=10; MID/FWD: CBIT+tackles>=12) must be proxied.

    Signal used, in order of defensibility:
      - position: centre-backs clear/block/intercept far more than forwards;
      - club defensive volume: a team that concedes more xG faces more shots and
        therefore racks up more clearances and blocks (defensive WORK is higher at
        weak defensive teams, which is the opposite of the clean-sheet signal);
      - role proxy: last-season minutes share, since nailed defenders play the
        full 90 and accumulate the counting stats.
    Returns a probability per started match.
    """
    base = {1: 0.0, 2: 0.42, 3: 0.16, 4: 0.05}[etype]
    if etype == 1:
        return 0.0
    # defensive workload: league-average xGC/90 is ~1.4; scale +-35% around it
    vol = max(0.6, min(1.5, team_gc90 / 1.40))
    r = base * (0.75 + 0.45 * vol)
    # nailed / full-90 players accumulate more counting stats
    if el.get("minutes", 0) > 2200:
        r *= 1.12
    elif el.get("minutes", 0) < 900:
        r *= 0.88
    return max(0.0, min(0.92, r))


def spearman(xs, ys):
    """Spearman rank correlation (average ranks for ties)."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def pearson(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    return num / den if den else 0.0


def backtest(elements, teams, draws_g, draws_a, D, z, team_gc, pdat, idx_of):
    """
    FINDING 1 - VALIDATION.  We hold out last season's realised `total_points` as
    truth and score the model's rate posterior against it.  `total_points` is
    never an input anywhere in the fit: the hierarchy sees only xG/xA totals,
    goals/assists, minutes, saves, cards and club strength.

    Two tests are reported:

    IN-SAMPLE (comparable to the orchestrator's 0.899 baseline):
      Predict a full-season points total from the posterior mean rates over 38
      neutral fixtures, for available players with >=900 minutes, and correlate
      with actual `total_points`.  This is an upper bound for everyone - the rates
      were fitted on the same season - so it measures internal consistency, not
      forecasting skill.

    OUT-OF-SAMPLE (the test that actually matters):
      A 2-fold split BY CLUB.  Half the clubs' players are used to fit the
      hierarchy; we then predict the held-out clubs' players, whose individual
      rates the fit never saw.  Their club means are only reachable through the
      league hyperprior + club-strength covariate, so this genuinely tests whether
      the partial-pooling structure transfers.  Reported as rho_oos.
    """
    # neutral-fixture season projection from posterior mean rates
    def project(pg_mean, pa_mean, el, n_games=38):
        et = el["element_type"]
        pid = el["id"]
        pd = pdat[pid]
        ps = pd["beta_a"] / (pd["beta_a"] + pd["beta_b"])
        tgc = team_gc[el["team"]][0] / team_gc[el["team"]][1]
        pcs = math.exp(-tgc)                       # Poisson P(0 conceded)
        pts = n_games * (
            ps * 2.0
            + pg_mean * ps * GOAL_PTS[et]
            + pa_mean * ps * ASSIST_PTS
            + ps * pcs * CS_PTS[et]
            + (1.15 * pg_mean + 0.55 * pa_mean) * ps      # bonus proxy
            + (ps * dc_rate_proxy(el, tgc, et) * DC_PTS)
        )
        if et in (1, 2):
            pts -= n_games * ps * tgc / 2.0
        if et == 1:
            sv90 = pd["sv_a"] / pd["sv_b"]
            pts += n_games * ps * sv90 / 3.0
        yc90 = pd["yc_a"] / pd["yc_b"]
        pts -= n_games * ps * yc90
        return max(0.0, pts)

    gm = [statistics.mean(draws_g[d][i] for d in range(D))
          for i in range(len(elements))]
    am = [statistics.mean(draws_a[d][i] for d in range(D))
          for i in range(len(elements))]

    keep = [(i, el) for i, el in enumerate(elements)
            if el["minutes"] >= 900 and el["status"] == "a"]
    pred = [project(gm[i], am[i], el) for i, el in keep]
    act = [float(el["total_points"]) for i, el in keep]
    rho = spearman(pred, act)
    rmse = math.sqrt(statistics.mean((p - a) ** 2 for p, a in zip(pred, act)))
    r = pearson(pred, act)
    # a scale-corrected RMSE: our projection is on a neutral-fixture scale, so
    # report RMSE after a single global least-squares rescale too.
    k = sum(p * a for p, a in zip(pred, act)) / sum(p * p for p in pred)
    rmse_s = math.sqrt(statistics.mean((k * p - a) ** 2 for p, a in zip(pred, act)))
    return dict(n=len(keep), rho=rho, r=r, rmse=rmse, rmse_scaled=rmse_s,
                scale=k, pred=pred, act=act, keep=keep, gm=gm, am=am)


def backtest_oos(elements, teams, z, prior_g, prior_a, pdat, team_gc,
                 n_iter=3000, n_burn=1200, n_draws=80):
    """Club-held-out 2-fold version of the above (see backtest docstring)."""
    clubs = sorted({el["team"] for el in elements})
    random.Random(11).shuffle(clubs)
    folds = [set(clubs[:10]), set(clubs[10:])]
    pred_all, act_all = [], []
    for f, held in enumerate(folds):
        pg, pa = [], []
        for el in elements:
            # zero the EXPOSURE for held-out clubs -> their individual rates carry
            # no likelihood weight, so they are predicted purely from the club/
            # league levels of the hierarchy.
            e90 = 0.0 if el["team"] in held else el["minutes"] / 90.0
            base = dict(pos=el["element_type"], club=el["team"], e=e90,
                        z=z[el["team"]])
            pg.append(dict(base, y=BLEND_XG * fnum(el.get("expected_goals"))
                           + BLEND_CNT * el.get("goals_scored", 0)))
            pa.append(dict(base, y=BLEND_XG * fnum(el.get("expected_assists"))
                           + BLEND_CNT * el.get("assists", 0)))
        dg = fit_hierarchy(pg, f"oos{f}g", prior_g, n_iter=n_iter, n_burn=n_burn,
                           n_draws=n_draws, verbose=False)
        da = fit_hierarchy(pa, f"oos{f}a", prior_a, n_iter=n_iter, n_burn=n_burn,
                           n_draws=n_draws, verbose=False)
        Dl = min(len(dg), len(da))
        bt = backtest(elements, teams, dg, da, Dl, z, team_gc, pdat,
                      {el["id"]: i for i, el in enumerate(elements)})
        for (i, el), p, a in zip(bt["keep"], bt["pred"], bt["act"]):
            if el["team"] in held:
                pred_all.append(p); act_all.append(a)
    rho = spearman(pred_all, act_all)
    k = sum(p * a for p, a in zip(pred_all, act_all)) / sum(p * p for p in pred_all)
    rmse = math.sqrt(statistics.mean((k * p - a) ** 2
                                     for p, a in zip(pred_all, act_all)))
    return dict(n=len(pred_all), rho=rho, rmse_scaled=rmse)


def build_start_prior(elements, teams):
    """
    Prior mean start-probability from price as a LEAGUE-WIDE market signal.

    Do NOT normalise price within club: at a promoted club every player is cheap,
    so a club-relative rank makes the cheapest squad filler at Coventry look as
    nailed as Haaland.  Instead we regress start-rate on the player's price
    percentile *within his position across the whole league* - the calibration
    targets below are read straight off the players who actually have minutes
    (see the quartile table in the repo notes: cheap25 ~0.2-0.3 of games started,
    top25 ~0.6-0.7).

    A player with zero PL minutes gets that price-implied prior but a much weaker
    pseudo-count (see `conc` at the call site), so his start probability stays
    genuinely uncertain rather than being asserted.
    """
    by_pos = defaultdict(list)
    for el in elements:
        by_pos[el["element_type"]].append(el["now_cost"])
    for k in by_pos:
        by_pos[k].sort()
    out = {}
    for el in elements:
        arr = by_pos[el["element_type"]]
        c = el["now_cost"]
        # price percentile within position (midpoint of ties)
        lo = sum(1 for v in arr if v < c)
        hi = sum(1 for v in arr if v <= c)
        pct = (lo + hi) / (2.0 * len(arr))
        out[el["id"]] = 0.14 + 0.62 * pct        # ~0.15 bottom .. ~0.75 top
    return out


# --------------------------------------------------------------- main pipeline

def main():
    global KAPPA
    t0 = time.time()
    boot, fixtures, teams = load()
    elements = boot["elements"]
    fx, gws = fixture_table(fixtures, HORIZON)
    print(f"Horizon GW{gws[0]}-{gws[-1]} ({len(gws)} GWs), {len(elements)} players.")

    # club strength z-score (covariate at the club level of the hierarchy)
    st = {t["id"]: (t["strength_overall_home"] + t["strength_overall_away"]) / 2.0
          for t in teams.values()}
    mus, sds = statistics.mean(st.values()), statistics.pstdev(st.values())
    z = {k: (v - mus) / sds for k, v in st.items()}

    # ---- assemble MCMC data ----
    pg, pa = [], []
    for el in elements:
        e90 = el["minutes"] / 90.0
        xg = fnum(el.get("expected_goals"))
        xa = fnum(el.get("expected_assists"))
        yg = BLEND_XG * xg + BLEND_CNT * el.get("goals_scored", 0)
        ya = BLEND_XG * xa + BLEND_CNT * el.get("assists", 0)
        base = dict(pos=el["element_type"], club=el["team"], e=e90, z=z[el["team"]])
        pg.append(dict(base, y=yg))
        pa.append(dict(base, y=ya))

    prior_g = {1: 0.005, 2: 0.05, 3: 0.13, 4: 0.30}
    prior_a = {1: 0.005, 2: 0.06, 3: 0.13, 4: 0.13}

    print("Running Metropolis-Hastings for goal rates...")
    draws_g = fit_hierarchy(pg, "goals", prior_g)
    print("Running Metropolis-Hastings for assist rates...")
    draws_a = fit_hierarchy(pa, "assists", prior_a)
    D = min(len(draws_g), len(draws_a))
    print(f"MCMC done in {time.time()-t0:.0f}s ({D} joint draws).")

    # ---- shrinkage diagnostic: raw xG90 vs posterior mean rate ----
    post_g = [statistics.mean(draws_g[d][i] for d in range(D))
              for i in range(len(elements))]
    print("\nShrinkage check (raw xG90 -> posterior xG90; low-minute players pull in):")
    show = sorted(range(len(elements)),
                  key=lambda i: -fnum(elements[i].get("expected_goals_per_90")))
    picked = [i for i in show if elements[i]["minutes"] < 700][:6] + \
             [i for i in show if elements[i]["minutes"] > 2500][:6]
    for i in picked:
        el = elements[i]
        raw = fnum(el.get("expected_goals_per_90"))
        print(f"    {el['web_name'][:16]:17}{POS[el['element_type']]:4}"
              f"{teams[el['team']]['short_name']:5}"
              f"mins {el['minutes']:5}  raw {raw:.3f} -> post {post_g[i]:.3f}"
              f"  ({100*(post_g[i]-raw)/max(raw,1e-6):+.0f}%)")

    # ---- conjugate posteriors for the nuisance rates ----
    start_prior = build_start_prior(elements, teams)

    # team goals-conceded per 90 : Gamma-Poisson, prior mean from strength
    team_gc_y, team_gc_e = defaultdict(float), defaultdict(float)
    for el in elements:
        if el["minutes"] > 0:
            team_gc_y[el["team"]] += 0.72 * fnum(el.get("expected_goals_conceded")) \
                                     + 0.28 * el.get("goals_conceded", 0)
            team_gc_e[el["team"]] += el["minutes"] / 90.0
    # every outfield+GK player double counts the team's concessions -> normalise
    # by 11 players on the pitch
    team_gc = {}
    for t in teams:
        yv = team_gc_y.get(t, 0.0) / 11.0
        ev = team_gc_e.get(t, 0.0) / 11.0
        pri_mean = 1.40 * math.exp(-0.30 * z[t])       # weak clubs concede more
        a0, b0 = 6.0, 6.0 / pri_mean                   # ~6 games of prior weight
        team_gc[t] = (a0 + yv, b0 + ev)                # Gamma(shape, rate)

    # per-player conjugate nuisances
    pdat = {}
    for el in elements:
        pid = el["id"]
        e90 = el["minutes"] / 90.0
        p0 = start_prior[pid]
        if el["minutes"] > 0:
            k, nn = el.get("starts", 0), 38
            conc = 9.0
        else:
            k, nn = 0, 0                                # no PL evidence at all
            conc = 7.0
        a = conc * p0 + k
        b = conc * (1 - p0) + max(0, nn - k)
        sv = el.get("saves", 0)
        yc = el.get("yellow_cards", 0)
        avail, note = availability(el)
        tgc90 = team_gc[el["team"]][0] / team_gc[el["team"]][1]
        pdat[pid] = dict(
            el=el, etype=el["element_type"], club=el["team"],
            price=el["now_cost"] / 10.0, name=el["web_name"],
            team=teams[el["team"]]["short_name"], status=el["status"],
            beta_a=a, beta_b=b, e90=e90, avail=avail, note=note,
            dc=dc_rate_proxy(el, tgc90, el["element_type"]),
            sv_a=2.0 + sv, sv_b=(2.0 / 2.6) + e90,      # saves/90 Gamma
            yc_a=1.0 + yc, yc_b=(1.0 / 0.16) + e90,     # cards/90 Gamma
        )

    idx_of = {el["id"]: i for i, el in enumerate(elements)}

    # ---- FINDING 1: BACKTEST (the headline number) ---------------------------
    print("\n" + "=" * 78)
    print("BACKTEST - posterior valuation vs realised total_points (held out)")
    print("=" * 78)
    bt = backtest(elements, teams, draws_g, draws_a, D, z, team_gc, pdat, idx_of)
    print(f"  in-sample  (>=900 mins, status a, n={bt['n']}):")
    print(f"    Spearman rho = {bt['rho']:.3f}   Pearson r = {bt['r']:.3f}")
    print(f"    RMSE = {bt['rmse']:.1f} pts (raw scale), "
          f"{bt['rmse_scaled']:.1f} pts after global rescale x{bt['scale']:.2f}")

    # naive baselines on the same n, for honest context
    keep = bt["keep"]
    act = bt["act"]
    for label, fn in [
        ("ppg x 38", lambda el: fnum(el.get("points_per_game")) * 38),
        ("minutes only", lambda el: float(el["minutes"])),
        ("ict_index", lambda el: fnum(el.get("ict_index"))),
        ("bps", lambda el: float(el.get("bps", 0))),
    ]:
        pv = [fn(el) for i, el in keep]
        print(f"    baseline {label:14} rho = {spearman(pv, act):.3f}")

    print("  out-of-sample (2-fold, HELD-OUT CLUBS - individual rates unseen):")
    oos = backtest_oos(elements, teams, z, prior_g, prior_a, pdat, team_gc)
    print(f"    Spearman rho = {oos['rho']:.3f}  RMSE = {oos['rmse_scaled']:.1f} "
          f"pts (n={oos['n']})")
    print(f"  ORCHESTRATOR BASELINE to beat (in-sample) = 0.899  ->  "
          f"ours {bt['rho']:.3f} "
          f"({'BEATS' if bt['rho'] > 0.899 else 'DOES NOT BEAT'})")

    # ---- posterior-predictive simulation ------------------------------------
    print("\nPosterior-predictive simulation over GW1-6...")
    # FINDING 2: candidacy is now driven by MODELLED availability, not status=='a'.
    # Anyone with a non-zero chance of featuring in the horizon is priced, and the
    # availability multiplier does the work inside the simulation.
    cand = [el for el in elements if max(pdat[el["id"]]["avail"]) > 0.0]
    vecs = {}   # pid -> list of D total 6-GW point totals

    for d in range(D):
        gd, ad = draws_g[d], draws_a[d]
        # club-level shared defensive events for this draw
        cs = {}
        gc = {}
        for t in teams:
            sh, rt = team_gc[t]
            lam_t = random.gammavariate(sh, 1.0 / rt)
            for gi, (diff, home) in enumerate(fx.get(t, [])):
                lam = lam_t * math.exp(0.20 * (diff - 3)) * (0.90 if home else 1.10)
                c = pois(lam)
                gc[(t, gi)] = c
                cs[(t, gi)] = (c == 0)
        # DefCon: one league-wide multiplicative shock per draw, so the *rule's*
        # overall generosity stays uncertain while per-player differences come
        # from the proxy. DC_PTS lets us run the 0 / +1 / +2 sensitivity.
        dc_shock = random.gammavariate(6.0, 1.0 / 6.0)

        for el in cand:
            pid = el["id"]
            pd = pdat[pid]
            i = idx_of[pid]
            et = pd["etype"]
            lam_g = gd[i]
            lam_a = ad[i]
            p_start = random.betavariate(pd["beta_a"], pd["beta_b"])
            sv90 = random.gammavariate(pd["sv_a"], 1.0 / pd["sv_b"]) if et == 1 else 0.0
            yc90 = random.gammavariate(pd["yc_a"], 1.0 / pd["yc_b"])
            dc_p = min(0.95, pd["dc"] * dc_shock)
            av = pd["avail"]
            tot = 0.0
            for gi, (diff, home) in enumerate(fx.get(pd["club"], [])):
                am = math.exp(-0.19 * (diff - 3)) * (1.07 if home else 0.94)
                # per-GW availability gates the start probability (Finding 2)
                p_start_gw = p_start * (av[gi] if gi < len(av) else av[-1])
                u = random.random()
                if u < p_start_gw:
                    frac, pts = 1.0, 2.0
                    full = True
                elif u < p_start_gw + 0.30 * (1 - p_start_gw):
                    frac, pts = 0.30, 1.0
                    full = False
                else:
                    continue
                g = pois(lam_g * am * frac)
                a = pois(lam_a * am * frac)
                pts += g * GOAL_PTS[et] + a * ASSIST_PTS
                clean = full and cs[(pd["club"], gi)]
                if clean:
                    pts += CS_PTS[et]
                if et in (1, 2) and full:
                    pts -= gc[(pd["club"], gi)] // 2
                if et == 1 and full:
                    pts += int(pois(sv90 * math.exp(0.20 * (diff - 3))) / 3)
                if DC_PTS and full and random.random() < dc_p:
                    pts += DC_PTS
                if random.random() < yc90 * frac:
                    pts -= 1
                # bonus points (BPS proxy: bonus tracks returns)
                pts += 1.15 * g + 0.55 * a + (0.35 if (clean and et in (1, 2)) else 0.0)
                tot += pts
            vecs.setdefault(pid, []).append(tot)

    print(f"Simulation done ({time.time()-t0:.0f}s total).")

    # ---- per-player posterior summaries ----
    players = []
    for el in cand:
        v = vecs[el["id"]]
        sv = sorted(v)
        players.append(dict(
            pid=el["id"], name=pdat[el["id"]]["name"], team=pdat[el["id"]]["team"],
            club=el["team"], etype=el["element_type"], pos=POS[el["element_type"]],
            price=el["now_cost"] / 10.0, own=fnum(el.get("selected_by_percent")),
            status=el["status"], avail=pdat[el["id"]]["avail"],
            note=pdat[el["id"]]["note"], chance=el.get("chance_of_playing_next_round"),
            mean=statistics.mean(v), sd=statistics.pstdev(v),
            p10=sv[int(0.10 * len(sv))], p50=sv[len(sv) // 2],
            p90=sv[int(0.90 * len(sv))], vec=v,
        ))
    by_pid = {p["pid"]: p for p in players}

    print("\nTop 18 by posterior mean 6-GW points:")
    for p in sorted(players, key=lambda r: -r["mean"])[:18]:
        print(f"  {p['pos']:3} {p['name'][:16]:17}{p['team']:4} £{p['price']:4.1f} "
              f"mean {p['mean']:5.1f}  sd {p['sd']:4.1f}  90% CI "
              f"[{p['p10']:5.1f},{p['p90']:5.1f}]  /£m {p['mean']/p['price']:5.2f}")

    # ---- candidate pruning (keep search tractable) ----
    pool, seen = [], set()
    for et in (1, 2, 3, 4):
        grp = [p for p in players if p["etype"] == et]
        grp.sort(key=lambda r: -(r["mean"] - KAPPA * r["sd"]))
        keep = grp[:34]
        # plus the cheapest few per position for legal bench fodder
        cheap = sorted(grp, key=lambda r: (r["price"], -r["mean"]))[:10]
        for p in keep + cheap:
            if p["pid"] not in seen:
                seen.add(p["pid"]); pool.append(p)
    print(f"\nSearch pool: {len(pool)} players.")

    # ------------------------------------------------------------ XI + scoring
    FORMS = [(d, m, f) for d in (3, 4, 5) for m in (2, 3, 4, 5) for f in (1, 2, 3)
             if d + m + f == 10]

    def pick_xi(squad):
        # rank within position by the same risk-adjusted score the objective uses
        def key(r):
            return -(r["mean"] - KAPPA * r["sd"])
        gk = sorted([p for p in squad if p["etype"] == 1], key=key)
        de = sorted([p for p in squad if p["etype"] == 2], key=key)
        mi = sorted([p for p in squad if p["etype"] == 3], key=key)
        fw = sorted([p for p in squad if p["etype"] == 4], key=key)
        best, bs = None, -1e18
        for (nd, nm, nf) in FORMS:
            if len(de) < nd or len(mi) < nm or len(fw) < nf:
                continue
            sel = de[:nd] + mi[:nm] + fw[:nf] + gk[:1]
            s = sum(p["mean"] - KAPPA * p["sd"] for p in sel)
            if s > bs:
                bs, best = s, (gk[:1] + de[:nd] + mi[:nm] + fw[:nf], (nd, nm, nf))
        return best

    def objective(squad, want_detail=False):
        r = pick_xi(squad)
        if r is None:
            return -1e18 if not want_detail else None
        xi, form = r
        base = [0.0] * D
        for p in xi:
            v = p["vec"]
            for k in range(D):
                base[k] += v[k]
        # captain choice is part of the objective: pick the armband that maximises
        # the same risk-adjusted criterion, not merely the highest mean.  Only the
        # top few by mean can ever win, so we score just those (keeps the inner
        # loop of the hill climb affordable).
        cands = sorted(xi, key=lambda p: -p["mean"])[:4]
        best_c, best_co, best_acc = None, -1e18, None
        for p in cands:
            v = p["vec"]
            acc = [base[k] + v[k] for k in range(D)]
            o = statistics.mean(acc) - KAPPA * statistics.pstdev(acc)
            if o > best_co:
                best_c, best_co, best_acc = p, o, acc
        capt, acc = best_c, best_acc
        mean = statistics.mean(acc)
        sd = statistics.pstdev(acc)
        xids = {p["pid"] for p in xi}
        bench = [p for p in squad if p["pid"] not in xids]
        bm = sum(p["mean"] for p in bench)
        obj = mean - KAPPA * sd + BENCH_W * bm
        if want_detail:
            s = sorted(acc)
            vice = max((p for p in xi if p["pid"] != capt["pid"]),
                       key=lambda p: p["mean"])
            return dict(obj=obj, mean=mean, sd=sd, xi=xi, form=form, capt=capt,
                        vice=vice, bench=bench, p05=s[int(0.05 * D)], p50=s[D // 2],
                        p95=s[int(0.95 * D)], dist=acc)
        return obj

    def legal(squad):
        if len(squad) != 15:
            return False
        cnt = defaultdict(int)
        for p in squad:
            cnt[p["etype"]] += 1
        if (cnt[1], cnt[2], cnt[3], cnt[4]) != (2, 5, 5, 3):
            return False
        if sum(p["price"] for p in squad) > 100.0 + 1e-9:
            return False
        cc = defaultdict(int)
        for p in squad:
            cc[p["club"]] += 1
            if cc[p["club"]] > 3:
                return False
        return True

    # ------------------------------------------------------------ greedy seed
    NEED = {1: 2, 2: 5, 3: 5, 4: 3}

    def greedy(jitter=0.0):
        squad, spend = [], 0.0
        cc = defaultdict(int)
        need = dict(NEED)
        # value ranking with a risk-adjusted per-million score
        have = set()
        while sum(need.values()) > 0:
            slots_left = sum(need.values()) - 1
            best, bs = None, -1e18
            for p in pool:
                if need[p["etype"]] == 0 or p["pid"] in have:
                    continue
                if cc[p["club"]] >= 3:
                    continue
                if spend + p["price"] + 4.0 * slots_left > 100.0 + 1e-9:
                    continue
                v = (p["mean"] - KAPPA * p["sd"]) / p["price"]
                v *= 1.0 + jitter * random.gauss(0, 1)
                if v > bs:
                    bs, best = v, p
            if best is None:
                return None
            squad.append(best); spend += best["price"]
            have.add(best["pid"])
            cc[best["club"]] += 1; need[best["etype"]] -= 1
        return squad if legal(squad) else None

    def hill(squad, passes=14):
        cur = objective(squad)
        improved = True
        it = 0
        while improved and it < passes:
            improved = False
            it += 1
            for si in range(15):
                have = {p["pid"] for p in squad}
                out = squad[si]
                for cnd in pool:
                    if cnd["etype"] != out["etype"] or cnd["pid"] in have:
                        continue
                    trial = squad[:si] + [cnd] + squad[si + 1:]
                    if not legal(trial):
                        continue
                    o = objective(trial)
                    if o > cur + 1e-9:
                        squad, cur = trial, o
                        out = squad[si]
                        have = {p["pid"] for p in squad}
                        improved = True
        return squad, cur

    print("Optimising (greedy seed + multi-restart hill climb)...")
    # FINDING 4: >=20 random restarts, and REPORT THE SPREAD. A wide spread means
    # the single reported squad is luck rather than optimisation.
    N_RESTART = 24
    best_squad, best_obj = None, -1e18
    finals = []
    for r in range(N_RESTART):
        s = greedy(jitter=0.0 if r == 0 else 0.08 + 0.02 * (r % 12))
        if s is None:
            continue
        s, o = hill(s)
        finals.append(o)
        if o > best_obj:
            best_squad, best_obj = s, o
    finals.sort(reverse=True)
    print(f"  {len(finals)} restarts: best {finals[0]:.1f}  median "
          f"{statistics.median(finals):.1f}  worst {finals[-1]:.1f}  "
          f"sd {statistics.pstdev(finals):.2f}")
    print(f"  spread best-worst = {finals[0]-finals[-1]:.1f} pts "
          f"({100*(finals[0]-finals[-1])/finals[0]:.1f}% of objective); "
          f"top-5 = {', '.join(f'{v:.1f}' for v in finals[:5])}")
    n_at_best = sum(1 for v in finals if v > finals[0] - 0.5)
    print(f"  {n_at_best}/{len(finals)} restarts landed within 0.5 pts of best")

    # two-swap polish
    def two_swap(squad, cur):
        have = {p["pid"] for p in squad}
        for a in range(15):
            for b in range(a + 1, 15):
                for c1 in pool:
                    if c1["etype"] != squad[a]["etype"] or c1["pid"] in have:
                        continue
                    for c2 in pool:
                        if (c2["etype"] != squad[b]["etype"] or c2["pid"] in have
                                or c2["pid"] == c1["pid"]):
                            continue
                        trial = list(squad)
                        trial[a], trial[b] = c1, c2
                        if not legal(trial):
                            continue
                        o = objective(trial)
                        if o > cur + 1e-9:
                            return trial, o, True
        return squad, cur, False

    # restrict 2-swap to a smaller elite pool for runtime
    elite = sorted(pool, key=lambda r: -(r["mean"] - KAPPA * r["sd"]) / r["price"])[:60]
    saved_pool = pool
    pool = elite
    ch = True
    rounds = 0
    while ch and rounds < 3:
        best_squad, best_obj, ch = two_swap(best_squad, best_obj)
        rounds += 1
        if ch:
            best_squad, best_obj = hill(best_squad, passes=6)
    pool = saved_pool
    best_squad, best_obj = hill(best_squad, passes=8)

    det = objective(best_squad, want_detail=True)

    # ---- ABLATION: what would a risk-blind (mean-only) optimiser have picked? --
    # Same posterior valuations, same search, but kappa = 0 - so the ONLY
    # difference is whether uncertainty is priced. Both squads are then scored on
    # the identical posterior-predictive distribution, which is the honest way to
    # ask whether the risk term bought anything.
    kappa_real = KAPPA
    KAPPA = 0.0
    naive, naive_obj = None, -1e18
    for r in range(4):
        s = greedy(jitter=0.0 if r == 0 else 0.18)
        if s is None:
            continue
        s, o = hill(s, passes=10)
        if o > naive_obj:
            naive, naive_obj = s, o
    KAPPA = kappa_real
    naive_det = objective(naive, want_detail=True) if naive else None

    # The kappa=0 optimum is a legitimate extra starting point for the real
    # objective. Polishing from it and keeping the better result guards against
    # the hill climb having stalled in a local optimum (it did, first time round).
    if naive:
        alt, alt_obj = hill(list(naive), passes=10)
        if alt_obj > best_obj:
            print(f"  (polished mean-only seed improved obj "
                  f"{best_obj:.1f} -> {alt_obj:.1f}; adopted)")
            best_squad, best_obj = alt, alt_obj
            det = objective(best_squad, want_detail=True)

    # captain / vice come straight from the posterior objective
    xi = det["xi"]
    capt, vice = det["capt"], det["vice"]

    # ---------------------------------------------------------------- reporting
    print("\n" + "=" * 92)
    print("FINAL SQUAD - Bayesian hierarchical MCMC / posterior-predictive")
    print("=" * 92)
    order = {1: 0, 2: 1, 3: 2, 4: 3}
    xi_ids = {p["pid"] for p in xi}
    rows = sorted(best_squad, key=lambda p: (p["pid"] not in xi_ids,
                                             order[p["etype"]], -p["mean"]))
    print(f"{'POS':4}{'PLAYER':17}{'CLUB':5}{'£m':>6}{'E[pts]':>8}{'sd':>6}"
          f"{'90% CI':>15}{'XI':>5}  ROLE")
    for p in rows:
        role = "C" if p is capt else ("V" if p is vice else "")
        print(f"{p['pos']:4}{p['name'][:16]:17}{p['team']:5}{p['price']:>6.1f}"
              f"{p['mean']:>8.1f}{p['sd']:>6.1f}"
              f"{'[%.0f,%.0f]' % (p['p10'], p['p90']):>15}"
              f"{'XI' if p['pid'] in xi_ids else 'BN':>5}  {role}")
    nd, nm, nf = det["form"]
    spend = sum(p["price"] for p in best_squad)
    cc = defaultdict(int)
    for p in best_squad:
        cc[p["team"]] += 1
    print(f"\nFormation {nd}-{nm}-{nf} | spend £{spend:.1f}m | "
          f"bank £{100.0-spend:.1f}m")
    print("Clubs: " + ", ".join(f"{k}:{v}" for k, v in sorted(cc.items(),
                                                              key=lambda x: -x[1])))
    print(f"\n6-GW XI total (captain doubled) posterior predictive:")
    print(f"  mean {det['mean']:.1f} | sd {det['sd']:.1f} | "
          f"90% CI [{det['p05']:.0f}, {det['p95']:.0f}] | median {det['p50']:.0f}")
    print(f"  objective (mean - {KAPPA}*sd + bench) = {det['obj']:.1f}")

    if naive_det:
        print("\nABLATION - risk-blind (kappa=0) squad, scored on the SAME posterior:")
        print(f"  risk-aware (kappa={kappa_real}) : mean {det['mean']:6.1f}  "
              f"sd {det['sd']:5.1f}  p05 {det['p05']:5.0f}  p95 {det['p95']:5.0f}")
        print(f"  mean-only  (kappa=0)   : mean {naive_det['mean']:6.1f}  "
              f"sd {naive_det['sd']:5.1f}  p05 {naive_det['p05']:5.0f}  "
              f"p95 {naive_det['p95']:5.0f}")
        dsd = det["sd"] - naive_det["sd"]
        dmu = det["mean"] - naive_det["mean"]
        if dmu >= 0 and dsd <= 0:
            verdict = "risk-aware dominates (better mean AND lower sd)"
        elif dmu >= 0:
            verdict = "risk-aware wins on mean; sd essentially unchanged"
        elif dsd < 0:
            verdict = f"traded {dmu:+.1f} mean for {dsd:+.1f} sd"
        else:
            verdict = "no gain - risk term not paying here"
        print(f"  delta: mean {dmu:+.1f}, sd {dsd:+.1f}  ->  {verdict}")
        dn = {p["pid"] for p in naive} ^ {p["pid"] for p in best_squad}
        if dn:
            print("  only in risk-aware: " + ", ".join(
                sorted(p["name"] for p in best_squad if p["pid"] in dn)))
            print("  only in mean-only : " + ", ".join(
                sorted(p["name"] for p in naive if p["pid"] in dn)))

    # ---- same-club stack correlation audit (cross-position vs same-position) --
    def pcorr(a, b):
        ma, mb = statistics.mean(a), statistics.mean(b)
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        den = math.sqrt(sum((x - ma) ** 2 for x in a)
                        * sum((y - mb) ** 2 for y in b))
        return num / den if den else 0.0

    stacks = defaultdict(list)
    for p in best_squad:
        stacks[p["team"]].append(p)
    print("\nSTACK AUDIT - realised posterior correlation inside same-club groups:")
    sp, xp = [], []
    for club, mem in sorted(stacks.items()):
        if len(mem) < 2:
            continue
        parts = []
        for i in range(len(mem)):
            for j in range(i + 1, len(mem)):
                c = pcorr(mem[i]["vec"], mem[j]["vec"])
                same = mem[i]["etype"] == mem[j]["etype"]
                (sp if same else xp).append(c)
                parts.append(f"{mem[i]['name'][:9]}~{mem[j]['name'][:9]} "
                             f"{c:+.2f}{'(same-pos)' if same else ''}")
        print(f"  {club} x{len(mem)}: " + "; ".join(parts))
    if sp:
        print(f"  mean same-position pair corr = {statistics.mean(sp):+.3f} "
              f"(n={len(sp)})")
    if xp:
        print(f"  mean cross-position pair corr = {statistics.mean(xp):+.3f} "
              f"(n={len(xp)})")

    # ---- availability audit (Finding 2): who got in because of the new model? --
    print("\nAVAILABILITY AUDIT (Finding 2) - flagged players now priced, not zeroed:")
    watch = sorted((p for p in players if p["status"] != "a"),
                   key=lambda r: -r["mean"])[:8]
    for p in watch:
        inn = "IN SQUAD" if any(q["pid"] == p["pid"] for q in best_squad) else ""
        print(f"  {p['pos']:3} {p['name'][:15]:16}{p['team']:5}£{p['price']:4.1f} "
              f"st={p['status']} avail={['%.2f'%v for v in p['avail']]} "
              f"E={p['mean']:5.1f} {p['note'][:26]:27}{inn}")

    # constraint self-check
    ct = defaultdict(int)
    for p in best_squad:
        ct[p["etype"]] += 1
    print("\nCONSTRAINT SELF-CHECK")
    checks = [
        ("15 players", len(best_squad) == 15, f"{len(best_squad)}"),
        ("2 GK / 5 DEF / 5 MID / 3 FWD",
         (ct[1], ct[2], ct[3], ct[4]) == (2, 5, 5, 3),
         f"{ct[1]}/{ct[2]}/{ct[3]}/{ct[4]}"),
        ("spend <= 100.0", spend <= 100.0 + 1e-9, f"£{spend:.1f}m"),
        ("max 3 per club", max(cc.values()) <= 3, f"max {max(cc.values())}"),
        ("XI = 11", len(xi) == 11, f"{len(xi)}"),
        ("XI shape 1GK/3-5D/2-5M/1-3F",
         nd in (3, 4, 5) and nm in (2, 3, 4, 5) and nf in (1, 2, 3), f"1-{nd}-{nm}-{nf}"),
        # Spec says PREFER status 'a' and FLAG any doubt - so this is reported as
        # a flag, and separately we assert nobody is unavailable for all 6 GWs.
        ("all status 'a' (else flagged below)",
         all(p["status"] == "a" for p in best_squad),
         ",".join(sorted({p["status"] for p in best_squad}))),
        ("nobody unavailable for the whole horizon",
         all(max(p["avail"]) > 0 for p in best_squad),
         f"min max-avail {min(max(p['avail']) for p in best_squad):.2f}"),
        ("XI all available for GW1",
         all(p["avail"][0] > 0 for p in xi),
         f"min GW1 avail {min(p['avail'][0] for p in xi):.2f}"),
        ("captain in XI", capt["pid"] in xi_ids, capt["name"]),
    ]
    for nme, ok, val in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {nme:34} {val}")

    # benchmark vs the repo baseline EP model's own top-15 style build
    try:
        base = {}
        for r in csv.DictReader(open(DATA + "/projections.csv")):
            base[int(r["id"])] = float(r["ep"])
        print("\nBaseline-EP (projections.csv) view of our picks:")
        for p in rows[:15]:
            print(f"  {p['name'][:16]:17} bayes {p['mean']:5.1f}  baseline "
                  f"{base.get(p['pid'], float('nan')):5.1f}")
    except Exception as ex:
        print("baseline compare skipped:", ex)

    print(f"\nTotal runtime {time.time()-t0:.0f}s")
    return best_squad, det


if __name__ == "__main__":
    main()
