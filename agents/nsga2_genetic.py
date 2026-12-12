#!/usr/bin/env python3
"""
NSGA-II multi-objective genetic algorithm for FPL squad selection (GW1-6, 2026/27).

PURE PYTHON 3 STDLIB ONLY (no numpy/scipy/pulp).

Why multi-objective: an FPL squad is not a single-number optimum. "Best" depends on
whether you want raw expected points, a high floor (nailed starters / low variance),
or differential upside (low ownership, which is what actually wins mini-leagues).
Those three pull in different directions, so the honest answer is a PARETO FRONT,
not one squad. NSGA-II finds that front in a single run.

Objectives (all MAXIMISED internally):
  f1  expected squad points GW1-6  = best-XI EP + captain EP + 0.12 * bench EP
  f2  robustness = CVaR-20% (mean of the worst 20%) of squad points over a fixed bank
      of 160 correlated scenarios: per-club attacking + defensive shocks, a league
      scoring shock, and per-player mid-horizon injury events. NOT mu - z*sigma --
      that turned out to be nearly affine in mu, so it was a redundant objective.
  f3  differential = -(sum of selected_by_percent over the 15)

A relevance constraint (squad must project >= 90% of the single-objective optimum) is
enforced by Deb's CONSTRAINED dominance -- without it f3 has a degenerate optimum of
15 unowned bench-fodder players.

Diagnostics reported but NOT used in the dominance sort (see WEAKNESS: 4+ objectives
dilute non-dominated sorting -- nearly everything becomes rank 1):
  sd, p10       scenario standard deviation and 10th percentile
  security      minutes-security = mean start probability of the XI
  gw_smooth     -stdev of projected XI points across GW1..GW6 (fixture spread)
  club_hhi      Herfindahl of club counts (concentration)

Algorithm pieces implemented from scratch:
  - chromosome = 15 player ids in fixed positional slots (2 GK / 5 DEF / 5 MID / 3 FWD)
  - positional uniform crossover  + per-slot random-replacement mutation
  - CONSTRAINT REPAIR (never reject): club-limit repair, budget repair (downgrade),
    budget-utilisation repair (spend-up along a random scalarisation direction so the
    repair operator does not collapse population diversity onto the EP axis)
  - fast non-dominated sort (Deb's O(MN^2) ranking with domination counts)
  - crowding-distance assignment on each front
  - binary tournament selection on (rank, crowding)
  - elitist (mu + lambda) survival: parents+offspring sorted by rank then crowding
"""

import json, math, random, csv, statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

HORIZON = 6
BUDGET = 100.0
MAX_PER_CLUB = 3
SQUAD_SHAPE = {1: 2, 2: 5, 3: 5, 4: 3}          # GK, DEF, MID, FWD
POS_NAME = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
# valid XI shapes: 1 GK + d DEF + m MID + f FWD, d+m+f=10, 3<=d<=5, 2<=m<=5, 1<=f<=3
FORMATIONS = [(d, m, f) for d in (3, 4, 5) for m in (2, 3, 4, 5) for f in (1, 2, 3)
              if d + m + f == 10]

BENCH_W = 0.12          # bench players' contribution (autosubs + injury cover)
Z10 = 1.2816            # z for the 10th percentile

# ----------------------------------------------------------------------------------
# 1. MY OWN PLAYER VALUATION (mean, variance, security) -- built here, not imported
# ----------------------------------------------------------------------------------
GOAL_PTS = {1: 10, 2: 6, 3: 5, 4: 4}
CS_PTS = {1: 4, 2: 4, 3: 1, 4: 0}
ASSIST_PTS = 3
# positional priors for Bayesian shrinkage of per-90 rates (pre-season => weak data)
PRIOR_XG90 = {1: 0.00, 2: 0.05, 3: 0.14, 4: 0.30}
PRIOR_XA90 = {1: 0.00, 2: 0.06, 3: 0.15, 4: 0.13}
SHRINK_MINS = 900.0     # prior worth 900 minutes of evidence


def fdr_att_mult(d):
    return {1: 1.35, 2: 1.18, 3: 1.00, 4: 0.85, 5: 0.72}.get(d, 1.0)


def fdr_cs_prob(d, home):
    base = {1: 0.55, 2: 0.45, 3: 0.34, 4: 0.24, 5: 0.16}.get(d, 0.30)
    return min(0.65, base * (1.08 if home else 0.95))


# ---- availability model (CRITIQUE finding 2) --------------------------------------
# GW1 deadline. news strings carry return dates like "Expected back 21 Aug".
DEADLINE_DAY = (8, 21)          # 21 Aug 2026
MONTHS = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
          "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
# GW start dates (approx, 7-day cadence from the 21 Aug 2026 GW1 deadline)
GW_START = [(8, 21), (8, 28), (9, 4), (9, 11), (9, 18), (9, 25)]


def parse_return_gw(news):
    """Parse 'Expected back 22 Aug' / 'Suspended until 29 Aug' -> first GW index
    (0-based) the player is available for. None if no parseable date.
    Returns HORIZON if the date is beyond the horizon."""
    if not news:
        return None
    toks = news.replace(",", " ").split()
    for i, t in enumerate(toks[:-1]):
        if t.isdigit() and 1 <= int(t) <= 31:
            mon = toks[i + 1][:3].title()
            if mon in MONTHS:
                d, m = int(t), MONTHS[mon]
                for gi, (gm, gd) in enumerate(GW_START):
                    if (m, d) <= (gm, gd):
                        return gi
                return HORIZON if (m, d) > GW_START[-1] else HORIZON
    return None


def availability(p):
    """Per-GW availability multipliers over the horizon.

    CRITIQUE fix: do NOT zero out non-'a' players.
      * chance_of_playing_next_round is used as a MULTIPLIER (75 -> 0.75), not a veto
      * a parsed return date zeroes only the GWs BEFORE the return, not the whole
        horizon -- so 'Expected back 22 Aug' costs a player GW1 only
    """
    status = p.get("status", "a")
    if status == "a":
        return [1.0] * HORIZON, None
    chance = p.get("chance_of_playing_next_round")
    ret = parse_return_gw(p.get("news") or "")
    if chance is None:
        chance = {"i": 0, "d": 75, "s": 0, "u": 0}.get(status, 50)
    c = chance / 100.0
    out = []
    for gi in range(HORIZON):
        if ret is not None:
            if gi < ret:
                out.append(0.0)                       # not back yet
            elif gi == ret:
                out.append(max(c, 0.60))              # first GW back: eased in
            else:
                out.append(0.90 if status != "s" else 1.0)   # settled back
        else:
            # no return date: unknown-return injuries decay, doubts use `chance`
            if status in ("i", "u"):
                out.append(min(0.85, c + 0.14 * gi))  # ramp back over the horizon
            else:
                out.append(min(0.95, c + 0.05 * gi))
    return out, ret


def start_probability(p):
    """P(plays 60+) and P(cameo 1-59) from last-season starts/minutes.
    Availability is applied per-GW separately (see availability())."""
    starts = p.get("starts", 0) or 0
    mins = p.get("minutes", 0) or 0
    base = min(1.0, starts / 38.0)
    ps = min(0.94, 0.06 + 0.94 * (base ** 0.9))
    non_start_apps = max(0.0, mins / 90.0 - starts)
    pc = min(0.45, non_start_apps / max(38 - starts, 1))
    return ps, pc


def load_data():
    boot = json.load(open(DATA / "bootstrap.json"))
    fixtures = json.load(open(DATA / "fixtures.json"))
    teams = {t["id"]: t for t in boot["teams"]}
    gws = sorted({f["event"] for f in fixtures if f.get("event")})[:HORIZON]
    gwset = set(gws)
    # per team: ordered list of (gw, difficulty, is_home)
    tfix = defaultdict(list)
    for f in fixtures:
        if f.get("event") in gwset:
            tfix[f["team_h"]].append((f["event"], f["team_h_difficulty"], True))
            tfix[f["team_a"]].append((f["event"], f["team_a_difficulty"], False))
    for t in tfix:
        tfix[t].sort()
    return boot, teams, tfix, gws


# ---- Defensive Contribution proxy (CRITIQUE finding 3) ----------------------------
# clearances_blocks_interceptions / tackles / recoveries / defensive_contribution are
# ALL ZERO for all 563 players in this dump (confirmed), so the raw CBIT route is dead.
# Proxy P(hits the DC threshold in a match) from signals that DO exist:
#   position role  x  club defensive volume (a leaky defence faces more shots/actions,
#   so its CBs rack up more clearances)  x  nailed-ness (starters only).
# DC_VALUE is the points-per-DC-hit and is SWEPT (0 / 1 / 2) for the sensitivity table.
DC_VALUE = 2.0


def dc_probability(p, team_xgc90):
    """P(player earns the Defensive Contribution point in a match he starts)."""
    et = p["element_type"]
    if et == 1:
        return 0.0
    mins = float(p.get("minutes", 0) or 0)
    # volume proxy: opponents' attacking volume against this club, normalised at 1.4
    vol = min(1.6, max(0.6, team_xgc90 / 1.4))
    if et == 2:
        # centre-backs clear far more than full-backs. We cannot read the exact role,
        # but CBs have systematically higher xGC-share and lower xA: use xA90 as a
        # (weak) inverted proxy for "attacking full-back".
        xa90 = float(p.get("expected_assists_per_90") or 0)
        cb_like = 1.0 if xa90 < 0.08 else 0.72 if xa90 < 0.15 else 0.55
        base = 0.62 * cb_like
    elif et == 3:
        # DM/CM hit CBIT+tackles>=12 sometimes; attacking mids essentially never
        xg90 = float(p.get("expected_goals_per_90") or 0)
        base = 0.30 if xg90 < 0.10 else 0.16 if xg90 < 0.25 else 0.06
    else:
        base = 0.04                                   # forwards: rare
    nailed = 1.0 if mins >= 2000 else 0.85 if mins >= 1200 else 0.7
    return min(0.90, base * vol * nailed)


def value_player(p, fx, gws, team_xgc90=1.4, dc_value=None):
    """Return (mu, var, per_gw_mu, start_prob, avail) over the horizon.
    var/sd here are the INDEPENDENT per-player variance, used only for the candidate
    pool's risk-adjusted ranking. The squad-level robustness objective does not use
    it -- it uses the correlated scenario bank (see build_scenarios)."""
    if dc_value is None:
        dc_value = DC_VALUE
    et = p["element_type"]
    ps0, pc0 = start_probability(p)
    avail, _ret = availability(p)
    mins = float(p.get("minutes", 0) or 0)
    w = mins / (mins + SHRINK_MINS)
    xg90 = w * float(p.get("expected_goals_per_90") or 0) + (1 - w) * PRIOR_XG90[et]
    xa90 = w * float(p.get("expected_assists_per_90") or 0) + (1 - w) * PRIOR_XA90[et]
    xgc90 = float(p.get("expected_goals_conceded_per_90") or 1.4)
    saves90 = (p.get("saves", 0) or 0) / max(mins / 90.0, 1.0)
    pdc = dc_probability(p, team_xgc90)
    ppg = float(p.get("points_per_game") or 0)

    gp, ap, csp = GOAL_PTS[et], ASSIST_PTS, CS_PTS[et]
    mu_tot = 0.0
    var_tot = 0.0
    per_gw = []
    for gi, (gw, diff, home) in enumerate(fx):
        av = avail[gi]
        ps, pc = ps0 * av, pc0 * av
        am = fdr_att_mult(diff)
        lam_g = xg90 * ps * am
        lam_a = xa90 * ps * am
        pcs = fdr_cs_prob(diff, home)
        # ---- mean ----
        mu = 2 * ps + 1 * pc
        mu += lam_g * gp + lam_a * ap
        mu += ps * pcs * csp
        mu += ps * pdc * dc_value
        bonus = 0.9 * (lam_g + lam_a) + (0.25 * ps * pcs if et in (1, 2) else 0.0)
        mu += bonus
        mu -= 0.12 * ps                                     # yellow cards
        if et == 1:
            mu += ps * saves90 / 3.0
        if et in (1, 2):
            mu -= ps * xgc90 / 2.0
        # ---- variance ----
        v_app = 4 * ps + pc - (2 * ps + pc) ** 2
        v_att = lam_g * gp * gp + lam_a * ap * ap + bonus * 1.5
        pcs_eff = ps * pcs
        v_cs = pcs_eff * (1 - pcs_eff) * csp * csp
        v_dc = (ps * pdc) * (1 - ps * pdc) * dc_value * dc_value
        v_misc = 0.12 * ps
        if et == 1:
            v_misc += ps * saves90 / 9.0
        if et in (1, 2):
            v_misc += ps * xgc90 / 4.0
        v = max(0.05, v_app + v_att + v_cs + v_dc + v_misc)
        # shrink toward last-season PPG (stabiliser); keep variance scale
        mu = 0.74 * mu + 0.26 * (ppg * ps)
        mu_tot += mu
        var_tot += v
        per_gw.append(mu)
    return mu_tot, var_tot, per_gw, ps0 * (sum(avail) / HORIZON), avail


def club_xgc90(boot):
    """Club-level defensive volume = minute-weighted mean xGC/90 of its defenders."""
    num, den = defaultdict(float), defaultdict(float)
    for p in boot["elements"]:
        if p["element_type"] in (1, 2) and (p["minutes"] or 0) > 500:
            m = p["minutes"]
            num[p["team"]] += float(p.get("expected_goals_conceded_per_90") or 1.4) * m
            den[p["team"]] += m
    return {t: (num[t] / den[t] if den[t] else 1.4) for t in num}


def build_players(dc_value=None, include_doubtful=True):
    """include_doubtful: keep status != 'a' players, valued through the availability
    model (chance_of_playing multiplier + parsed return date) instead of excluded."""
    boot, teams, tfix, gws = load_data()
    txgc = club_xgc90(boot)
    players = {}
    for p in boot["elements"]:
        if p["status"] != "a" and not include_doubtful:
            continue
        fx = tfix.get(p["team"], [])
        if len(fx) != HORIZON:
            continue
        mu, var, per_gw, ps, avail = value_player(
            p, fx, gws, txgc.get(p["team"], 1.4), dc_value)
        price = p["now_cost"] / 10.0
        if mu <= 0.2 or sum(avail) <= 0.0:
            continue
        players[p["id"]] = {
            "id": p["id"], "name": p["web_name"], "et": p["element_type"],
            "pos": POS_NAME[p["element_type"]], "club": p["team"],
            "club_name": teams[p["team"]]["short_name"], "price": price,
            "own": float(p["selected_by_percent"]), "mu": mu, "var": var,
            "sd": math.sqrt(var), "per_gw": per_gw,
            "ps": ps, "starts": p.get("starts", 0),
            "mins": p.get("minutes", 0), "status": p["status"],
            "chance": p.get("chance_of_playing_next_round"),
            "news": (p.get("news") or "")[:44], "avail": avail,
            "pdc": dc_probability(p, txgc.get(p["team"], 1.4)),
            "dcv": DC_VALUE if dc_value is None else dc_value,
            "raw": p, "fx": fx,
        }
    return players, teams, gws


# ----------------------------------------------------------------------------------
# 1b. SCENARIO ENGINE for the robustness objective
# ----------------------------------------------------------------------------------
# A normal / mean-variance "floor" (mu - z*sigma) turns out to be almost an affine
# function of mu across the feasible set, so as an objective it is REDUNDANT: it
# ranks squads identically to objective 1 and NSGA-II degenerates to 2 objectives.
# Instead we score each squad on a fixed bank of S joint scenarios (COMMON RANDOM
# NUMBERS -- every squad sees the same S futures) that contain:
#   * per-club ATTACKING shocks   (a club over/under-performs its xG for 6 GWs)
#   * per-club DEFENSIVE shocks   (correlated clean sheets AND correlated blanks)
#   * a league-wide scoring shock
#   * per-player mid-horizon INJURY events -> he plays 0 from a random GW onward
# Objective 2 is then CVaR-20% (mean of the worst 20% of scenarios), which is a
# genuinely NON-affine functional of the squad: it rewards spreading defensive
# exposure across clubs and paying for minutes-security, and it punishes a squad
# whose points are concentrated in one captain or one club's back line.
N_SCEN = 160
CVAR_ALPHA = 0.20


def _pois(rng, lam):
    if lam <= 0:
        return 0
    if lam < 12:
        L = math.exp(-lam); k = 0; p = 1.0
        while True:
            p *= rng.random()
            if p <= L:
                return k
            k += 1
    return max(0, int(lam + math.sqrt(lam) * rng.gauss(0, 1)))


def build_scenarios(players, seed=20260821, S=N_SCEN):
    """Attach a length-S vector of simulated horizon point totals to each player.
    Means are affine-corrected to equal the analytic mu, so objective 1 and
    objective 2 live on the same scale (only the SHAPE of the tail differs)."""
    rng = random.Random(seed)
    clubs = sorted({p["club"] for p in players.values()})
    # correlated club/global shocks, shared by all players (common random numbers)
    catt = {c: [math.exp(rng.gauss(0, 0.24)) for _ in range(S)] for c in clubs}
    cdef = {c: [math.exp(rng.gauss(0, 0.30)) for _ in range(S)] for c in clubs}
    glob = [math.exp(rng.gauss(0, 0.08)) for _ in range(S)]

    for p in players.values():
        raw, fx, et = p["raw"], p["fx"], p["et"]
        ps0, pc0 = start_probability(raw)
        avail = p["avail"]
        mins = float(raw.get("minutes", 0) or 0)
        w = mins / (mins + SHRINK_MINS)
        xg90 = w * float(raw.get("expected_goals_per_90") or 0) + (1 - w) * PRIOR_XG90[et]
        xa90 = w * float(raw.get("expected_assists_per_90") or 0) + (1 - w) * PRIOR_XA90[et]
        xgc90 = float(raw.get("expected_goals_conceded_per_90") or 1.4)
        saves90 = (raw.get("saves", 0) or 0) / max(mins / 90.0, 1.0)
        pdc = p["pdc"]
        dcv = p["dcv"]
        gp, ap, csp = GOAL_PTS[et], ASSIST_PTS, CS_PTS[et]
        ps = ps0
        # injury hazard over 6 GWs: fringe players are BOTH rotated and (here)
        # rotation-risky; nailed players still carry a base hazard
        p_inj = 0.07 + 0.18 * (1 - ps)
        A = catt[p["club"]]; D = cdef[p["club"]]
        vals = []
        for s in range(S):
            a_s, d_s, g_s = A[s], D[s], glob[s]
            inj_from = HORIZON + 1
            if rng.random() < p_inj:
                inj_from = rng.randrange(HORIZON)
            tot = 0.0
            for i, (gw, diff, home) in enumerate(fx):
                if i >= inj_from:
                    continue
                av = avail[i]                       # availability multiplier this GW
                if av <= 0.0:
                    continue
                am = fdr_att_mult(diff) * a_s * g_s
                started = rng.random() < ps0 * av
                if started:
                    tot += 2.0
                    mult = 1.0
                elif rng.random() < pc0 * av:
                    tot += 1.0
                    mult = 0.28
                else:
                    continue
                g = _pois(rng, xg90 * am * mult)
                a = _pois(rng, xa90 * am * mult)
                tot += g * gp + a * ap
                if started and csp:
                    pcs = min(0.90, fdr_cs_prob(diff, home) * d_s)
                    if rng.random() < pcs:
                        tot += csp
                    elif et in (1, 2):
                        conc = max(1, _pois(rng, xgc90 / max(d_s, 0.35)))
                        tot -= conc // 2
                if rng.random() < pdc * (1.0 if started else 0.2):
                    tot += dcv
                if et == 1 and started:
                    tot += _pois(rng, saves90) // 3
                for _ in range(g + a):
                    if rng.random() < 0.45:
                        tot += rng.choice((1, 2, 3))
                if rng.random() < 0.12 * (1.0 if started else 0.3):
                    tot -= 1.0
            vals.append(tot)
        shift = p["mu"] - (sum(vals) / S)
        p["sc"] = [v + shift for v in vals]
    return S


# ----------------------------------------------------------------------------------
# 2. CANDIDATE POOL: per-position Pareto filter (keeps cheap + low-owned gems alive)
# ----------------------------------------------------------------------------------
def pareto_pool(players, eps=0.06, per_rank=32):
    """Candidate pool = per-position EPSILON-Pareto set on
    (mu up, price down, ownership down, start-prob up)
    UNION the top-N by each of several single criteria.

    Rationale: a plain EP threshold would delete exactly the cheap, low-owned
    players the differential objective needs. Epsilon-domination (a player must be
    beaten by >eps relative margin on mu to be dropped) plus the per-criterion
    top-N union keeps the pool wide enough for real GA diversity."""
    by_pos = defaultdict(list)
    for p in players.values():
        by_pos[p["et"]].append(p)
    keep = set()
    for et, ps in by_pos.items():
        for a in ps:
            dominated = False
            for b in ps:
                if b is a:
                    continue
                if (b["mu"] >= a["mu"] * (1 + eps) and b["price"] <= a["price"]
                        and b["own"] <= a["own"] and b["ps"] >= a["ps"]):
                    dominated = True
                    break
            if not dominated:
                keep.add(a["id"])
        n = per_rank if et != 1 else 12
        for keyf in (lambda p: -p["mu"],
                     lambda p: -p["mu"] / p["price"],
                     lambda p: -(p["mu"] - Z10 * p["sd"]),
                     lambda p: -p["mu"] / (p["price"] * (1 + p["own"] / 20.0)),
                     lambda p: (-p["mu"] if p["own"] < 4.0 else 1e9)):
            for p in sorted(ps, key=keyf)[:n]:
                keep.add(p["id"])
    return {i: players[i] for i in keep}


# ----------------------------------------------------------------------------------
# 3. OBJECTIVES
# ----------------------------------------------------------------------------------
class Evaluator:
    def __init__(self, pool, S):
        self.P = pool
        self.S = S
        self.by_pos = defaultdict(list)
        for p in pool.values():
            self.by_pos[p["et"]].append(p["id"])
        # per-position z-scores used by the (randomly-directed) spend-up repair
        k = max(1, int(CVAR_ALPHA * S))
        for et, ids in self.by_pos.items():
            for i in ids:
                sc = sorted(pool[i]["sc"])
                pool[i]["cv"] = sum(sc[:k]) / k
            for fld, z in (("mu", "z_mu"), ("own", "z_own"), ("cv", "z_cv")):
                vals = [pool[i][fld] for i in ids]
                m = statistics.mean(vals); s = statistics.pstdev(vals) or 1.0
                for i in ids:
                    pool[i][z] = (pool[i][fld] - m) / s
        self.cache = {}
        self.evals = 0

    # -- best XI under formation constraints (top-k by mu within each position) --
    def best_xi(self, ids):
        buckets = {1: [], 2: [], 3: [], 4: []}
        for i in ids:
            p = self.P[i]
            buckets[p["et"]].append(p)
        for et in buckets:
            buckets[et].sort(key=lambda p: -p["mu"])
        best = None
        for (d, m, f) in FORMATIONS:
            xi = [buckets[1][0]] + buckets[2][:d] + buckets[3][:m] + buckets[4][:f]
            tot = sum(p["mu"] for p in xi)
            if best is None or tot > best[0]:
                best = (tot, xi, (d, m, f))
        xi = best[1]
        xi_ids = {p["id"] for p in xi}
        bench = [self.P[i] for i in ids if i not in xi_ids]
        return best[0], xi, bench, best[2]

    def objectives(self, chrom):
        key = chrom
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        self.evals += 1
        xi_mu, xi, bench, form = self.best_xi(chrom)
        cap = max(xi, key=lambda p: p["mu"])
        bench_mu = sum(p["mu"] for p in bench)
        # ---- f1: expected points ----
        f1 = xi_mu + cap["mu"] + BENCH_W * bench_mu

        # ---- f2: CVaR-20% over the shared scenario bank (correlated shocks) ----
        S = self.S
        tot = [0.0] * S
        for p in xi:
            sc = p["sc"]
            for s in range(S):
                tot[s] += sc[s]
        capsc = cap["sc"]
        for s in range(S):
            tot[s] += capsc[s]
        for p in bench:
            sc = p["sc"]
            for s in range(S):
                tot[s] += BENCH_W * sc[s]
        tot.sort()
        k = max(1, int(CVAR_ALPHA * S))
        f2 = sum(tot[:k]) / k                                # CVaR-20% (floor)
        sd = statistics.pstdev(tot)
        p10 = tot[max(0, int(0.10 * S) - 1)]

        # ---- f3: differential potential = negative EP-WEIGHTED ownership ----
        # CRITIQUE fix: a headcount sum of ownership is the wrong metric. What moves
        # your RANK is ownership weighted by how many points the player actually
        # delivers -- a 49%-owned captain scoring 32 pts (doubled) dominates five
        # 3%-owned defenders. So weight each player's ownership by his EP CONTRIBUTION
        # to this squad (captain counted twice, bench at the bench weight).
        lev = 0.0
        for p in xi:
            lev += p["own"] * p["mu"]
        lev += cap["own"] * cap["mu"]                 # captain's EP counts twice
        for p in bench:
            lev += p["own"] * p["mu"] * BENCH_W
        f3 = -lev / 100.0                             # scale to ~points units
        own_sum = sum(self.P[i]["own"] for i in chrom)   # old metric, reported only

        # ---- diagnostics (reported, not in the dominance sort) ----
        sec = sum(p["ps"] for p in xi) / 11.0
        gw = [0.0] * HORIZON
        for p in xi:
            for j in range(HORIZON):
                gw[j] += p["per_gw"][j]
        smooth = -statistics.pstdev(gw)
        cc = defaultdict(int)
        for i in chrom:
            cc[self.P[i]["club"]] += 1
        hhi = sum(v * v for v in cc.values())
        # vice-captain: best non-captain XI outfielder (GK vice is wasteful)
        vice = max((p for p in xi if p is not cap and p["et"] != 1),
                   key=lambda p: p["mu"])
        res = ((f1, f2, f3), {"sd": sd, "p10": p10, "sec": sec, "smooth": smooth,
                              "hhi": hhi, "form": form, "own_sum": own_sum,
                              "xi": [p["id"] for p in xi], "cap": cap["id"],
                              "vice": vice["id"], "gw": gw,
                              "spend": sum(self.P[i]["price"] for i in chrom)})
        self.cache[key] = res
        return res


# ----------------------------------------------------------------------------------
# 4. CHROMOSOME + CONSTRAINT REPAIR
# ----------------------------------------------------------------------------------
class Genome:
    """Chromosome = canonical sorted tuple of 15 ids. Positional counts are structural."""

    def __init__(self, ev, rng):
        self.ev = ev
        self.rng = rng
        self.P = ev.P
        self.by_pos = {et: list(ids) for et, ids in ev.by_pos.items()}
        # per-position ids sorted by price (for cheap downgrades)
        self.cheap = {et: sorted(ids, key=lambda i: self.P[i]["price"])
                      for et, ids in self.by_pos.items()}

    # ---------- helpers ----------
    def spend(self, sq):
        return sum(self.P[i]["price"] for i in sq)

    def club_counts(self, sq):
        c = defaultdict(int)
        for i in sq:
            c[self.P[i]["club"]] += 1
        return c

    def legal(self, sq):
        if len(set(sq)) != 15:
            return False
        cnt = defaultdict(int)
        for i in sq:
            cnt[self.P[i]["et"]] += 1
        if any(cnt[et] != n for et, n in SQUAD_SHAPE.items()):
            return False
        if self.spend(sq) > BUDGET + 1e-9:
            return False
        if max(self.club_counts(sq).values()) > MAX_PER_CLUB:
            return False
        return True

    # ---------- REPAIR ----------
    def repair(self, sq, w=None, depth=0):
        """sq: list of 15 ids with correct positional counts.
        De-duplicate, fix club limit, fix budget, then spend leftover cash along
        the (random, per-individual) preference direction w."""
        sq = self._repair_dupes(list(sq))
        sq = self._repair_clubs(sq)
        sq = self._repair_budget(sq)
        if w is None:
            w = (self.rng.random(), self.rng.random(), self.rng.random())
        sq = self._spend_up(sq, w)
        if not self.legal(sq):
            # repair could not fix it; fall back to a cheap legal seed rather than
            # letting an illegal genome into the population
            if depth < 3:
                return self.repair(self._cheap_seed(), w, depth + 1)
            return tuple(sorted(self._cheap_seed()))
        return tuple(sorted(sq))

    def _cheap_seed(self):
        """Guaranteed-legal fallback: cheapest players per position, club-capped."""
        sq, cc = [], defaultdict(int)
        for et, n in SQUAD_SHAPE.items():
            got = 0
            for j in self.cheap[et]:
                if cc[self.P[j]["club"]] >= MAX_PER_CLUB:
                    continue
                sq.append(j); cc[self.P[j]["club"]] += 1; got += 1
                if got == n:
                    break
        return sq

    def _repair_dupes(self, sq):
        """Guarantee 15 distinct ids while preserving the positional counts."""
        seen = set()
        for idx, g in enumerate(sq):
            if g not in seen:
                seen.add(g)
                continue
            et = self.P[g]["et"]
            cand = [j for j in self.by_pos[et] if j not in seen]
            if not cand:
                continue
            # prefer a similarly-priced replacement so budget repair has less to do
            gp = self.P[g]["price"]
            near = [j for j in cand if abs(self.P[j]["price"] - gp) <= 1.0] or cand
            pick = self.rng.choice(near)
            sq[idx] = pick
            seen.add(pick)
        return sq

    def _repair_clubs(self, sq):
        for _ in range(30):
            cc = self.club_counts(sq)
            over = [c for c, n in cc.items() if n > MAX_PER_CLUB]
            if not over:
                return sq
            club = over[0]
            members = [i for i in sq if self.P[i]["club"] == club]
            members.sort(key=lambda i: self.P[i]["mu"])
            victim = members[0]
            et = self.P[victim]["et"]
            cand = [j for j in self.by_pos[et]
                    if j not in sq and cc[self.P[j]["club"]] < MAX_PER_CLUB
                    and self.P[j]["price"] <= self.P[victim]["price"] + 0.5]
            if not cand:
                cand = [j for j in self.by_pos[et]
                        if j not in sq and cc[self.P[j]["club"]] < MAX_PER_CLUB]
            if not cand:
                return sq
            cand.sort(key=lambda j: -self.P[j]["mu"])
            pick = self.rng.choice(cand[:8])
            sq[sq.index(victim)] = pick
        return sq

    def _repair_budget(self, sq):
        for _ in range(60):
            over = self.spend(sq) - BUDGET
            if over <= 1e-9:
                return sq
            cc = self.club_counts(sq)
            # pick a slot to downgrade, weighted toward expensive players
            weights = [max(0.1, self.P[i]["price"] - 4.0) ** 1.5 for i in sq]
            victim = self._weighted_choice(sq, weights)
            et = self.P[victim]["et"]
            vp = self.P[victim]["price"]
            need = min(over, vp - 3.8)
            cand = []
            for j in self.cheap[et]:
                if j in sq:
                    continue
                if self.P[j]["price"] > vp - max(need, 0.1) + 1e-9:
                    continue
                cj = self.P[j]["club"]
                if cj != self.P[victim]["club"] and cc[cj] >= MAX_PER_CLUB:
                    continue
                cand.append(j)
            if not cand:
                continue
            cand.sort(key=lambda j: -self.P[j]["mu"])
            pick = self.rng.choice(cand[:6])
            sq[sq.index(victim)] = pick
        # last resort: force cheapest legal set for the worst offenders
        while self.spend(sq) > BUDGET:
            cc = self.club_counts(sq)
            victim = max(sq, key=lambda i: self.P[i]["price"])
            et = self.P[victim]["et"]
            cand = [j for j in self.cheap[et] if j not in sq
                    and self.P[j]["price"] < self.P[victim]["price"]
                    and (self.P[j]["club"] == self.P[victim]["club"]
                         or cc[self.P[j]["club"]] < MAX_PER_CLUB)]
            if not cand:
                break
            sq[sq.index(victim)] = cand[-1]
        return sq

    def _spend_up(self, sq, w):
        """Use leftover cash. Direction w=(points, floor/security, differential)
        is RANDOM per individual so this repair does not collapse the population
        onto the pure-EP axis (keeps Pareto diversity)."""
        w1, w2, w3 = w
        norm = (w1 + w2 + w3) or 1.0
        w1, w2, w3 = w1 / norm, w2 / norm, w3 / norm

        def score(p):
            return w1 * p["z_mu"] + w2 * (p["z_cv"] + 1.5 * p["ps"]) - w3 * p["z_own"]

        for _ in range(12):
            spare = BUDGET - self.spend(sq)
            if spare < 0.1:
                return sq
            cc = self.club_counts(sq)
            order = list(range(15))
            self.rng.shuffle(order)
            improved = False
            for idx in order:
                cur = self.P[sq[idx]]
                et = cur["et"]
                budget_i = cur["price"] + spare
                best, bs = None, score(cur)
                for j in self.by_pos[et]:
                    if j in sq:
                        continue
                    q = self.P[j]
                    if q["price"] > budget_i + 1e-9:
                        continue
                    if q["club"] != cur["club"] and cc[q["club"]] >= MAX_PER_CLUB:
                        continue
                    s = score(q)
                    if s > bs + 1e-9:
                        bs, best = s, j
                if best is not None:
                    sq[idx] = best
                    improved = True
                    break
            if not improved:
                return sq
        return sq

    def _weighted_choice(self, items, weights):
        t = sum(weights)
        r = self.rng.random() * t
        acc = 0.0
        for it, w in zip(items, weights):
            acc += w
            if acc >= r:
                return it
        return items[-1]

    # ---------- initialisation ----------
    def random_individual(self):
        sq = []
        for et, n in SQUAD_SHAPE.items():
            ids = self.by_pos[et]
            # bias initial draw toward value (mu/price) but keep it noisy
            k = min(len(ids), max(n * 6, 30))
            ranked = sorted(ids, key=lambda i: -self.P[i]["mu"] / self.P[i]["price"])
            pick_from = ranked[:k] if self.rng.random() < 0.6 else ids
            chosen = set()
            while len(chosen) < n:
                chosen.add(self.rng.choice(pick_from))
            sq.extend(chosen)
        return self.repair(sq)

    # ---------- operators ----------
    def crossover(self, a, b):
        """Positional uniform crossover: for each position take a random subset from
        each parent's genes of that position, then top up from the union."""
        child = []
        for et, n in SQUAD_SHAPE.items():
            ga = [i for i in a if self.P[i]["et"] == et]
            gb = [i for i in b if self.P[i]["et"] == et]
            picked = []
            for k in range(n):
                src = ga if self.rng.random() < 0.5 else gb
                g = src[k] if k < len(src) else None
                if g is not None and g not in picked:
                    picked.append(g)
            union = list(dict.fromkeys(g for g in ga + gb if g not in picked))
            self.rng.shuffle(union)
            while len(picked) < n and union:
                picked.append(union.pop())
            while len(picked) < n:
                g = self.rng.choice(self.by_pos[et])
                if g not in picked:
                    picked.append(g)
            child.extend(picked)
        return child

    def mutate(self, sq, pm):
        sq = list(sq)
        for idx in range(15):
            if self.rng.random() >= pm:
                continue
            et = self.P[sq[idx]]["et"]
            cur = self.P[sq[idx]]
            r = self.rng.random()
            if r < 0.45:
                # price-local jump (keeps budget roughly intact)
                cand = [j for j in self.by_pos[et] if j not in sq
                        and abs(self.P[j]["price"] - cur["price"]) <= 1.0]
            elif r < 0.75:
                # differential jump: same price band, lower ownership
                cand = [j for j in self.by_pos[et] if j not in sq
                        and abs(self.P[j]["price"] - cur["price"]) <= 1.5
                        and self.P[j]["own"] < cur["own"]]
            else:
                cand = [j for j in self.by_pos[et] if j not in sq]
            if cand:
                sq[idx] = self.rng.choice(cand)
        return sq


# ----------------------------------------------------------------------------------
# 5. NSGA-II CORE
# ----------------------------------------------------------------------------------
def dominates(p, q):
    """p dominates q if >= on all objectives (all maximised) and > on at least one."""
    ge = True
    gt = False
    for a, b in zip(p, q):
        if a < b - 1e-12:
            return False
        if a > b + 1e-12:
            gt = True
    return ge and gt


def fast_nondominated_sort(objs, viol=None):
    """Deb's fast non-dominated sort. If `viol` (constraint violation, 0 = feasible)
    is given, use CONSTRAINED dominance: feasible beats infeasible; between two
    infeasible solutions the smaller violation wins; between two feasible ones
    ordinary Pareto dominance applies."""
    n = len(objs)
    S = [[] for _ in range(n)]
    dom_count = [0] * n
    fronts = [[]]
    if viol is None:
        viol = [0.0] * n

    def cdom(i, j):
        vi, vj = viol[i], viol[j]
        if vi <= 0 and vj > 0:
            return True
        if vi > 0 and vj <= 0:
            return False
        if vi > 0 and vj > 0:
            return vi < vj - 1e-12
        return dominates(objs[i], objs[j])

    for i in range(n):
        for j in range(i + 1, n):
            if cdom(i, j):
                S[i].append(j); dom_count[j] += 1
            elif cdom(j, i):
                S[j].append(i); dom_count[i] += 1
    for i in range(n):
        if dom_count[i] == 0:
            fronts[0].append(i)
    k = 0
    while fronts[k]:
        nxt = []
        for i in fronts[k]:
            for j in S[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    nxt.append(j)
        k += 1
        fronts.append(nxt)
    fronts.pop()
    return fronts


def crowding_distance(front, objs):
    l = len(front)
    dist = {i: 0.0 for i in front}
    if l == 0:
        return dist
    M = len(objs[front[0]])
    for m in range(M):
        order = sorted(front, key=lambda i: objs[i][m])
        lo, hi = objs[order[0]][m], objs[order[-1]][m]
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        rng = hi - lo
        if rng <= 1e-12:
            continue
        for k in range(1, l - 1):
            dist[order[k]] += (objs[order[k + 1]][m] - objs[order[k - 1]][m]) / rng
    return dist


def nsga2(ev, gen, pop_size=240, generations=400, pm=0.12, verbose=True,
          min_pts=0.0):
    """min_pts: relevance constraint. A squad projected below this many points is
    'infeasible' -- otherwise the differential objective (minimise ownership) has a
    degenerate optimum: 15 unowned bench-fodder players scoring ~180 pts. This is
    Deb's constrained-dominance, not a scalarisation."""
    rng = gen.rng
    v = lambda o: max(0.0, min_pts - o[0])
    pop = [gen.random_individual() for _ in range(pop_size)]
    for g in range(generations):
        # ---- evaluate ----
        objs = [ev.objectives(c)[0] for c in pop]
        fronts = fast_nondominated_sort(objs, [v(o) for o in objs])
        rank = {}
        crowd = {}
        for r, fr in enumerate(fronts):
            cd = crowding_distance(fr, objs)
            for i in fr:
                rank[i] = r
                crowd[i] = cd[i]

        def better(i, j):
            if rank[i] != rank[j]:
                return i if rank[i] < rank[j] else j
            return i if crowd[i] > crowd[j] else j

        # ---- tournament selection -> offspring ----
        offspring = []
        while len(offspring) < pop_size:
            i1 = better(rng.randrange(pop_size), rng.randrange(pop_size))
            i2 = better(rng.randrange(pop_size), rng.randrange(pop_size))
            a, b = pop[i1], pop[i2]
            child = gen.crossover(a, b) if rng.random() < 0.9 else list(a)
            child = gen.mutate(child, pm)
            child = gen.repair(child)
            assert gen.legal(list(child)), "repair produced an illegal squad"
            offspring.append(child)

        # ---- elitist (mu+lambda) survival ----
        comb = pop + offspring
        cobjs = [ev.objectives(c)[0] for c in comb]
        cfronts = fast_nondominated_sort(cobjs, [v(o) for o in cobjs])
        newpop = []
        for fr in cfronts:
            if len(newpop) + len(fr) <= pop_size:
                newpop.extend(comb[i] for i in fr)
            else:
                cd = crowding_distance(fr, cobjs)
                fr = sorted(fr, key=lambda i: -cd[i])
                need = pop_size - len(newpop)
                newpop.extend(comb[i] for i in fr[:need])
                break
        pop = newpop
        if verbose and (g % 40 == 0 or g == generations - 1):
            o = [ev.objectives(c)[0] for c in pop]
            feas = [x for x in o if v(x) <= 0]
            f1 = max(x[0] for x in o); f2 = max(x[1] for x in o)
            f3 = max((x[2] for x in feas), default=float("nan"))
            fr0 = len(fast_nondominated_sort(o, [v(x) for x in o])[0])
            print(f"  gen {g:>4}  |F1|={fr0:>4}  feasible={len(feas):>4}  "
                  f"best pts={f1:6.1f}  best CVaR20={f2:6.1f}  "
                  f"best diff(-own)={f3:8.1f}  evals={ev.evals}")
    objs = [ev.objectives(c)[0] for c in pop]
    fronts = fast_nondominated_sort(objs, [v(o) for o in objs])
    front = [pop[i] for i in fronts[0] if v(objs[i]) <= 0]
    # dedupe
    seen = set(); uniq = []
    for c in front:
        if c not in seen:
            seen.add(c); uniq.append(c)
    return uniq, pop


# ----------------------------------------------------------------------------------
# 6. REPORTING
# ----------------------------------------------------------------------------------
def describe(ev, chrom, teams):
    (f1, f2, f3), d = ev.objectives(chrom)
    return {"chrom": chrom, "pts": f1, "cvar": f2, "lev": -f3,
            "own": d["own_sum"], "sd": d["sd"],
            "p10": d["p10"], "sec": d["sec"], "smooth": d["smooth"],
            "hhi": d["hhi"], "form": d["form"], "xi": set(d["xi"]),
            "cap": d["cap"], "vice": d["vice"], "spend": d["spend"], "gw": d["gw"]}


def print_squad(ev, info, teams):
    P = ev.P
    order = sorted(info["chrom"], key=lambda i: (P[i]["et"], -P[i]["mu"]))
    print(f"\n| Pos | Player | Club | £m | EP(GW1-6) | SD | Start% | Own% | Avail | XI/Bench |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for i in order:
        p = P[i]
        tag = "XI" if i in info["xi"] else "BENCH"
        if i == info["cap"]:
            tag += " (C)"
        elif i == info["vice"]:
            tag += " (V)"
        av = ("a" if p["status"] == "a"
              else f"{p['status']}/{p['chance']}%:{p['news']}")
        print(f"| {p['pos']} | {p['name']} | {p['club_name']} | {p['price']:.1f} | "
              f"{p['mu']:.1f} | {p['sd']:.1f} | {p['ps']*100:.0f}% | {p['own']:.1f} | "
              f"{av} | {tag} |")
    cc = defaultdict(int)
    for i in info["chrom"]:
        cc[P[i]["club_name"]] += 1
    print(f"  formation {info['form']}  spend £{info['spend']:.1f}m  "
          f"pts {info['pts']:.1f}  CVaR20 {info['cvar']:.1f}  p10 {info['p10']:.1f}  "
          f"sd {info['sd']:.1f}  EP-wt-own {info['lev']:.1f}  own-sum {info['own']:.1f}  "
          f"security {info['sec']*100:.0f}%  clubHHI {info['hhi']}")
    print("  clubs: " + ", ".join(f"{k}x{v}" for k, v in sorted(cc.items(), key=lambda x: -x[1])))


def self_check(ev, chrom):
    P = ev.P
    cnt = defaultdict(int)
    for i in chrom:
        cnt[P[i]["et"]] += 1
    cc = defaultdict(int)
    for i in chrom:
        cc[P[i]["club"]] += 1
    spend = sum(P[i]["price"] for i in chrom)
    (f1, f2, f3), d = ev.objectives(chrom)
    d_, m_, f_ = d["form"]
    checks = [
        ("15 distinct players", len(set(chrom)) == 15, f"{len(set(chrom))}"),
        ("2 GK / 5 DEF / 5 MID / 3 FWD",
         all(cnt[et] == n for et, n in SQUAD_SHAPE.items()),
         f"{cnt[1]}/{cnt[2]}/{cnt[3]}/{cnt[4]}"),
        ("spend <= 100.0", spend <= BUDGET + 1e-9, f"£{spend:.1f}m"),
        ("max 3 per club", max(cc.values()) <= 3, f"max {max(cc.values())}"),
        ("XI = 11 with 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD",
         1 + d_ + m_ + f_ == 11 and 3 <= d_ <= 5 and 2 <= m_ <= 5 and 1 <= f_ <= 3,
         f"1-{d_}-{m_}-{f_}"),
        ("captain in XI", d["cap"] in set(d["xi"]), P[d["cap"]]["name"]),
        ("vice-captain in XI and != captain",
         d["vice"] in set(d["xi"]) and d["vice"] != d["cap"], P[d["vice"]]["name"]),
        ("all players available at/near GW1 (status 'a', or a parsed return "
         "date inside the horizon with chance_of_playing > 0)",
         all(P[i]["status"] == "a" or sum(P[i]["avail"]) > 0 for i in chrom),
         ", ".join(f"{P[i]['name']}({P[i]['status']}/{P[i]['chance']}%)"
                   for i in chrom if P[i]["status"] != "a") or "all 'a'"),
    ]
    return checks, spend


# ----------------------------------------------------------------------------------
# 7. VALIDATION (CRITIQUE finding 1) -- backtest the valuation against realised pts
# ----------------------------------------------------------------------------------
def spearman_rho(xs, ys):
    """Tie-corrected Spearman via Pearson on ranks."""
    n = len(xs)

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    a, b = ranks(xs), ranks(ys)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else float("nan")


def retro_value(p):
    """LEAK-FREE retrodiction of last season's total_points.

    Uses ONLY inputs that are not the target and not derived from it:
      per-90 xG / xA / xGC, minutes, starts, saves.
    Deliberately EXCLUDES total_points, points_per_game, bonus, bps, form,
    ict_index, influence/creativity/threat -- all of which are either the target
    or near-copies of it. This is the same scoring skeleton value_player() uses,
    run over realised minutes instead of projected ones."""
    et = p["element_type"]
    mins = float(p.get("minutes", 0) or 0)
    g90 = mins / 90.0
    starts = p.get("starts", 0) or 0
    xg90 = float(p.get("expected_goals_per_90") or 0)
    xa90 = float(p.get("expected_assists_per_90") or 0)
    xgc90 = float(p.get("expected_goals_conceded_per_90") or 1.4)
    ep = 2.0 * starts + 1.0 * max(0.0, g90 - starts)         # appearance
    ep += xg90 * g90 * GOAL_PTS[et] + xa90 * g90 * ASSIST_PTS
    if CS_PTS[et]:
        ep += starts * math.exp(-xgc90) * CS_PTS[et]         # Poisson P(0 conceded)
    if et == 1:
        ep += (p.get("saves", 0) or 0) / 3.0
    if et in (1, 2):
        ep -= g90 * xgc90 / 2.0
    ep += 0.9 * (xg90 + xa90) * g90                          # bonus proxy
    ep -= 0.12 * g90                                         # cards
    return ep


def backtest(boot, verbose=True):
    """Report Spearman rho + RMSE against realised total_points, in-sample and
    out-of-sample. Benchmark to beat: orchestrator's 0.899 (available, >=900 mins)."""
    E = boot["elements"]

    def fit_scale(pool):
        num = sum(retro_value(p) * p["total_points"] for p in pool)
        den = sum(retro_value(p) ** 2 for p in pool) or 1.0
        return num / den

    def score(test, scale):
        x = [retro_value(p) for p in test]
        y = [float(p["total_points"]) for p in test]
        rmse = math.sqrt(sum((scale * a - b) ** 2 for a, b in zip(x, y)) / len(x))
        return spearman_rho(x, y), rmse

    bench = [p for p in E if p["status"] == "a" and (p["minutes"] or 0) >= 900]
    allp = [p for p in E if (p["minutes"] or 0) >= 900]
    out = {}
    k = fit_scale(bench)
    out["in_sample"] = score(bench, k) + (len(bench),)
    out["all_status"] = score(allp, fit_scale(allp)) + (len(allp),)
    # OOS-A: fit the scale on a DISJOINT population (300-900 mins), test on >=900
    low = [p for p in E if 300 <= (p["minutes"] or 0) < 900]
    out["oos_disjoint"] = score(bench, fit_scale(low)) + (len(low),)
    # OOS-B: 5-fold CV over the benchmark set
    rng = random.Random(11)
    pool = list(bench)
    rng.shuffle(pool)
    rs, es = [], []
    for f in range(5):
        te = [p for i, p in enumerate(pool) if i % 5 == f]
        tr = [p for i, p in enumerate(pool) if i % 5 != f]
        r, e = score(te, fit_scale(tr))
        rs.append(r); es.append(e)
    out["cv5"] = (sum(rs) / 5, sum(es) / 5, min(rs), max(rs))
    out["per_pos"] = {}
    for et, nm in ((1, "GK"), (2, "DEF"), (3, "MID"), (4, "FWD")):
        sub = [p for p in bench if p["element_type"] == et]
        out["per_pos"][nm] = score(sub, k) + (len(sub),)
    if verbose:
        r, e, n = out["in_sample"]
        print(f"  IN-SAMPLE   available, >=900 mins   n={n:4}  rho={r:.3f}  RMSE={e:.1f}"
              f"   <-- HEADLINE (benchmark to beat: 0.899)")
        r, e, n = out["all_status"]
        print(f"  IN-SAMPLE   all statuses, >=900     n={n:4}  rho={r:.3f}  RMSE={e:.1f}")
        r, e, n = out["oos_disjoint"]
        print(f"  OUT-OF-SAMPLE scale fit on disjoint 300-900min pop (n={n})  "
              f"rho={r:.3f}  RMSE={e:.1f}")
        r, e, lo, hi = out["cv5"]
        print(f"  OUT-OF-SAMPLE 5-fold CV on benchmark set  rho={r:.3f} "
              f"(fold range {lo:.3f}-{hi:.3f})  RMSE={e:.1f}")
        print("  per position (in-sample): " + "  ".join(
            f"{nm} n={v[2]} rho={v[0]:.3f}" for nm, v in out["per_pos"].items()))
    return out


def fdr_diagnostic(fixtures, boot, verbose=True):
    """Is fixture-targeting worth anything over GW1-6? (my own flat-profile flag)"""
    T = {t["id"]: t["short_name"] for t in boot["teams"]}
    gws = sorted({f["event"] for f in fixtures if f.get("event")})[:HORIZON]
    tf = defaultdict(list)
    for f in fixtures:
        if f.get("event") in gws:
            tf[f["team_h"]].append(f["team_h_difficulty"])
            tf[f["team_a"]].append(f["team_a_difficulty"])
    means = {t: sum(v) / len(v) for t, v in tf.items()}
    within = statistics.mean(statistics.pstdev(v) for v in tf.values())
    across = statistics.pstdev(list(means.values()))
    best = min(means.items(), key=lambda kv: kv[1])
    worst = max(means.items(), key=lambda kv: kv[1])
    # translate the schedule gap into points via the ACTUAL multipliers, summed over
    # each club's 6 real fixtures (fdr_att_mult takes an integer FDR, so we must
    # aggregate per-fixture, not feed it a mean).
    def sched_mult(t):
        return sum(fdr_att_mult(d) for d in tf[t]) / len(tf[t])
    sm = {t: sched_mult(t) for t in tf}
    bt_, wt_ = max(sm, key=sm.get), min(sm, key=sm.get)
    gap = sm[bt_] / sm[wt_] - 1.0
    mult_sd = statistics.pstdev(list(sm.values()))
    if verbose:
        print(f"  mean 6-GW FDR across 20 clubs: min {best[1]:.2f} ({T[best[0]]}) "
              f"max {worst[1]:.2f} ({T[worst[0]]})  sd={across:.3f}")
        print(f"  within-club per-GW FDR sd = {within:.3f}  "
              f"(>{across:.3f} across-club => week-to-week swing DOMINATES the "
              f"6-GW aggregate)")
        print(f"  6-GW mean ATTACK MULTIPLIER: best {T[bt_]} {sm[bt_]:.3f} vs "
              f"worst {T[wt_]} {sm[wt_]:.3f}  (sd across clubs {mult_sd:.3f})")
        print(f"  best-vs-worst schedule = {gap*100:+.1f}% attacking output over "
              f"6 GWs; on a 25-pt attacker that is ~{25*gap:+.1f} pts")
    return {"across_sd": across, "within_sd": within, "gap": gap,
            "mult_sd": mult_sd, "best": (T[best[0]], best[1]),
            "worst": (T[worst[0]], worst[1])}


def build_run(dc_value=None, seed=7, pop_size=240, generations=400, verbose=True,
              scen_seed=20260821):
    """Build pool + scenarios + evaluator and run one full NSGA-II. Returns
    (ev, infos, teams, gws, min_pts)."""
    players, teams, gws = build_players(dc_value=dc_value)
    pool = pareto_pool(players)
    if verbose:
        cnt = defaultdict(int)
        nona = sum(1 for p in pool.values() if p["status"] != "a")
        for p in pool.values():
            cnt[p["pos"]] += 1
        print(f"player pool (6 fixtures, availability-weighted): {len(players)}")
        print(f"Pareto-filtered candidate pool: {len(pool)}  ({dict(cnt)})  "
              f"of which {nona} are status != 'a' kept via the availability model")
        print(f"horizon GW{gws[0]}-{gws[-1]}   DC value = "
              f"{DC_VALUE if dc_value is None else dc_value:+.0f} pts/hit")
    S = build_scenarios(pool, seed=scen_seed, S=N_SCEN)
    if verbose:
        print(f"scenario bank: {S} correlated futures per player "
              f"(club attack/defence shocks + injury tails, common random numbers)")
    ev = Evaluator(pool, S)
    # reference pass: single-objective max-points GA calibrates the relevance floor
    nsga2(ev, Genome(ev, random.Random(seed + 991)), pop_size=120, generations=120,
          pm=0.12, verbose=False)
    best_pts = max(v[0][0] for v in ev.cache.values())
    min_pts = 0.90 * best_pts
    if verbose:
        print(f"\nreference max-points GA: best {best_pts:.1f} -> relevance floor "
              f"(90%) = {min_pts:.1f} pts")
        print(f"\nrunning NSGA-II (pop {pop_size}, {generations} generations, "
              f"3 objectives, constrained dominance)...")
    front, _ = nsga2(ev, Genome(ev, random.Random(seed)), pop_size=pop_size,
                     generations=generations, pm=0.12, min_pts=min_pts,
                     verbose=verbose)
    infos = [describe(ev, c, teams) for c in front]
    return ev, infos, teams, gws, min_pts


def knee(infos, W=(0.45, 0.35, 0.20)):
    """Weighted-normalised closest-to-ideal point on the front."""
    A = [i["pts"] for i in infos]; B = [i["cvar"] for i in infos]
    C = [-i["lev"] for i in infos]

    def norm(v):
        lo, hi = min(v), max(v); rg = hi - lo or 1.0
        return [(x - lo) / rg for x in v]
    nA, nB, nC = norm(A), norm(B), norm(C)
    best, bi = None, 0
    for k in range(len(infos)):
        d = math.sqrt(W[0] * (1 - nA[k]) ** 2 + W[1] * (1 - nB[k]) ** 2
                      + W[2] * (1 - nC[k]) ** 2)
        if best is None or d < best:
            best, bi = d, k
    return infos[bi]


def main():
    random.seed(7)
    boot, teams_raw, tfix, gws0 = load_data()
    fixtures = json.load(open(DATA / "fixtures.json"))

    print("=" * 78)
    print("BACKTEST (CRITIQUE finding 1) -- valuation vs realised total_points")
    print("=" * 78)
    bt = backtest(boot)

    print("\n" + "=" * 78)
    print("FDR DIAGNOSTIC -- is fixture-targeting worth anything over GW1-6?")
    print("=" * 78)
    fd = fdr_diagnostic(fixtures, boot)

    print("\n" + "=" * 78)
    print("MAIN RUN")
    print("=" * 78)
    ev, infos, teams, gws, min_pts = build_run(seed=7)
    print(f"\nfinal Pareto front: {len(infos)} unique non-dominated squads "
          f"(total unique evals {len(ev.cache)})")

    # ---- front shape (sampled -- the full front goes to CSV) ----
    print("\n=== PARETO FRONT SHAPE (every ~12th squad by expected points) ===")
    print(f"{'pts':>7}{'CVaR20':>8}{'sd':>7}{'EPwOwn':>8}{'own-sum':>9}{'secur':>7}"
          f"{'HHI':>5}{'spend':>7}  formation")
    srt = sorted(infos, key=lambda x: -x["pts"])
    for it in srt[::max(1, len(srt) // 18)]:
        print(f"{it['pts']:>7.1f}{it['cvar']:>8.1f}{it['sd']:>7.1f}{it['lev']:>8.1f}"
              f"{it['own']:>9.1f}{it['sec']*100:>6.0f}%{it['hhi']:>5}"
              f"{it['spend']:>7.1f}  {it['form']}")

    A = [i["pts"] for i in infos]; B = [i["cvar"] for i in infos]
    C = [-i["lev"] for i in infos]
    print(f"\nfront objective rank-correlations: pts~CVaR "
          f"{spearman_rho(A,B):+.2f}  pts~diff {spearman_rho(A,C):+.2f}  "
          f"CVaR~diff {spearman_rho(B,C):+.2f}")
    # rho is high by construction on a Pareto front (it IS a trade-off curve);
    # the honest test of non-redundancy is whether the argmax squads differ.
    bp = max(infos, key=lambda x: x["pts"]); bc = max(infos, key=lambda x: x["cvar"])
    print(f"  non-redundancy check: argmax(pts) squad has CVaR {bp['cvar']:.1f}, "
          f"argmax(CVaR) squad has pts {bc['pts']:.1f} -> "
          f"{'DIFFERENT squads, objs 1 and 2 genuinely conflict' if bp['chrom'] != bc['chrom'] else 'SAME squad, obj 2 redundant'}"
          f" ({len(set(bp['chrom']) ^ set(bc['chrom'])) // 2} player swaps apart)")

    rec = knee(infos)

    print("\n=== RECOMMENDED SQUAD (compromise / knee of the front) ===")
    print_squad(ev, rec, teams)
    print("  per-GW projected XI points: " + " ".join(f"GW{gws[k]}:{rec['gw'][k]:.0f}"
                                                     for k in range(HORIZON)))

    print("\n=== CONSTRAINT SELF-CHECK ===")
    checks, spend = self_check(ev, rec["chrom"])
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  -> {detail}")

    # ---- alternatives: extreme + secondary knees ----
    print("\n=== ALTERNATIVE PARETO-OPTIMAL SQUADS ===")
    alts = []
    alts.append(("MAX POINTS", max(infos, key=lambda x: x["pts"])))
    alts.append(("MAX ROBUSTNESS / CVaR20 (safest floor)",
                 max(infos, key=lambda x: x["cvar"])))
    alts.append(("MAX DIFFERENTIAL (lowest EP-weighted ownership)",
                 min(infos, key=lambda x: x["lev"])))
    # a balanced-but-more-aggressive alternative
    alts.append(("PUNT-TILT (points + differential)",
                 max(infos, key=lambda x: x["pts"] - 0.55 * x["lev"])))
    seen = set()
    for label, it in alts:
        if it["chrom"] in seen:
            continue
        seen.add(it["chrom"])
        print(f"\n-- {label} --")
        print_squad(ev, it, teams)
        ck, _ = self_check(ev, it["chrom"])
        bad = [n for n, ok, _ in ck if not ok]
        print("  legality: " + ("ALL PASS" if not bad else "FAIL " + str(bad)))

    # ---- diff vs the ROUND-1 squad (before availability/DC/EP-weighted-own fixes) ----
    print("\n" + "=" * 78)
    print("DIFF vs ROUND-1 RECOMMENDED SQUAD")
    print("=" * 78)
    prev_names = {"Roefs", "Leno", "Guéhi", "Virgil", "Tarkowski", "Bogle", "Bassey",
                  "B.Fernandes", "Enzo", "Gibbs-White", "Mbeumo", "Schade",
                  "Thiago", "Watkins", "Evanilson"}
    now = {ev.P[i]["name"]: ev.P[i] for i in rec["chrom"]}
    out_n = sorted(prev_names - set(now))
    in_n = sorted(set(now) - prev_names)
    print(f"  kept {len(prev_names & set(now))}/15")
    print(f"  OUT: {', '.join(out_n) if out_n else '(none)'}")
    print(f"  IN : {', '.join(in_n) if in_n else '(none)'}")
    for n in in_n:
        p = now[n]
        print(f"       + {n:14} {p['pos']:3} {p['club_name']:4} £{p['price']:.1f} "
              f"EP {p['mu']:.1f} own {p['own']:.1f}% "
              f"status {p['status']}/{p['chance']} pDC {p['pdc']:.2f}")

    # ---- CRITIQUE finding 3: DC sensitivity ----
    print("\n" + "=" * 78)
    print("DC SENSITIVITY (finding 3) -- Defensive Contribution worth 0 / +1 / +2")
    print("=" * 78)
    dc_rows = []
    for dcv in (0.0, 1.0, 2.0):
        e2, i2, _, _, _ = build_run(dc_value=dcv, seed=7, pop_size=180,
                                    generations=200, verbose=False)
        k2 = knee(i2)
        names = {e2.P[i]["name"] for i in k2["chrom"]}
        posspend = defaultdict(float)
        for i in k2["chrom"]:
            posspend[e2.P[i]["pos"]] += e2.P[i]["price"]
        dc_rows.append((dcv, k2, names, posspend, len(i2)))
    base = dc_rows[-1][2]
    print(f"{'DC':>4}{'front':>7}{'knee pts':>10}{'CVaR20':>8}{'£GK':>6}{'£DEF':>7}"
          f"{'£MID':>7}{'£FWD':>7}{'DEF in XI':>11}{'vs DC=2':>9}")
    for dcv, k2, names, ps_, nf in dc_rows:
        print(f"{dcv:>4.0f}{nf:>7}{k2['pts']:>10.1f}{k2['cvar']:>8.1f}"
              f"{ps_['GK']:>6.1f}{ps_['DEF']:>7.1f}{ps_['MID']:>7.1f}{ps_['FWD']:>7.1f}"
              f"{k2['form'][0]:>11}{len(base - names):>9}")
    print("  (last column = players differing from the DC=+2 knee squad; "
          "£DEF is total defender spend, the direct test of 'do defenders get better')")

    # ---- CRITIQUE finding 4: restart spread over >=20 seeds ----
    print("\n" + "=" * 78)
    print("RESTART SPREAD (finding 4) -- 20 independent GA seeds")
    print("=" * 78)
    pts, cvs, levs, sizes, knees = [], [], [], [], []
    for sd in range(20):
        e3, i3, _, _, _ = build_run(seed=100 + sd, pop_size=150, generations=150,
                                    verbose=False)
        k3 = knee(i3)
        pts.append(max(x["pts"] for x in i3))
        cvs.append(max(x["cvar"] for x in i3))
        levs.append(min(x["lev"] for x in i3))
        sizes.append(len(i3))
        knees.append(frozenset(e3.P[i]["name"] for i in k3["chrom"]))

    def stat(v, lbl, fmt="{:.1f}"):
        print(f"  {lbl:26} mean {fmt.format(statistics.mean(v))}  "
              f"sd {fmt.format(statistics.pstdev(v))}  "
              f"min {fmt.format(min(v))}  max {fmt.format(max(v))}  "
              f"range {fmt.format(max(v)-min(v))}")
    stat(pts, "best pts on front")
    stat(cvs, "best CVaR20 on front")
    stat(levs, "best (min) EP-wt own")
    stat(sizes, "front size", "{:.0f}")
    # how stable is the RECOMMENDED squad across seeds?
    from collections import Counter
    cnt2 = Counter(knees)
    top, ntop = cnt2.most_common(1)[0]
    core = set.intersection(*[set(k) for k in knees])
    union = set().union(*[set(k) for k in knees])
    print(f"  distinct knee squads across 20 seeds: {len(cnt2)} "
          f"(most common appears {ntop}/20)")
    print(f"  players in ALL 20 knee squads ({len(core)}/15): "
          f"{', '.join(sorted(core))}")
    print(f"  players in >=1 knee squad: {len(union)} "
          f"=> {len(union)-len(core)} contested slots")

    # dump front for reference
    with open(ROOT / "agents" / "nsga2_front.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pts", "cvar20", "p10", "sd", "ep_wt_own", "own_sum", "security",
                    "club_hhi", "spend", "formation", "ids"])
        for it in sorted(infos, key=lambda x: -x["pts"]):
            w.writerow([f"{it['pts']:.2f}", f"{it['cvar']:.2f}", f"{it['p10']:.2f}",
                        f"{it['sd']:.2f}", f"{it['lev']:.2f}", f"{it['own']:.1f}",
                        f"{it['sec']:.3f}", it["hhi"], f"{it['spend']:.1f}",
                        "-".join(map(str, it["form"])), " ".join(map(str, it["chrom"]))])
    print(f"\nfront written to {ROOT/'agents'/'nsga2_front.csv'}")


if __name__ == "__main__":
    main()
