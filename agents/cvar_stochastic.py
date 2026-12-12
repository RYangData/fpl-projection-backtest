#!/usr/bin/env python3
"""
CVaR / distributionally-robust FPL squad optimisation  (pure Python 3 stdlib only)
=================================================================================

TECHNIQUE
    Scenario-based stochastic programming with a coherent risk measure.
    1. Monte-Carlo a joint scenario set of GW1-6 player points with an explicit
       CLUB-LEVEL LATENT FACTOR structure (team match-goal totals are the latent
       variable; clean sheets, goals-conceded, goal/assist allocation and bonus
       competition are all *derived* from it), so teammates are correlated by
       construction and rivals in the same match are anti-correlated.
    2. Optimise CVaR_20 (Conditional Value-at-Risk = mean of the worst 20% of
       scenarios) of the XI+captain 6-GW total, i.e. the downside-protected
       score, over the FPL feasible set. Also report a mean-variance squad and a
       risk-seeking upper-tail (CVaR of the best 20%) squad.
    3. No LP solver available -> simulated annealing over the feasible squad
       polytope with incremental scenario-vector updates.
    4. Ablate correlation by independently permuting each player's scenario row:
       identical marginals, zero cross-correlation. Re-optimise -> quantifies
       exactly how much a naive uncorrelated model over-rates club stacking.

Run:  python3 agents/cvar_stochastic.py
"""

import json, csv, math, random, re, statistics, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# ----------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------
HORIZON      = 6          # GW1-6
S            = 3000       # scenarios
ALPHA        = 0.20       # CVaR tail fraction
LAM_MV       = 0.50       # mean-variance risk aversion (mean - LAM*sd)
BENCH_W      = 0.06       # autosub-insurance weight on bench mean (heuristic)
BUDGET       = 100.0
SEED         = 20260821
ITERS        = 9000       # SA iterations per restart
RESTARTS     = 4
SUB_TARGET   = 500        # scenarios used inside the autosub-aware polish loop
POLISH_ROUNDS = 2

POS   = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
NEED  = {1: 2, 2: 5, 3: 5, 4: 3}
GOAL_PTS   = {1: 10, 2: 6, 3: 5, 4: 4}
CS_PTS     = {1: 4, 2: 4, 3: 1, 4: 0}
ASSIST_PTS = 3
DEFCON_PTS = 2

# team-goal latent-factor dispersion (Gamma shape; lower = fatter club factor)
# Pre-season, "is this club's true attack/defence level what last year said?" is a
# BIG uncertainty, and it is shared by every player at the club -> undiversifiable.
K_SEASON = 5.0    # per club, per scenario, constant across GW1-6 (model risk)
K_MATCH  = 5.0    # per club-match (form / game state)
K_PLAYER = 9.0    # per player, per scenario: true-rate uncertainty
ASSIST_RATE = 0.72
OTHER_SHARE = 0.15   # share of team xG going to players outside our pool


# ----------------------------------------------------------------------------
# 1. data
# ----------------------------------------------------------------------------
def load():
    boot = json.load(open(DATA / "bootstrap.json"))
    fixtures = json.load(open(DATA / "fixtures.json"))
    teams = {t["id"]: t for t in boot["teams"]}
    return boot, fixtures, teams


def fixture_schedule(fixtures):
    """[gw][ (home_id, away_id, h_diff, a_diff) ]  for GW1..HORIZON"""
    sched = [[] for _ in range(HORIZON)]
    for f in fixtures:
        gw = f.get("event")
        if gw and 1 <= gw <= HORIZON:
            sched[gw - 1].append((f["team_h"], f["team_a"],
                                  f["team_h_difficulty"], f["team_a_difficulty"]))
    return sched


MONTHS = {m: i + 1 for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}
GW1_DEADLINE = (2026, 8, 21)
# GW n kicks off ~7 days after GW1; used to decide which GWs a returning player misses
GW_DATES = [(2026, 8, 21 + 7 * g) for g in range(HORIZON)]


def _parse_return(news):
    """Extract 'Expected back <D Mon>' / 'Suspended until <D Mon>' -> (month, day).

    The FPL news field is the ONLY place return dates live. GW1 deadline is
    21 Aug 2026, so 'Expected back 21 Aug' means available for GW1 and
    'Expected back 22 Aug' means available from GW2 - NOT permanently out.
    """
    if not news:
        return None
    m = re.search(r"(?:back|until)\s+(\d{1,2})\s+([A-Z][a-z]{2})", news)
    if not m:
        return None
    d, mon = int(m.group(1)), m.group(2)
    if mon not in MONTHS:
        return None
    return (MONTHS[mon], d)


def availability(p):
    """Per-GW availability multiplier vector over GW1..HORIZON.

    Three signals, combined instead of the old single status kill-switch:
      1. `status` ('a' available, 'd' doubtful, 'i' injured, 's' susp, 'u' unavailable)
      2. `chance_of_playing_next_round` -> a MULTIPLIER (75 => 0.75), not a zero
      3. a return date parsed out of `news`, compared against each GW's date
    """
    status = p.get("status", "a")
    cop = p.get("chance_of_playing_next_round")
    news = (p.get("news") or "").strip()
    ret = _parse_return(news)

    if status == "u" or "loan" in news.lower() or "returned to" in news.lower() \
            or "joined" in news.lower():
        return [0.0] * HORIZON                    # left the club / not in the league

    if ret is not None:
        # available from the first GW on/after the return date; ramp back up
        av = []
        back = 0
        for g, (yy, mm, dd) in enumerate(GW_DATES):
            gm, gd = mm, dd
            while gd > 31:
                gd -= 31; gm += 1
            if (gm, gd) >= ret:
                back += 1
                # first GW back = rusty/bench risk, then full
                av.append(0.55 if back == 1 else (0.85 if back == 2 else 1.0))
            else:
                av.append(0.0)
        if any(av):
            return av
        return [0.0] * HORIZON

    if status == "a":
        return [1.0] * HORIZON
    if cop is not None and cop > 0:
        # 'd' with chance=75 => 0.75 in GW1, recovering toward 1.0 later
        c = max(0.0, min(1.0, cop / 100.0))
        return [c] + [min(1.0, c + 0.10 * g) for g in range(1, HORIZON)]
    if status == "d":
        return [0.65] + [0.80] * (HORIZON - 1)
    if status == "s":
        return [0.0, 0.30] + [0.85] * (HORIZON - 2)
    return [0.05] * HORIZON                        # injured, unknown return date


def start_prob(p):
    """P(starts & plays 60+) from last-season minutes/starts, BEFORE availability.

    Availability is applied per-GW in the simulator (see `availability`), so this
    is the pure minutes/role prior.
    """
    st, mn = p.get("starts", 0), p.get("minutes", 0)
    if st >= 32:   base = 0.90
    elif st >= 26: base = 0.84
    elif st >= 20: base = 0.74
    elif st >= 14: base = 0.60
    elif st >= 8:  base = 0.40
    elif mn > 500: base = 0.28
    elif mn > 120: base = 0.15
    else:          base = 0.10
    return max(0.0, min(0.94, base))


def per90(p, field):
    m = p.get("minutes", 0)
    if m < 90:
        return 0.0
    return float(p.get(field) or 0) / (m / 90.0)


def defcon_prob(p, etype, club_xgc90, cs_rate):
    """P(hits the Defensive-Contribution threshold in a started match).

    CBIT/tackles/recoveries/defensive_contribution are ALL ZERO for all 563
    players in this dump, so the raw signal does not exist. Instead of a flat
    positional prior, build a continuous score from four defensible proxies:
      1. ROLE within position: creativity/90 separates centre-backs (low) from
         full/wing-backs (high); influence-share separates holding from
         attacking midfielders. CBs and DMs rack up clearances and tackles.
      2. CLUB DEFENSIVE VOLUME: club xGC/90. A leakier club defends more, so its
         defenders face more shots/crosses -> more blocks and clearances.
      3. LAST-SEASON CLEAN-SHEET RATE: a proxy for how much of the game the side
         spends without the ball vs comfortably ahead.
      4. MINUTES/ROLE SECURITY: only nailed starters accumulate 10+ CBIT.
    Returns a probability, clamped to a defensible band per position.
    """
    cr = per90(p, "creativity")
    inf = per90(p, "influence")
    thr = per90(p, "threat")
    # club defensive workload index, ~0 (elite) .. ~1 (leaky)
    vol = max(0.0, min(1.0, (club_xgc90 - 1.05) / 0.65))
    # clean-sheet rate: high CS => fewer defensive actions needed
    csr = max(0.0, min(1.0, cs_rate))
    if etype == 2:
        base = 0.52 if cr < 3.2 else 0.34         # CB vs full/wing-back
        pr = base + 0.16 * vol - 0.10 * csr
        return max(0.12, min(0.68, pr))
    if etype == 3:
        tot = inf + cr + thr
        share = inf / tot if tot > 0 else 0.4
        base = 0.32 if share > 0.46 else 0.10
        pr = base + 0.12 * vol
        return max(0.04, min(0.50, pr))
    if etype == 4:
        return max(0.02, min(0.12, 0.05 + 0.05 * vol))
    return 0.0


def fdr_att_mult(d):
    return {1: 1.34, 2: 1.17, 3: 1.00, 4: 0.86, 5: 0.73}.get(d, 1.0)


def build_players(boot, teams):
    """Per-player generative parameters + the candidate pool."""
    # team attacking rate from last-season xG, shrunk to league mean
    tot_xg, tot_xgc, n_reg = defaultdict(float), defaultdict(list), defaultdict(int)
    for p in boot["elements"]:
        tot_xg[p["team"]] += float(p.get("expected_goals") or 0)
        if p.get("minutes", 0) > 1200:
            tot_xgc[p["team"]].append(float(p.get("expected_goals_conceded_per_90") or 0))
    LEAGUE_XG = 1.42
    xg_pm, xgc_pm = {}, {}
    for tid in teams:
        obs = tot_xg[tid] / 38.0
        if obs < 0.15:                        # promoted / no data
            xg_pm[tid] = 1.02
        else:
            xg_pm[tid] = 0.72 * obs + 0.28 * LEAGUE_XG
        l = tot_xgc[tid]
        xgc_pm[tid] = statistics.median(l) if l else 1.70
    med_xgc = statistics.median(list(xgc_pm.values()))
    weak_def = {tid: xgc_pm[tid] > med_xgc for tid in teams}
    # club clean-sheet rate proxy (Poisson P(0) from club xGC/90)
    cs_rate = {tid: math.exp(-xgc_pm[tid]) for tid in teams}

    players = {}
    for p in boot["elements"]:
        et = p["element_type"]
        ps = start_prob(p)
        av = availability(p)
        players[p["id"]] = {
            "id": p["id"], "name": p["web_name"], "team": p["team"],
            "club": teams[p["team"]]["short_name"], "etype": et, "pos": POS[et],
            "price": p["now_cost"] / 10.0, "status": p["status"],
            "own": float(p["selected_by_percent"]),
            "p_start": ps,
            "avail": av,                       # per-GW availability multiplier
            "avail_mean": sum(av) / HORIZON,
            "p_cameo": min(0.30, max(0.03, (1 - ps) * 0.30)),
            "xg90": per90(p, "expected_goals"),
            "xa90": per90(p, "expected_assists"),
            "sv90": float(p.get("saves_per_90") or 0),
            "yc90": min(0.45, per90(p, "yellow_cards")),
            "bps90": per90(p, "bps"),
            "p_defcon": defcon_prob(p, et, xgc_pm[p["team"]], cs_rate[p["team"]]),
            "ppg": float(p.get("points_per_game") or 0),
            "cop": p.get("chance_of_playing_next_round"),
            "news": (p.get("news") or "").strip(),
        }
    return players, xg_pm, xgc_pm, weak_def


def build_pool(players):
    """Plausible-selection universe: nailed players + cheap bench fodder."""
    pool = []
    for pl in players.values():
        # gate on EXPECTED AVAILABILITY over GW1-6, not on the status letter.
        # A 'd' with chance=75, or an 'i' due back 21-22 Aug, now survives.
        if pl["avail_mean"] < 0.15:
            continue
        eff = pl["p_start"] * pl["avail_mean"]
        keep = eff >= 0.40
        if pl["price"] <= 4.5 and eff >= 0.05:
            keep = True                       # bench fodder must be available
        if pl["etype"] == 1 and eff >= 0.32:
            keep = True
        if keep:
            pool.append(pl)
    # cap pool for runtime: keep best value per position
    def score(pl):
        return pl["p_start"] * pl["avail_mean"] * (
            2 + 5 * pl["xg90"] + 3 * pl["xa90"] + 0.35 * pl["bps90"])
    out = []
    caps = {1: 14, 2: 62, 3: 70, 4: 32}
    for et, cap in caps.items():
        cand = [p for p in pool if p["etype"] == et]
        cand.sort(key=lambda p: -score(p))
        cheap = [p for p in cand if p["price"] <= 4.5][:8]   # always keep fodder
        sel = cand[:cap]
        for c in cheap:
            if c not in sel:
                sel.append(c)
        out.extend(sel)
    for i, pl in enumerate(out):
        pl["idx"] = i
    return out


# ----------------------------------------------------------------------------
# 2. correlated scenario generator
# ----------------------------------------------------------------------------
def poisson(lam, rnd):
    if lam <= 0:
        return 0
    if lam > 12:                     # not reached here, but safe
        return max(0, int(lam + math.sqrt(lam) * (rnd() + rnd() + rnd() - 1.5) * 2))
    L, k, p = math.exp(-lam), 0, rnd()
    while p > L:
        k += 1
        p *= rnd()
        if k > 12:
            break
    return k


def simulate(pool, players, sched, xg_pm, teams, n_scen=S, seed=SEED,
             k_season=None, dc_pts=None):
    """Return PG[gw][i] -> list of n_scen ints (points), MS[gw][i] -> played flag.

    Latent structure per scenario:
      club season factor  F_c   ~ Gamma(K_SEASON)      (constant over GW1-6)
      club match factor   f_cg  ~ Gamma(K_MATCH)
      team goals          G_cg  ~ Poisson(lam_cg * F_c * f_cg)
      -> clean sheet of the OPPONENT is 1{G_cg == 0}; conceded = G_opp
      -> the G_cg goals are allocated multinomially to that club's players
    Everything a teammate earns therefore flows through the same latent draws.
    """
    rng = random.Random(seed)
    rnd = rng.random
    gam = rng.gammavariate
    n = len(pool)
    KS = K_SEASON if k_season is None else k_season
    DCP = DEFCON_PTS if dc_pts is None else dc_pts

    # per-team base attack rate per GW (from FDR of that fixture)
    lam = {}   # (team, gw) -> rate
    opp = {}   # (team, gw) -> opponent
    for g in range(HORIZON):
        for (h, a, hd, ad) in sched[g]:
            lam[(h, g)] = xg_pm[h] * fdr_att_mult(hd) * 1.10
            lam[(a, g)] = xg_pm[a] * fdr_att_mult(ad) * 0.92
            opp[(h, g)] = a
            opp[(a, g)] = h

    by_team = defaultdict(list)
    for pl in pool:
        by_team[pl["team"]].append(pl)
    match_of = [dict() for _ in range(HORIZON)]   # team -> match index
    matches = []
    for g in range(HORIZON):
        for mi, (h, a, hd, ad) in enumerate(sched[g]):
            match_of[g][h] = mi
            match_of[g][a] = mi
        matches.append(sched[g])

    PG = [[[0] * n_scen for _ in range(n)] for _ in range(HORIZON)]
    MS = [[[0] * n_scen for _ in range(n)] for _ in range(HORIZON)]

    tids = list(teams.keys())
    for s in range(n_scen):
        # --- club season factors (model risk: is this club really that good?) ---
        # F[t] = attacking level of t ; D[t] = defensive leakiness of t.
        # D[t] scales the rate at which t's OPPONENTS score, so it is the shared
        # latent behind every clean sheet / goal-conceded event for t's GK+DEFs.
        F = {t: gam(KS, 1.0 / KS) for t in tids}
        D = {t: gam(KS, 1.0 / KS) for t in tids}
        # --- player true-rate factors (is this player's per-90 real?) ---
        pf = [gam(K_PLAYER, 1.0 / K_PLAYER) for _ in range(n)]
        # role uncertainty: perturb start prob per scenario
        psv = []
        for pl in pool:
            p0 = pl["p_start"]
            j = p0 + (rnd() - 0.5) * 0.34 * (1.0 if 0.15 < p0 < 0.9 else 0.5)
            psv.append(max(0.0, min(0.97, j)))

        for g in range(HORIZON):
            # 1) minutes state for every pool player.
            # PER-GW availability multiplier: a player due back 22 Aug has
            # avail[0]=0 (misses GW1) then ramps up; a 'd' with chance=75 has
            # avail[0]=0.75. This scales the start AND cameo probability.
            state = [0] * n            # 0 dnp, 1 cameo, 2 full
            for i, pl in enumerate(pool):
                av = pl["avail"][g]
                if av <= 0.0:
                    continue
                ps_g = psv[i] * av
                u = rnd()
                if u < ps_g:
                    state[i] = 2
                elif u < ps_g + pl["p_cameo"] * av:
                    state[i] = 1
            # 2) team goals via latent factors
            goals_t = {}
            for (h, a, hd, ad) in matches[g]:
                for t, o in ((h, a), (a, h)):
                    rate = lam[(t, g)] * F[t] * D[o] * gam(K_MATCH, 1.0 / K_MATCH)
                    goals_t[t] = poisson(rate, rnd)
            # 3) allocate goals / assists inside each club
            g_cnt = [0] * n
            a_cnt = [0] * n
            for t, G in goals_t.items():
                if G == 0:
                    continue
                roster = by_team[t]
                wsum = 0.0
                cw, idxs = [], []
                for pl in roster:
                    i = pl["idx"]
                    st = state[i]
                    if st == 0:
                        continue
                    m = 1.0 if st == 2 else 0.35
                    w = pl["xg90"] * m * pf[i]
                    if w > 0:
                        wsum += w
                        cw.append(wsum)
                        idxs.append(i)
                other = wsum * OTHER_SHARE / max(1e-9, 1 - OTHER_SHARE)
                tot = wsum + other
                for _ in range(G):
                    scorer = -1
                    if tot > 0:
                        u = rnd() * tot
                        if u <= wsum:
                            lo, hi = 0, len(cw) - 1
                            while lo < hi:
                                mid = (lo + hi) // 2
                                if cw[mid] < u:
                                    lo = mid + 1
                                else:
                                    hi = mid
                            scorer = idxs[lo]
                    if scorer >= 0:
                        g_cnt[scorer] += 1
                    if rnd() < ASSIST_RATE:
                        aws, acw, aidx = 0.0, [], []
                        for pl in roster:
                            i = pl["idx"]
                            if i == scorer or state[i] == 0:
                                continue
                            m = 1.0 if state[i] == 2 else 0.35
                            w = pl["xa90"] * m * pf[i]
                            if w > 0:
                                aws += w
                                acw.append(aws)
                                aidx.append(i)
                        aoth = aws * OTHER_SHARE / max(1e-9, 1 - OTHER_SHARE)
                        at = aws + aoth
                        if at > 0:
                            u = rnd() * at
                            if u <= aws:
                                lo, hi = 0, len(acw) - 1
                                while lo < hi:
                                    mid = (lo + hi) // 2
                                    if acw[mid] < u:
                                        lo = mid + 1
                                    else:
                                        hi = mid
                                a_cnt[aidx[lo]] += 1
            # 4) player points + bps proxy
            pts = [0] * n
            bps = [0.0] * n
            for i, pl in enumerate(pool):
                st = state[i]
                if st == 0:
                    continue
                et = pl["etype"]
                t = pl["team"]
                conceded = goals_t.get(opp[(t, g)], 0)
                v = 2 if st == 2 else 1
                b = 12.0 if st == 2 else 4.0
                gl, asx = g_cnt[i], a_cnt[i]
                if gl:
                    v += gl * GOAL_PTS[et]
                    b += gl * (30 if et <= 2 else 24 if et == 3 else 24)
                if asx:
                    v += asx * ASSIST_PTS
                    b += asx * 18
                if st == 2 and CS_PTS[et] and conceded == 0:
                    v += CS_PTS[et]
                    b += 12 if et <= 2 else 2
                if et <= 2 and st == 2 and conceded >= 2:
                    v -= conceded // 2
                    b -= 4 * (conceded // 2)
                if et == 1 and pl["sv90"] > 0:
                    sv = poisson(pl["sv90"] * (1.0 if st == 2 else 0.4), rnd)
                    v += sv // 3
                    b += 2 * sv
                if pl["p_defcon"] and rnd() < pl["p_defcon"] * (1.0 if st == 2 else 0.3):
                    v += DCP
                    b += 8
                if rnd() < pl["yc90"] * (1.0 if st == 2 else 0.4):
                    v -= 1
                    b -= 9
                b += pl["bps90"] * 0.55 * (1.0 if st == 2 else 0.35) + (rnd() - 0.5) * 9
                pts[i] = v
                bps[i] = b
            # 5) bonus: top-3 bps within each match (teammates compete -> anti-corr)
            for mi, (h, a, hd, ad) in enumerate(matches[g]):
                cand = [(bps[pl["idx"]], pl["idx"]) for t in (h, a)
                        for pl in by_team[t] if state[pl["idx"]] > 0]
                if len(cand) < 3:
                    continue
                cand.sort(reverse=True)
                pts[cand[0][1]] += 3
                pts[cand[1][1]] += 2
                pts[cand[2][1]] += 1
            PGg, MSg = PG[g], MS[g]
            for i in range(n):
                PGg[i][s] = pts[i]
                MSg[i][s] = state[i]
    return PG, MS


def aggregate(PG, n, n_scen):
    P6 = [[0] * n_scen for _ in range(n)]
    for g in range(HORIZON):
        PGg = PG[g]
        for i in range(n):
            row, src = P6[i], PGg[i]
            for s in range(n_scen):
                row[s] += src[s]
    return P6


def subsample(PG, MS, P6, n_scen, m, seed=5):
    """Contiguous-stride scenario subsample (keeps the joint dependence intact).

    Used only to make the autosub-aware polish loop affordable; the final
    reported numbers always use all n_scen scenarios.
    """
    step = max(1, n_scen // m)
    keep = list(range(0, n_scen, step))[:m]
    PGs = [[[PG[g][i][s] for s in keep] for i in range(len(P6))] for g in range(HORIZON)]
    MSs = [[[MS[g][i][s] for s in keep] for i in range(len(P6))] for g in range(HORIZON)]
    P6s = [[P6[i][s] for s in keep] for i in range(len(P6))]
    return PGs, MSs, P6s, len(keep)


def decorrelate(PG, MS, P6, n, n_scen, seed=99):
    """Shuffle the SCENARIO INDEX independently for each player.

    One permutation pi_i per player, applied to that player's whole GW1-6 record
    (points and minutes states). Consequences:
      * every player's own marginal distribution is bit-for-bit unchanged,
      * every player's own within-player GW1..GW6 dependence is unchanged,
      * ALL cross-player dependence is destroyed -> exactly independence.
    This is the controlled ablation for "what would a naive optimiser that
    ignores club correlation believe?". Only the copula changes.
    """
    rng = random.Random(seed)
    perms = []
    for _ in range(n):
        p = list(range(n_scen))
        rng.shuffle(p)
        perms.append(p)
    PGu = [[[PG[g][i][perms[i][s]] for s in range(n_scen)] for i in range(n)]
           for g in range(HORIZON)]
    MSu = [[[MS[g][i][perms[i][s]] for s in range(n_scen)] for i in range(n)]
           for g in range(HORIZON)]
    P6u = [[P6[i][perms[i][s]] for s in range(n_scen)] for i in range(n)]
    return PGu, MSu, P6u


# ----------------------------------------------------------------------------
# 3. risk functionals
# ----------------------------------------------------------------------------
def cvar_lower(v, alpha=ALPHA):
    k = max(1, int(len(v) * alpha))
    return sum(sorted(v)[:k]) / k


def cvar_upper(v, alpha=ALPHA):
    k = max(1, int(len(v) * alpha))
    return sum(sorted(v, reverse=True)[:k]) / k


def risk_fn(mode):
    """Map a mode name to its risk functional (all 'larger is better')."""
    return {"cvar": cvar_lower, "upper": cvar_upper, "mv": mean_var,
            "mean": lambda v: sum(v) / len(v)}[mode]


def mean_var(v, lam=LAM_MV):
    """Markowitz utility mean - lam*stdev, in one O(n) pass."""
    nn = len(v)
    s = s2 = 0.0
    for x in v:
        s += x
        s2 += x * x
    m = s / nn
    var = max(0.0, (s2 - nn * m * m) / (nn - 1))
    return m - lam * math.sqrt(var)


def stats(v):
    sv = sorted(v)
    nn = len(sv)
    m = sum(sv) / nn
    sd = math.sqrt(sum((x - m) ** 2 for x in sv) / (nn - 1))
    k = max(1, int(nn * ALPHA))
    return {"mean": m, "sd": sd,
            "cvar20": sum(sv[:k]) / k, "cvar80up": sum(sv[-k:]) / k,
            "p10": sv[nn // 10], "p50": sv[nn // 2], "p90": sv[9 * nn // 10],
            "min": sv[0], "max": sv[-1]}


# ----------------------------------------------------------------------------
# 4. squad machinery
# ----------------------------------------------------------------------------
FORMATIONS = [(d, m, f) for d in range(3, 6) for m in range(2, 6) for f in range(1, 4)
              if d + m + f == 10]


def pick_xi(idxs, u, pool):
    """Best legal XI + captain by a scalar per-player utility u (dict idx->float)."""
    by = {1: [], 2: [], 3: [], 4: []}
    for i in idxs:
        by[pool[i]["etype"]].append(i)
    for et in by:
        by[et].sort(key=lambda i: -u[i])
    gk = by[1][0]
    best, bestv = None, -1e18
    for (d, m, f) in FORMATIONS:
        if d > len(by[2]) or m > len(by[3]) or f > len(by[4]):
            continue
        xi = [gk] + by[2][:d] + by[3][:m] + by[4][:f]
        v = sum(u[i] for i in xi)
        if v > bestv:
            bestv, best = v, (xi, (d, m, f))
    xi, form = best
    cap = max(xi, key=lambda i: u[i])
    return xi, form, cap


def squad_vec(xi, cap, P6, n_scen):
    T = [0.0] * n_scen
    for i in xi:
        row = P6[i]
        for s in range(n_scen):
            T[s] += row[s]
    row = P6[cap]
    for s in range(n_scen):
        T[s] += row[s]
    return T


def feasible(idxs, pool):
    if len(idxs) != 15:
        return False
    cnt = defaultdict(int)
    club = defaultdict(int)
    tot = 0.0
    for i in idxs:
        pl = pool[i]
        cnt[pl["etype"]] += 1
        club[pl["club"]] += 1
        tot += pl["price"]
    if cnt != NEED:
        return False
    if tot > BUDGET + 1e-9:
        return False
    if club and max(club.values()) > 3:
        return False
    return True


# ----------------------------------------------------------------------------
# 5. simulated annealing on the scenario matrix
# ----------------------------------------------------------------------------
def make_objective(P6, pool, mode, n_scen):
    mu = [sum(r) / n_scen for r in P6]
    sd = []
    for i, r in enumerate(P6):
        m = mu[i]
        sd.append(math.sqrt(sum((x - m) ** 2 for x in r) / (n_scen - 1)))
    if mode == "cvar":
        u = {i: mu[i] - 0.35 * sd[i] for i in range(len(P6))}
        risk = cvar_lower
    elif mode == "mv":
        u = {i: mu[i] - LAM_MV * sd[i] for i in range(len(P6))}
        risk = mean_var
    elif mode == "mean":
        u = {i: mu[i] for i in range(len(P6))}
        risk = lambda v: sum(v) / len(v)
    elif mode == "upper":
        u = {i: mu[i] + 0.35 * sd[i] for i in range(len(P6))}
        risk = cvar_upper
    else:
        raise ValueError(mode)

    def obj(idxs):
        xi, form, cap = pick_xi(idxs, u, pool)
        T = squad_vec(xi, cap, P6, n_scen)
        bench = [i for i in idxs if i not in set(xi)]
        return risk(T) + BENCH_W * sum(mu[i] for i in bench), xi, form, cap
    return obj, u, mu, sd


def greedy_seed(pool, u, rng):
    """Value-greedy feasible seed, randomised."""
    order = sorted(range(len(pool)), key=lambda i: -(u[i] / max(0.5, pool[i]["price"])
                                                     + rng.random() * 0.35))
    idxs, cnt, club, spend = [], defaultdict(int), defaultdict(int), 0.0
    for i in order:
        pl = pool[i]
        if cnt[pl["etype"]] >= NEED[pl["etype"]] or club[pl["club"]] >= 3:
            continue
        if spend + pl["price"] > BUDGET:
            continue
        idxs.append(i); cnt[pl["etype"]] += 1; club[pl["club"]] += 1; spend += pl["price"]
        if len(idxs) == 15:
            break
    if len(idxs) < 15:                       # top up with cheapest legal
        for i in sorted(range(len(pool)), key=lambda i: pool[i]["price"]):
            pl = pool[i]
            if i in idxs or cnt[pl["etype"]] >= NEED[pl["etype"]] or club[pl["club"]] >= 3:
                continue
            if spend + pl["price"] > BUDGET:
                continue
            idxs.append(i); cnt[pl["etype"]] += 1; club[pl["club"]] += 1; spend += pl["price"]
            if len(idxs) == 15:
                break
    return idxs


def anneal(P6, pool, mode, n_scen, iters=9000, restarts=3, seed=7, verbose=False):
    obj, u, mu, sd = make_objective(P6, pool, mode, n_scen)
    by_et = defaultdict(list)
    for i, pl in enumerate(pool):
        by_et[pl["etype"]].append(i)
    rng = random.Random(seed)
    best_global, best_val = None, -1e18
    for r in range(restarts):
        cur = greedy_seed(pool, u, rng)
        curv, xi, form, cap = obj(cur)
        loc_best, loc_val = cur[:], curv
        T0, T1 = 6.0, 0.05
        for it in range(iters):
            temp = T0 * (T1 / T0) ** (it / iters)
            trial = cur[:]
            nswap = 1 if rng.random() < 0.82 else 2
            ok = True
            for _ in range(nswap):
                k = rng.randrange(15)
                out_i = trial[k]
                et = pool[out_i]["etype"]
                cand = by_et[et]
                in_i = cand[rng.randrange(len(cand))]
                if in_i in trial:
                    ok = False; break
                trial[k] = in_i
            if not ok or not feasible(trial, pool):
                continue
            tv, txi, tform, tcap = obj(trial)
            if tv > curv or rng.random() < math.exp((tv - curv) / max(1e-9, temp)):
                cur, curv = trial, tv
                if tv > loc_val:
                    loc_best, loc_val = trial[:], tv
        if loc_val > best_val:
            best_val, best_global = loc_val, loc_best
        if verbose:
            print(f"    restart {r}: {loc_val:.2f}  (best {best_val:.2f})", file=sys.stderr)
    xi, form, cap = pick_xi(best_global, u, pool)
    return best_global, xi, form, cap, best_val


# ----------------------------------------------------------------------------
# 6. honest evaluation: fixed XI + autosubs + vice-captain, per GW
# ----------------------------------------------------------------------------
def evaluate_squad(idxs, xi, cap, vice, PG, MS, pool, n_scen, mu, ngw=None):
    """Weekly realised score under real FPL rules: fixed XI, autosubs, vice-captain.

    Bench order for autosubs = descending mean (the order a manager would set).
    """
    if ngw is None:
        ngw = len(PG)
    xis = set(xi)
    bench = [i for i in idxs if i not in xis]
    bench_out = sorted([i for i in bench if pool[i]["etype"] != 1], key=lambda i: -mu[i])
    bench_gk = [i for i in bench if pool[i]["etype"] == 1]
    xi_gk = [i for i in xi if pool[i]["etype"] == 1][0]
    xi_out = [i for i in xi if pool[i]["etype"] != 1]
    base_cnt = {2: 0, 3: 0, 4: 0}
    for i in xi_out:
        base_cnt[pool[i]["etype"]] += 1

    tot = [0.0] * n_scen
    for g in range(ngw):
        Pg, Mg = PG[g], MS[g]
        for s in range(n_scen):
            sc = 0
            gi = xi_gk
            if Mg[gi][s] == 0 and bench_gk and Mg[bench_gk[0]][s] > 0:
                gi = bench_gk[0]
            sc += Pg[gi][s]
            cnt = dict(base_cnt)
            avail = [b for b in bench_out if Mg[b][s] > 0]
            for i in xi_out:
                if Mg[i][s] > 0:
                    sc += Pg[i][s]
                    continue
                et_out = pool[i]["etype"]
                for k, b in enumerate(avail):
                    etb = pool[b]["etype"]
                    nd = cnt[2] + (1 if etb == 2 else 0) - (1 if et_out == 2 else 0)
                    nm = cnt[3] + (1 if etb == 3 else 0) - (1 if et_out == 3 else 0)
                    nf = cnt[4] + (1 if etb == 4 else 0) - (1 if et_out == 4 else 0)
                    if 3 <= nd <= 5 and 2 <= nm <= 5 and 1 <= nf <= 3:
                        sc += Pg[b][s]
                        cnt[2], cnt[3], cnt[4] = nd, nm, nf
                        avail.pop(k)
                        break
                else:
                    cnt[et_out] -= 1     # played 10 men
            pc = cap if Mg[cap][s] > 0 else (vice if Mg[vice][s] > 0 else None)
            if pc is not None:
                sc += Pg[pc][s]
            tot[s] += sc
    return tot


def choose_captain(xi, P6, pool, n_scen, mode="cvar"):
    """Exact captain choice: maximise the risk functional of XI+cap."""
    base = [0.0] * n_scen
    for i in xi:
        row = P6[i]
        for s in range(n_scen):
            base[s] += row[s]
    risk = risk_fn(mode)
    scored = []
    for c in xi:
        row = P6[c]
        v = [base[s] + row[s] for s in range(n_scen)]
        scored.append((risk(v), sum(v) / n_scen, c))
    scored.sort(reverse=True)
    return scored[0][2], scored[1][2], scored


def polish(idxs, P6, pool, mode, n_scen, rounds=4):
    """Exhaustive 1-swap hill-climb on the exact risk objective (no scalar proxy).

    SA uses a scalar utility to pick the XI cheaply; this pass re-scores every
    legal single substitution against the true CVaR/mean functional, which fixes
    the leftover-budget and last-mile errors SA leaves behind.
    """
    obj, u, mu, sd = make_objective(P6, pool, mode, n_scen)
    cur = idxs[:]
    curv = obj(cur)[0]
    by_et = defaultdict(list)
    for i, pl in enumerate(pool):
        by_et[pl["etype"]].append(i)
    for _ in range(rounds):
        improved = False
        for k in range(15):
            out_i = cur[k]
            et = pool[out_i]["etype"]
            best = None
            for in_i in by_et[et]:
                if in_i in cur:
                    continue
                trial = cur[:]
                trial[k] = in_i
                if not feasible(trial, pool):
                    continue
                v = obj(trial)[0]
                if v > curv + 1e-9 and (best is None or v > best[0]):
                    best = (v, trial)
            if best:
                curv, cur = best[0], best[1]
                improved = True
        if not improved:
            break
    return cur, curv


def refine_xi(idxs, P6, pool, n_scen, mode="cvar"):
    """Exhaustive-ish XI refinement: try several scalar utilities, keep best exact risk."""
    mu = [sum(r) / n_scen for r in P6]
    sd = []
    for i, r in enumerate(P6):
        m = mu[i]
        sd.append(math.sqrt(sum((x - m) ** 2 for x in r) / (n_scen - 1)))
    risk = risk_fn(mode)
    best = None
    for lam in (-0.6, -0.3, 0.0, 0.2, 0.35, 0.5, 0.8):
        u = {i: mu[i] - lam * sd[i] for i in idxs}
        xi, form, _ = pick_xi(idxs, u, pool)
        cap, vice, _ = choose_captain(xi, P6, pool, n_scen, mode)
        T = squad_vec(xi, cap, P6, n_scen)
        v = risk(T)
        if best is None or v > best[0]:
            best = (v, xi, form, cap, vice)
    return best


# ---- honest objective: the random variable a manager actually lives with ----
def honest_eval(idxs, PG, MS, P6, pool, n_scen, mu, mode):
    """Best (XI, cap, vice) for `idxs` under FPL autosub rules + its risk value.

    This is the objective that matters: unlike the fixed-XI proxy it credits
    bench players for the weeks an XI player is benched/rotated, and credits the
    vice-captain for the weeks the captain doesn't play.
    """
    risk = risk_fn(mode)
    sdv = {}
    for i in idxs:
        m = mu[i]
        sdv[i] = math.sqrt(sum((x - m) ** 2 for x in P6[i]) / (n_scen - 1))
    best = None
    for lam in (-0.4, 0.0, 0.3, 0.6):
        u = {i: mu[i] - lam * sdv[i] for i in idxs}
        xi, form, _ = pick_xi(idxs, u, pool)
        cap, vice, _ = choose_captain(xi, P6, pool, n_scen, mode)
        T = evaluate_squad(idxs, xi, cap, vice, PG, MS, pool, n_scen, mu)
        v = risk(T)
        if best is None or v > best[0]:
            best = (v, xi, form, cap, vice, T)
    return best


def polish_honest(idxs, PG, MS, P6, pool, n_scen, mu, mode, topk=34, rounds=2,
                  verbose=False):
    """Single-swap hill-climb on the HONEST (autosub-aware) risk objective."""
    by_et = defaultdict(list)
    for i, pl in enumerate(pool):
        by_et[pl["etype"]].append(i)
    for et in by_et:
        by_et[et].sort(key=lambda i: -mu[i])
        by_et[et] = by_et[et][:topk] + [i for i in by_et[et][topk:]
                                        if pool[i]["price"] <= 4.5][:6]
    cur = idxs[:]
    curv = honest_eval(cur, PG, MS, P6, pool, n_scen, mu, mode)[0]
    for r in range(rounds):
        improved = False
        for k in range(15):
            et = pool[cur[k]]["etype"]
            best = None
            for in_i in by_et[et]:
                if in_i in cur:
                    continue
                trial = cur[:]
                trial[k] = in_i
                if not feasible(trial, pool):
                    continue
                v = honest_eval(trial, PG, MS, P6, pool, n_scen, mu, mode)[0]
                if v > curv + 1e-9 and (best is None or v > best[0]):
                    best = (v, trial)
            if best:
                curv, cur = best
                improved = True
                if verbose:
                    print(f"    honest slot{k}: {curv:.2f}", file=sys.stderr)
        if not improved:
            break
    return cur, curv


# ----------------------------------------------------------------------------
# 7. reporting helpers
# ----------------------------------------------------------------------------
def squad_table(idxs, xi, cap, vice, pool, mu, sd, P6, n_scen):
    xis = set(xi)
    rows = []
    for i in sorted(idxs, key=lambda i: (pool[i]["etype"], -mu[i])):
        pl = pool[i]
        rows.append({
            "pos": pl["pos"], "name": pl["name"], "club": pl["club"],
            "price": pl["price"], "mean": mu[i], "sd": sd[i],
            "cvar": cvar_lower(P6[i]),
            "xi": "XI" if i in xis else "BEN",
            "cap": "(C)" if i == cap else ("(V)" if i == vice else ""),
            "own": pl["own"], "status": pl["status"], "news": pl["news"],
            "p_start": pl["p_start"],
        })
    return rows


def club_counts(idxs, pool):
    c = defaultdict(int)
    for i in idxs:
        c[pool[i]["club"]] += 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def selfcheck(idxs, xi, pool):
    cnt, club, spend = defaultdict(int), defaultdict(int), 0.0
    for i in idxs:
        pl = pool[i]
        cnt[pl["etype"]] += 1; club[pl["club"]] += 1; spend += pl["price"]
    xic = defaultdict(int)
    for i in xi:
        xic[pool[i]["etype"]] += 1
    checks = [
        ("squad size == 15", len(idxs) == 15, len(idxs)),
        ("2 GK / 5 DEF / 5 MID / 3 FWD",
         (cnt[1], cnt[2], cnt[3], cnt[4]) == (2, 5, 5, 3),
         f"{cnt[1]}/{cnt[2]}/{cnt[3]}/{cnt[4]}"),
        ("spend <= 100.0", spend <= 100.0 + 1e-9, round(spend, 1)),
        ("max 3 per club", max(club.values()) <= 3, max(club.values())),
        ("XI size == 11", len(xi) == 11, len(xi)),
        ("XI 1 GK", xic[1] == 1, xic[1]),
        ("XI 3-5 DEF", 3 <= xic[2] <= 5, xic[2]),
        ("XI 2-5 MID", 2 <= xic[3] <= 5, xic[3]),
        ("XI 1-3 FWD", 1 <= xic[4] <= 3, xic[4]),
        ("all distinct", len(set(idxs)) == 15, len(set(idxs))),
        ("all avail (E[avail GW1-6] >= 0.5)",
         all(pool[i]["avail_mean"] >= 0.5 for i in idxs),
         round(min(pool[i]["avail_mean"] for i in idxs), 2)),
        ("statuses present", True, sorted({pool[i]["status"] for i in idxs})),
    ]
    return checks, spend, dict(club)


# ----------------------------------------------------------------------------
# 8. main
# ----------------------------------------------------------------------------
def main():
    t0 = time.time()
    boot, fixtures, teams = load()
    sched = fixture_schedule(fixtures)
    players, xg_pm, xgc_pm, weak_def = build_players(boot, teams)
    pool = build_pool(players)
    n = len(pool)
    print(f"pool = {n} players ; scenarios = {S} ; horizon = GW1-{HORIZON}", file=sys.stderr)

    PG, MS = simulate(pool, players, sched, xg_pm, teams, n_scen=S)
    P6 = aggregate(PG, n, S)
    print(f"scenarios built in {time.time()-t0:.1f}s", file=sys.stderr)

    # naive belief: identical marginals, independence imposed
    PGu, MSu, P6u = decorrelate(PG, MS, P6, n, S)

    mu = [sum(r) / S for r in P6]
    sd = [math.sqrt(sum((x - sum(r) / S) ** 2 for x in r) / (S - 1)) for r in P6]
    mu_true = mu

    # ---------------- correlation diagnostics ----------------
    def corr(a, b):
        ma, mb = mu[a], mu[b]
        ca = cb = cab = 0.0
        ra, rb = P6[a], P6[b]
        for s in range(S):
            da, db = ra[s] - ma, rb[s] - mb
            ca += da * da; cb += db * db; cab += da * db
        return cab / math.sqrt(ca * cb) if ca * cb else 0.0

    # club-stack variance inflation: 3 best DEF of each club
    stack_rows = []
    by_club_def = defaultdict(list)
    for i, pl in enumerate(pool):
        if pl["etype"] in (1, 2):
            by_club_def[pl["club"]].append(i)
    for club, lst in by_club_def.items():
        lst.sort(key=lambda i: -mu[i])
        top = lst[:3]
        if len(top) < 3:
            continue
        vc = [sum(P6[i][s] for i in top) for s in range(S)]
        vu = [sum(P6u[i][s] for i in top) for s in range(S)]
        sc, su = stats(vc), stats(vu)
        stack_rows.append((club, [pool[i]["name"] for i in top], sc, su))
    stack_rows.sort(key=lambda r: -(r[2]["sd"] / max(1e-9, r[3]["sd"])))

    # ---------- controlled stack-vs-spread experiment ----------
    # Take the recommended-quality defensive tier and build matched-cost triples:
    #  (a) 3 defenders from ONE club, (b) 3 defenders from THREE clubs,
    # matched on total price AND total mean, then compare CVaR20 / sd.
    def matched_pairs(limit=6):
        defs = [i for i, pl in enumerate(pool) if pl["etype"] == 2 and pl["p_start"] >= 0.7]
        byc = defaultdict(list)
        for i in defs:
            byc[pool[i]["club"]].append(i)
        for c in byc:
            byc[c].sort(key=lambda i: -mu[i])
        out = []
        for c, l in byc.items():
            if len(l) < 3:
                continue
            stack = l[:3]
            sp = sum(pool[i]["price"] for i in stack)
            sm = sum(mu[i] for i in stack)
            # find a 3-club spread of similar price & mean
            best = None
            others = [i for i in defs if pool[i]["club"] != c]
            others.sort(key=lambda i: -mu[i])
            for _ in range(4000):
                pick = rng_exp.sample(others, 3)
                if len({pool[i]["club"] for i in pick}) < 3:
                    continue
                pp = sum(pool[i]["price"] for i in pick)
                pm = sum(mu[i] for i in pick)
                err = abs(pp - sp) * 3 + abs(pm - sm)
                if best is None or err < best[0]:
                    best = (err, pick, pp, pm)
            if best and best[0] < 3.0:
                vc = [sum(P6[i][s] for i in stack) for s in range(S)]
                vs = [sum(P6[i][s] for i in best[1]) for s in range(S)]
                out.append((c, stack, best[1], stats(vc), stats(vs), sp, best[2]))
        out.sort(key=lambda r: -(r[3]["sd"] - r[4]["sd"]))
        return out[:limit]

    rng_exp = random.Random(4242)
    matched = matched_pairs()

    # ---------------- optimise ----------------
    ARMS = [
        ("CVaR20 (correlated)", P6,  "cvar"),
        ("MeanVar (correlated)", P6, "mv"),
        ("Mean-only (correlated)", P6, "mean"),
        ("Upper-tail (correlated)", P6, "upper"),
        ("CVaR20 (NAIVE uncorrelated)", P6u, "cvar"),
        ("Mean-only (NAIVE uncorrelated)", P6u, "mean"),
    ]
    # per-arm belief tensors (correlated arms see the truth, naive arms see P6u)
    PGb, MSb, matrix_s, mu_bel = {}, {}, {}, {}
    PGs_c, MSs_c, P6s_c, SUB = subsample(PG, MS, P6, S, SUB_TARGET)
    PGs_u, MSs_u, P6s_u, _ = subsample(PGu, MSu, P6u, S, SUB_TARGET)
    mu_bel_u = [sum(r) / S for r in P6u]
    for label, matrix, mode in ARMS:
        naive = matrix is P6u
        PGb[label], MSb[label] = (PGu, MSu) if naive else (PG, MS)
        matrix_s[label] = P6s_u if naive else P6s_c
        mu_bel[label] = mu_bel_u if naive else mu
    runs = {}
    for label, matrix, mode in ARMS:
        PGs, MSs = (PGs_u, MSs_u) if matrix is P6u else (PGs_c, MSs_c)
        ts = time.time()
        rm = mode
        # stage 1: SA on the cheap fixed-XI proxy
        idxs, xi, form, cap, val = anneal(matrix, pool, mode, S, iters=ITERS,
                                         restarts=RESTARTS, seed=11, verbose=False)
        # stage 2: exact single-swap hill-climb, same proxy
        idxs, val = polish(idxs, matrix, pool, mode, S)
        # stage 3: hill-climb on the AUTOSUB-AWARE objective (subsampled scenarios).
        # The optimiser's own belief matrix is used here so the naive arms stay naive.
        mus = [sum(r) / SUB for r in matrix_s[label]]
        idxs, valh = polish_honest(idxs, PGs, MSs, matrix_s[label], pool, SUB,
                                   mus, rm, rounds=POLISH_ROUNDS)
        # final: score under the TRUE correlated scenarios, full S
        vt, xi2, form2, cap_t, vice_t, Ttrue = honest_eval(idxs, PG, MS, P6, pool,
                                                          S, mu_true, rm)
        # what the optimiser BELIEVED it was getting (its own matrix)
        vb, xib, _, capb, viceb, Tbel = honest_eval(idxs, PGb[label], MSb[label],
                                                    matrix, pool, S, mu_bel[label], rm)
        runs[label] = {
            "idxs": idxs, "xi": xi2, "form": form2, "cap": cap_t, "vice": vice_t,
            "selfval": vt, "true": stats(Ttrue), "matrix": matrix,
            "own_est": stats(Tbel), "clubs": club_counts(idxs, pool),
        }
        print(f"  optimised {label} in {time.time()-ts:.1f}s "
              f"(true CVaR20 {runs[label]['true']['cvar20']:.1f})", file=sys.stderr)

    # ---------------- champion stage ----------------
    # SA + hill-climb is a heuristic: a run can converge to a worse point on its
    # OWN objective than another run reached incidentally. So for the CVaR arm,
    # take the best CVaR20 squad found by ANY arm as the starting point and
    # hill-climb again on the correlated autosub-aware CVaR20. This makes the
    # reported CVaR squad the true argmax over everything the search has seen.
    ts = time.time()
    ch_start = runs["CVaR20 (correlated)"]["true"]["cvar20"]
    cands = {tuple(sorted(r["idxs"])): r["idxs"] for r in runs.values()}
    # re-polish the two strongest starting points on the correlated subsample
    seeds = sorted(runs.values(), key=lambda r: -r["true"]["cvar20"])[:2]
    for sd_ in seeds:
        pol, _ = polish_honest(sd_["idxs"], PGs_c, MSs_c, P6s_c, pool, SUB, mu,
                               "cvar", rounds=3)
        cands[tuple(sorted(pol))] = pol
    # decide on FULL S under the true correlated scenarios (no subsample overfit)
    best = None
    for idxs_c in cands.values():
        vt, cxi, cform, ccap, cvice, CT = honest_eval(idxs_c, PG, MS, P6, pool, S,
                                                      mu_true, "cvar")
        st = stats(CT)
        if best is None or st["cvar20"] > best[0]:
            best = (st["cvar20"], idxs_c, cxi, cform, ccap, cvice, st, vt)
    _, bi, bxi, bform, bcap, bvice, bst, bvt = best
    runs["CVaR20 (correlated)"] = {
        "idxs": bi, "xi": bxi, "form": bform, "cap": bcap, "vice": bvice,
        "selfval": bvt, "true": bst, "matrix": P6, "own_est": bst,
        "clubs": club_counts(bi, pool),
    }
    print(f"  champion stage {time.time()-ts:.1f}s over {len(cands)} candidates: "
          f"CVaR20 {ch_start:.1f} -> {bst['cvar20']:.1f}", file=sys.stderr)

    # ---------------- output ----------------
    out = []
    W = out.append
    W("=" * 78)
    W("CVaR / DISTRIBUTIONALLY-ROBUST FPL OPTIMISER  (pure python)")
    W("=" * 78)
    W(f"pool={n} players  scenarios={S}  horizon=GW1-{HORIZON}  alpha={ALPHA}")
    W("")
    W("--- CORRELATION IS REAL: sample teammate correlations of 6-GW totals ---")
    pairs = []
    for club in ("ARS", "MCI", "LIV", "MUN", "CHE"):
        l = by_club_def.get(club, [])
        if len(l) >= 2:
            pairs.append((club, l[0], l[1]))
    for club, a, b in pairs:
        W(f"  {club:4} corr({pool[a]['name']:12},{pool[b]['name']:12}) = {corr(a,b):+.3f}")
    W("")
    W("--- STACK VARIANCE INFLATION (3 best GK/DEF per club, 6-GW total) ---")
    W(f"  {'club':5}{'mean':>8}{'sd_corr':>9}{'sd_indep':>10}{'infl':>7}"
      f"{'CVaR20_corr':>13}{'CVaR20_ind':>12}{'illusion':>10}")
    for club, names, sc, su in stack_rows[:8]:
        W(f"  {club:5}{sc['mean']:>8.1f}{sc['sd']:>9.1f}{su['sd']:>10.1f}"
          f"{sc['sd']/su['sd']:>7.2f}{sc['cvar20']:>13.1f}{su['cvar20']:>12.1f}"
          f"{su['cvar20']-sc['cvar20']:>+10.1f}")
    W("")
    W("--- MATCHED STACK vs SPREAD (3 DEF, price- AND mean-matched) ---")
    W(f"  {'club stack':22}{'£':>5}{'mean':>7}{'sd':>6}{'CVaR20':>8}   "
      f"{'vs 3-club spread':24}{'£':>5}{'mean':>7}{'sd':>6}{'CVaR20':>8}{'dCVaR':>7}")
    for c, stack, spread, sc, ss, sp, pp in matched:
        W(f"  {c+': '+'/'.join(pool[i]['name'][:6] for i in stack):22}{sp:>5.1f}"
          f"{sc['mean']:>7.1f}{sc['sd']:>6.1f}{sc['cvar20']:>8.1f}   "
          f"{'/'.join(pool[i]['name'][:6] for i in spread):24}{pp:>5.1f}"
          f"{ss['mean']:>7.1f}{ss['sd']:>6.1f}{ss['cvar20']:>8.1f}"
          f"{ss['cvar20']-sc['cvar20']:>+7.1f}")
    W("")
    W("--- SAME-POSITION vs CROSS-POSITION STACKING (both are '3 from one club') ---")
    W("  The max-3-per-club rule does NOT say which 3. Pairwise correlation of the")
    W("  6-GW totals differs sharply by whether the 3 share a scoring channel:")
    W(f"  {'club':5}{'trio':34}{'kind':7}{'mean_pair_corr':>16}{'sd':>7}{'CVaR20':>8}{'mean':>7}")
    def trio_row(club, names, kind):
        ix = []
        for nm in names:
            hit = [i for i, pl in enumerate(pool)
                   if pl["name"] == nm and pl["club"] == club]
            if not hit:
                return
            ix.append(hit[0])
        ps = [corr(ix[i], ix[j]) for i in range(3) for j in range(i + 1, 3)]
        v = [sum(P6[i][s] for i in ix) for s in range(S)]
        st = stats(v)
        W(f"  {club:5}{'/'.join(n[:10] for n in names):34}{kind:7}"
          f"{sum(ps)/3:>+16.3f}{st['sd']:>7.1f}{st['cvar20']:>8.1f}{st['mean']:>7.1f}")
    # same-position trio = 3 best DEF of a club ; cross-position = DEF+MID+FWD
    for club in ("NEW", "NFO", "TOT", "MCI"):
        d = sorted([i for i, pl in enumerate(pool)
                    if pl["club"] == club and pl["etype"] == 2], key=lambda i: -mu[i])
        if len(d) >= 3:
            trio_row(club, [pool[i]["name"] for i in d[:3]], "DEFx3")
        cross = []
        for et in (2, 3, 4):
            c = sorted([i for i, pl in enumerate(pool)
                        if pl["club"] == club and pl["etype"] == et], key=lambda i: -mu[i])
            if c:
                cross.append(c[0])
        if len(cross) == 3:
            trio_row(club, [pool[i]["name"] for i in cross], "D/M/F")
    W("")
    W("--- OPTIMISER RUNS (all re-scored under the TRUE correlated scenarios,")
    W("    real FPL rules: fixed XI + autosubs + vice-captain) ---")
    W(f"  {'model':32}{'mean':>7}{'sd':>7}{'CVaR20':>8}{'p10':>6}{'p90':>6}"
      f"{'up20':>7}{'maxclub':>8}{'#3stk':>6}")
    for label, r in runs.items():
        t = r["true"]
        cc = r["clubs"]
        mx = max(cc.values())
        n3 = sum(1 for v in cc.values() if v == 3)
        W(f"  {label:32}{t['mean']:>7.1f}{t['sd']:>7.1f}{t['cvar20']:>8.1f}"
          f"{t['p10']:>6.0f}{t['p90']:>6.0f}{t['cvar80up']:>7.1f}{mx:>8}{n3:>6}")
    W("")
    W("--- SELF-DELUSION OF THE NAIVE MODEL ---")
    for label in ("CVaR20 (NAIVE uncorrelated)", "Mean-only (NAIVE uncorrelated)"):
        r = runs[label]
        W(f"  {label}: believes CVaR20={r['own_est']['cvar20']:.1f} / sd={r['own_est']['sd']:.1f}; "
          f"truth CVaR20={r['true']['cvar20']:.1f} / sd={r['true']['sd']:.1f} "
          f"(overstated floor by {r['own_est']['cvar20']-r['true']['cvar20']:+.1f})")
    W("")

    # recommended squad = CVaR20 correlated
    rec_label = "CVaR20 (correlated)"
    rec = runs[rec_label]
    idxs, xi, cap, vice = rec["idxs"], rec["xi"], rec["cap"], rec["vice"]
    checks, spend, clubs = selfcheck(idxs, xi, pool)
    Tfix = squad_vec(xi, cap, P6, S)
    Tsub = evaluate_squad(idxs, xi, cap, vice, PG, MS, pool, S, mu)
    sfix, ssub = stats(Tfix), stats(Tsub)

    W("=" * 78)
    W(f"RECOMMENDED SQUAD  ({rec_label})")
    W("=" * 78)
    W(f"  {'pos':4}{'player':16}{'club':5}{'£':>6}{'mean':>7}{'sd':>6}{'CVaR20':>8}"
      f"{'pstart':>7}{'own%':>6}  slot")
    for row in squad_table(idxs, xi, cap, vice, pool, mu, sd, P6, S):
        W(f"  {row['pos']:4}{row['name'][:15]:16}{row['club']:5}{row['price']:>6.1f}"
          f"{row['mean']:>7.1f}{row['sd']:>6.1f}{row['cvar']:>8.1f}"
          f"{row['p_start']:>7.2f}{row['own']:>6.1f}  {row['xi']} {row['cap']}"
          + (f"  [{row['status']}] {row['news']}" if row['status'] != 'a' else ""))
    W(f"  formation {rec['form'][0]}-{rec['form'][1]}-{rec['form'][2]}   "
      f"spend £{spend:.1f}m   clubs: " + ", ".join(f"{k}x{v}" for k, v in clubs.items()))
    W("")
    W("  distribution of the 6-GW total (XI + captain), 3000 correlated scenarios:")
    W(f"    HEADLINE (autosubs + vice, real rules):")
    W(f"      mean {ssub['mean']:.1f}   stdev {ssub['sd']:.1f}   "
      f"CVaR20 (floor) {ssub['cvar20']:.1f}   p90 (ceiling) {ssub['p90']:.0f}")
    W(f"      p10 {ssub['p10']:.0f}   p50 {ssub['p50']:.0f}   "
      f"upper-CVaR20 {ssub['cvar80up']:.1f}   min {ssub['min']:.0f}   max {ssub['max']:.0f}")
    W(f"    reference (fixed XI, no autosubs, no vice): mean {sfix['mean']:.1f}  "
      f"sd {sfix['sd']:.1f}  CVaR20 {sfix['cvar20']:.1f}  p90 {sfix['p90']:.0f}")
    W(f"    autosub + vice insurance worth {ssub['mean']-sfix['mean']:+.1f} mean / "
      f"{ssub['cvar20']-sfix['cvar20']:+.1f} on the floor")
    W("")
    # per-GW breakdown
    W("  per-GW mean (autosub-aware):")
    pg_line = []
    for g in range(HORIZON):
        Tg = evaluate_squad(idxs, xi, cap, vice, [PG[g]], [MS[g]], pool, S, mu)
        pg_line.append(f"GW{g+1} {sum(Tg)/S:.1f}")
    W("    " + "  ".join(pg_line))
    W("")
    W("--- CONSTRAINT SELF-CHECK ---")
    for name, ok, got in checks:
        W(f"  [{'PASS' if ok else 'FAIL'}] {name:34} = {got}")
    W("")

    # risk-seeking alternative
    for lab, tag in (("Upper-tail (correlated)", "RISK-SEEKING (max upper-tail CVaR20)"),
                     ("MeanVar (correlated)", f"MEAN-VARIANCE (max mean - {LAM_MV}*sd)"),
                     ("Mean-only (correlated)", "NAIVE MEAN-EP BENCHMARK")):
        a = runs[lab]
        at = a["true"]
        W(f"--- ALTERNATIVE: {tag} ---")
        W("  " + ", ".join(f"{pool[i]['name']}({pool[i]['club']})"
                           + ("*" if i in set(a['xi']) else "")
                           for i in sorted(a['idxs'], key=lambda i: pool[i]['etype'])))
        W(f"  captain {pool[a['cap']]['name']}  vice {pool[a['vice']]['name']}   "
          f"mean {at['mean']:.1f}  sd {at['sd']:.1f}  CVaR20 {at['cvar20']:.1f}  "
          f"p90 {at['p90']:.0f}  up20 {at['cvar80up']:.1f}   "
          f"clubs " + ",".join(f"{k}{v}" for k, v in a['clubs'].items() if v >= 2))
        W("")
    W("  ('*' = starting XI)")
    W("")

    # head-to-head: does the CVaR squad actually beat the mean squad on the floor?
    rc = runs["CVaR20 (correlated)"]["true"]
    rm_ = runs["Mean-only (correlated)"]["true"]
    W("--- HEAD TO HEAD: CVaR20 squad vs naive mean-EP squad (same scenarios) ---")
    W(f"  mean   : {rc['mean']:7.1f} vs {rm_['mean']:7.1f}   "
      f"({rc['mean']-rm_['mean']:+.1f} <- CVaR gives up mean, as expected)")
    W(f"  stdev  : {rc['sd']:7.1f} vs {rm_['sd']:7.1f}   ({rc['sd']-rm_['sd']:+.1f})")
    W(f"  CVaR20 : {rc['cvar20']:7.1f} vs {rm_['cvar20']:7.1f}   "
      f"({rc['cvar20']-rm_['cvar20']:+.1f} <- the floor CVaR buys)")
    W(f"  pts of mean sacrificed per pt of floor gained: "
      + (f"{(rm_['mean']-rc['mean'])/(rc['cvar20']-rm_['cvar20']):.2f}"
         if rc['cvar20'] > rm_['cvar20'] else "n/a (no floor gain)"))
    W(f"  p90    : {rc['p90']:7.0f} vs {rm_['p90']:7.0f}   ({rc['p90']-rm_['p90']:+.0f})")
    W("")
    W(f"total runtime {time.time()-t0:.1f}s")

    txt = "\n".join(out)
    print(txt)
    return txt


if __name__ == "__main__":
    main()
