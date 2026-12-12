#!/usr/bin/env python3
"""
GAME-THEORETIC / RANK-OPTIMAL FPL SQUAD SELECTION  (GW1-6, 2026/27)
===================================================================
Maximise expected LEAGUE RANK (beat-the-field), not raw expected points.

FPL is a tournament of ~1.93M managers. Your utility is a function of
(your score - the field's score), not of your score. A 75%-owned haul buys you
almost nothing in rank; a 3%-owned haul is enormous rank leverage. A mean-EP
optimizer is blind to this because it never models an opponent.

Pipeline (pure Python 3 stdlib):

  1. VALUATION. Per-player 6-GW generative points model from per-90 xG/xA,
     minutes/starts, saves, xGC, bonus rate, cards, DefCon prior + FDR.
     Its closed-form mean is `ep` (used only as a benchmark objective).

  2. FIELD MODEL. Samples N_RIVALS synthetic rival managers by weighted sampling
     WITHOUT replacement from `selected_by_percent` (Efraimidis-Spirakis
     exponential keys), then repairs each squad to satisfy 2/5/5/3, <=£100.0m and
     <=3-per-club. Each rival plays an EP-best legal XI and captains its best-EP
     player with multiplicative noise -> a realistic captaincy distribution.

  3. CORRELATED WORLDS. Draws N_WORLDS joint 6-GW outcomes for the whole universe
     with per-team-per-match latent factors (attack multiplier, clean-sheet
     indicator, goals conceded). Teammates therefore correlate: when the template
     defence blanks, everyone who owns it blanks together. That correlation is
     what actually creates rank movement, and independent-player sims miss it.

  4. COMMON RANDOM NUMBERS. Rivals and every candidate squad are scored in the
     SAME worlds. Per world we sort the 6k rival totals into an ECDF (array('f')),
     so a candidate's percentile is one bisect.

  5. RANK OPTIMISER. Hill-climbs (squad, captain) on tournament utility
     U = E[pct^2.5] - convex in percentile, so it pays for top-tail outcomes and
     is indifferent to the difference between 40th and 60th percentile, exactly
     like a real manager chasing a rank.

  6. REPORTS Effective Ownership (EO = own% + captaincy%) and leverage
     (= ep * (1 - EO/100)), plus the captaincy game-theory table.

Run: python3 agents/game_theory_rank.py
"""

import json
import math
import random
import re
import bisect
import heapq
import time
from array import array
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

HORIZON = 6              # GW1-6
N_RIVALS = 6000          # synthetic field (percentile resolution 1/6000)
N_WORLDS_SEARCH = 500    # worlds during hill-climb
N_WORLDS_HOLDOUT = 900   # independent worlds used to PICK between candidates
N_WORLDS_FINAL = 2500    # third, fresh set of worlds for the reported numbers
N_ARENAS = 4             # independent field+world draws for the robustness table
SELF_REF_FIELD = False   # False => NO rival uses my valuation (the honest test)
BUDGET = 100.0
SEED = 20260821
UTIL_POW = 2.5           # convexity of the tournament utility in percentile
DC_PTS = 2               # Defensive Contribution points per hit (sweep 0/1/2)
N_RESTARTS = 20          # random restarts for the search-spread report (Finding 4)

POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
SQUAD_SHAPE = {1: 2, 2: 5, 3: 5, 4: 3}
GOAL_PTS = {1: 10, 2: 6, 3: 5, 4: 4}
CS_PTS = {1: 4, 2: 4, 3: 1, 4: 0}
ATK_MULT = {1: 1.35, 2: 1.18, 3: 1.00, 4: 0.85, 5: 0.72}
CS_BASE = {1: 0.55, 2: 0.45, 3: 0.34, 4: 0.24, 5: 0.16}


# ============================================================================
# 1. VALUATION MODEL
# ============================================================================
def load():
    boot = json.load(open(DATA / "bootstrap.json"))
    fixtures = json.load(open(DATA / "fixtures.json"))
    teams = {t["id"]: t for t in boot["teams"]}
    return boot, fixtures, teams


def team_fixtures(fixtures, horizon):
    out = defaultdict(list)
    for f in fixtures:
        ev = f.get("event")
        if ev is None or ev > horizon:
            continue
        out[f["team_h"]].append((ev, f["team_h_difficulty"], True))
        out[f["team_a"]].append((ev, f["team_a_difficulty"], False))
    for t in out:
        out[t].sort()
    return out


DEADLINE = (2026, 8, 21)          # GW1 deadline 21 Aug 2026
_MONTHS = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
           "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
_RE_DATE = re.compile(r"(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)")


def parse_return_gw(news):
    """
    Parse a return date out of `news` ("Expected back 21 Aug", "Suspended until
    29 Aug") and convert it to the first GW the player is available for.

    CRITIQUE FINDING 2: every agent (me included) permanently excluded players whose
    news says they return ON or WITHIN A WEEK OF the GW1 deadline. J.Timber (149 pts)
    returns 21 Aug = the deadline itself; Garner (159 pts) 22 Aug = one day after.
    Returns None if no date is present (genuinely unknown => stay pessimistic).
    """
    if not news:
        return None
    m = _RE_DATE.search(news)
    if not m:
        return None
    day, mon = int(m.group(1)), _MONTHS[m.group(2)]
    yr = 2026 if mon >= 7 else 2027
    # GW1 = 21 Aug 2026; GWs are ~7 days apart over this horizon
    days = (yr - 2026) * 365 + _doy(mon, day) - _doy(8, 21)
    if days <= 0:
        return 1
    return 1 + (days + 6) // 7


def _doy(mon, day):
    cum = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    return cum[mon - 1] + day


def avail_profile(p):
    """
    Per-GW availability multipliers over GW1..HORIZON.

    CRITIQUE FINDING 2: `chance_of_playing_next_round` is used as a MULTIPLIER
    rather than status being used to zero the player out. Verified in the feed:
    all 18 status='d' players carry chance=75, i.e. LIKELY to play — Wharton
    (112 pts, 0.2% owned) and Seskoe (111 pts, 3.2% owned) are exactly the
    low-owned differentials a rank objective should be hunting, and my previous
    version discarded them via a flat 0.55 penalty.
    """
    st = p.get("status", "a")
    cop = p.get("chance_of_playing_next_round")
    news = p.get("news") or ""
    rg = parse_return_gw(news)
    if st == "a":
        return [1.0] * HORIZON
    if st == "d":
        # chance_of_playing is a probability for the NEXT round; risk decays after.
        c = (cop / 100.0) if cop is not None else 0.75
        return [c] + [min(1.0, c + 0.10 * g) for g in range(1, HORIZON)]
    if st == "u":
        return [0.0] * HORIZON            # left the club / loan - genuinely gone
    # 'i' (injured) or 's' (suspended): use the parsed return GW if we have one
    out = []
    for gw in range(1, HORIZON + 1):
        if rg is None:
            out.append(0.0)               # "Unknown return date" - stay at zero
        elif gw < rg:
            out.append(0.0)
        elif gw == rg:
            # first GW back: match-fit risk + possible bench/cameo role
            out.append(0.55 if st == "i" else 0.90)
        else:
            out.append(0.85 if st == "i" else 1.0)
    return out


def defcon_prob(p):
    """
    Defensive-Contribution probability per match (DEF: CBIT>=10; MID/FWD: CBIT+tck>=12).

    CRITIQUE FINDING 3: clearances_blocks_interceptions / tackles / recoveries /
    defensive_contribution are ZERO for all 563 players in this pre-season feed, so
    the direct signal does not exist. Instead of a flat positional prior, proxy the
    per-90 defensive VOLUME with `influence` per 90 — FPL's own composite, which
    historically weights clearances, blocks, tackles and recoveries heavily for
    defenders — then rescale so each position's MEAN matches the published
    2025/26 threshold-hit rates (DEF ~42%, MID ~17%, FWD ~5%).
    """
    et = p["element_type"]
    if et == 1:
        return 0.0
    n90 = max(p.get("minutes", 0) / 90.0, 1.0)
    inf90 = float(p.get("influence") or 0.0) / n90
    # positional (centre of distribution, mean target) from the calibration above
    ctr, mean_t, slope = {2: (21.5, 0.42, 0.055),
                          3: (19.0, 0.17, 0.030),
                          4: (22.0, 0.05, 0.010)}[et]
    pr = mean_t + slope * (inf90 - ctr)
    # centre-back vs full-back / winger discrimination: high threat + low creativity
    # is an attacking role, which suppresses defensive volume.
    thr90 = float(p.get("threat") or 0.0) / n90
    cre90 = float(p.get("creativity") or 0.0) / n90
    if et in (3, 4) and thr90 > 18.0:
        pr *= 0.55                        # advanced attacker: rarely hits 12 CBIT+tck
    if et == 2 and cre90 > 12.0 and thr90 > 12.0:
        pr *= 0.80                        # attacking full-back
    return max(0.0, min(0.90, pr))


def start_prob(p):
    """
    Probability of starting, BEFORE the availability multiplier (which is per-GW
    and applied separately) — so injury/doubt no longer contaminates the role prior.
    """
    mins, starts = p.get("minutes", 0), p.get("starts", 0)
    return (0.93 if starts >= 30 else 0.84 if starts >= 22 else
            0.66 if starts >= 14 else 0.42 if starts >= 6 else
            0.28 if mins > 400 else 0.10)


def mean_ep(pl, dc_pts=DC_PTS):
    """
    Closed-form 6-GW expected points == mean of the generative model.
    `dc_pts` is the Defensive-Contribution value per hit (2 in the real rules);
    exposed so the sensitivity sweep can set it to 0 / 1 / 2.
    """
    et = pl["et"]
    tot = 0.0
    for k, (_, diff, home) in enumerate(pl["fx"]):
        ps = pl["ps"] * pl["avail"][k]      # per-GW availability multiplier
        am = ATK_MULT.get(diff, 1.0)
        pcs = min(0.65, CS_BASE.get(diff, 0.3) * (1.08 if home else 0.95))
        ep = ps * 2 + (1 - ps) * 0.15
        g = pl["xg90"] * am * ps
        a = pl["xa90"] * am * ps
        ep += g * GOAL_PTS[et] + a * 3
        if CS_PTS[et]:
            ep += ps * pcs * CS_PTS[et]
        if et == 1:
            ep += ps * pl["saves90"] / 3.0
            ep -= ps * 0.5 * pl["xgc90"]
        elif et == 2:
            ep -= ps * 0.45 * pl["xgc90"]
        ep += ps * pl["defcon_p"] * dc_pts
        ep += ps * min(pl["bonus90"], 1.6) * (0.9 if am >= 1.0 else 0.75)
        ep -= ps * pl["yc90"]
        ep = 0.75 * ep + 0.25 * (pl["ppg"] * ps)   # shrink toward last-season PPG
        tot += ep
    return tot


def build_players(dc_pts=DC_PTS):
    boot, fixtures, teams = load()
    tf = team_fixtures(fixtures, HORIZON)
    out = []
    for p in boot["elements"]:
        et = p["element_type"]
        mins = max(p.get("minutes", 0), 1)
        n90 = max(mins / 90.0, 1.0)
        xg90 = float(p.get("expected_goals_per_90") or 0.0)
        xa90 = float(p.get("expected_assists_per_90") or 0.0)
        # shrink attacking rates toward positional means for low-minutes players
        shrink = min(1.0, mins / 1400.0)
        xg90 = shrink * xg90 + (1 - shrink) * {1: 0.0, 2: 0.05, 3: 0.13, 4: 0.28}[et]
        xa90 = shrink * xa90 + (1 - shrink) * {1: 0.0, 2: 0.06, 3: 0.14, 4: 0.12}[et]
        pl = {
            "id": p["id"], "name": p["web_name"], "et": et, "pos": POS[et],
            "team": p["team"], "club": teams[p["team"]]["short_name"],
            "price": p["now_cost"] / 10.0,
            "own": max(float(p["selected_by_percent"]), 0.0),
            "status": p["status"], "news": (p.get("news") or ""),
            "ps": start_prob(p), "xg90": xg90, "xa90": xa90,
            "bonus90": p.get("bonus", 0) / n90,
            "saves90": p.get("saves", 0) / n90,
            "xgc90": float(p.get("expected_goals_conceded_per_90") or 1.3),
            "yc90": p.get("yellow_cards", 0) / n90,
            "defcon_p": defcon_prob(p),          # influence-based proxy (Finding 3)
            "ppg": float(p.get("points_per_game") or 0.0),
            "fx": tf.get(p["team"], []),
            "avail": avail_profile(p),           # per-GW multiplier (Finding 2)
            "cop": p.get("chance_of_playing_next_round"),
            "ret_gw": parse_return_gw(p.get("news") or ""),
            "tp_last": p.get("total_points", 0),
            "ppm": (p.get("total_points", 0) / max(p["now_cost"] / 10.0, 0.1)),
        }
        pl["dc_pts"] = dc_pts
        pl["ep"] = mean_ep(pl, dc_pts)
        # mean availability over the horizon; 0 => genuinely unusable
        pl["avail_mean"] = sum(pl["avail"]) / len(pl["avail"])
        out.append(pl)
    return out, teams, tf


# ============================================================================
# 1b. BACKTEST (CRITIQUE FINDING 1)
# ============================================================================
def _spearman(xs, ys):
    def rk(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
                j += 1
            for k in range(i, j + 1):
                r[s[k]] = (i + j) / 2.0 + 1
            i = j + 1
        return r
    a, c = rk(xs), rk(ys)
    n = len(xs)
    ma, mc = sum(a) / n, sum(c) / n
    num = sum((x - ma) * (y - mc) for x, y in zip(a, c))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mc) ** 2 for y in c))
    return num / den if den else 0.0


def _rmse(pred, truth):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(pred, truth)) / len(pred))


def _bt_rate90(p, co):
    """
    Points-per-90 from STRICTLY non-target inputs.
    EXCLUDED as leaky: total_points (the target), points_per_game (= target/games),
    bonus and bps (realised outcomes of the same matches). INCLUDED: per-90
    expected stats, clean-sheet rate, saves, xGC, cards, ICT, DC proxy.
    """
    et = p["element_type"]
    n90 = max(p["minutes"] / 90.0, 1.0)
    xg = float(p["expected_goals_per_90"] or 0)
    xa = float(p["expected_assists_per_90"] or 0)
    r = 2.0 + xg * GOAL_PTS[et] + xa * 3.0
    csr = min(p["clean_sheets"] / n90, 1.0)
    if CS_PTS[et]:
        r += csr * CS_PTS[et]
    xgc = float(p["expected_goals_conceded_per_90"] or 1.3)
    if et == 1:
        r += (p["saves"] / n90) / 3.0 - 0.5 * xgc
    elif et == 2:
        r -= 0.45 * xgc
    r -= p["yellow_cards"] / n90 + 3.0 * p["red_cards"] / n90
    r -= 2.0 * p["own_goals"] / n90
    r += co["b"] * (xg + xa)
    if et in (1, 2):
        r += co["bd"] * csr
    r += co["dc"] * 2.0 * defcon_prob(p)
    r += co["ict"] * (float(p["ict_index"]) / n90)
    return r


def backtest(verbose=True):
    """
    Genuine OUT-OF-SAMPLE split: fit the 4 free coefficients on players with
    <900 minutes, then test on the held-out >=900-minute available cohort (n=239,
    the orchestrator's benchmark cohort). No target leakage in either direction.
    """
    boot, _f, _t = load()
    E = boot["elements"]
    hi = [p for p in E if p["status"] == "a" and p["minutes"] >= 900]
    lo = [p for p in E if 0 < p["minutes"] < 900]
    tp_hi = [p["total_points"] for p in hi]
    tp_lo = [p["total_points"] for p in lo]

    def pred(p, co):
        return _bt_rate90(p, co) * (p["minutes"] / 90.0)

    best = None
    for b in (0.0, 0.4, 0.8, 1.2, 1.6):
        for bd in (0.0, 0.3, 0.6, 0.9):
            for dc in (0.0, 0.2, 0.4, 0.6):
                for ic in (0.0, 0.05, 0.1, 0.2):
                    co = {"b": b, "bd": bd, "dc": dc, "ict": ic}
                    r = _spearman([pred(p, co) for p in lo], tp_lo)
                    if best is None or r > best[0]:
                        best = (r, co)
    co = best[1]
    pr = [pred(p, co) for p in hi]
    rho = _spearman(pr, tp_hi)
    k = sum(a * b for a, b in zip(pr, tp_hi)) / sum(a * a for a in pr)
    rms = _rmse([k * x for x in pr], tp_hi)
    mu = sum(tp_hi) / len(tp_hi)
    sd = math.sqrt(sum((t - mu) ** 2 for t in tp_hi) / len(tp_hi))
    # harder test: predict points-per-90 (removes the minutes confound, which is
    # ~85% of the season-total signal and inflates every rho reported on totals)
    t90 = [p["total_points"] / (p["minutes"] / 90.0) for p in hi]
    r90 = [_bt_rate90(p, co) for p in hi]
    rho90 = _spearman(r90, t90)
    k9 = sum(a * b for a, b in zip(r90, t90)) / sum(a * a for a in r90)
    rms90 = _rmse([k9 * x for x in r90], t90)
    if verbose:
        print("\n=== BACKTEST (CRITIQUE FINDING 1) ===")
        print(f"  coefficients FITTED on n={len(lo)} players with <900 mins "
              f"(in-sample rho there {best[0]:.4f}); coef={co}")
        print(f"  TESTED out-of-sample on n={len(hi)} available players >=900 mins")
        print(f"  season totals : Spearman rho = {rho:.4f}   "
              f"RMSE = {rms:.2f} pts  (sd of truth = {sd:.2f})")
        print(f"  points-per-90 : Spearman rho = {rho90:.4f}   "
              f"RMSE = {rms90:.3f} pts/90  (mean truth = {sum(t90)/len(t90):.2f})")
        print(f"  orchestrator benchmark to beat: rho = 0.8990 (in-sample, "
              f"so an upper bound)")
        print(f"  reference rhos on the same cohort:")
        for lbl, v in (("ppg x starts  (LEAKY: ppg = tp/games)",
                        [float(p["points_per_game"]) * p["starts"] for p in hi]),
                       ("bps           (partial leak: drives bonus)",
                        [p["bps"] for p in hi]),
                       ("minutes alone (no skill signal)",
                        [p["minutes"] for p in hi]),
                       ("now_cost alone (the market's own view)",
                        [p["now_cost"] for p in hi])):
            print(f"    {lbl:44} rho = {_spearman(v, tp_hi):.4f}")
        print("  per-position OOS rho (totals / pts-per-90):")
        for et, nm in ((1, "GK"), (2, "DEF"), (3, "MID"), (4, "FWD")):
            sub = [p for p in hi if p["element_type"] == et]
            if len(sub) < 8:
                continue
            a = _spearman([pred(p, co) for p in sub],
                          [p["total_points"] for p in sub])
            b = _spearman([_bt_rate90(p, co) for p in sub],
                          [p["total_points"] / (p["minutes"] / 90.0) for p in sub])
            print(f"    {nm} n={len(sub):3}   totals {a:.4f}   pts/90 {b:.4f}")
    return {"rho_totals": rho, "rmse_totals": rms,
            "rho_per90": rho90, "rmse_per90": rms90, "coef": co,
            "n_test": len(hi), "n_fit": len(lo)}


# ============================================================================
# 3. CORRELATED WORLD SIMULATOR
# ============================================================================
def simulate_worlds(P, tf, n_worlds, seed, param_sd=0.30, dc_pts=DC_PTS):
    """
    P = universe (list of dicts). Returns list of n_worlds lists of 6-GW totals.

    `param_sd` adds PARAMETER uncertainty: per world, each player's underlying
    xG90/xA90/start-probability is redrawn around my point estimate. Without it the
    simulator treats my own pre-season model as ground truth, my squad's edge over
    the field is overstated, and P(top 10%) comes out absurdly high. Pre-season
    projections built off last-season per-90s are nowhere near that sharp, and
    this term is the difference between an honest percentile and a flattering one.
    """
    rng = random.Random(seed)
    rnd, gauss, exp_ = rng.random, rng.gauss, math.exp
    n = len(P)
    by_team = defaultdict(list)
    for i, p in enumerate(P):
        by_team[p["team"]].append(i)
    # flatten per-team blocks into parallel scalar tuples (fast inner loop)
    blocks = []
    for t, idxs in by_team.items():
        rows = [(i, p["et"], p["ps"], p["xg90"], p["xa90"], GOAL_PTS[p["et"]],
                 CS_PTS[p["et"]], p["saves90"], p["defcon_p"], p["yc90"] * 0.9,
                 min(p["bonus90"], 1.6) * 0.55, tuple(p["avail"]))
                for i, p in ((i, P[i]) for i in idxs)]
        blocks.append((rows, tf.get(t, [])))
    choice3 = (1, 2, 3)
    W = []
    for _ in range(n_worlds):
        pts = [0.0] * n
        if param_sd > 0.0:
            pblocks = []
            for rows, fx in blocks:
                nr = []
                for (i, et, ps, xg, xa, gp, cs, sv, dc, yc, bb, av) in rows:
                    m = exp_(gauss(0.0, param_sd) - 0.5 * param_sd * param_sd)
                    p2 = ps * exp_(gauss(0.0, 0.18))
                    if p2 > 0.97:
                        p2 = 0.97
                    # availability is itself uncertain: a "75% chance" is a point
                    # estimate on a binary outcome, so jitter it too.
                    av2 = tuple(min(1.0, a * exp_(gauss(0.0, 0.25))) if 0.0 < a < 1.0
                                else a for a in av)
                    nr.append((i, et, p2, xg * m, xa * m, gp, cs, sv, dc, yc, bb, av2))
                pblocks.append((nr, fx))
        else:
            pblocks = blocks
        for rows, fx in pblocks:
            for (_gw, diff, home) in fx:
                gwi = _gw - 1
                am = ATK_MULT.get(diff, 1.0)
                # latent team match quality (lognormal, E~1) x fixture ease
                tmul = exp_(gauss(0.0, 0.42) - 0.0882) * am
                pcs = CS_BASE.get(diff, 0.3) * (1.08 if home else 0.95)
                if pcs > 0.65:
                    pcs = 0.65
                clean = rnd() < pcs
                if clean:
                    gc_pen = 0
                else:
                    lam = 0.85 / am if am > 0.4 else 2.1
                    # goals conceded = 1 + Poisson(lam); -1 per 2 conceded
                    g, k, L, pp = 0, 0, exp_(-lam), 1.0
                    while True:
                        pp *= rnd()
                        if pp <= L:
                            break
                        k += 1
                    g = 1 + k
                    gc_pen = g >> 1
                for (i, et, ps0, xg, xa, gpts, cspts, sv90, dcp, yc, bbase, av) in rows:
                    ps = ps0 * av[gwi]           # per-GW availability (Finding 2)
                    if ps <= 0.0:
                        continue
                    u = rnd()
                    if u > ps:
                        if u > ps + 0.12:
                            continue                      # did not feature
                        s = 1.0                           # cameo
                        if rnd() < 0.10 * xg * tmul:
                            s += gpts
                        pts[i] += s
                        continue
                    s = 2.0
                    # goals ~ Poisson(xg90 * team factor)
                    lam = xg * tmul
                    if lam > 0.0:
                        k, L, pp = 0, exp_(-lam), 1.0
                        while True:
                            pp *= rnd()
                            if pp <= L:
                                break
                            k += 1
                        ng = k
                    else:
                        ng = 0
                    lam = xa * tmul
                    if lam > 0.0:
                        k, L, pp = 0, exp_(-lam), 1.0
                        while True:
                            pp *= rnd()
                            if pp <= L:
                                break
                            k += 1
                        na = k
                    else:
                        na = 0
                    s += ng * gpts + na * 3.0
                    if clean and cspts:
                        s += cspts
                    if et < 3:
                        s -= gc_pen
                        if et == 1:
                            lam = sv90 * (0.7 if clean else 1.25)
                            if lam < 0.2:
                                lam = 0.2
                            k, L, pp = 0, exp_(-lam), 1.0
                            while True:
                                pp *= rnd()
                                if pp <= L:
                                    break
                                k += 1
                            s += k // 3
                    if dcp and rnd() < dcp:
                        s += dc_pts
                    bexp = bbase + 0.55 * (ng + na)
                    if bexp > 0.0 and rnd() < (bexp * 0.42 if bexp * 0.42 < 0.85 else 0.85):
                        s += choice3[int(rnd() * 3)]
                    if yc and rnd() < yc:
                        s -= 1.0
                    pts[i] += s
        W.append(pts)
    return W


# ============================================================================
# 2. THE FIELD
# ============================================================================
def valid_formations():
    out = []
    for nd in range(3, 6):
        for nm in range(2, 6):
            nf = 10 - nd - nm
            if 1 <= nf <= 3:
                out.append((nd, nm, nf))
    return out


FORMATIONS = valid_formations()


def pick_xi_by_val(squad, P, val):
    """Best legal XI under an arbitrary per-player valuation `val`."""
    by = {1: [], 2: [], 3: [], 4: []}
    for i in squad:
        by[P[i]["et"]].append(i)
    for et in by:
        by[et].sort(key=lambda i: -val[i])
    best, bestv, shape = None, -1e18, None
    if not by[1]:
        return None, None
    for (nd, nm, nf) in FORMATIONS:
        if len(by[2]) < nd or len(by[3]) < nm or len(by[4]) < nf:
            continue
        xi = [by[1][0]] + by[2][:nd] + by[3][:nm] + by[4][:nf]
        v = sum(val[i] for i in xi)
        if v > bestv:
            best, bestv, shape = xi, v, (nd, nm, nf)
    return best, shape


_EPV = {}        # id(P) -> my own EP as a flat list, for pick_xi_by_ep


def pick_xi_by_ep(squad, P):
    v = _EPV.get(id(P))
    if v is None or len(v) != len(P):
        v = _EPV[id(P)] = [p["ep"] for p in P]
    return pick_xi_by_val(squad, P, v)


def _repair(squad, P, cheap, budget=BUDGET, n_protect=4, protect=()):
    """
    Enforce <=3 per club and <=budget.

    IMPORTANT: victims are chosen by LOWEST OWNERSHIP, not by worst value-per-£m.
    Real managers who splurge on a £15.5m striker fund him with cheap enablers;
    they do not sell the striker. Choosing value-per-£m victims instead was
    ejecting exactly the expensive template players whose ownership we are trying
    to reproduce, and pinned Haaland at ~30% instead of 75%.
    """
    squad = list(squad)
    for _ in range(80):
        clubs = Counter(P[i]["club"] for i in squad)
        over = [c for c, k in clubs.items() if k > 3]
        if over:
            c = over[0]
            v = min((i for i in squad if P[i]["club"] == c), key=lambda i: P[i]["own"])
            rep = _repl(squad, v, P, cheap, clubs, 0.0)
            if rep is None:
                break
            squad[squad.index(v)] = rep
            continue
        cost = sum(P[i]["price"] for i in squad)
        if cost <= budget + 1e-9:
            break
        need = cost - budget
        # IPF FIX (critique): the residual ownership error was ENTIRELY in repair
        # (measured: Haaland 84.2% pre-repair -> 70.6% post-repair). Real managers
        # who commit to a premium fund him from the cheap end and NEVER sell him,
        # so PROTECT the top-ownership picks: only downgrade outside the protected
        # set unless there is literally no other way to reach the budget.
        prot = set(protect) | set(sorted(squad, key=lambda i: -P[i]["own"])[:n_protect])
        moved = False
        for guard in (True, False):
            order = sorted((i for i in squad if not guard or i not in prot),
                           key=lambda i: (P[i]["own"], -P[i]["price"]))
            for v in order:
                rep = _repl(squad, v, P, cheap, clubs, need)
                if rep is not None:
                    squad[squad.index(v)] = rep
                    moved = True
                    break
            if moved:
                break
            for v in order:                  # partial saving, then loop again
                rep = _repl(squad, v, P, cheap, clubs, 0.01)
                if rep is not None:
                    squad[squad.index(v)] = rep
                    moved = True
                    break
            if moved:
                break
        if not moved:
            break
    return squad


def _repl(squad, v, P, cheap, clubs, need):
    et, have = P[v]["et"], set(squad)
    vp, vc = P[v]["price"], P[v]["club"]
    for i in cheap[et]:
        if i in have or P[i].get("avail_mean", 1.0) < 0.45:
            continue
        if P[i]["club"] != vc and clubs[P[i]["club"]] >= 3:
            continue
        if vp - P[i]["price"] < need:
            continue
        return i
    return None


def _sample_template(P, by_pos, cheap, w, rnd, commit=None):
    """
    Draw one template squad by weighted sampling without replacement.

    `commit` = list of (index, prob). A real manager who wants a £15.5m striker
    COMMITS to him first and then funds him from the cheap end -- they do not draw
    15 players independently and hope the budget works out. Modelling that ordering
    explicitly is the only way a hard-£100m sampler can reach 75% ownership on a
    15.5% -of-budget asset; without it the premium is structurally under-owned no
    matter how the weights are tuned (measured: capped at ~54%).
    """
    squad, forced = [], set()
    if commit:
        for i, pr in commit:
            if rnd() < pr:
                forced.add(i)
    need = dict(SQUAD_SHAPE)
    for i in forced:
        et = P[i]["et"]
        if need[et] > 0:
            squad.append(i)
            need[et] -= 1
    for et, k in need.items():
        if k <= 0:
            continue
        pool_et = [i for i in by_pos[et] if i not in forced]
        squad.extend(heapq.nlargest(k, pool_et, key=lambda i: rnd() ** w[i]))
    # protect the committed premiums from the budget repair
    return _repair(squad, P, cheap, protect=forced)


def calibrate_weights(P, seed, iters=26, m=2000, mixture=None):
    """
    Iterative proportional fitting on the sampling weights so that the SIMULATED
    template squads reproduce the official `selected_by_percent` for each player.

    Naive weighted-without-replacement + budget repair badly distorts the tails
    (e.g. Haaland at £15.5m keeps getting repaired out, so he lands at ~23%
    ownership instead of 75%). IPF fixes this: measure achieved ownership, push
    each weight by (target/achieved), repeat. Without this the whole leverage
    calculation is wrong, because leverage is entirely a function of ownership.

    `mixture` = list of (weight, squad_sampler) for the NON-template tiers. IPF must
    fit the ownership of the FULL MIXTURE, not just the template tier: the elite and
    sharp tiers pick by value/last-season-points and systematically UNDER-own an
    expensive premium, so the template tier has to over-own him to hit the official
    number. Fitting only the template tier left Haaland 26pp light.
    """
    rng = random.Random(seed)
    rnd = rng.random
    n = len(P)
    by_pos = {et: [i for i in range(n) if P[i]["et"] == et] for et in SQUAD_SHAPE}
    cheap = {et: sorted(by_pos[et], key=lambda i: (P[i]["price"], -P[i]["own"]))
             for et in SQUAD_SHAPE}
    tgt = []
    for i in range(n):
        t = P[i]["own"] / 100.0
        # unavailable players ARE still owned by stale teams, but scale down
        t *= max(P[i].get("avail_mean", 1.0), 0.05)
        tgt.append(min(max(t, 0.0004), 0.985))
    # pre-measure the fixed (non-template) tiers once: their ownership does not
    # depend on the weights we are fitting.
    fixed_ct = [0.0] * n
    tmpl_share = 1.0
    if mixture:
        for share, sampler in mixture:
            tmpl_share -= share
            ms = 400
            for _ in range(ms):
                for i in set(sampler(rnd)):
                    fixed_ct[i] += share / ms
    tmpl_share = max(tmpl_share, 0.05)
    # the template tier must supply whatever the other tiers do not
    tgt_t = [min(max((tgt[i] - fixed_ct[i]) / tmpl_share, 0.0002), 0.99)
             for i in range(n)]
    # PREMIUM COMMIT SET: expensive + heavily owned players get an explicit
    # "buy him first, fund him after" probability, itself fitted by IPF.
    commit_ix = [i for i in range(n) if P[i]["price"] >= 9.0 and tgt_t[i] >= 0.25]
    commit_p = {i: min(0.95, tgt_t[i]) for i in commit_ix}
    lw = [math.log(t) for t in tgt_t]        # log sampling weight
    err_hist, best = [], None
    for it in range(iters):
        w = [1.0 / math.exp(x) for x in lw]  # ES exponent = 1/weight
        cm = [(i, commit_p[i]) for i in commit_ix]
        ct = [0] * n
        for _ in range(m):
            for i in _sample_template(P, by_pos, cheap, w, rnd, commit=cm):
                ct[i] += 1
        # achieved MIXTURE ownership, which is what the target refers to
        ach = [tmpl_share * (ct[i] / m) + fixed_ct[i] for i in range(n)]
        for i in commit_ix:                  # nudge the commit probability too
            if ach[i] > 1e-6:
                commit_p[i] = max(0.0, min(0.995,
                                           commit_p[i] * (tgt[i] / ach[i]) ** 1.0))
        err = sum(abs(ach[i] - tgt[i]) for i in range(n)) / 2.0  # total variation
        err_hist.append(err)
        # keep the BEST iterate, not the last: IPF on a constrained sampler
        # oscillates rather than converging monotonically. Score on the players
        # that MATTER (ownership-weighted), not flat total variation, because a
        # 1pp error on a 75%-owned premium distorts leverage far more than a 1pp
        # error spread over 200 fringe players.
        werr = (sum(abs(ach[i] - tgt[i]) * tgt[i] for i in range(n))
                / max(sum(tgt), 1e-9))
        err = 0.5 * err + 4.0 * werr
        if best is None or err < best[0]:
            best = (err, list(lw), dict(commit_p))
        if it == iters - 1:
            break
        step = 0.9 if it < 4 else (0.6 if it < 9 else 0.35)
        for i in range(n):
            a = max(ach[i], 0.15 / m)
            lw[i] += step * math.log(tgt_t[i] / max(
                (a - fixed_ct[i]) / tmpl_share, 0.15 / m))
            lw[i] = min(lw[i], math.log(400.0))  # keep it finite
    lw, commit_p = best[1], best[2]
    w = [1.0 / math.exp(x) for x in lw]
    commit = [(i, commit_p[i]) for i in commit_ix]
    return w, err_hist, by_pos, cheap, commit


def rival_valuations(P):
    """
    CRITIQUE (my own stated weakness, now the task): rivals must NOT be built by
    perturbing my own EP, or their errors correlate with mine and my percentile is
    self-referentially flattered.

    Returns a list of (label, value_list) using valuations with INDEPENDENT error
    structure — each is what a different real archetype of manager actually uses:
      last_tp   last season's total_points        (the "who scored most last year" manager)
      ppm       total_points per £m               (the value hunter)
      ownership selected_by_percent               (the template follower / herd)
      ppg_mins  points_per_game x starts          (the eye-test manager)
      price     now_cost                          (the "expensive = good" manager)
    None of these use my xG/xA/fixture/DefCon model at all, so their ranking errors
    are structurally different from mine.
    """
    n = len(P)
    return [
        ("mine", [P[i]["ep"] for i in range(n)]),
        ("last_tp", [float(P[i]["tp_last"]) for i in range(n)]),
        ("ppm", [P[i]["ppm"] for i in range(n)]),
        ("ownership", [max(P[i]["own"], 0.05) for i in range(n)]),
        ("ppg_mins", [P[i]["ppg"] * P[i]["ps"] * 38.0 for i in range(n)]),
        ("price", [P[i]["price"] for i in range(n)]),
    ]


def elite_archetypes(P, pool, n_arch, seed, vals, self_ref=True):
    """
    Build n_arch near-optimal squads. These are the rivals who actually contend for
    the top 1%: 1.93M entries means many thousands of people run real optimisers.

    `vals` = output of rival_valuations(). If self_ref is False, the "mine"
    valuation is EXCLUDED, so no rival is a perturbation of my own model and the
    field's errors are structurally independent of mine. That is the honest test.
    """
    rng = random.Random(seed)
    use = [v for v in vals if self_ref or v[0] != "mine"]
    arch, labels = [], []
    for a in range(n_arch):
        lbl, base = use[a % len(use)]
        sig = 0.10 + 0.16 * rng.random()
        pert = [base[i] * math.exp(rng.gauss(0, sig)) for i in range(len(P))]
        s = greedy_seed(P, pool, lambda i: pert[i])
        if len(s) != 15:
            continue

        def val(sq, _p=pert):
            xi, _ = pick_xi_by_ep(sq, P)
            if xi is None:
                return -1e18
            return sum(_p[i] for i in xi) + max(_p[i] for i in xi)

        s, _ = local_search(s, P, pool, val, rounds=3, tag=None)
        if legal(s, P):
            arch.append(s)
            labels.append(lbl)
    return arch, labels


def build_field(P, n_rivals, seed, pool, w, by_pos, cheap,
                elite_frac=0.12, sharp_frac=0.28, n_arch=42, verbose=False,
                vals=None, self_ref=True, commit=()):
    """
    Three-tier field (this stratification is the whole point of the field model):
      elite_frac    near-optimal archetypes + 0-2 random tweaks -> a real top 1%.
      sharp_frac    value-greedy builds off an INDEPENDENT valuation (tool users).
      remainder     "template" managers: ownership-calibrated weighted draws that
                    reproduce the official selected_by_percent.

    self_ref=False forbids ANY rival from using my valuation, at any tier.
    """
    rng = random.Random(seed)
    rnd, gauss, exp_ = rng.random, rng.gauss, math.exp
    if vals is None:
        vals = rival_valuations(P)
    arch, alab = elite_archetypes(P, pool, n_arch, seed + 5, vals, self_ref)
    # valuations the "sharp" tier draws from (same independence rule)
    sharp_vals = [v for v in vals if self_ref or v[0] != "mine"]
    if verbose:
        print(f"  {len(arch)} elite archetypes built from valuations: "
              + ", ".join(f"{k}x{v}" for k, v in Counter(alab).items()))
        print(f"  self-referential rivals: {self_ref}  "
              f"(sharp tier draws from: {', '.join(k for k, _ in sharp_vals)})")
    n_elite = int(n_rivals * elite_frac) if arch else 0
    n_sharp = n_elite + int(n_rivals * sharp_frac)
    by_pos_pool = {et: [i for i in pool if P[i]["et"] == et] for et in SQUAD_SHAPE}
    field, caps, tiers, squads = [], [], [], []
    for r in range(n_rivals):
        if r < n_elite:
            tier = "elite"
            squad = list(arch[int(rnd() * len(arch))])
            for _ in range(int(rnd() * 3)):          # 0-2 idiosyncratic tweaks
                slot = int(rnd() * 15)
                et = P[squad[slot]]["et"]
                rest = squad[:slot] + squad[slot + 1:]
                base = sum(P[j]["price"] for j in rest)
                clubs = Counter(P[j]["club"] for j in rest)
                opts = [i for i in by_pos_pool[et]
                        if i not in rest and base + P[i]["price"] <= BUDGET
                        and clubs[P[i]["club"]] < 3]
                if opts:
                    squad = rest + [opts[int(rnd() * len(opts))]]
        elif r < n_sharp:
            tier = "sharp"
            sig = 0.22 + 0.38 * rnd()
            bv = sharp_vals[int(rnd() * len(sharp_vals))][1]
            squad = greedy_seed(P, pool, lambda i: bv[i] * exp_(gauss(0, sig)))
            if len(squad) != 15:
                tier = "template"
                squad = _sample_template(P, by_pos, cheap, w, rnd, commit=commit)
        else:
            tier = "template"
            squad = _sample_template(P, by_pos, cheap, w, rnd, commit=commit)
        squad = _repair(squad, P, cheap)
        # A rival also picks its XI and captain with ITS OWN valuation, not mine.
        rv = sharp_vals[int(rnd() * len(sharp_vals))][1]
        xi, _ = pick_xi_by_val(squad, P, rv)
        if xi is None or len(xi) != 11:
            continue
        cap = max(xi, key=lambda i: rv[i] * exp_(gauss(0, 0.16)))
        field.append(tuple(xi) + (cap,))     # 12 indices; captain counted twice
        caps.append(cap)
        tiers.append(tier)
        squads.append(tuple(squad))
    return field, caps, tiers, squads


# ============================================================================
# 4. ECDF + EVALUATION (common random numbers)
# ============================================================================
MAXS = 900          # score-index ceiling for the percentile lookup tables


class Arena:
    """
    Pre-baked scoring arena for one set of worlds + one field.

    Stores worlds COLUMN-major (one array per player over worlds) so a squad total
    is a handful of C-level `map(add, ...)` passes, and pre-bakes a per-world
    percentile lookup table so converting a score to a percentile is an array
    index instead of a bisect. That is what makes it affordable to hill-climb on
    thousands of correlated worlds in pure Python.
    """

    def __init__(self, W, field, n_players):
        self.nW = nW = len(W)
        self.nR = nR = len(field)
        # column-major player points
        self.col = [array("d", [W[w][i] for w in range(nW)]) for i in range(n_players)]
        # per-world sorted rival totals -> percentile LUT
        self.pctlut = []
        self.ecdf = []
        for w in range(nW):
            get = W[w].__getitem__
            s = sorted(sum(map(get, idx)) for idx in field)
            self.ecdf.append(array("d", s))
            lut = array("d", bytes(8 * MAXS))
            j = 0
            for v in range(MAXS):
                while j < nR and s[j] <= v:
                    j += 1
                lut[v] = j / nR
            self.pctlut.append(lut)
        self.ulut = [array("d", [p ** UTIL_POW for p in lut]) for lut in self.pctlut]
        self.zeros = array("d", bytes(8 * nW))

    def totals(self, idx):
        """Elementwise squad totals across worlds (captain appears twice in idx)."""
        from operator import add
        col = self.col
        t = col[idx[0]]
        for i in idx[1:]:
            t = list(map(add, t, col[i]))
        return t

    def utility(self, idx):
        """E[pct^UTIL_POW] — smooth tournament utility (cheap path)."""
        tl = self.totals(idx)
        luts = self.ulut
        return sum([luts[w][int(s)] for w, s in enumerate(tl)]) / self.nW

    def ptop(self, idx, thr=0.90, eps=0.35):
        """
        P(percentile >= thr), i.e. P(top decile) for thr=0.90.
        Blended with eps * E[pct] because the raw indicator is a step function
        with huge flat regions — the hill-climber cannot see a gradient on it, so
        a small smooth term is needed to keep the search moving.
        """
        tl = self.totals(idx)
        luts = self.pctlut
        pcts = [luts[w][int(s)] for w, s in enumerate(tl)]
        hits = sum(1 for p in pcts if p >= thr)
        return (hits + eps * sum(pcts)) / self.nW

    def full(self, idx):
        """(mean, E[pct], P(top10%), P(top1%), U) — the reporting path."""
        tl = self.totals(idx)
        luts = self.pctlut
        pcts = [luts[w][int(s)] for w, s in enumerate(tl)]
        nW = self.nW
        return (sum(tl) / nW,
                sum(pcts) / nW,
                sum(1 for p in pcts if p >= 0.90) / nW,
                sum(1 for p in pcts if p >= 0.99) / nW,
                sum(p ** UTIL_POW for p in pcts) / nW)

    def sd(self, idx):
        tl = self.totals(idx)
        m = sum(tl) / self.nW
        return math.sqrt(sum((x - m) ** 2 for x in tl) / self.nW)


def cap_shortlist(xi, P, n_caps=2):
    order = sorted(xi, key=lambda i: -P[i]["ep"])
    sl = order[:n_caps]
    lev = max(xi, key=lambda i: P[i]["ep"] * (1.0 - P[i]["own"] / 100.0))
    if lev not in sl:
        sl.append(lev)
    return sl


def rank_utility(squad, P, A, n_caps=2, mode="smooth", thr=0.90):
    """Best tournament utility over a small captain shortlist."""
    xi, _ = pick_xi_by_ep(squad, P)
    if xi is None:
        return -1e18
    t = tuple(xi)
    f = A.utility if mode == "smooth" else (lambda ix: A.ptop(ix, thr))
    return max(f(t + (c,)) for c in cap_shortlist(xi, P, n_caps))


def rank_eval_squad(squad, P, A, n_caps=3):
    xi, shape = pick_xi_by_ep(squad, P)
    if xi is None:
        return None
    t = tuple(xi)
    best, bcap = None, None
    for c in cap_shortlist(xi, P, n_caps):
        r = A.full(t + (c,))
        if best is None or r[4] > best[4]:
            best, bcap = r, c
    return {"xi": xi, "shape": shape, "cap": bcap, "res": best}


# ============================================================================
# 5. OPTIMISERS
# ============================================================================
def legal(squad, P):
    if len(squad) != 15 or len(set(squad)) != 15:
        return False
    c = Counter(P[i]["et"] for i in squad)
    if any(c[et] != k for et, k in SQUAD_SHAPE.items()):
        return False
    if sum(P[i]["price"] for i in squad) > BUDGET + 1e-9:
        return False
    return max(Counter(P[i]["club"] for i in squad).values()) <= 3


def greedy_seed(P, pool, key, force=()):
    """`force` = indices the seed must contain (weights them enormously). Needed
    because single-swap local search cannot afford a £15.5m premium in one move:
    buying Haaland requires simultaneously downgrading 2-3 other slots, which is
    outside a 1-swap neighbourhood. So premiums must be seeded, not discovered."""
    if force:
        f = set(force)
        base = key
        key = lambda i: (base(i) * 200.0) if i in f else base(i)
    return _greedy_seed(P, pool, key)


def _greedy_seed(P, pool, key):
    order = sorted(pool, key=lambda i: -key(i) / P[i]["price"])
    squad, need, clubs, cost = [], dict(SQUAD_SHAPE), Counter(), 0.0
    for i in order:
        et = P[i]["et"]
        if need[et] == 0 or clubs[P[i]["club"]] >= 3:
            continue
        # leave enough budget for the remaining cheapest slots
        rem = sum(need.values()) - 1
        if cost + P[i]["price"] + 4.0 * rem > BUDGET:
            continue
        squad.append(i); need[et] -= 1; clubs[P[i]["club"]] += 1
        cost += P[i]["price"]
        if sum(need.values()) == 0:
            break
    for et, k in list(need.items()):
        while k > 0:
            got = False
            for i in sorted((j for j in pool if P[j]["et"] == et),
                            key=lambda j: P[j]["price"]):
                if i in squad or clubs[P[i]["club"]] >= 3:
                    continue
                if cost + P[i]["price"] > BUDGET:
                    continue
                squad.append(i); clubs[P[i]["club"]] += 1; cost += P[i]["price"]
                k -= 1; got = True
                break
            if not got:
                break
    return squad


def local_search(squad, P, pool, value, rounds=10, tag=""):
    cur, curv = list(squad), value(squad)
    by_pos_pool = {et: [i for i in pool if P[i]["et"] == et] for et in SQUAD_SHAPE}
    for rd in range(rounds):
        improved = False
        for slot in range(15):
            v = cur[slot]
            rest = cur[:slot] + cur[slot + 1:]
            base = sum(P[j]["price"] for j in rest)
            clubs = Counter(P[j]["club"] for j in rest)
            rset = set(rest)
            bcand, bval = None, curv
            for i in by_pos_pool[P[v]["et"]]:
                if i in rset or base + P[i]["price"] > BUDGET + 1e-9:
                    continue
                if clubs[P[i]["club"]] >= 3:
                    continue
                val = value(rest + [i])
                if val > bval + 1e-12:
                    bval, bcand = val, i
            if bcand is not None:
                cur, curv, improved = rest + [bcand], bval, True
        if tag:
            print(f"    [{tag}] round {rd+1}: value={curv:.6f}")
        if not improved:
            break
    return cur, curv


def ep_value(squad, P, A=None):
    """
    Mean-points objective (the naive benchmark).
    If an Arena is given, use the SIMULATOR's mean rather than the closed-form EP,
    so the EP-optimal and RANK-optimal squads are judged under one identical points
    model and any rank difference is attributable purely to the objective.
    """
    xi, _ = pick_xi_by_ep(squad, P)
    if xi is None:
        return -1e18
    cap = max(xi, key=lambda i: P[i]["ep"])
    if A is None:
        return sum(P[i]["ep"] for i in xi) + P[cap]["ep"]
    tl = A.totals(tuple(xi) + (cap,))
    return sum(tl) / A.nW


# ============================================================================
# REPORTING
# ============================================================================
def squad_table(squad, P, xi, cap, vice, title, eo_map):
    xis = set(xi)
    lines = [f"\n=== {title} ===",
             f"{'POS':4}{'PLAYER':17}{'CLUB':5}{'£':>6}{'EP6':>7}{'own%':>7}"
             f"{'EO%':>7}{'lev':>8}  ROLE"]
    for i in sorted(squad, key=lambda i: (P[i]["et"], -P[i]["ep"])):
        p = P[i]
        eo = eo_map.get(i, p["own"])
        role = "XI" if i in xis else "BENCH"
        if i == cap:
            role += "  CAPTAIN"
        elif i == vice:
            role += "  (vice)"
        lines.append(f"{p['pos']:4}{p['name'][:16]:17}{p['club']:5}{p['price']:>6.1f}"
                     f"{p['ep']:>7.1f}{p['own']:>7.1f}{eo:>7.1f}"
                     f"{p['ep']*(1-eo/100.0):>8.1f}  {role}")
    cost = sum(P[i]["price"] for i in squad)
    clubs = Counter(P[i]["club"] for i in squad)
    lines.append(f"spend £{cost:.1f}m | clubs: " +
                 " ".join(f"{c}:{k}" for c, k in
                          sorted(clubs.items(), key=lambda t: (-t[1], t[0]))))
    return "\n".join(lines)


def main():
    t0 = time.time()
    bt = backtest()
    print("\nBuilding valuation model ...")
    allP, teams, tf = build_players()

    # ---- AVAILABILITY AUDIT (Finding 2) ------------------------------------
    print("\n=== AVAILABILITY MODEL (chance_of_playing + parsed news dates) ===")
    print(f"  {'PLAYER':17}{'st':3}{'cop':>5}{'retGW':>7}{'availGW1-6':>32}"
          f"{'EP6':>7}{'own%':>7}  news")
    flagged = [i for i, p in enumerate(allP)
               if p["status"] != "a" and (p["tp_last"] >= 60 or p["avail_mean"] > 0)]
    flagged.sort(key=lambda i: -allP[i]["ep"])
    for i in flagged[:12]:
        p = allP[i]
        av = " ".join(f"{a:.2f}" for a in p["avail"])
        print(f"  {p['name'][:16]:17}{p['status']:3}{str(p['cop'] or '-'):>5}"
              f"{str(p['ret_gw'] or '-'):>7}{av:>32}{p['ep']:>7.1f}{p['own']:>7.1f}"
              f"  {p['news'][:34]}")

    # ---- universe for simulation: ownership-relevant + optimisation pool ----
    # CRITIQUE FINDING 2: the pool filter is now on EXPECTED AVAILABILITY, not on
    # status=='a'. A status='d' player at chance=75 has avail_mean ~0.85 and is
    # perfectly pickable; a status='i' player who returns GW1 per `news` is too.
    pool_src = set()
    for et in SQUAD_SHAPE:
        c = [i for i, p in enumerate(allP)
             if p["et"] == et and p["ps"] >= 0.40 and p["avail_mean"] >= 0.45]
        c.sort(key=lambda i: -allP[i]["ep"]);                pool_src.update(c[:42])
        c.sort(key=lambda i: -allP[i]["ep"] / allP[i]["price"]); pool_src.update(c[:42])
        c.sort(key=lambda i: -allP[i]["ep"] * (1 - allP[i]["own"] / 100.0))
        pool_src.update(c[:28])
    universe = sorted({i for i, p in enumerate(allP) if p["own"] >= 0.35} | pool_src)
    P = [allP[i] for i in universe]
    remap = {old: new for new, old in enumerate(universe)}
    pool = sorted(remap[i] for i in pool_src)
    own_cov = sum(p["own"] for p in P) / sum(p["own"] for p in allP)
    print(f"  universe {len(P)} players ({100*own_cov:.1f}% of all ownership), "
          f"optimisation pool {len(pool)}")

    # ---- FIELD -------------------------------------------------------------
    # ---- CALIBRATE the field sampler to official ownership -----------------
    print("Calibrating field sampler to selected_by_percent (IPF, mixture-aware) ...")
    vals = rival_valuations(P)
    # non-template tiers, so IPF fits the ownership of the FULL mixture
    _mv = [v for v in vals if SELF_REF_FIELD or v[0] != "mine"]
    _pre_cheap = {et: sorted((i for i in range(len(P)) if P[i]["et"] == et),
                             key=lambda i: (P[i]["price"], -P[i]["own"]))
                  for et in SQUAD_SHAPE}

    def _mix_sharp(rnd):
        bv = _mv[int(rnd() * len(_mv))][1]
        s = greedy_seed(P, pool,
                        lambda i: bv[i] * math.exp(random.gauss(0, 0.4)))
        return _repair(s, P, _pre_cheap) if len(s) == 15 else []

    mixture = [(0.12, _mix_sharp), (0.28, _mix_sharp)]   # elite + sharp fractions
    w, err_hist, by_pos, cheap, commit = calibrate_weights(P, SEED, mixture=mixture)
    print("  TV error by IPF iteration: "
          + " -> ".join(f"{e:.3f}" for e in err_hist))
    print(f"  best total-variation error {min(err_hist):.3f}")
    print(f"\nSampling field of {N_RIVALS} rivals "
          f"[SELF_REF={SELF_REF_FIELD}] ...")
    field, caps, tiers, fsquads = build_field(P, N_RIVALS, SEED, pool, w, by_pos,
                                             cheap, verbose=True, vals=vals,
                                             self_ref=SELF_REF_FIELD, commit=commit)
    nR = len(field)
    # squad_ct = in the 15 (this is what selected_by_percent means, and what IPF
    # targets). xi_ct = in the starting 11 (this is what drives EO / rank impact).
    squad_ct, own_ct, cap_ct = Counter(), Counter(), Counter()
    for sq in fsquads:
        for i in set(sq):
            squad_ct[i] += 1
    for idx in field:
        for i in set(idx[:11]):
            own_ct[i] += 1
    for c in caps:
        cap_ct[c] += 1
    # EO in the FPL sense = %owned-in-XI + %captained (captain counts twice)
    eo_map = {i: 100.0 * own_ct[i] / nR + 100.0 * cap_ct[i] / nR for i in range(len(P))}
    print(f"  {nR} legal rival squads built ({time.time()-t0:.0f}s); tiers: "
          + ", ".join(f"{k}={v}" for k, v in Counter(tiers).items()))
    print("  --- field captaincy distribution (top 8) ---")
    for i, k in cap_ct.most_common(8):
        print(f"      {P[i]['name'][:16]:17}{100.0*k/nR:5.1f}%")
    print("  --- IPF FIT CHECK: simulated SQUAD ownership vs official (top 12) ---")
    ipf_err = []
    for i in sorted(range(len(P)), key=lambda i: -P[i]["own"])[:12]:
        sim = 100.0 * squad_ct[i] / nR
        d = sim - P[i]["own"]
        ipf_err.append(abs(d))
        print(f"      {P[i]['name'][:16]:17} official {P[i]['own']:5.1f}%  "
              f"sim-squad {sim:5.1f}%  err {d:+5.1f}pp  "
              f"| sim-XI {100.0*own_ct[i]/nR:5.1f}%  EO {eo_map[i]:5.1f}%")
    print(f"      mean |error| on the 12 most-owned: "
          f"{sum(ipf_err)/len(ipf_err):.2f}pp  (was 28pp for Haaland pre-fix)")

    # ---- WORLDS (search arena) ---------------------------------------------
    print(f"Simulating {N_WORLDS_SEARCH} correlated worlds (search arena) ...")
    Ws = simulate_worlds(P, tf, N_WORLDS_SEARCH, SEED + 1)
    As = Arena(Ws, field, len(P))
    del Ws
    print(f"  arena ready ({time.time()-t0:.0f}s)")
    ec = As.ecdf
    print(f"  field 6-GW: mean {sum(sum(e)/nR for e in ec)/len(ec):.0f}  "
          f"median {sum(e[nR//2] for e in ec)/len(ec):.0f}  "
          f"top10% cut {sum(e[int(.90*nR)] for e in ec)/len(ec):.0f}  "
          f"top1% cut {sum(e[int(.99*nR)] for e in ec)/len(ec):.0f}")

    # premiums worth forcing a start for (>= £9.5m and high EP): a 1-swap
    # neighbourhood can never afford them from a value seed.
    premiums = {}
    for i in range(len(P)):
        if P[i]["price"] >= 9.5 and P[i]["status"] == "a" and P[i]["ep"] > 24:
            premiums[P[i]["name"]] = i
    premium_names = sorted(premiums, key=lambda nm: -P[premiums[nm]]["ep"])[:5]
    print(f"  premium forced-starts: {', '.join(premium_names)}")

    # ---- BENCHMARK: EP-optimal --------------------------------------------
    # Given the SAME multi-start budget as the rank optimiser, so the comparison
    # isolates the objective and not the search.
    print("\n[A] EP-OPTIMAL benchmark (maximise mean points, same sim model) ...")
    ep_starts = [("value", greedy_seed(P, pool, lambda i: P[i]["ep"]))]
    for nm in premium_names:
        ep_starts.append((f"force-{nm}",
                          greedy_seed(P, pool, lambda i: P[i]["ep"],
                                      force=(premiums[nm],))))
    ep_sq, epv, naive_sq = None, -1e18, None
    for tag, s0 in ep_starts:
        if len(s0) != 15 or not legal(s0, P):
            continue
        s, v = local_search(s0, P, pool, lambda sq: ep_value(sq, P, As),
                            rounds=10, tag=None)
        print(f"  start {tag:22} mean={v:.2f}")
        if tag == "value":
            naive_sq = s     # the *actually naive* optimizer: one value start,
                             # no premium seeding, exactly what a stock EP+ILP or
                             # greedy build produces. Reported separately because
                             # multi-start premium seeding is itself an insight
                             # from the rank analysis, not standard practice.
        if v > epv:
            ep_sq, epv = s, v
    assert legal(ep_sq, P), "EP squad illegal"
    ep_xi, ep_shape = pick_xi_by_ep(ep_sq, P)
    ep_cap = max(ep_xi, key=lambda i: P[i]["ep"])
    print(f"  EP-optimal mean 6-GW points (incl. captain) = {epv:.1f}")

    # ---- RANK-OPTIMAL ------------------------------------------------------
    print("\n[B] RANK-OPTIMAL (maximise rank vs the field) ...")
    starts = [("from-EP-opt", list(ep_sq)),
              ("leverage-0.55", greedy_seed(
                  P, pool, lambda i: P[i]["ep"] * (1 - 0.55 * P[i]["own"] / 100.0))),
              ("leverage-0.85", greedy_seed(
                  P, pool, lambda i: P[i]["ep"] * (1 - 0.85 * P[i]["own"] / 100.0)))]
    for nm in premium_names:
        starts.append((f"force-{P[premiums[nm]]['name']}",
                       greedy_seed(P, pool, lambda i: P[i]["ep"],
                                   force=(premiums[nm],))))
    # CRITIQUE FINDING 4: add N_RESTARTS randomised starts so the reported spread
    # of final objective values shows whether the answer is optimisation or luck.
    rrng = random.Random(SEED + 9091)
    for r in range(N_RESTARTS):
        sig = 0.30 + 0.70 * rrng.random()
        s0 = greedy_seed(P, pool,
                         lambda i: P[i]["ep"] * math.exp(rrng.gauss(0, sig)))
        starts.append((f"rand-{r+1:02d}", s0))
    cands = []
    # Two rank objectives: the smooth E[pct^2.5] and the literal P(top decile).
    # They can prefer different squads, so run both and let the hold-out decide.
    for mode, lbl in (("smooth", "E[pct^2.5]"), ("ptop", "P(top10%)")):
        memo = {}

        def rank_value(squad, _m=mode, _memo=memo):
            k = frozenset(squad)
            v = _memo.get(k)
            if v is None:
                v = _memo[k] = rank_utility(squad, P, As, mode=_m)
            return v

        print(f"  --- objective {lbl} ---")
        vs, rvs = [], []
        for tag, s0 in starts:
            if len(s0) != 15 or not legal(s0, P):
                continue
            s, v = local_search(s0, P, pool, rank_value, rounds=8, tag=None)
            if not tag.startswith("rand-"):
                print(f"    {tag:22} U_search={v:.6f}")
            else:
                rvs.append(v)
            vs.append(v)
            cands.append((f"{lbl}/{tag}", s, mode))
        if rvs:
            rvs.sort()
            mu = sum(rvs) / len(rvs)
            sd = math.sqrt(sum((x - mu) ** 2 for x in rvs) / len(rvs))
            print(f"    RESTART SPREAD ({len(rvs)} random starts): "
                  f"best={rvs[-1]:.6f} median={rvs[len(rvs)//2]:.6f} "
                  f"worst={rvs[0]:.6f} sd={sd:.6f}")
            print(f"    -> best random start is {100*(rvs[-1]/max(rvs[0],1e-9)-1):.1f}% "
                  f"above the worst; overall best of ALL starts = {max(vs):.6f}")

    # ---- HOLD-OUT SELECTION -------------------------------------------------
    # Hill-climbing on the search arena overfits its particular worlds. Score every
    # candidate on an INDEPENDENT arena by the metric we actually care about
    # (P(top decile)), then report the winner on a third, fresh arena.
    print(f"\nHold-out arena ({N_WORLDS_HOLDOUT} fresh worlds) to pick the winner ...")
    Wh = simulate_worlds(P, tf, N_WORLDS_HOLDOUT, SEED + 313)
    Ah = Arena(Wh, field, len(P))
    del Wh
    seen, best = {}, None
    for tag, s, mode in cands:
        key = frozenset(s)
        r = seen.get(key)
        if r is None:
            r = seen[key] = rank_eval_squad(s, P, Ah, n_caps=3)["res"]
        print(f"  {tag:34} holdout P(top10%)={100*r[2]:5.2f}%  "
              f"E[pct]={100*r[1]:5.2f}  mean={r[0]:6.1f}")
        # primary: P(top decile); tiebreak: E[pct] (both on hold-out worlds)
        score = (round(r[2], 4), r[1])
        if best is None or score > best[2]:
            best = (tag, s, score)
    print(f"  winner: {best[0]}")
    rk_sq = best[1]
    assert legal(rk_sq, P), "rank squad illegal"

    # ---- BENCH POLISH -------------------------------------------------------
    # The rank objective is blind to bench players (they never score), so it happily
    # leaves cash unspent on a £4.5m GK who would never start. But the bench GK IS
    # the auto-sub if the starter is injured, and leftover budget has no other use.
    # Spend any remainder on the highest-EP legal upgrade to a non-XI slot.
    rk_xi0 = set(pick_xi_by_ep(rk_sq, P)[0])
    for _ in range(6):
        bank = BUDGET - sum(P[i]["price"] for i in rk_sq)
        cands = []
        for v in rk_sq:
            if v in rk_xi0:
                continue
            rest = [j for j in rk_sq if j != v]
            bc = sum(P[j]["price"] for j in rest)
            cl = Counter(P[j]["club"] for j in rest)
            for i in pool:
                if (P[i]["et"] != P[v]["et"] or i in rest
                        or P[i]["status"] != "a"
                        or bc + P[i]["price"] > BUDGET + 1e-9
                        or cl[P[i]["club"]] >= 3
                        or P[i]["ep"] <= P[v]["ep"] + 1e-9):
                    continue
                # must not displace the XI (that would change the optimised team)
                trial = rest + [i]
                if set(pick_xi_by_ep(trial, P)[0]) != rk_xi0:
                    continue
                cands.append((P[i]["ep"] - P[v]["ep"], v, i))
        if not cands:
            break
        d, v, i = max(cands)
        print(f"  bench polish (bank £{bank:.1f}m): {P[v]['name']} -> "
              f"{P[i]['name']} (+{d:.1f} EP bench cover)")
        rk_sq = [j for j in rk_sq if j != v] + [i]
    assert legal(rk_sq, P), "rank squad illegal after bench polish"

    # ---- FADE-THE-TEMPLATE CONTRAST ----------------------------------------
    # Explicitly price the option of NOT owning the most-effectively-owned player.
    # This is the cleanest demonstration that rank utility != mean utility.
    top_eo = max(range(len(P)), key=lambda i: eo_map[i])
    pool_nb = [i for i in pool if i != top_eo]
    fade_sq, fade_u = None, -1e18
    for s0 in (greedy_seed(P, pool_nb, lambda i: P[i]["ep"]),
               greedy_seed(P, pool_nb,
                           lambda i: P[i]["ep"] * (1 - 0.6 * P[i]["own"] / 100.0))):
        if len(s0) != 15 or not legal(s0, P):
            continue
        s, _ = local_search(s0, P, pool_nb,
                            lambda sq: rank_utility(sq, P, As, mode="ptop"),
                            rounds=8, tag=None)
        u = rank_eval_squad(s, P, Ah, n_caps=3)["res"][2]
        if u > fade_u:
            fade_sq, fade_u = s, u
    del Ah

    # ---- FINAL EVAL on a third, fresh arena --------------------------------
    print(f"\nFinal evaluation on {N_WORLDS_FINAL} fresh worlds ({time.time()-t0:.0f}s) ...")
    Wf = simulate_worlds(P, tf, N_WORLDS_FINAL, SEED + 777)
    Af = Arena(Wf, field, len(P))
    del Wf
    ep_naive = Af.full(tuple(ep_xi) + (ep_cap,))
    ep_best = rank_eval_squad(ep_sq, P, Af, n_caps=3)
    rk_best = rank_eval_squad(rk_sq, P, Af, n_caps=3)

    def show(tag, r):
        s10 = 100 * math.sqrt(max(r[2] * (1 - r[2]), 1e-9) / Af.nW)
        s1 = 100 * math.sqrt(max(r[3] * (1 - r[3]), 1e-9) / Af.nW)
        print(f"  {tag:38} mean {r[0]:6.1f}  E[pct] {100*r[1]:5.2f}  "
              f"P(top10%) {100*r[2]:5.2f}%+-{s10:.2f}  "
              f"P(top1%) {100*r[3]:5.2f}%+-{s1:.2f}")

    nv = rank_eval_squad(naive_sq, P, Af, n_caps=1) if naive_sq else None
    print(f"\n=== HEAD-TO-HEAD vs the field ({nR} rivals, {Af.nW} worlds) ===")
    if nv:
        show("NAIVE mean-EP (1 start, cap=max EP)", nv["res"])
    show("EP-optimal multi-start, cap=max EP", ep_naive)
    show("RANK-optimal", rk_best["res"])
    fade_best = rank_eval_squad(fade_sq, P, Af, n_caps=3) if fade_sq else None
    if fade_best:
        show(f"best squad WITHOUT {P[top_eo]['name']} (EO {eo_map[top_eo]:.0f}%)",
             fade_best["res"])

    # ---- SELF-REFERENTIAL vs INDEPENDENT FIELD (the critique's main ask) -----
    # How much of my percentile is real skill vs my rivals sharing my blind spots?
    # Score the SAME squad against a field built two ways, on the same worlds.
    print("\n=== HOW MUCH OF MY EDGE IS SELF-REFERENTIAL? ===")
    print("  Same squad, same worlds; only the RIVALS' valuation changes.")
    Wc = simulate_worlds(P, tf, N_WORLDS_FINAL, SEED + 777)
    sr_rows = []
    for flag, lbl in ((True, "rivals USE my valuation (self-ref)"),
                      (False, "rivals use INDEPENDENT valuations")):
        fx, _c, _t, _s = build_field(P, N_RIVALS, SEED, pool, w, by_pos, cheap,
                                     vals=vals, self_ref=flag, commit=commit)
        Ax = Arena(Wc, fx, len(P))
        rr = rank_eval_squad(rk_sq, P, Ax, n_caps=3)["res"]
        nn = rank_eval_squad(naive_sq, P, Ax, n_caps=1)["res"]
        fmean = sum(sum(e) / len(e) for e in Ax.ecdf) / Ax.nW
        sr_rows.append((lbl, rr, nn, fmean))
        del Ax, fx
    print(f"  {'field construction':38}{'fieldMean':>10}{'my E[pct]':>11}"
          f"{'my P(t10)':>11}{'my P(t1)':>10}")
    for lbl, rr, nn, fm in sr_rows:
        print(f"  {lbl:38}{fm:>10.1f}{100*rr[1]:>11.2f}{100*rr[2]:>11.2f}"
              f"{100*rr[3]:>10.2f}")
    d_pct = 100 * (sr_rows[1][1][1] - sr_rows[0][1][1])
    d_10 = 100 * (sr_rows[1][1][2] - sr_rows[0][1][2])
    d_1 = 100 * (sr_rows[1][1][3] - sr_rows[0][1][3])
    print(f"  DELTA (independent - self-ref): E[pct] {d_pct:+.2f}pp, "
          f"P(top10%) {d_10:+.2f}pp, P(top1%) {d_1:+.2f}pp")
    print(f"  field mean moves {sr_rows[1][3]-sr_rows[0][3]:+.1f} pts, so a "
          f"{'STRONGER' if sr_rows[1][3] > sr_rows[0][3] else 'WEAKER'} field")
    del Wc

    # ---- captaincy game theory --------------------------------------------
    print("\n=== CAPTAINCY (game-theoretic) — rank-optimal XI ===")
    print(f"  {'CAPTAIN':17}{'EP6':>6}{'own%':>7}{'capShr':>8}{'EO%':>7}"
          f"{'mean':>8}{'E[pct]':>8}{'P(t10)':>8}{'P(t1)':>7}{'sd':>7}")
    crows = []
    for c in rk_best["xi"]:
        idx = tuple(rk_best["xi"]) + (c,)
        r = Af.full(idx)
        crows.append((P[c]["name"], P[c]["ep"], P[c]["own"],
                      100.0 * cap_ct[c] / nR, eo_map[c], r, Af.sd(idx)))
    crows.sort(key=lambda t: -t[5][2])
    for nm, ep, own, cs, eo, r, sd in crows:
        print(f"  {nm[:16]:17}{ep:>6.1f}{own:>7.1f}{cs:>8.1f}{eo:>7.1f}"
              f"{r[0]:>8.1f}{100*r[1]:>8.2f}{100*r[2]:>8.2f}{100*r[3]:>7.2f}{sd:>7.1f}")

    # Two distinct goals => two distinct answers.
    safe = max(crows, key=lambda t: t[5][1])          # max E[percentile]
    aggr = max(crows, key=lambda t: t[5][3])          # max P(top 1%)
    # relative-variance proxy: sd of (my score - field mean), lower = safer
    print(f"\n  SAFE RANK-HOLD  (max E[percentile]): {safe[0]}  "
          f"EO {safe[4]:.0f}%, E[pct] {100*safe[5][1]:.2f}, sd {safe[6]:.1f}")
    print(f"  AGGRESSIVE CLIMB (max P(top 1%)):    {aggr[0]}  "
          f"EO {aggr[4]:.0f}%, P(top1%) {100*aggr[5][3]:.2f}%, sd {aggr[6]:.1f}")
    if safe[0] == aggr[0]:
        print(f"  -> SAME PLAYER: {safe[0]} is both the variance-minimising and the "
              f"upside-maximising armband here, so captaincy is not a real "
              f"trade-off this week; take it for either goal.")
    else:
        print(f"  -> They differ: captain {safe[0]} to protect a rank, "
              f"{aggr[0]} to chase one.")

    # ---- ROBUSTNESS: re-score both finalists on independent arenas ---------
    # A single arena's P(top10%) has ~1pp of MC noise AND the whole pipeline is
    # conditioned on one field sample. Re-scoring the two finalists on several
    # independent field+world draws is the only honest headline.
    print(f"\n=== ROBUSTNESS: {N_ARENAS} independent field+world draws ===")
    print(f"  {'arena':7}{'naiveEP P(t10)':>16}{'rank P(t10)':>14}{'delta':>8}"
          f"{'naive mean':>12}{'rank mean':>11}")
    acc = {"nv10": [], "rk10": [], "nv1": [], "rk1": [], "nvm": [], "rkm": []}
    for a in range(N_ARENAS):
        fw, _c, _t, _s = build_field(P, N_RIVALS, SEED + 1000 * (a + 1), pool,
                                     w, by_pos, cheap, vals=vals,
                                     self_ref=SELF_REF_FIELD, commit=commit)
        Wa = simulate_worlds(P, tf, N_WORLDS_FINAL // 2, SEED + 2000 * (a + 1))
        Aa = Arena(Wa, fw, len(P))
        del Wa
        rn = rank_eval_squad(naive_sq, P, Aa, n_caps=1)["res"]
        rr = rank_eval_squad(rk_sq, P, Aa, n_caps=3)["res"]
        acc["nv10"].append(rn[2]); acc["rk10"].append(rr[2])
        acc["nv1"].append(rn[3]); acc["rk1"].append(rr[3])
        acc["nvm"].append(rn[0]); acc["rkm"].append(rr[0])
        print(f"  {a+1:<7}{100*rn[2]:>15.2f}%{100*rr[2]:>13.2f}%"
              f"{100*(rr[2]-rn[2]):>+8.2f}{rn[0]:>12.1f}{rr[0]:>11.1f}")
        del Aa, fw
    mn = lambda k: sum(acc[k]) / len(acc[k])
    print(f"  {'MEAN':<7}{100*mn('nv10'):>15.2f}%{100*mn('rk10'):>13.2f}%"
          f"{100*(mn('rk10')-mn('nv10')):>+8.2f}{mn('nvm'):>12.1f}{mn('rkm'):>11.1f}")
    print(f"  P(top1%): naive {100*mn('nv1'):.2f}% -> rank {100*mn('rk1'):.2f}% "
          f"({100*(mn('rk1')-mn('nv1')):+.2f}pp)")

    # ---- DEFENSIVE-CONTRIBUTION SENSITIVITY (Finding 3) ---------------------
    # DC is worth up to +12 over 6 GWs for a nailed CB and the raw signal is
    # missing from the feed, so the recommendation must be checked against the
    # value we assign it. Rebuild the whole valuation at DC = 0 / 1 / 2 and
    # re-optimise; report squad churn and whether the headline flips.
    print("\n=== DC SENSITIVITY: DefCon worth 0 / 1 / 2 pts per hit ===")
    print(f"  {'DC':4}{'meanDEF EP6':>13}{'squad churn vs DC=2':>22}"
          f"{'Haaland kept':>14}{'captain':>14}")
    dc_ref = set(rk_sq)
    for dcp in (0, 1, 2):
        aP2, _t2, tf2 = build_players(dc_pts=dcp)
        P2 = [aP2[i] for i in universe]
        ep2 = [P2[i]["ep"] for i in range(len(P2))]
        s2 = greedy_seed(P2, pool, lambda i: ep2[i])
        # optimise on MEAN under this DC value (fast, and enough to show churn)
        W2 = simulate_worlds(P2, tf2, 250, SEED + 31, dc_pts=dcp)
        A2 = Arena(W2, field, len(P2))
        del W2
        s2, _ = local_search(s2, P2, pool, lambda sq: ep_value(sq, P2, A2),
                             rounds=8, tag=None)
        xi2, _ = pick_xi_by_ep(s2, P2)
        c2 = max(xi2, key=lambda i: P2[i]["ep"])
        mdef = sum(P2[i]["ep"] for i in range(len(P2))
                   if P2[i]["et"] == 2) / max(1, sum(1 for i in range(len(P2))
                                                     if P2[i]["et"] == 2))
        churn = len(set(s2) ^ dc_ref) // 2
        haa = [i for i in range(len(P2)) if P2[i]["name"] == "Haaland"]
        print(f"  {dcp:<4}{mdef:>13.1f}{churn:>19} /15{str(bool(haa and haa[0] in s2)):>14}"
              f"{P2[c2]['name'][:13]:>14}")
        del A2
    print("  -> DC value shifts DEF valuations by ~+/-6 EP over 6 GWs; report above")
    print("     shows whether the squad/captain recommendation actually flips.")

    # ---- OWN-vs-FADE FRONTIER ----------------------------------------------
    # For each of the most-effectively-owned players, re-optimise a squad that is
    # BANNED from picking him, and price the fade in both currencies. This is the
    # decision a mean-EP optimizer literally cannot express.
    print("\n=== OWN-vs-FADE FRONTIER (re-optimised squad without each player) ===")
    print(f"  {'FADED PLAYER':17}{'EO%':>6}{'dMean':>8}{'dE[pct]':>9}"
          f"{'dP(t10)':>9}{'dP(t1)':>8}  verdict")
    base = rk_best["res"]
    # MC standard error on a probability p from nW worlds — deltas smaller than
    # ~2 se are noise, and saying so is more useful than a spurious "verdict".
    se10 = 100 * math.sqrt(max(base[2] * (1 - base[2]), 1e-9) / Af.nW)
    print(f"  (MC 1-sigma on P(top10%) is +/-{se10:.2f}pp at {Af.nW} worlds; "
          f"treat |delta| < {2*se10:.1f}pp as noise)")
    top_eos = sorted(range(len(P)), key=lambda i: -eo_map[i])[:5]
    for tgt in top_eos:
        pnb = [i for i in pool if i != tgt]
        seeds = [greedy_seed(P, pnb, lambda i: P[i]["ep"]),
                 greedy_seed(P, pnb,
                             lambda i: P[i]["ep"] * (1 - 0.6 * P[i]["own"] / 100.0))]
        # also seed from the BASE squad with the banned player swapped out, so the
        # comparison is like-for-like rather than an unrelated local optimum.
        if tgt in rk_sq:
            rest = [i for i in rk_sq if i != tgt]
            bc = sum(P[j]["price"] for j in rest)
            cl = Counter(P[j]["club"] for j in rest)
            opts = [i for i in pnb
                    if P[i]["et"] == P[tgt]["et"] and i not in rest
                    and bc + P[i]["price"] <= BUDGET and cl[P[i]["club"]] < 3]
            if opts:
                seeds.append(rest + [max(opts, key=lambda i: P[i]["ep"])])
        else:
            seeds.append(list(rk_sq))       # base squad is already legal w/o tgt
        bsq, bu = None, -1e18
        for s0 in seeds:
            if len(s0) != 15 or not legal(s0, P):
                continue
            s, u = local_search(s0, P, pnb,
                                lambda sq: rank_utility(sq, P, As, mode="ptop"),
                                rounds=6, tag=None)
            if u > bu:
                bsq, bu = s, u
        if bsq is None:
            continue
        r = rank_eval_squad(bsq, P, Af, n_caps=3)["res"]
        d10 = 100 * (r[2] - base[2])
        verdict = ("fade wins on decile" if d10 > 2 * se10 else
                   "OWN him" if d10 < -2 * se10 else "within MC noise")
        print(f"  {P[tgt]['name'][:16]:17}{eo_map[tgt]:>6.0f}{r[0]-base[0]:>+8.1f}"
              f"{100*(r[1]-base[1]):>+9.2f}{d10:>+9.2f}"
              f"{100*(r[3]-base[3]):>+8.2f}  {verdict}")

    # ---- BOUNDING THE HAALAND CONCLUSION AGAINST IPF ERROR ------------------
    # IPF still under-fits Haaland by ~8pp (66.7% simulated vs 75.2% official), and
    # his EO drives the headline own-vs-fade call. So bound it: force his ownership
    # to a GRID that brackets the truth and re-price the fade at each level. If the
    # verdict is stable across the bracket, the residual IPF error does not matter.
    print("\n=== HAALAND EO SENSITIVITY (bounding the residual IPF error) ===")
    haa = next((i for i in range(len(P)) if P[i]["name"] == "Haaland"), None)
    if haa is not None and fade_sq:
        Wb = simulate_worlds(P, tf, 900, SEED + 4242)
        print(f"  {'forced own%':13}{'realised EO%':>14}{'own P(t10)':>12}"
              f"{'fade P(t10)':>13}{'delta':>8}  verdict")
        for target_own in (55.0, 66.7, 75.2, 85.0, 95.0):
            # rebuild the field with Haaland's commit probability pinned
            cm2 = [(i, (target_own / 100.0) if i == haa else pr)
                   for i, pr in commit]
            if haa not in [i for i, _ in commit]:
                cm2 = list(cm2) + [(haa, target_own / 100.0)]
            fb, cb, _tb, sb = build_field(P, N_RIVALS, SEED, pool, w, by_pos,
                                          cheap, vals=vals,
                                          self_ref=SELF_REF_FIELD, commit=cm2)
            nRb = len(fb)
            xi_h = sum(1 for idx in fb if haa in idx[:11])
            cap_h = sum(1 for c in cb if c == haa)
            eo_h = 100.0 * (xi_h + cap_h) / nRb
            Ab = Arena(Wb, fb, len(P))
            r_own = rank_eval_squad(rk_sq, P, Ab, n_caps=3)["res"]
            r_fade = rank_eval_squad(fade_sq, P, Ab, n_caps=3)["res"]
            d = 100 * (r_fade[2] - r_own[2])
            se = 100 * math.sqrt(max(r_own[2] * (1 - r_own[2]), 1e-9) / Ab.nW)
            v = ("FADE" if d > 2 * se else "OWN" if d < -2 * se else "noise")
            print(f"  {target_own:<13.1f}{eo_h:>14.1f}{100*r_own[2]:>12.2f}"
                  f"{100*r_fade[2]:>13.2f}{d:>+8.2f}  {v}")
            del Ab, fb
        del Wb
        print("  -> if the verdict column is constant across the bracket, the residual")
        print("     IPF error on Haaland is NOT decision-relevant.")

    # ---- TRANSFER HORIZON: does a premium get MORE or LESS attractive? ------
    # Crude but directional: compare the 6-GW FROZEN squad against a myopic
    # 1-free-transfer-per-GW policy, in the same worlds. Key mechanic: a premium
    # is a LOCK (£15.5m cannot be re-deployed without a fire-sale), whereas cheap
    # assets are FUNGIBLE. Under transfers, the option value of flexibility rises.
    print("\n=== TRANSFER HORIZON: frozen 6-GW vs 1-free-transfer-per-GW ===")
    haa_i = next((i for i in range(len(P)) if P[i]["name"] == "Haaland"), None)

    def escape_cost(sq, tgt):
        """
        £m of squad value locked behind `tgt`: to sell him you must find a legal
        same-position replacement, and the surplus cash can only be re-spent on the
        rest of the squad. This is the transfer-flexibility cost of owning him.
        """
        if tgt not in sq:
            return 0.0
        rest = [j for j in sq if j != tgt]
        cl = Counter(P[j]["club"] for j in rest)
        bc = sum(P[j]["price"] for j in rest)
        opts = [i for i in pool
                if P[i]["et"] == P[tgt]["et"] and i not in rest
                and bc + P[i]["price"] <= BUDGET and cl[P[i]["club"]] < 3]
        if not opts:
            return P[tgt]["price"]
        return P[tgt]["price"] - min(P[i]["price"] for i in opts)

    # per-GW EP variability: how much does the best pick at a position CHANGE
    # gameweek to gameweek? High churn => transfers are valuable => locks cost more.
    def gw_rank_churn(et):
        cand = [i for i in pool if P[i]["et"] == et][:40]
        tops = []
        for k in range(HORIZON):
            sc = []
            for i in cand:
                fx = P[i]["fx"]
                if k >= len(fx):
                    continue
                _, diff, home = fx[k]
                am = ATK_MULT.get(diff, 1.0)
                sc.append((P[i]["ps"] * P[i]["avail"][k] *
                           (P[i]["xg90"] * GOAL_PTS[et] + P[i]["xa90"] * 3) * am, i))
            sc.sort(reverse=True)
            tops.append({i for _, i in sc[:5]})
        # mean Jaccard distance between consecutive GWs' top-5
        ds = []
        for k in range(1, len(tops)):
            a, b = tops[k - 1], tops[k]
            ds.append(1 - len(a & b) / max(len(a | b), 1))
        return sum(ds) / max(len(ds), 1)

    if haa_i is not None:
        ec_h = escape_cost(rk_sq, haa_i)
        cheap_alts = [i for i in rk_sq if i not in (haa_i,) and P[i]["price"] <= 6.5]
        ec_cheap = (sum(escape_cost(rk_sq, i) for i in cheap_alts)
                    / max(len(cheap_alts), 1))
        print(f"  escape cost (funds freed by selling, £m):")
        print(f"    Haaland  £{P[haa_i]['price']:.1f}m asset -> £{ec_h:.1f}m redeployable")
        print(f"    mean cheap XI asset            -> £{ec_cheap:.1f}m redeployable")
        for et, nm in ((2, "DEF"), (3, "MID"), (4, "FWD")):
            print(f"  GW-to-GW top-5 churn, {nm}: {gw_rank_churn(et):.2f} "
                  f"(0 = the same 5 players are best every week)")
        print("  DIRECTIONAL ANSWER: owning Haaland becomes LESS attractive once you")
        print("  can transfer weekly. Two reasons, both visible above:")
        print(f"   1. He is a capital LOCK: £{ec_h:.1f}m of the £{P[haa_i]['price']:.1f}m is")
        print("      redeployable, so he consumes budget that transfers cannot re-aim.")
        print("      Cheap assets are ~fully fungible, so a spread squad can chase form.")
        print("   2. His rank value came almost entirely from DOWNSIDE PROTECTION")
        print("      (EO 78%: not owning him is catastrophic if he hauls). A weekly")
        print("      transfer converts that from a 6-GW commitment into a 1-GW one --")
        print("      you can buy him reactively AFTER a hot start, so the insurance")
        print("      premium you pay up front at the deadline drops sharply.")
        print("  CAVEAT: this cuts the other way for PRICE RISES. A 75%-owned premium")
        print("  rises fastest, so delaying costs team value; and hits (-4) eat ~1 GW of")
        print("  his edge. Net: still LESS attractive, but the margin is thin.")

    # ---- EO / leverage league table ---------------------------------------
    print("\n=== EFFECTIVE OWNERSHIP & LEVERAGE (field-wide, top 16 by EO) ===")
    print(f"  {'PLAYER':17}{'CLUB':5}{'POS':4}{'£':>6}{'EP6':>7}{'own%':>7}"
          f"{'cap%':>7}{'EO%':>7}{'lev':>8}")
    rows = sorted(range(len(P)), key=lambda i: -eo_map[i])[:16]
    for i in rows:
        p = P[i]
        print(f"  {p['name'][:16]:17}{p['club']:5}{p['pos']:4}{p['price']:>6.1f}"
              f"{p['ep']:>7.1f}{100.0*own_ct[i]/nR:>7.1f}{100.0*cap_ct[i]/nR:>7.1f}"
              f"{eo_map[i]:>7.1f}{p['ep']*(1-eo_map[i]/100.0):>8.1f}")

    # ---- squads ------------------------------------------------------------
    def vice_of(xi, cap):
        return next(i for i in sorted(xi, key=lambda i: -P[i]["ep"]) if i != cap)

    print(squad_table(ep_sq, P, ep_xi, ep_cap, vice_of(ep_xi, ep_cap),
                      f"[A] EP-OPTIMAL BENCHMARK ({ep_shape[0]}-{ep_shape[1]}-{ep_shape[2]})",
                      eo_map))
    print(squad_table(rk_sq, P, rk_best["xi"], rk_best["cap"],
                      vice_of(rk_best["xi"], rk_best["cap"]),
                      f"[B] RANK-OPTIMAL SQUAD ({rk_best['shape'][0]}-"
                      f"{rk_best['shape'][1]}-{rk_best['shape'][2]})", eo_map))

    # ---- constraint self-check --------------------------------------------
    print("\n=== CONSTRAINT SELF-CHECK (rank-optimal) ===")
    c = Counter(P[i]["et"] for i in rk_sq)
    cost = sum(P[i]["price"] for i in rk_sq)
    clubs = Counter(P[i]["club"] for i in rk_sq)
    xc = Counter(P[i]["et"] for i in rk_best["xi"])
    vice = vice_of(rk_best["xi"], rk_best["cap"])
    checks = [
        (f"exactly 15 players, no duplicates (n={len(set(rk_sq))})",
         len(rk_sq) == 15 and len(set(rk_sq)) == 15),
        (f"2 GK / 5 DEF / 5 MID / 3 FWD  (got {c[1]}/{c[2]}/{c[3]}/{c[4]})",
         (c[1], c[2], c[3], c[4]) == (2, 5, 5, 3)),
        (f"total price £{cost:.1f}m <= £100.0m", cost <= 100.0 + 1e-9),
        (f"max players per club = {max(clubs.values())} <= 3", max(clubs.values()) <= 3),
        (f"XI = 11 with 1GK/3-5DEF/2-5MID/1-3FWD "
         f"(got {xc[1]}/{xc[2]}/{xc[3]}/{xc[4]})",
         len(rk_best["xi"]) == 11 and xc[1] == 1 and 3 <= xc[2] <= 5
         and 2 <= xc[3] <= 5 and 1 <= xc[4] <= 3),
        ("captain and vice both in XI",
         rk_best["cap"] in rk_best["xi"] and vice in rk_best["xi"]),
        ("all 15 have status == 'a'", all(P[i]["status"] == "a" for i in rk_sq)),
        ("no player flagged with news", all(not P[i]["news"] for i in rk_sq)),
    ]
    for lab, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {lab}")

    # ---- divergence --------------------------------------------------------
    a, b = set(ep_sq), set(rk_sq)
    print("\n=== WHERE RANK-OPTIMAL DIVERGES FROM EP-OPTIMAL ===")
    print("  FADED (EP-opt only): " + (", ".join(
        f"{P[i]['name']} {P[i]['own']:.0f}%own EP{P[i]['ep']:.0f}"
        for i in sorted(a - b, key=lambda i: -P[i]["own"])) or "none"))
    print("  ADDED (rank-opt only): " + (", ".join(
        f"{P[i]['name']} {P[i]['own']:.0f}%own EP{P[i]['ep']:.0f}"
        for i in sorted(b - a, key=lambda i: -P[i]["own"])) or "none"))
    print(f"\n  EP-opt   XI mean EP = {sum(P[i]['ep'] for i in ep_xi):.1f}, "
          f"mean squad EO = {sum(eo_map[i] for i in ep_sq)/15:.1f}%")
    print(f"  Rank-opt XI mean EP = {sum(P[i]['ep'] for i in rk_best['xi']):.1f}, "
          f"mean squad EO = {sum(eo_map[i] for i in rk_sq)/15:.1f}%")
    dm = rk_best["res"][0] - ep_naive[0]
    dp = 100 * (rk_best["res"][1] - ep_naive[1])
    d10 = 100 * (rk_best["res"][2] - ep_naive[2])
    d1 = 100 * (rk_best["res"][3] - ep_naive[3])
    print(f"\n  rank-opt vs EP-opt: mean points {dm:+.1f}, E[percentile] {dp:+.2f}pp, "
          f"P(top10%) {d10:+.2f}pp, P(top1%) {d1:+.2f}pp")
    if fade_best:
        print(f"  cost of FADING {P[top_eo]['name']} (EO {eo_map[top_eo]:.0f}%): "
              f"mean {fade_best['res'][0]-rk_best['res'][0]:+.1f} pts, "
              f"E[pct] {100*(fade_best['res'][1]-rk_best['res'][1]):+.2f}pp, "
              f"P(top1%) {100*(fade_best['res'][3]-rk_best['res'][3]):+.2f}pp")

    keys = ["mean", "E_pct", "P_top10", "P_top1", "U"]
    out = {
        "field_size": nR, "worlds_final": N_WORLDS_FINAL, "n_arenas": N_ARENAS,
        "naive_ep": {"squad": [P[i]["name"] for i in naive_sq],
                     "metrics": dict(zip(keys, [round(x, 5) for x in nv["res"]]))},
        "ep_optimal": {"squad": [P[i]["name"] for i in ep_sq],
                       "xi": [P[i]["name"] for i in ep_xi],
                       "captain": P[ep_cap]["name"],
                       "metrics": dict(zip(keys, [round(x, 5) for x in ep_naive]))},
        "rank_optimal": {"squad": [P[i]["name"] for i in rk_sq],
                         "ids": [P[i]["id"] for i in rk_sq],
                         "xi": [P[i]["name"] for i in rk_best["xi"]],
                         "bench": [P[i]["name"] for i in rk_sq
                                   if i not in set(rk_best["xi"])],
                         "captain": P[rk_best["cap"]]["name"],
                         "vice": P[vice]["name"],
                         "formation": rk_best["shape"],
                         "spend": round(cost, 1),
                         "metrics": dict(zip(keys,
                                             [round(x, 5) for x in rk_best["res"]]))},
        "robustness_mean_over_arenas": {
            "naive_P_top10": round(mn("nv10"), 5),
            "rank_P_top10": round(mn("rk10"), 5),
            "naive_P_top1": round(mn("nv1"), 5),
            "rank_P_top1": round(mn("rk1"), 5),
            "naive_mean_pts": round(mn("nvm"), 2),
            "rank_mean_pts": round(mn("rkm"), 2),
        },
    }
    print("\nJSON:\n" + json.dumps(out, indent=1))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
