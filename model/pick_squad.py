#!/usr/bin/env python3
"""
Squad optimiser — greedy seed + local search over the GW projections.

Constraints (official FPL): 15 players = 2 GK / 5 DEF / 5 MID / 3 FWD,
budget <= 100.0, max 3 per club, XI = 1 GK + 3-5 DEF + 2-5 MID + 1-3 FWD.

Objective: XI expected points + captain (best EP doubled) + 0.15 * bench EP
(bench weighted low but non-zero: autosubs are worth real points).

Emits several DRAFTS so a matchweek can carry more than one candidate team:
  A  balanced   — straight EP maximisation
  B  differential — rewards low ownership (rank leverage)
  C  premium-defence — DC-aware, forces 5 defenders in the XI
Pure stdlib.
"""
import csv, json, argparse
from pathlib import Path
from collections import Counter
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bw_model.control import (CAPTAIN_POS_TILT as CAP_TILT,
                              BENCH_SLOT_WEIGHTS, BENCH_GK_WEIGHT)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

BUDGET = 100.0        # overridden by --bank at runtime
QUOTA = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
TEAM_MAX = 3
XI_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
XI_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
# Penalty per CS-dependent player beyond two from the same club. See
# defence_concentration_penalty: expresses risk preference, not expected points.
CORR_PENALTY = 0.6
# per-position shortlist size for the pair-swap pass (see build()); bounds the search.
# Applied TWICE per position - once ranked by value, once by value-per-million - and unioned.
# See the shortlist construction in build() for why one ranking alone cannot work.
PAIR_CANDIDATES = 12
# Weight on bench EP. NOT inert - a peer review claimed 0.00-0.15 give an identical squad,
# but measured here 0.0 gives a £96.5m squad and 0.05+ gives a different £98.0m one. It does
# saturate quickly (0.05, 0.15, 0.30 and 0.60 all agree), so the exact value matters little
# above 0.05.
# Known imperfection: a flat weight per bench slot is the wrong SHAPE. Autosubs fire in
# order, so slot 1 is far more likely to be used than slot 3 - measured per-slot values on
# nailed players are roughly 0.67 / 0.29 / 0.08. Left flat for now because the squad is
# insensitive to it above 0.05.
BENCH_WEIGHT = 0.15


def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        r["price"] = float(r["price"]); r["ep"] = float(r["ep"])
        r["own"] = float(r["own"]); r["start_prob"] = float(r["start_prob"])
        r["p_dc"] = float(r["p_dc"]); r["if_start"] = float(r["if_start"])
        rows.append(r)
    # only genuinely available players
    return [r for r in rows if r["status"] == "a" and r["start_prob"] >= 0.35]


def defence_concentration_penalty(xi, weight=CORR_PENALTY):
    """Penalise stacking clean-sheet-dependent players from the SAME club.

    A goalkeeper and the defenders in front of him do not have independent outcomes: one
    goal conceded wipes out the clean sheet for all of them at once. The objective is
    linear in EP and therefore completely blind to this, which is how the model came to
    recommend three Bournemouth defenders plus the Bournemouth keeper.

    The penalty is on the COUNT beyond two per club among CS-dependent positions
    (GK/DEF), which leaves ordinary doubling-up alone and bites on genuine stacks.
    It expresses risk preference, not expected points - EP is unchanged, so this is a
    deliberate, documented tilt away from variance rather than a claim about accuracy.
    """
    if weight <= 0:
        return 0.0
    cs_dep = Counter(p["team"] for p in xi if p["pos"] in ("GK", "DEF"))
    return weight * sum(max(0, n - 2) for n in cs_dep.values())


def _captain(xi):
    """The captain, by EP x positional tilt. ONE definition, used everywhere.

    Bug 2026-08-26: best_xi used max(key=(ep*tilt, name)) which breaks ties on the LARGEST
    name, while describe() used sorted(key=(-ep*tilt, name))[0] which takes the SMALLEST.
    Two forwards both at EP 9.0 meant the objective optimised for 'Omega' while the armband
    went on 'Alpha' - silently decoupling the scored team from the emitted one.
    """
    return max(xi, key=lambda p: (p["ep"] * CAP_TILT.get(p["pos"], 1.0), p["name"]))


def _vice(xi, cap):
    """The vice: best EP from a DIFFERENT club to the captain.

    A same-club vice is no insurance - one postponement or rotated XI removes both.
    """
    alt = [p for p in xi if p is not cap and p["team"] != cap["team"]]
    if not alt:
        alt = [p for p in xi if p is not cap]
    return max(alt, key=lambda p: (p["ep"], p["name"])) if alt else None


def best_xi(squad, force_def=None, corr_penalty=CORR_PENALTY):
    by = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for p in squad:
        by[p["pos"]].append(p)
    for k in by:
        # deterministic tie-break: equal EP must not depend on dict ordering, or two
        # runs of the same pipeline can emit different squads
        by[k].sort(key=lambda r: (-r["ep"], r["name"], r["id"]))
    best = None
    for nd in range(XI_MIN["DEF"], XI_MAX["DEF"] + 1):
        if force_def and nd != force_def:
            continue
        for nm in range(XI_MIN["MID"], XI_MAX["MID"] + 1):
            nf = 10 - nd - nm
            if not (XI_MIN["FWD"] <= nf <= XI_MAX["FWD"]):
                continue
            if nd > len(by["DEF"]) or nm > len(by["MID"]) or nf > len(by["FWD"]) or not by["GK"]:
                continue
            xi = [by["GK"][0]] + by["DEF"][:nd] + by["MID"][:nm] + by["FWD"][:nf]
            # identity-based, not dict-equality: two players with identical field values
            # would otherwise collide and silently drop someone from the bench
            xi_ids = {id(p) for p in xi}
            bench = [p for p in squad if id(p) not in xi_ids]
            # CAPTAIN. `ep` is ALREADY P(start)-weighted (verified: ep/if_start tracks
            # start_prob across the whole pool), so the previous `ep * start_prob` applied
            # the availability discount TWICE and biased captaincy toward whoever had the
            # highest P(start) rather than the highest expected return. Use `ep` directly.
            # Captaincy uses a POSITIONAL TILT, not raw EP - see control.CAPTAIN_POS_TILT.
            # EP is an expectation; a captain multiplies the tail, and forwards carry more
            # upside per unit of EP. Measured +29% on the captain's own points.
            cap = _captain(xi)
            cap_ep = cap["ep"]
            # VICE. Worth a term of its own: if the captain does not play, the vice is
            # doubled instead. That is P(captain absent) x vice EP - roughly
            # 0.13 x 5.3 = 0.7 pts a week, which was previously unpriced entirely.
            #
            # The vice MUST be from a DIFFERENT CLUB, matching describe(). A same-club vice is
            # no insurance: a postponed fixture or a rotated XI takes out both at once.
            # Bug 2026-08-26: best_xi scored the vice term on the best EP among all others
            # while describe() picked a different-club player, so the objective could credit a
            # vice it would never actually field. Constructed case: captain EP 9.0 at club ZZZ,
            # objective credited a 8.0 same-club vice, reality delivered 4.2 - overstating by
            # 0.76 pts.
            v = _vice(xi, cap)
            vice_ep = v["ep"] if v else 0.0
            p_cap_absent = 1.0 - cap["start_prob"]
            # BENCH. Two fixes here, 2026-08-26:
            #  (a) `ep * start_prob` DOUBLE-DISCOUNTED availability. `ep` already has
            #      P(start) baked in - measured ep/(if_start*start_prob) has median 1.0335
            #      across the 260-player filtered pool. This is the same mistake the comment
            #      above says was fixed for the captain, left in place one line below. It
            #      understated a rotation-risk bench player by up to 69%.
            #  (b) a FLAT weight is the wrong shape. Autosubs fire in ORDER, so slot 1 is far
            #      more likely to be used than slot 3. control.BENCH_SLOT_WEIGHTS has said
            #      (0.30, 0.10, 0.03) since 2026-08-22 but pick_squad never imported it, so
            #      the supersession never happened.
            # Order by ep * start_prob because slot 1 only pays if that player actually PLAYS.
            outfield = sorted((p for p in bench if p["pos"] != "GK"),
                              key=lambda b: (-(b["ep"] * b["start_prob"]), b["name"]))
            bench_gk = [p for p in bench if p["pos"] == "GK"]
            bench_term = sum(w * p["ep"] for w, p in zip(BENCH_SLOT_WEIGHTS, outfield))
            bench_term += sum(BENCH_GK_WEIGHT * p["ep"] for p in bench_gk)
            score = (sum(p["ep"] for p in xi) + cap_ep
                     + p_cap_absent * vice_ep
                     + bench_term
                     - defence_concentration_penalty(xi, corr_penalty))
            if best is None or score > best[0]:
                best = (score, xi, bench, (nd, nm, nf))
    return best


def build(pool, own_bonus=0.0, force_def=None, dc_bonus=0.0, mover_penalty=None,
          must_include=()):
    """`must_include` is a set of player NAMES locked into the squad.

    Used to answer "what is the best team that contains X?" — a constrained optimum, so it is
    by construction <= the unconstrained one. The lock is enforced in legal() as well as in the
    seed, because the local search would otherwise simply swap the forced player straight back
    out and silently return the unconstrained squad.

    `mover_penalty` is {element_id: points/gw to subtract} for SELECTION ONLY.

    Used to de-prioritise players who have changed club and have not yet strung together
    control.MOVER_MIN_START_RUN starts in a row. It is applied here, in the objective, and
    NOT to the published EP - the measured evidence says an unsettled mover is if anything
    MORE likely to start than a comparable stayer, so this is a risk preference about role
    uncertainty rather than a correction to the expectation. See control.MOVER_* for the
    numbers, and keep it out of project.py so calibration and the gate stay honest.
    """
    mover_penalty = mover_penalty or {}

    def val(p):
        v = p["ep"] + own_bonus * (1 - min(p["own"], 40) / 40.0) + dc_bonus * p["p_dc"]
        if not mover_penalty:
            return v
        # horizon-scaled: p["ep"] is a horizon TOTAL, the penalty is quoted per gameweek
        n = max(1, int(p.get("n_gw", 1) or 1))
        # Key type-agnostically. The LIVE pool carries a numeric element id; the SQUAD
        # BACKTEST pool uses the player's NAME as its id. Coercing with int() broke
        # squad_backtest outright ("invalid literal for int(): 'Ryan Christie'") - a
        # regression introduced 2026-09-04 and not caught because the squad backtest was
        # not re-run after the change. Look the raw key up first, then a numeric variant.
        pid = p.get("id")
        pen = mover_penalty.get(pid)
        if pen is None and isinstance(pid, str) and pid.isdigit():
            pen = mover_penalty.get(int(pid))
        return v - (pen or 0.0) * n
    # Resolve the locks to player IDS, not names. `name` is not unique in FPL data - the gw4
    # pool has two Palmers (CHE MID and IPS GK) and two Gomezes - so matching on `p["name"] in
    # must` silently forced EVERY player of that name. It only looked correct because the
    # second Palmer happens to be filtered out by load()'s start_prob floor. Ambiguity now
    # RAISES and asks for `Name|CLUB`, per LEARNINGS.md #4a.
    forced, must_ids = [], set()
    for spec in (must_include or ()):
        nm, _, tm = str(spec).partition("|")
        nm, tm = nm.strip(), tm.strip().upper()
        hits = [p for p in pool if p["name"] == nm and (not tm or p["team"].upper() == tm)]
        if not hits:
            raise SystemExit(f"must_include {spec!r} is not in the available pool "
                             f"(pool is status=='a' and start_prob>=0.35)")
        if len(hits) > 1:
            opts = ", ".join(f"{h['name']}|{h['team']} ({h['pos']} £{h['price']})" for h in hits)
            raise SystemExit(f"must_include {spec!r} is ambiguous: {opts}. "
                             f"Disambiguate as Name|CLUB.")
        forced.append(hits[0])
        must_ids.add(hits[0]["id"])
    if len(must_ids) > 15:
        raise SystemExit(f"{len(must_ids)} locks cannot fit in a 15-man squad")
    over = [f"{k} {v}/{QUOTA[k]}" for k, v in Counter(p["pos"] for p in forced).items()
            if v > QUOTA[k]]
    if over:
        raise SystemExit(f"locks exceed the positional quota: {', '.join(over)}")
    over = [f"{t} {c}/{TEAM_MAX}" for t, c in Counter(p["team"] for p in forced).items()
            if c > TEAM_MAX]
    if over:
        raise SystemExit(f"locks exceed max-{TEAM_MAX}-per-club: {', '.join(over)}")

    def greedy(key, cap):
        """Fill 15 slots in `key` order under quota / max-3-club / `cap`. May return < 15.

        `forced` players go in first so a lock cannot be crowded out by the greedy order.
        Every key carries a (name, id) tie-break so repeat runs on the same projections
        always produce the same squad.

        `cap` is the spend limit for this rung of the ladder, which may be tighter than BUDGET.
        """
        squad, spent = [], 0.0
        tc, pc = Counter(), Counter()
        for p in forced:
            squad.append(p); spent += p["price"]; tc[p["team"]] += 1; pc[p["pos"]] += 1
        for p in sorted(pool, key=key):
            if p["id"] in must_ids:
                continue
            if pc[p["pos"]] >= QUOTA[p["pos"]] or tc[p["team"]] >= TEAM_MAX:
                continue
            if spent + p["price"] > cap + 1e-9:
                continue
            squad.append(p); spent += p["price"]; tc[p["team"]] += 1; pc[p["pos"]] += 1
            if len(squad) == 15:
                break
        return squad

    # MULTI-START. The local search below is a hill climber, so the squad it returns is a
    # function of where it starts. That is not a theoretical worry: with only the
    # value-per-million seed, a search CONSTRAINED to include Isak beat the free search, and
    # improving one unrelated player's EP moved the gw4 objective by +0.78 without that
    # player being picked. Both are the same symptom - a single seed lands in one basin and
    # stays there.
    #
    # Three seeds, deliberately spanning the space rather than being random restarts:
    #   value/£m  - the historical seed; good value, tends to strand budget unspent
    #   value     - premium-first; the opposite failure, cannot afford a legal completion
    #   cheapest  - the old repair path, promoted to a first-class start: leaves nearly the
    #               whole budget for the search to allocate
    # Best final objective wins, ties break toward the earlier seed, so the result is
    # deterministic AND can never be worse than the historical seed alone.
    SEEDS = (
        ("value/£m", lambda r: (-(val(r) / r["price"]), r["name"], r["id"])),
        ("value",    lambda r: (-val(r), r["name"], r["id"])),
        # `-val(r)` not `-r["ep"]`: the draft tilts must reach the seed, per the obj() note.
        ("cheapest", lambda r: (r["price"], -val(r), r["name"], r["id"])),
    )
    # ...each also seeded under a TIGHTER cap, so the search can start from the shape a
    # smaller budget would have chosen and then spend the slack back. The climb always runs at
    # the real BUDGET.
    #
    # KNOWN REMAINING LIMITATION - draft B is still not monotone in budget. On gw4 it scores
    # 167.541 at £99.1m but only 167.067 at £100.0m, and every £99.1m squad is legal at
    # £100.0m, so that is a search failure, not a judgement call. Drafts A and C are monotone
    # across £97.0-100.0m on both gw4 projections; only the ownership tilt is rough enough to
    # still trap the climb. A CARRY-FORWARD BUDGET LADDER was built and measured: it does make
    # monotonicity structural, but only between budgets sharing its rungs, so £99.1m vs
    # £100.0m was unchanged at 4x the runtime (73s vs 18s a build). Guaranteeing it for
    # arbitrary pairs needs rungs on a fixed absolute grid - ~11 of them - which is ~10x
    # slower again. Not worth it for the differential draft; revisit if B is ever the one
    # being entered. tests/test_optimiser.py holds the violation to its measured size.
    SEED_CAPS = (0.0, 1.5, 3.0)     # money withheld from the seed only, in £m

    def legal(s, cap):
        if len(s) != 15: return False
        if must_ids and not must_ids <= {x["id"] for x in s}: return False
        if any(Counter(x["pos"] for x in s)[k] != v for k, v in QUOTA.items()): return False
        if sum(x["price"] for x in s) > cap + 1e-9: return False
        if any(v > TEAM_MAX for v in Counter(x["team"] for x in s).values()): return False
        return best_xi(s, force_def) is not None

    def obj(s):
        """Objective for the local search.

        The draft-specific tilts (own_bonus, dc_bonus) must appear HERE and not only in
        the greedy seed. Previously they biased the seed and the local search then
        optimised pure EP, so every draft converged on the same squad and the
        "differential" and "balanced" teams came out byte-identical.
        """
        b = best_xi(s, force_def)
        if not b:
            return -1e9
        # Tilt over ALL 15, not just the XI. Bug 2026-08-26: the greedy seed sorted by
        # val(p)/price over all 15 and the pair shortlist by val(p), but obj() applied the
        # tilt to the XI only - so a differential BENCH player earned own_bonus in the seed
        # and nothing in the objective the search actually optimises.
        tilt = sum(val(p) - p["ep"] for p in s)
        return b[0] + tilt

    # Build every seed first. A seed that cannot reach 15 is DISCARDED, not repaired: the
    # "cheapest" seed exists precisely because it is the one that always can, so the old
    # bespoke repair path (2026-08-26, for the value/£m seed stranding itself at 12-14
    # players under --bank) is now just another start rather than a special case.
    seeds = [(f"{name}@-{held:.1f}", greedy(key, BUDGET - held))
             for name, key in SEEDS for held in SEED_CAPS]
    # De-duplicate: a tighter cap often reproduces the same 15 (the cheapest seed especially),
    # and climbing an identical start twice is pure cost.
    starts, seen_starts = [], set()
    for nm, s15 in seeds:
        sig = frozenset(p["id"] for p in s15)
        if len(s15) == 15 and sig not in seen_starts:
            seen_starts.add(sig)
            starts.append((nm, s15))

    if not starts:
        # INFEASIBLE POOL. No seed could fill 15 slots under the quota, budget and
        # max-3-per-club rules. Previously this returned a short squad silently, and the caller
        # then hit an opaque `TypeError: cannot unpack non-iterable NoneType` inside describe().
        # Measured 2026-08-26: a pool restricted to 3 clubs yielded a 7-man "squad".
        name, best_partial = max(seeds, key=lambda ns: len(ns[1]))
        by_pos = Counter(x["pos"] for x in best_partial)
        raise ValueError(
            f"infeasible pool: best seed ({name}) built only {len(best_partial)}/15 players "
            f"({dict(by_pos)}, spent GBP {sum(x['price'] for x in best_partial):.1f}m "
            f"of {BUDGET}). Pool has {len(pool)} players across "
            f"{len({x['team'] for x in pool})} clubs. Check the status/start_prob filter in "
            f"load(), or the budget."
        )

    # PAIR swaps break out of local optima that single swaps cannot: upgrading one
    # player often needs a downgrade elsewhere to stay inside the budget, and no
    # single swap can express that. This is where the leftover budget gets spent.
    #
    # Restricted to a per-position shortlist. The full cross product over a 600-player
    # pool is ~10^9 evaluations and does not terminate; the shortlist keeps it
    # seconds-fast. This is a deliberate bound on search completeness, not an
    # exhaustive optimum.
    #
    # BUG FIXED 2026-09-09: the shortlist was top-PAIR_CANDIDATES by `val` ALONE, and
    # BOTH sides of the swap were drawn from it. But the comment directly above says
    # this pass exists to fund an upgrade with a downgrade - and a cheap enabler is by
    # definition NOT top-12 by value. Measured on gw4: the cheapest DEF in the shortlist
    # was £4.9m while the pool had £4.0m, and the free squad's own £4.0m DEF and £5.5m
    # MID were both unreachable. So every pair the pass could form brought in two
    # high-EP players, which nearly always costs MORE money, and the funding move the
    # pass was written for could never be expressed. Proof it was losing points: a
    # search CONSTRAINED to include Isak returned a strictly BETTER objective (168.523)
    # than the free search (168.513), which is impossible at a true optimum.
    #
    # Fix: union two rankings - by `val` (the upgrade candidates) and by `val` per
    # million (the cheap enablers). Both sides then draw from a shortlist that actually
    # contains a downgrade.
    short = {}
    for pos in QUOTA:
        at_pos = [p for p in pool if p["pos"] == pos]
        by_val = sorted(at_pos, key=lambda r: (-val(r), r["name"]))[:PAIR_CANDIDATES]
        by_vpm = sorted(at_pos, key=lambda r: (-(val(r) / r["price"]), r["name"]))[:PAIR_CANDIDATES]
        seen, merged = set(), []
        for p in by_val + by_vpm:          # union, order-stable so runs stay reproducible
            if p["id"] not in seen:
                seen.add(p["id"]); merged.append(p)
        short[pos] = merged

    def climb(squad, cap):
        """Hill-climb from `squad` under spend `cap`: single swaps, then pair swaps."""
        ids = {p["id"] for p in squad}
        cur = obj(squad)
        improved = True
        while improved:
            improved = False
            # single swaps, best-improvement (not first-improvement): evaluate every legal
            # swap and take the best one, which converges to a better local optimum
            best_move = None
            for i, out_p in enumerate(squad):
                for in_p in pool:
                    if in_p["id"] in ids or in_p["pos"] != out_p["pos"]:
                        continue
                    trial = squad[:i] + [in_p] + squad[i + 1:]
                    if not legal(trial, cap):
                        continue
                    s = obj(trial)
                    if s > cur + 1e-6 and (best_move is None or s > best_move[0]):
                        best_move = (s, trial)
            if best_move:
                cur, squad = best_move[0], best_move[1]
                ids = {p["id"] for p in squad}
                improved = True
                continue
            for i in range(len(squad)):
                for j in range(i + 1, len(squad)):
                    if squad[i]["pos"] == squad[j]["pos"]:
                        continue
                    for a in short[squad[i]["pos"]]:
                        if a["id"] in ids:
                            continue
                        for b in short[squad[j]["pos"]]:
                            if b["id"] in ids or b["id"] == a["id"]:
                                continue
                            trial = list(squad)
                            trial[i], trial[j] = a, b
                            if not legal(trial, cap):
                                continue
                            s = obj(trial)
                            if s > cur + 1e-6 and (best_move is None or s > best_move[0]):
                                best_move = (s, trial)
            if best_move:
                cur, squad = best_move[0], best_move[1]
                ids = {p["id"] for p in squad}
                improved = True
        return cur, squad

    # Climb from each start; keep the best. Tie-break on START ORDER, not on squad contents -
    # that keeps repeat runs identical and leaves "value/£m at full budget" the default, so an
    # unchanged answer means the extra starts genuinely found nothing.
    climbed = [(climb(s15, BUDGET), k) for k, (nm, s15) in enumerate(starts)]
    ((_, best_squad), _) = max(climbed, key=lambda t: (t[0][0], -t[1]))
    return best_squad


def describe(label, squad, force_def=None):
    score, xi, bench, shape = best_xi(squad, force_def)
    # ONE shared definition for both, so the scored team and the emitted team agree
    cap = _captain(xi)
    vice = _vice(xi, cap)
    return {
        "label": label,
        "formation": f"{shape[0]}-{shape[1]}-{shape[2]}",
        "spend": round(sum(p["price"] for p in squad), 1),
        "objective": round(score, 1),
        "xi_ep": round(sum(p["ep"] for p in xi), 1),
        "captain": cap["name"], "vice": vice["name"],
        "own_sum": round(sum(p["own"] for p in squad), 1),
        "clubs": dict(Counter(p["team"] for p in squad)),
        "xi": [dict(p, role="C" if p is cap else ("V" if p is vice else "XI")) for p in xi],
        "bench": [dict(p, role="bench") for p in
                  sorted(bench, key=lambda b: (b["pos"] != "GK", -b["ep"]))],
    }


def check(d):
    """Validate a squad against every official rule. -> {check name: passed}

    HARDENED 2026-08-26. Three classes of illegal squad previously reported ALL PASS:
      - a DUPLICATED player. `check` counted positions but never DISTINCT ids, so 14 players
        with one appearing twice still counted 2/5/5/3 and passed everything.
      - a squad over a REDUCED budget. The old line hardcoded 100.0, so a run at `--bank 5.0`
        (cap 95.0) emitting a 100.0m squad reported "budget<=100: True". The one check that
        would catch the --bank path failing was blind to it.
      - a malformed XI/bench split (wrong bench size, overlap, missing or duplicated armband).

    "all available" is retained but is largely vacuous - `load()` already filters on
    status == 'a' - so it cannot catch a player flagged AFTER the projections were built.
    That is what bw_model.availability.audit() is for.
    """
    xi, bench = d["xi"], d["bench"]
    sq = xi + bench
    pc = Counter(p["pos"] for p in sq)
    tc = Counter(p["team"] for p in sq)
    xpc = Counter(p["pos"] for p in xi)
    ids = [p["id"] for p in sq]
    roles = Counter(p.get("role", "") for p in sq)
    return {
        "15 players": len(sq) == 15,
        "15 DISTINCT": len(set(ids)) == 15,
        "2/5/5/3": (pc["GK"], pc["DEF"], pc["MID"], pc["FWD"]) == (2, 5, 5, 3),
        f"spend<={BUDGET}": d["spend"] <= BUDGET + 1e-9,
        "max3/club": max(tc.values()) <= 3,
        "XI=11": len(xi) == 11,
        "bench=4": len(bench) == 4,
        "XI/bench disjoint": not ({p["id"] for p in xi} & {p["id"] for p in bench}),
        "XI shape": (xpc["GK"] == 1 and 3 <= xpc["DEF"] <= 5
                     and 2 <= xpc["MID"] <= 5 and 1 <= xpc["FWD"] <= 3),
        "one C, one V": roles["C"] == 1 and roles["V"] == 1,
        "all available": all(p["status"] == "a" for p in sq),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--bank", type=float, default=0.0,
                    help="money to leave unspent (e.g. 0.4 caps spend at 99.6) - "
                         "a buffer so price rises cannot block a transfer")
    ap.add_argument("--src", default=None, help="projections csv to use")
    ap.add_argument("--must", default="", help="comma-separated names to LOCK into every draft, "
                                              "e.g. --must Isak. Gives a constrained optimum.")
    ap.add_argument("--exclude", default="", help="comma-separated names to BAN from the pool, "
                                                 "e.g. --exclude Haaland")
    a = ap.parse_args()
    must = tuple(x.strip() for x in a.must.split(",") if x.strip())
    ban = {x.strip() for x in a.exclude.split(",") if x.strip()}
    if a.bank:
        globals()["BUDGET"] = round(100.0 - a.bank, 1)
        print(f"bank {a.bank:.1f} -> spend cap £{BUDGET}m\n")
    pool = load(DATA / (a.src or f"projections_gw{a.gw}_h{a.horizon}.csv"))
    if ban:
        gone = {p["name"] for p in pool} & ban
        if gone != ban:
            raise SystemExit(f"--exclude names not in the pool: {sorted(ban - gone)}")
        pool = [p for p in pool if p["name"] not in ban]
        print(f"excluded: {', '.join(sorted(ban))}")
    print(f"pool: {len(pool)} available players\n")
    if must:
        print(f"locked in: {', '.join(must)}\n")
    drafts = [
        describe("A · Balanced (max EP)", build(pool, must_include=must)),
        describe("B · Differential (low ownership)", build(pool, own_bonus=1.5, must_include=must)),
        describe("C · Premium defence (DC-aware, 5 DEF)",
                 build(pool, dc_bonus=1.0, force_def=5, must_include=must), force_def=5),
    ]
    out = DATA / f"drafts_gw{a.gw}.json"
    json.dump(drafts, open(out, "w"), indent=1)
    for d in drafts:
        chk = check(d)
        print(f"=== {d['label']} | {d['formation']} | £{d['spend']}m | XI EP {d['xi_ep']} "
              f"| C: {d['captain']} | own {d['own_sum']}%")
        print("    checks:", "ALL PASS" if all(chk.values()) else
              "FAIL -> " + ", ".join(k for k, v in chk.items() if not v))
        for p in d["xi"]:
            print(f"      {p['role']:2} {p['pos']:3} {p['name'][:16]:17}{p['team']:5}£{p['price']:>5.1f} "
                  f"EP{p['ep']:>5.1f} pDC{p['p_dc']:>5.2f} own{p['own']:>5.1f}%")
        print("      bench: " + ", ".join(f"{p['name']}({p['pos']},£{p['price']})" for p in d["bench"]))
        print()
    print(f"wrote {out.name}")
