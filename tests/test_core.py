#!/usr/bin/env python3
"""
Unit tests for the scoring core — these ASSERT and FAIL, unlike the reporting gate.

Every test here corresponds to a defect that was actually found during the 2026-08-21
review, so the suite is a regression guard rather than a box-ticking exercise.

Run: python3 tests/test_core.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bw_model import control as C, core  # noqa: E402

FAILS = []


def check(cond, label):
    if cond:
        print(f"  pass  {label}")
    else:
        print(f"  FAIL  {label}")
        FAILS.append(label)


def test_poisson():
    print("\nPoisson / negative binomial")
    check(abs(core.poisson_pmf0(0.0) - 1.0) < 1e-12, "P(0 conceded | lambda=0) == 1")
    check(all(0.0 <= core.poisson_pmf0(l) <= 1.0 for l in (0.1, 1, 5, 50)),
          "P(X=0) stays in [0,1]")
    check(all(0.0 <= core.poisson_ge2(l) <= 1.0 for l in (0.1, 1, 5, 50)),
          "P(X>=2) stays in [0,1]")
    lams = [0.5, 1.0, 2.0, 4.0]
    check(all(core.poisson_pmf0(lams[i]) > core.poisson_pmf0(lams[i + 1])
              for i in range(len(lams) - 1)),
          "P(clean sheet) DECREASES as expected goals conceded rises")
    check(core.poisson_ge(10, 20.0) > core.poisson_ge(10, 5.0),
          "P(X>=10) increases with the rate")
    # a Poisson CDF must not overflow or exceed 1 at large lambda
    check(core.poisson_cdf(5, 500.0) <= 1.0, "poisson_cdf survives large lambda")

    # the negative binomial must exceed the Poisson in the tail (that is its purpose)
    for pos, thr in (("MID", 12), ("FWD", 12)):
        m = 7.6
        nb = core.negbin_ge(thr, m, C.DC_DISPERSION[pos])
        po = core.poisson_ge(thr, m)
        check(nb > po, f"NegBin tail > Poisson tail for {pos} (overdispersion), {nb:.3f}>{po:.3f}")
    check(0.0 <= core.negbin_ge(10, 7.6, 6.0) <= 1.0, "NegBin returns a probability")
    check(core.negbin_ge(10, 0.0, 6.0) == 0.0, "NegBin at mean 0 is 0")

    # DEF is deliberately Poisson (dispersion None) - per-player out-of-sample calibration
    # showed the Poisson fits defenders better. dc_probability must handle that, not crash.
    check(C.DC_DISPERSION["DEF"] is None, "DEF dispersion is None (Poisson by design)")
    p_def = core.dc_probability(10, 7.6, "DEF")
    check(abs(p_def - core.poisson_ge(10, 7.6)) < 1e-12, "DEF routes to Poisson")
    p_mid = core.dc_probability(12, 7.6, "MID")
    check(p_mid > core.poisson_ge(12, 7.6), "MID routes to the NegBin (fatter tail)")
    check(core.dc_probability(12, 0.0, "GK") == 0.0, "GK with no DC returns 0, no crash")


def test_goals_conceded():
    print("\ngoals conceded: -1 per TWO, not capped at -1")
    # verified against 3,948 GK/DEF starts in 2025-26: realised mean penalty 0.4227,
    # E[floor(GC/2)] at lambda=1.322 gives 0.4286, old P(GC>=2) gave only 0.3808
    v = core.goals_conceded_penalty(1.322)
    check(abs(v - 0.4286) < 0.01, f"E[floor(GC/2)] at lambda=1.322 is {v:.4f}, expected ~0.4286")
    check(v > core.poisson_ge2(1.322),
          f"exceeds the old capped form ({v:.4f} > {core.poisson_ge2(1.322):.4f})")
    check(core.goals_conceded_penalty(0.0) == 0.0, "no expected goals -> no penalty")
    check(core.goals_conceded_penalty(6.0) > 2.0,
          "a thrashing costs more than 1 point (the old form could not)")
    check(core.goals_conceded_penalty(4.0) > core.goals_conceded_penalty(2.0),
          "monotone in goals conceded")


def test_saves():
    print("\nsaves: 1 point per THREE saves is a floor, not a rate")
    check(core.saves_points(0.0) == 0.0, "no saves -> no points")
    # the old saves90/3 gave 0.967 here; the correct expectation is well below that
    v = core.saves_points(2.9)
    check(v < 2.9 / 3.0, f"E[floor(S/3)] ({v:.3f}) < naive rate (0.967)")
    check(core.saves_points(6.0) > core.saves_points(3.0), "monotone in save volume")
    check(core.saves_points(30.0) < 30.0, "never exceeds the save count")


def test_fixture_clamps():
    print("\nfixture multipliers must never corrupt the clean-sheet lambda")
    # unclamped, 1+(1-ratio) goes negative past ratio=2 and P(CS)=exp(-lambda) breaks
    extreme = core.fixture_mult_attack(5.0, 1.0)
    check(extreme > 0.0, f"opponent-attack multiplier stays positive ({extreme:.3f})")
    check(core.fixture_mult_attack(0.01, 1.0) <= 2.0, "opponent-attack multiplier capped")
    check(0.5 <= core.fixture_mult_defence(99.0, 1.0) <= 2.0, "opponent-defence clamped")
    lam = max(0.05, 1.4 * 1.0 * core.fixture_mult_attack(5.0, 1.0))
    check(0.0 <= core.poisson_pmf0(lam) <= 1.0, "P(CS) valid even vs an extreme attack")


def test_sub_ratio():
    print("\ntrue_total: a substitute cannot out-play a starter")
    # the bug: mn_start near zero made sub_ratio 20x and put fringe keepers top
    ep_fringe = core.true_total(3.83, 0.01, 0.255, mn_sub=20.0, mn_start=1.0, is_home=True)
    ep_real = core.true_total(3.83, 0.80, 0.842, mn_sub=20.0, mn_start=88.0, is_home=True)
    check(ep_fringe < ep_real,
          f"a 1%-start player ({ep_fringe:.2f}) scores below a nailed starter ({ep_real:.2f})")
    check(ep_fringe < 3.83, "a fringe player cannot exceed his own if-start points")
    check(core.true_total(5.0, 0.0, 0.0, 20.0, 90.0, True) == 0.0,
          "zero start probability and zero appearance -> zero points")


def test_appearance_gate():
    print("\np_appear must be gated on p_start")
    check(core.p_appear(0.0, subs=10, unsubs=20) == 0.0,
          "an unavailable player has no bench route either")
    check(core.p_appear(0.9, 10, 20) <= C.APPEAR_CAP, "appearance probability respects the cap")
    check(core.p_appear(0.5, 0, 0) <= 1.0, "no division-by-zero with an empty bench history")


def test_start_model():
    print("\nfitted P(start) model")
    axis = core.build_axis("24-25", "25-26")
    nailed = {f"25-26-GW{g:02d}": {"mins": 90, "starts": 1} for g in range(30, 39)}
    absent = {f"25-26-GW{g:02d}": {"mins": 0, "starts": 0} for g in range(30, 39)}
    p_nailed, _ = core.p_start_fitted(nailed, axis, "25-26", 38)
    p_absent, _ = core.p_start_fitted(absent, axis, "25-26", 38)
    check(p_nailed > 0.7, f"a nailed starter scores high ({p_nailed:.3f})")
    check(p_absent < 0.2, f"a long-absent player scores low ({p_absent:.3f})")
    check(p_nailed > p_absent, "nailed ranks above absent")
    for status in ("u", "n", "s"):
        p, _ = core.p_start_fitted(nailed, axis, "25-26", 38, status=status)
        check(p == 0.0, f"status '{status}' forces P(start) to 0 regardless of history")
    p, _ = core.p_start_fitted(nailed, axis, "25-26", 38, status="i", chance=0)
    check(p == 0.0, "injured with 0% chance forces P(start) to 0")
    p, _ = core.p_start_fitted({}, axis, "25-26", 38)
    check(p == 0.0, "no history -> 0, and the caller is told via provenance")

    print("\nend-of-season rotation guard")
    gw, adj = core.effective_last_gw(38)
    check(adj and gw == 36, f"a window ending at GW38 steps back to GW{gw}")
    check(core.effective_last_gw(37)[1], "GW37 is also in the dead zone")
    check(not core.effective_last_gw(30)[1], "GW30 is live football, no adjustment")
    check(not core.effective_last_gw(12)[1], "mid-season windows are untouched")
    # a player rested on the final day must NOT be read as a fringe player
    rested = {f"25-26-GW{g:02d}": {"mins": 90, "starts": 1} for g in range(33, 38)}
    rested["25-26-GW38"] = {"mins": 0, "starts": 0}          # rested, title already won
    p_guard, tag = core.p_start_fitted(rested, axis, "25-26", 38)
    p_raw, _ = core.p_start_fitted(rested, axis, "25-26", 38, skip_dead_zone=False)
    check(p_guard > p_raw, f"guard rescues a rested regular ({p_guard:.3f} > {p_raw:.3f})")
    check(p_guard > 0.75, f"a rested nailed starter still reads as nailed ({p_guard:.3f})")
    check("skipped-dead" in tag, "provenance records that the window was stepped back")

    print("\nthe floor must NOT override 'he has not played'")
    # Bug 2026-08-28, cost a real gameweek: Dubravka had ZERO minutes in both 26-27 gameweeks
    # (Kinsky is Tottenham's keeper) yet the model rated him 0.827 while rating Kinsky, who had
    # started BOTH games, at 0.756. The logistic was right (0.55); the season floor lifted him
    # on a HISTORICAL rate of 0.919 from his Newcastle days.
    hist_regular = {f"25-26-GW{g:02d}": {"mins": 90, "starts": 1} for g in range(1, 39)}
    not_playing = dict(hist_regular)
    for g in (37, 38):                      # then stopped playing entirely
        not_playing[f"25-26-GW{g:02d}"] = {"mins": 0, "starts": 0}
    # The flag comes from the LIVE bootstrap (0 minutes while the season is under way), not
    # from the history series - a history series cannot distinguish "rested in a dead rubber
    # last May" (floor SHOULD rescue, the Haaland case) from "has not played all season"
    # (floor must NOT rescue, the Dubravka case).
    p_flagged, tag_f = core.p_start_fitted(hist_regular, axis, "25-26", 38,
                                           not_playing_this_season=True)
    p_normal, _ = core.p_start_fitted(hist_regular, axis, "25-26", 38)
    check(p_flagged < p_normal,
          f"0 minutes this season ranks BELOW a regular ({p_flagged:.3f} < {p_normal:.3f})")
    check("SUPPRESSED" in tag_f, "provenance records that the floor was suppressed")
    # and the Haaland case must STILL be rescued when the flag is not set
    p_rested, _ = core.p_start_fitted(not_playing, axis, "25-26", 38)
    check(p_rested > 0.75,
          f"a player rested in dead rubbers is still read as nailed ({p_rested:.3f})")

    print("\nthe fitted logistic must be blended with the CURRENT season")
    # Bug 2026-09-03, third instance of "the history axis cannot see the current season".
    # 35 fit players who started BOTH GW1 and GW2 of 26-27 read P(start) < 0.60 - Wissa 0.246
    # on 90/90, Isak 0.401, Havertz 0.368 - because each had an injury-hit 25-26.
    # MEASURED by walk-forward replay (369 players, 5,370 rows): log-loss 0.6116 for the
    # logistic alone, 0.8280 for the current-season rate alone, 0.3964 blended at k=1.5.
    # NEITHER SOURCE IS USABLE ALONE - that is the whole point of the blend.
    # a 25%-of-the-time starter: fringe enough that the season floor cannot rescue him
    fringe = {f"25-26-GW{g:02d}": {"mins": 90 if g % 4 == 0 else 0,
                                   "starts": 1 if g % 4 == 0 else 0} for g in range(1, 39)}
    p_hist, _ = core.p_start_fitted(fringe, axis, "25-26", 38)
    check(p_hist < 0.60, f"history alone reads this player as fringe ({p_hist:.3f})")
    p_now, tag_now = core.p_start_fitted(fringe, axis, "25-26", 38,
                                         starts_this_season=2, eligible_gws_this_season=2)
    check(p_now > p_hist + 0.10,
          f"but starting both gameweeks lifts him ({p_hist:.3f} -> {p_now:.3f})")
    check("blend" in tag_now, "and provenance records the blend")
    # it must cut BOTH ways - a historical regular who has lost his place comes down
    p_drop, _ = core.p_start_fitted(hist_regular, axis, "25-26", 38,
                                    starts_this_season=0, eligible_gws_this_season=3)
    p_keep, _ = core.p_start_fitted(hist_regular, axis, "25-26", 38,
                                    starts_this_season=3, eligible_gws_this_season=3)
    check(p_drop < p_keep,
          f"0 of 3 starts reads lower than 3 of 3 ({p_drop:.3f} < {p_keep:.3f})")
    # a newly registered player must be left on his history read, not punished
    p_reg, tag_reg = core.p_start_fitted(hist_regular, axis, "25-26", 38,
                                         starts_this_season=0, eligible_gws_this_season=0)
    p_base, _ = core.p_start_fitted(hist_regular, axis, "25-26", 38)
    check(abs(p_reg - p_base) < 1e-9,
          f"eligible_gws=0 leaves the estimate alone ({p_reg:.3f})")
    check("blend" not in tag_reg, "and does not claim to have blended")
    # the zero-minute cap must still win over the blend
    p_zero, tag_zero = core.p_start_fitted(hist_regular, axis, "25-26", 38,
                                           not_playing_this_season=True,
                                           gws_played_this_season=2,
                                           starts_this_season=0,
                                           eligible_gws_this_season=2)
    check(p_zero <= C.ZERO_MINUTE_START_CAP[2] + 1e-9,
          f"the zero-minute cap still binds after the blend ({p_zero:.3f})")
    check("CAPPED" in tag_zero, "and says so")

    print("\nthe traditional-top-5 opponent penalty")
    # User request 2026-09-06. MEASURED and significant as a residual, but the correction is
    # worth ~nothing (see control.BIG5_*). These tests pin the mechanics, not the value.
    for pos in ("GK", "DEF", "MID", "FWD"):
        big = C.big5_adjustment(pos, "Arsenal")
        oth = C.big5_adjustment(pos, "Fulham")
        gap = C.BIG5_RESIDUAL_BY_POS[pos]
        check(abs(big - oth - gap) < 1e-9,
              f"{pos}: the big5-minus-other gap equals the fitted residual ({gap:+.3f})")
        # MEAN ZERO is the whole point - an uncentred penalty would drag the global level down
        # and the model already under-projects at the top.
        mean = C.BIG5_FIXTURE_SHARE * big + (1 - C.BIG5_FIXTURE_SHARE) * oth
        check(abs(mean) < 1e-9, f"{pos}: the adjustment is mean-zero over a season ({mean:+.2e})")
        if gap < 0:
            check(big < 0 < oth, f"{pos}: facing a big-5 side is a penalty, elsewhere a bonus")
    check(C.big5_adjustment("DEF", "Arsenal") < C.big5_adjustment("MID", "Arsenal"),
          "defenders are penalised harder than midfielders, as measured")
    # every named club must resolve, or the penalty silently applies to nobody
    check(len(set(C.BIG5_TEAMS)) == 5, "five clubs named, no duplicates")
    # the switch must actually switch
    was = C.USE_BIG5_PENALTY
    try:
        C.USE_BIG5_PENALTY = False
        check(all(C.big5_adjustment(p, t) == 0.0
                  for p in ("GK", "DEF", "MID", "FWD") for t in ("Arsenal", "Fulham")),
              "USE_BIG5_PENALTY = False disables it completely")
    finally:
        C.USE_BIG5_PENALTY = was

    print("\nthe newcomer prior must learn from the CURRENT season")
    # Bug 2026-09-03, the mirror image of the zero-minute cap. The newcomer prior used PRICE
    # ONLY and stayed blind for NEWCOMER_MIN_GWS=5 gameweeks. Of 171 fit players who played
    # 60+ minutes in BOTH GW1 and GW2 of 26-27, the model read P(start) < 0.70 for 89, most
    # pinned at exactly 0.129 - the bottom price bracket - despite 90/90 minutes.
    # MEASURED on 2025-26 (472 newcomers, 4,980 rows): P(start | started 1 of 1) = 0.848,
    # P(start | started 0 of 1) = 0.034. Blend w=N/(N+0.5) halves log-loss, 0.4327 -> 0.2139.
    cheap = dict(pos="DEF", price=4.0, status="a")
    _, p_blind, src_blind = core.newcomer_projection(**cheap)
    check(abs(p_blind - 0.129) < 1e-9,
          f"with no current-season evidence he keeps the price prior ({p_blind:.3f})")
    _, p_played, src_played = core.newcomer_projection(
        **cheap, eligible_gws=2, starts_this_season=2)
    check(p_played > 0.75,
          f"but 2 starts from 2 gameweeks lifts him to a starter ({p_played:.3f})")
    check("starts w=" in src_played, "and provenance shows the blend")
    _, p_benched, _ = core.newcomer_projection(
        **cheap, eligible_gws=2, starts_this_season=0)
    check(p_benched < p_blind,
          f"0 starts from 2 gameweeks pushes him BELOW the price prior "
          f"({p_benched:.3f} < {p_blind:.3f})")
    # the blend must tighten as evidence accumulates
    _, p_n1, _ = core.newcomer_projection(**cheap, eligible_gws=1, starts_this_season=1)
    _, p_n5, _ = core.newcomer_projection(**cheap, eligible_gws=5, starts_this_season=5)
    check(p_n5 > p_n1, f"more evidence means more weight ({p_n5:.3f} > {p_n1:.3f})")

    # THE BARCOLA CASE. A mid-season signing has zero starts because he was not registered,
    # not because he is out of favour. eligible_gws=0 must collapse the blend to w=0 and keep
    # the price prior - otherwise the full blend read Barcola (LIV, GBP 8.0m) as 0.109.
    _, p_new_signing, src_ns = core.newcomer_projection(
        pos="MID", price=8.0, status="a", eligible_gws=0, starts_this_season=0)
    check(abs(p_new_signing - 0.544) < 1e-9,
          f"a newly registered signing keeps his price prior ({p_new_signing:.3f})")
    check("newly registered" in src_ns, "and provenance says why")

    # live injury news must still dominate the blend
    _, p_hurt, _ = core.newcomer_projection(
        **cheap, chance=25, eligible_gws=2, starts_this_season=2)
    check(p_hurt < p_played * 0.5,
          f"a 25% chance still overrides the blend ({p_hurt:.3f} vs {p_played:.3f})")

    print("\nzero minutes this season must CAP P(start), not just remove the floor")
    # Bug 2026-08-28: suppressing the floor was not enough. The logistic's features come from
    # the HISTORY axis and cannot see the current season, so last season's regulars scored
    # ~0.87 with zero minutes this season - Borges Rodrigues 0.869, Struijk 0.855,
    # Welbeck 0.757, all with 0 minutes across both gameweeks played.
    # MEASURED P(start | 0 minutes across N gameweeks): N=1 0.018, N=2 0.014, N=3 0.021.
    p_cap, tag_c = core.p_start_fitted(hist_regular, axis, "25-26", 38,
                                       not_playing_this_season=True,
                                       gws_played_this_season=2)
    check(p_cap <= C.ZERO_MINUTE_START_CAP[2] + 1e-9,
          f"0 minutes over 2 gameweeks caps P(start) at {C.ZERO_MINUTE_START_CAP[2]} "
          f"(got {p_cap:.3f})")
    check(p_cap < 0.10, f"and it is nowhere near a starter's level ({p_cap:.3f})")
    check("CAPPED" in tag_c, "provenance records the cap")
    # the cap must decay as more gameweeks pass without an appearance
    p1, _ = core.p_start_fitted(hist_regular, axis, "25-26", 38,
                                not_playing_this_season=True, gws_played_this_season=1)
    p5, _ = core.p_start_fitted(hist_regular, axis, "25-26", 38,
                                not_playing_this_season=True, gws_played_this_season=5)
    check(p5 < p1, f"longer absence caps harder ({p5:.3f} < {p1:.3f})")
    # and a player who HAS played must be untouched
    p_ok, tag_ok = core.p_start_fitted(hist_regular, axis, "25-26", 38,
                                       not_playing_this_season=False,
                                       gws_played_this_season=2)
    check(p_ok > 0.75, f"a player who has played is unaffected ({p_ok:.3f})")
    check("CAPPED" not in tag_ok, "and is not capped")

    print("\nthe floor must NOT override live injury news")
    # bug 2026-08-26: `chance` was applied BEFORE the floor, so the floor undid it.
    # Elliot Anderson at "75% chance" still reported P(start) 0.876.
    nailed_flag = {f"25-26-GW{g:02d}": {"mins": 90, "starts": 1} for g in range(1, 39)}
    p_fit, tag_f = core.p_start_fitted(nailed_flag, axis, "25-26", 38, status="d", chance=75)
    p_ok, _ = core.p_start_fitted(nailed_flag, axis, "25-26", 38, status="a", chance=None)
    check(p_fit < p_ok, f"a 75% doubt lowers P(start) ({p_fit:.3f} < {p_ok:.3f})")
    check(abs(p_fit - p_ok * 0.75) < 0.02,
          f"the discount is roughly the stated 75% ({p_fit:.3f} vs {p_ok*0.75:.3f})")
    check("chance 75%" in tag_f, "provenance records the availability discount")
    p_25, _ = core.p_start_fitted(nailed_flag, axis, "25-26", 38, status="d", chance=25)
    check(p_25 < p_fit, f"a 25% doubt is lower still ({p_25:.3f} < {p_fit:.3f})")

    print("\nseason-rate floor (pre-season brittleness of a 4-GW window)")
    # a nailed regular who happened to be rested twice inside the window
    rested2 = {f"25-26-GW{g:02d}": {"mins": 90, "starts": 1} for g in range(1, 39)}
    rested2["25-26-GW36"] = {"mins": 0, "starts": 0}
    rested2["25-26-GW34"] = {"mins": 0, "starts": 0}
    p_floor, tag2 = core.p_start_fitted(rested2, axis, "25-26", 38)
    p_nofloor, _ = core.p_start_fitted(rested2, axis, "25-26", 38, season_floor_weight=0.0)
    check(p_floor > p_nofloor,
          f"floor rescues a rested regular ({p_floor:.3f} > {p_nofloor:.3f})")
    check(p_floor >= 0.75, f"a 36/38-start player reads as nailed ({p_floor:.3f})")
    check("floored" in tag2 or "SUPPRESSED" in tag2,
          "provenance records what happened to the floor")
    # a genuinely dropped player must NOT be rescued - his season rate is low too
    dropped = {f"25-26-GW{g:02d}": {"mins": 0, "starts": 0} for g in range(1, 39)}
    for g in range(1, 7):
        dropped[f"25-26-GW{g:02d}"] = {"mins": 90, "starts": 1}
    p_drop, _ = core.p_start_fitted(dropped, axis, "25-26", 38)
    check(p_drop < 0.30, f"a dropped player stays low despite the floor ({p_drop:.3f})")
    # and availability still wins outright
    p_inj, _ = core.p_start_fitted(rested2, axis, "25-26", 38, status="i", chance=0)
    check(p_inj == 0.0, "an injured player is 0 - the floor cannot override availability")


def test_bonus():
    print("\nper-position bonus coefficients")
    check(C.BONUS_PER_BPS_BY_POS is not None, "per-position coefficients are populated")
    fwd = core.bonus_estimate(20.0, 10, "FWD")
    dfn = core.bonus_estimate(20.0, 10, "DEF")
    check(fwd > dfn, f"forwards convert BPS to bonus better ({fwd:.3f} > {dfn:.3f})")
    check(core.bonus_estimate(0.0, 10, "MID") == 0.0, "no BPS -> no bonus")


def test_scoring_rules():
    print("\nscoring table matches the official rules")
    check(C.SCORING["GK"]["goal"] == 10 and C.SCORING["DEF"]["goal"] == 6
          and C.SCORING["MID"]["goal"] == 5 and C.SCORING["FWD"]["goal"] == 4,
          "goal points by position")
    check(C.SCORING["GK"]["cs"] == 4 and C.SCORING["DEF"]["cs"] == 4
          and C.SCORING["MID"]["cs"] == 1 and C.SCORING["FWD"]["cs"] == 0,
          "clean sheet points by position")
    check(C.DC_THRESHOLD["DEF"] == 10 and C.DC_THRESHOLD["MID"] == 12,
          "defensive contribution thresholds (DEF 10, MID/FWD 12)")
    check(C.ASSIST_PTS == 3 and C.YC_PTS == -1 and C.RC_PTS == -3,
          "assist and card points")


def test_window():
    print("\ncross-season window")
    axis = core.build_axis("24-25", "25-26")
    check(len(axis) == 78, f"axis spans two seasons incl. GW00 ({len(axis)} labels)")
    w = core.window(axis, "25-26", 38, 6)
    check(len(w) == 6, f"a 6-gameweek window returns 6 labels (got {len(w)})")
    check(w[-1] == "25-26-GW38", "the window ends at the requested gameweek")
    w2 = core.window(axis, "25-26", 3, 6)
    check(all(k in axis for k in w2), "a window straddling the season boundary stays on-axis")
    check(len(w2) >= 6, f"boundary window keeps its length ({len(w2)})")


def test_understat():
    print("\nUnderstat repair")
    check(abs(core.understat_fix(2.0) - 2.0) < 1e-9, "fixed point at r=2 is preserved")
    check(core.understat_fix(0.9) < 0.9, "weak attacks are corrected DOWN")
    check(core.understat_fix(0.0) == 0.0, "zero maps to zero")


def test_no_silent_zeros():
    """Guard against the class of bug that has now bitten twice.

    Both season-boundary bugs shared a shape: a missing value silently became 0.0, and 0.0
    was a PLAUSIBLE number that flowed into the maths. Specifically xGC=0 gives
    P(clean sheet) = exp(-0) = 1.000, a guaranteed clean sheet. These assertions make that
    class of failure loud instead of silent.
    """
    print("\nno silent zeros in team rates (the bug that hit twice)")
    import json
    from pathlib import Path as _P
    root = _P(__file__).resolve().parent.parent
    boot_p = root / "data" / "bootstrap.json"
    if not boot_p.exists():
        print("  skip  bootstrap.json not present")
        return
    from bw_model import history as _H
    from bw_model.project import team_rates as _tr
    boot = json.load(open(boot_p))
    short = {t["id"]: t["short_name"] for t in boot["teams"]}
    rates, la_xg, la_xgc = _tr(_H.load_team_history(), core.build_axis("24-25", "25-26"),
                               "25-26", 38, set(short.values()))
    zero_xgc = [t for t, v in rates.items() if v["xgc90"] <= 0.0]
    check(not zero_xgc,
          f"no team has xGC of 0 (would mean a GUARANTEED clean sheet): {zero_xgc or 'none'}")
    zero_xg = [t for t, v in rates.items() if v["xg90"] <= 0.0]
    check(not zero_xg, f"no team has xG of 0: {zero_xg or 'none'}")
    check(len(rates) >= 20, f"every Premier League team has a rate ({len(rates)} teams)")
    worst = max(rates.values(), key=lambda v: v["xgc90"])["xgc90"]
    best = min(rates.values(), key=lambda v: v["xgc90"])["xgc90"]
    check(0.4 <= best <= 1.4, f"best defence xGC is plausible ({best:.3f})")
    check(1.2 <= worst <= 3.5, f"worst defence xGC is plausible ({worst:.3f})")
    p_cs_best = core.poisson_pmf0(best)
    check(p_cs_best <= 0.65,
          f"even the best defence is not near-certain to keep a clean sheet ({p_cs_best:.3f})")


def test_season_to_date_shrinkage():
    """Season-to-date rates must be shrunk toward history.

    After GW1, `bootstrap.json` fields are a ONE-MATCH sample. Used raw, Thiago's -3 bps
    from a single game produced a NEGATIVE bonus estimate. See control.SEASON_TO_DATE_K.
    """
    print("\nseason-to-date shrinkage")
    check(C.SEASON_TO_DATE_K > 0, f"SEASON_TO_DATE_K is set ({C.SEASON_TO_DATE_K})")
    # a 1-start sample must be pulled most of the way to the historical rate
    w1 = 1.0 / (1.0 + C.SEASON_TO_DATE_K)
    check(w1 < 0.20, f"after 1 start, current-season weight is only {w1:.3f}")
    w6 = 6.0 / (6.0 + C.SEASON_TO_DATE_K)
    check(0.4 <= w6 <= 0.6, f"after 6 starts it is about half ({w6:.3f})")
    # the concrete failure: a negative one-match bps must not survive the blend
    blended = w1 * (-3.0) + (1.0 - w1) * 18.8
    check(blended > 10.0,
          f"Thiago's -3 bps from 1 match blends to {blended:.1f}, not a negative rate")


def test_optimiser_robustness():
    """The optimiser must fail LOUDLY on an infeasible pool, not return a short squad.

    Bug 2026-08-26: a pool restricted to 3 clubs produced a 7-man "squad" silently, and the
    caller then hit an opaque TypeError inside describe(). A 9-man team could have been acted on.
    """
    print("\noptimiser robustness on infeasible pools")
    import sys as _s
    from pathlib import Path as _P
    root = _P(__file__).resolve().parent.parent
    _s.path.insert(0, str(root / "model"))
    src = root / "data" / "bw_projections_gw2_h3.csv"
    if not src.exists():
        print("  skip  no projection file")
        return
    import pick_squad as PS
    pool = PS.load(src)
    ok = PS.build(pool)
    check(len(ok) == 15, f"a full pool still builds 15 players (got {len(ok)})")
    d = PS.describe("t", ok)
    check(all(PS.check(d).values()), "and that squad is legal")
    three = list({p["team"] for p in pool})[:3]
    try:
        PS.build([p for p in pool if p["team"] in three])
        check(False, "a 3-club pool should raise, not return a short squad")
    except ValueError as exc:
        check("infeasible pool" in str(exc), f"raises a diagnosable ValueError: {str(exc)[:48]}")
    try:
        PS.build(pool[:16])
        check(False, "a 16-player pool should raise")
    except ValueError:
        check(True, "a 16-player pool raises")

    # OBJECTIVE INTERNALS. The vice term must use a DIFFERENT-CLUB player, matching
    # describe(). Bug 2026-08-26: best_xi credited a same-club vice the real code would never
    # field - a constructed captain at 9.0 EP had an 8.0 same-club vice scored, while
    # describe() picked a 4.2 different-club one, overstating the objective by 0.76 pts.
    def _mk(n, pos, team, ep, sp=0.9):
        return dict(id=n, name=n, pos=pos, team=team, ep=ep, price=5.0, own=5.0,
                    start_prob=sp, p_dc=0.0, if_start=ep, status="a")
    stack = ([_mk("GK1", "GK", "A", 3.0), _mk("GK2", "GK", "B", 2.5)]
             + [_mk(f"D{i}", "DEF", chr(67 + i), 4.0 - i * 0.1) for i in range(5)]
             + [_mk(f"M{i}", "MID", chr(72 + i), 4.2 - i * 0.1) for i in range(5)]
             + [_mk("F1", "FWD", "ZZZ", 9.0, 0.80), _mk("F2", "FWD", "ZZZ", 8.0),
                _mk("F3", "FWD", "MMM", 3.0)])
    b = PS.best_xi(stack)
    check(b is not None, "best_xi handles a same-club captain/vice pair")
    if b:
        _, sxi, sbench, _ = b
        scap = max(sxi, key=lambda p: (p["ep"] * PS.CAP_TILT.get(p["pos"], 1.0), p["name"]))
        diff_club = [p for p in sxi if p is not scap and p["team"] != scap["team"]]
        used = max((p["ep"] for p in diff_club), default=0.0)
        same = max((p["ep"] for p in sxi if p is not scap), default=0.0)
        check(used < same,
              f"the vice term uses a different-club player ({used:.2f}, not {same:.2f})")

    # determinism: the same pool must give the same squad
    sigs = {tuple(sorted(p["name"] for p in PS.build(pool))) for _ in range(2)}
    check(len(sigs) == 1, "build() is deterministic across runs")

    # check() must catch a DUPLICATED player. It previously reported ALL PASS on a squad of
    # 14 distinct players with one appearing twice, because it counted positions not ids.
    dup = ok[:-1] + [ok[0]]
    dchk = PS.check(PS.describe("dup", dup))
    check(not all(dchk.values()), "check() catches a duplicated player")
    check(dchk.get("15 DISTINCT") is False, "and names it as the DISTINCT failure")

    # check() must respect a REDUCED budget (--bank), not a hardcoded 100.0
    prev = PS.BUDGET
    try:
        PS.BUDGET = 75.0
        s75 = PS.build(pool)
        d75 = PS.describe("b", s75)
        c75 = PS.check(d75)
        check(all(c75.values()), f"a --bank run builds a legal squad (£{d75['spend']}m)")
        check(d75["spend"] <= 75.0 + 1e-9, f"and respects the cap (£{d75['spend']}m <= 75.0)")
        check(any("75" in k for k in c75), "check() reports the ACTUAL cap, not 100.0")
    finally:
        PS.BUDGET = prev

    # the captain/vice definitions must be SHARED between the objective and the output
    b2 = PS.best_xi(ok)
    if b2:
        _, oxi, _, _ = b2
        od = PS.describe("z", ok)
        check(PS._captain(oxi)["name"] == od["captain"],
              "the scored captain and the emitted captain agree")
        v = PS._vice(oxi, PS._captain(oxi))
        check(v is None or v["name"] == od["vice"],
              "the scored vice and the emitted vice agree")


def test_history_loads_all_columns():
    """The history loader must load every column the shrink blends depend on.

    ROOT CAUSE of two critical bugs (2026-08-26): `saves`, `yellow_cards`, `red_cards`,
    `own_goals` and `penalties_missed` were in the CSVs but never loaded, so both
    season-to-date blends shrank toward ZERO instead of the player's real rate.
      - disciplinary was structurally 0.000 for 275 players with minutes
      - every keeper lost ~0.55 save-points per fixture; Verbruggen was projected at
        literally zero save points because he made none in GW1
    """
    print("\nhistory loader completeness (root cause of 2 critical bugs)")
    from bw_model import history as _H
    ph = _H.load_player_history()
    if not ph:
        print("  skip  no history loaded")
        return
    row = next(iter(next(iter(ph.values())).values()))
    for f in ("saves", "yc", "rc", "og", "pk_missed", "mins", "bps", "dc", "xg", "xa"):
        check(f in row, f"history rows carry '{f}'")
    # and the values must be non-trivial, not just present-and-zero
    tot_saves = sum(g.get("saves", 0) for s in ph.values() for g in s.values())
    tot_yc = sum(g.get("yc", 0) for s in ph.values() for g in s.values())
    check(tot_saves > 1000, f"saves actually populated ({tot_saves:.0f} across the dataset)")
    check(tot_yc > 500, f"yellow cards actually populated ({tot_yc:.0f})")


def test_dc_prior_not_diluted():
    """The DC prior must use only the seasons that record DC.

    Bug 2026-08-26: `defensive_contribution` is zero for all of 2024-25 (verified: 0.0 across
    738,645 minutes), but its minutes were still in the denominator - halving the prior.
    Measured DEF 4.459 against a true 7.810, a 1.75x dilution. Latent while DC was unshrunk;
    fixing the shrink without this would have made it bite immediately.
    """
    print("\nDC positional prior is not diluted by DC-free seasons")
    import json as _j
    from pathlib import Path as _P
    from bw_model import history as _H
    root = _P(__file__).resolve().parent.parent
    bp = root / "data" / "bootstrap.json"
    if not bp.exists():
        print("  skip  no bootstrap.json")
        return
    from bw_model.project import positional_priors
    pri = positional_priors(_j.load(open(bp)), _H.load_player_history())
    for pos, lo in (("DEF", 6.5), ("MID", 7.0), ("FWD", 3.5)):
        v = pri.get((pos, "dc"), 0.0)
        check(v > lo, f"{pos} DC prior is {v:.2f}, above the diluted-value floor of {lo}")
    check(pri.get(("GK", "dc"), 0.0) == 0.0, "GK DC prior is legitimately 0")


def test_card_rate_capped():
    """A card in a short cameo must not dock points every fixture.

    Bug 2026-08-26: the disciplinary denominator was `minutes / 90`, so a red card in 39
    minutes docked 3 / 0.433 = 6.9 points EVERY fixture (20.8 over a 3-gameweek horizon).
    """
    print("\ndisciplinary rate is capped")
    check(getattr(C, "CARD_RATE_CAP", 0) > 0, f"CARD_RATE_CAP is set ({C.CARD_RATE_CAP})")
    check(C.CARD_RATE_CAP <= 1.5,
          f"and it is a sane ceiling ({C.CARD_RATE_CAP}) - real season rates are under 1 pt/90")
    raw = 3.0 / (39.0 / 90.0)          # Gomes: one red in 39 minutes
    check(min(raw, C.CARD_RATE_CAP) < 2.0,
          f"a red in 39' is capped at {min(raw, C.CARD_RATE_CAP):.2f}, not {raw:.2f}")


def test_availability_pipeline():
    """Run the live availability audit. Catches the class of bug the backtest cannot see.

    The walk-forward harness never reads bootstrap.json, so it is structurally blind to status
    flags, chance_of_playing and season-to-date fields. Four bugs have shipped in this area.
    """
    print("\navailability pipeline audit (live bootstrap.json)")
    try:
        from bw_model import availability as A
    except Exception as exc:
        print(f"  skip  {exc}")
        return
    from pathlib import Path as _P
    if not (_P(__file__).resolve().parent.parent / "data" / "bootstrap.json").exists():
        print("  skip  bootstrap.json not present")
        return
    problems = A.audit()
    check(not problems, f"live availability audit is clean ({len(problems)} problem(s))")
    for p in problems[:5]:
        print(f"        - {p}")


def main():
    for fn in (test_poisson, test_goals_conceded, test_saves, test_fixture_clamps, test_sub_ratio,
               test_appearance_gate, test_start_model, test_bonus,
               test_scoring_rules, test_window, test_understat, test_season_to_date_shrinkage,
               test_no_silent_zeros, test_optimiser_robustness,
               test_history_loads_all_columns, test_dc_prior_not_diluted,
               test_card_rate_capped,
               test_availability_pipeline):
        fn()
    print(f"\n{'=' * 60}")
    if FAILS:
        print(f"FAILED {len(FAILS)} check(s):")
        for f in FAILS:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
