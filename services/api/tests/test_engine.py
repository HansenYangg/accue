import math

import pytest
from pydantic import ValidationError

from accue.engine import candidates as cm
from accue.engine import geometry as g
from accue.engine.cues import speed_level, tip_clock, tip_summary
from accue.engine.planner import plan
from accue.engine.rules import EightBall, ShotContext
from accue.physics.sim import SimResult
from accue.schemas import PlayerGroup, ShotRequest, ShotType, SkillLevel, TABLE_DIMENSIONS, TableSize

from .conftest import make_state

W, L = TABLE_DIMENSIONS[TableSize.nine]
RULES = EightBall()


def _sim(first=1, potted=None, cushion=True, final=None):
    return SimResult(
        potted=potted or {}, potted_time={}, first_contact=first, cushion_after_contact=cushion,
        final=final or {0: (0.5, 0.5)}, duration=3.0,
    )


# ------------------------------------------------------------------ schema


def test_rejects_overlapping_balls():
    with pytest.raises(ValidationError, match="overlap"):
        make_state({0: (0.5, 0.5), 1: (0.51, 0.5)})


def test_rejects_missing_cue_ball():
    with pytest.raises(ValidationError, match="cue ball"):
        make_state({1: (0.5, 0.5)})


def test_rejects_off_table():
    with pytest.raises(ValidationError, match="off the playing surface"):
        make_state({0: (0.5, 0.5), 1: (W + 0.1, 0.5)})


# ------------------------------------------------------------------ rules


def test_legal_targets():
    on = frozenset({0, 1, 2, 8, 9})
    assert RULES.legal_targets(ShotContext(on, PlayerGroup.open)) == [1, 2, 9]
    assert RULES.legal_targets(ShotContext(on, PlayerGroup.stripes)) == [9]
    assert RULES.legal_targets(ShotContext(frozenset({0, 8, 9}), PlayerGroup.solids)) == [8]


def test_wrong_group_first_is_foul():
    ctx = ShotContext(frozenset({0, 1, 9}), PlayerGroup.solids)
    out = RULES.judge(ctx, 1, "rt", _sim(first=9, potted={1: "rt"}))
    assert out.foul and not out.target_potted


def test_scratch_is_foul():
    ctx = ShotContext(frozenset({0, 1}), PlayerGroup.solids)
    out = RULES.judge(ctx, 1, "rt", _sim(potted={1: "rt", 0: "lb"}))
    assert out.scratch and not out.target_potted


def test_no_rail_is_foul():
    ctx = ShotContext(frozenset({0, 1}), PlayerGroup.solids)
    assert RULES.judge(ctx, 1, "rt", _sim(cushion=False)).foul == "no rail after contact"


def test_eight_ball_results():
    ctx = ShotContext(frozenset({0, 8}), PlayerGroup.solids)
    assert RULES.judge(ctx, 8, "rt", _sim(first=8, potted={8: "rt"})).game_result == "win"
    assert RULES.judge(ctx, 8, "rt", _sim(first=8, potted={8: "lb"})).game_result == "loss"
    early = ShotContext(frozenset({0, 1, 8}), PlayerGroup.solids)
    assert RULES.judge(early, 1, "rt", _sim(first=1, potted={1: "rt", 8: "lb"})).game_result == "loss"


# ------------------------------------------------------------------ geometry / candidates


def test_ghost_ball_and_cut():
    obj, pocket = (0.5, 1.0), (0.5, 2.0)
    assert g.ghost_ball(obj, pocket) == pytest.approx((0.5, 1.0 - 2 * g.R))
    assert g.cut_angle_deg((0.5, 0.5), obj, pocket) == pytest.approx(0.0, abs=1e-6)
    assert g.cut_angle_deg((0.3, 0.5), obj, pocket) > 15


def test_blocked_direct_shot_is_not_a_candidate():
    layout = {0: (W - 0.8, L - 0.8), 1: (W - 0.4, L - 0.4), 2: (W - 0.2, L - 0.2)}
    cands = cm.generate(layout, [1], W, L, "9ft")
    assert not any(c.type == ShotType.direct and c.pocket == "rt" for c in cands)


def test_bank_candidate_geometry():
    layout = {0: (0.6, 0.6), 1: (0.6, 1.0)}
    banks = [c for c in cm.generate(layout, [1], W, L, "9ft") if c.type == ShotType.bank]
    assert banks
    for c in banks:
        bp = c.bank_point
        on_rail = min(abs(bp[0] - g.R), abs(bp[0] - (W - g.R)), abs(bp[1] - g.R), abs(bp[1] - (L - g.R)))
        assert on_rail < 1e-6


# ------------------------------------------------------------------ cues


def test_cue_language():
    assert tip_clock(0, 0) == "center"
    assert tip_clock(0, -0.5) == "6 o'clock, 2 tips"
    assert tip_clock(0.25, 0) == "3 o'clock, 1 tip"
    assert tip_summary(0, 0.3) == "follow"
    assert tip_summary(-0.3, -0.3) == "draw with left english"
    assert speed_level(0.8) == 1 and speed_level(7.0) == 7


# ------------------------------------------------------------------ planner (uses physics)


def test_planner_prefers_easy_straight_shot():
    state = make_state(
        {0: (W - 0.8, L - 0.8), 1: (W - 0.4, L - 0.4), 3: (0.25, 0.35), 9: (0.6, 1.3)},
        group="solids",
    )
    resp = plan(ShotRequest(table=state, skill=SkillLevel.intermediate, explain=False))
    assert resp.shots, resp.message
    best = resp.shots[0]
    assert (best.target_ball, best.pocket) == (1, "rt")
    assert best.p_make >= 0.8
    assert best.cues.cut_angle_deg < 3
    assert best.explanation
    assert best.trajectory.tracks
    # ranking is monotone
    assert all(a.score >= b.score for a, b in zip(resp.shots, resp.shots[1:]))


def test_planner_eight_ball_win():
    state = make_state({0: (W - 0.8, L - 0.8), 8: (W - 0.4, L - 0.4), 9: (0.3, 0.4)}, group="solids")
    resp = plan(ShotRequest(table=state, explain=False))
    assert resp.legal_targets == [8]
    assert resp.shots[0].target_ball == 8
    assert resp.shots[0].outcome.game_result == "win"


def test_planner_never_returns_empty_even_when_nothing_is_legal():
    # solids player; the 8 is walled in by stripes: no legal hit exists, yet a least-bad stroke is shown
    r = 2 * g.R + 0.001
    c = (W / 2, L / 2)
    ring = {9 + k: (c[0] + r * math.cos(k * math.pi / 3), c[1] + r * math.sin(k * math.pi / 3)) for k in range(6)}
    state = make_state({0: (0.2, 0.2), 8: c, **ring}, group="solids")
    resp = plan(ShotRequest(table=state, explain=False))
    assert resp.shots, "the planner must always offer a stroke"
    assert resp.message


def test_boxed_in_cue_ball_is_detected_fast_and_still_answers():
    from accue.engine import brute

    st = _scenarios()["snookered"]
    layout = {b.id: (b.x, b.y) for b in st.balls}
    assert brute.boxed_in(layout, {1, 2, 3, 4, 5, 6, 7})
    resp = plan(ShotRequest(table=st, explain=False))
    assert resp.shots and "boxed in" in (resp.message or "")


def test_brute_classify_kinds():
    from accue.engine import brute

    from accue.physics.sim import simulate_shot

    # straight into the left side pocket: direct
    layout = {0: (0.9, L / 2), 1: (0.4, L / 2)}
    sim = simulate_shot(layout, "9ft", 180.0, 2.0, want_paths=True)
    assert 1 in sim.potted
    assert brute.classify(sim, 1, W, L, "9ft")[0] == ShotType.direct
    # straight up the middle into the short rail (no pocket there): the object ball banks
    sim = simulate_shot({0: (0.635, 0.6), 1: (0.635, 1.6)}, "9ft", 90.0, 2.0, want_paths=True)
    assert brute.classify(sim, 1, W, L, "9ft")[0] == ShotType.bank


# ------------------------------------------------------------------ hard positions


def _scenarios():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "eval"))
    from engine_scenarios import scenarios

    return scenarios()


def test_hidden_ball_finds_kick_or_safety():
    resp = plan(ShotRequest(table=_scenarios()["hidden_ball"], explain=False))
    types = {s.type for s in resp.shots}
    assert ShotType.kick in types or ShotType.combo in types
    assert ShotType.safety in types


def test_no_pot_position_recommends_safety():
    resp = plan(ShotRequest(table=_scenarios()["frozen_mess"], explain=False))
    assert resp.shots and resp.shots[0].type == ShotType.safety
    assert resp.shots[0].p_make >= 0.8  # the safety is a legal hit almost every time
    assert resp.shots[0].pocket == ""


def test_kick_geometry_reaches_ghost_ball():
    layout = {0: (0.635, 0.5), 8: (0.635, 1.2), 3: (0.635, 1.32)}
    kicks = cm.generate_kicks(layout, [3], W, L, "9ft")
    assert kicks
    k = kicks[0]
    assert k.kick_points
    for p in k.kick_points:  # rail contact points lie on a cushion line
        assert min(abs(p[0] - g.R), abs(p[0] - (W - g.R)), abs(p[1] - g.R), abs(p[1] - (L - g.R))) < 1e-6


def test_training_call_verdict():
    from accue.schemas import ShotCall

    st = _scenarios()["easy"]
    best = plan(ShotRequest(table=st, explain=False, call=ShotCall(target=1, pocket="rt")))
    assert best.verdict and best.verdict.rank == 1 and best.verdict.shot is not None
    worse = plan(ShotRequest(table=st, explain=False, call=ShotCall(target=1, pocket="lt")))
    assert worse.verdict and worse.verdict.shot is not None and (worse.verdict.rank or 0) > 1
    illegal = plan(ShotRequest(table=st, explain=False, call=ShotCall(target=9, pocket="lb")))
    assert illegal.verdict and not illegal.verdict.legal


def test_two_rail_bank_geometry():
    layout = {0: (0.3, 0.4), 5: (0.9, 1.0)}
    banks = cm.generate_two_rail_banks(layout, [5], W, L, "9ft")
    assert banks
    for c in banks[:5]:
        assert c.type == ShotType.bank and "two-rail" in c.notes[0]
        p = c.bank_point
        assert min(abs(p[0] - g.R), abs(p[0] - (W - g.R)), abs(p[1] - g.R), abs(p[1] - (L - g.R))) < 1e-6


def test_potted_ball_track_ends_at_the_pocket_mouth():
    # pooltool teleports a potted ball into the pocket; that frame must not reach the replay
    from accue.physics.sim import pocket_centers, sample_trajectory

    layout = {0: (0.9, L / 2), 1: (0.4, L / 2)}
    traj = sample_trajectory(layout, "9ft", 180.0, 2.0, 0, 0, 0)
    tr = next(t for t in traj["tracks"] if t["id"] == 1)
    assert tr["pocket"] == "lc"
    x, y = tr["frames"][-1][:2]
    pc = pocket_centers("9ft")["lc"]
    # still on (or at the lip of) the bed, not jumped to the pocket centre
    assert x > -0.01 and abs(y - L / 2) < 0.1
    assert (x - pc[0]) ** 2 + (y - pc[1]) ** 2 > 0.0004


def test_shot_probabilities_are_always_in_range():
    resp = plan(ShotRequest(table=_scenarios()["hidden_ball"], explain=False))
    for s in resp.shots:
        for v in (s.p_make, s.scratch_risk, s.position_value):
            assert 0.0 <= v <= 1.0
