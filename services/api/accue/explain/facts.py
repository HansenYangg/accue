"""Engine-computed facts about a shot. Explanations (template or Claude) may only use these."""

from __future__ import annotations

from accue.engine import geometry as g
from accue.schemas import POCKET_NAMES, Shot, ball_label


def describe_cut(cut: float) -> str:
    if cut < 8:
        return "nearly straight in"
    if cut < 25:
        return "a gentle cut"
    if cut < 45:
        return "a medium cut"
    if cut < 65:
        return "a thin cut"
    return "a very thin cut"


def cue_ball_motion(shot: Shot) -> str:
    end = shot.outcome.cue_final
    if end is None:
        return "the cue ball is pocketed"
    ghost = shot.cues.ghost_ball
    travel = g.sub(end, ghost)
    dist = g.norm(travel)
    if dist < 0.08:
        return "the cue ball stops almost dead at contact"
    obj_dir = g.unit(g.sub(shot.cues.contact_point, ghost))
    along = g.dot(g.unit(travel), obj_dir)
    if along > 0.5:
        way = "rolls forward"
    elif along < -0.5:
        way = "comes back toward you"
    else:
        way = "drifts off to the side"
    return f"the cue ball {way} about {dist * 100:.0f} cm"


def next_shot_text(code: str | None, colours: dict[int, str | None] | None = None) -> str | None:
    if not code:
        return None
    ball, pocket = code.split("|")
    b = int(ball)
    return f"the {ball_label(b, (colours or {}).get(b))} into the {POCKET_NAMES.get(pocket, pocket)}"


def fact_sheet(shot: Shot, runner_up: Shot | None, skill: str, colours: dict[int, str | None] | None = None) -> dict:
    colours = colours or {}
    facts = {
        "rank": shot.rank,
        "shot_type": shot.type.value,
        "ball": ball_label(shot.target_ball, colours.get(shot.target_ball)),
        "pocket": shot.cues.pocket_name,
        "cut": describe_cut(shot.cues.cut_angle_deg),
        "cut_angle_deg": shot.cues.cut_angle_deg,
        "tip": shot.cues.tip_summary,
        "tip_position": shot.cues.tip_clock,
        "speed": shot.cues.speed_label,
        "make_probability_pct": round(shot.p_make * 100),
        "scratch_risk_pct": round(shot.scratch_risk * 100),
        "cue_ball_after": cue_ball_motion(shot),
        "sets_up": next_shot_text(shot.next_shot, colours),
        "leave_quality_0_to_1": round(shot.position_value, 2),
        "game_result_if_made": shot.outcome.game_result,
        "notes": shot.notes,
        "player_skill": skill,
    }
    if shot.via_ball is not None:
        facts["combination_first_ball"] = ball_label(shot.via_ball, colours.get(shot.via_ball))
    if shot.type.value == "safety":
        facts["opponent_leave_quality_0_to_1"] = round(1 - shot.position_value, 2)
        facts["foul_risk_pct"] = round(shot.scratch_risk * 100)
        facts.pop("make_probability_pct", None)
        facts.pop("sets_up", None)
    if runner_up is not None:
        facts["compared_to_next_best"] = {
            "ball": ball_label(runner_up.target_ball, colours.get(runner_up.target_ball)),
            "pocket": runner_up.cues.pocket_name,
            "make_probability_pct": round(runner_up.p_make * 100),
            "leave_quality_0_to_1": round(runner_up.position_value, 2),
        }
    return facts
