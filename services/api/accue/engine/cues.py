"""Translate engine parameters into instructions a player can execute."""

from __future__ import annotations

import math

from accue.engine import geometry as g
from accue.engine.geometry import R
from accue.schemas import POCKET_NAMES, HumanCues

# stick speed (m/s) upper bounds for levels 1..6; 7 = anything faster
_SPEED_BOUNDS = (1.0, 1.7, 2.5, 3.4, 4.6, 6.0)
_SPEED_LABELS = ("very soft", "soft", "medium-soft", "medium", "firm", "hard", "power")
TIP_UNIT = 0.25  # one "tip" of english, in ball radii


def speed_level(v0: float) -> int:
    for i, bound in enumerate(_SPEED_BOUNDS):
        if v0 <= bound:
            return i + 1
    return 7


def tip_clock(a: float, b: float) -> str:
    r = math.hypot(a, b)
    if r < 0.08:
        return "center"
    hour = round(math.degrees(math.atan2(a, b)) / 30.0) % 12 or 12
    tips = round(r / TIP_UNIT * 2) / 2  # nearest half tip
    tips_txt = f"{tips:g} tip" + ("" if tips == 1 else "s")
    return f"{hour} o'clock, {tips_txt}"


def tip_summary(a: float, b: float) -> str:
    vertical = "follow" if b > 0.15 else "draw" if b < -0.15 else "stun" if abs(a) < 0.15 else "center-ball"
    if a > 0.15:
        return f"{vertical} with right english" if vertical != "center-ball" else "right english"
    if a < -0.15:
        return f"{vertical} with left english" if vertical != "center-ball" else "left english"
    return vertical


def build_cues(
    target: int,
    pocket: str,
    cue_xy: tuple[float, float],
    obj_xy: tuple[float, float],
    ghost: tuple[float, float],
    a: float,
    b: float,
    v0: float,
    elevation_deg: float,
) -> HumanCues:
    lvl = speed_level(v0)
    contact = g.add(obj_xy, g.scale(g.unit(g.sub(ghost, obj_xy)), R))
    cut = g.angle_between_deg(g.sub(ghost, cue_xy), g.sub(obj_xy, ghost))
    if elevation_deg < 1:
        elev = "Keep the cue as level as possible."
    else:
        elev = f"Raise the butt about {elevation_deg:.0f}° to clear the obstruction."
    return HumanCues(
        target_ball=target,
        pocket=pocket,
        pocket_name=POCKET_NAMES.get(pocket, "safety"),
        cut_angle_deg=round(cut, 1),
        ghost_ball=(round(ghost[0], 4), round(ghost[1], 4)),
        contact_point=(round(contact[0], 4), round(contact[1], 4)),
        tip_clock=tip_clock(a, b),
        tip_summary=tip_summary(a, b),
        speed_level=lvl,
        speed_label=_SPEED_LABELS[lvl - 1],
        elevation_note=elev,
    )
