"""Pure 2-D geometry on the table frame. No physics here: this is used to *propose*
shots cheaply and to score cue-ball position; pooltool decides what really happens."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from accue.schemas import BALL_RADIUS

R = BALL_RADIUS
Vec = tuple[float, float]


def sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1])


def add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1])


def scale(a: Vec, k: float) -> Vec:
    return (a[0] * k, a[1] * k)


def norm(a: Vec) -> float:
    return math.hypot(a[0], a[1])


def unit(a: Vec) -> Vec:
    n = norm(a)
    return (a[0] / n, a[1] / n) if n > 1e-12 else (0.0, 0.0)


def dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1]


def cross(a: Vec, b: Vec) -> float:
    return a[0] * b[1] - a[1] * b[0]


def heading_deg(v: Vec) -> float:
    """Direction of v in degrees CCW from +x, in [0, 360)."""
    return math.degrees(math.atan2(v[1], v[0])) % 360.0


def angle_between_deg(a: Vec, b: Vec) -> float:
    ua, ub = unit(a), unit(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, dot(ua, ub)))))


def point_segment_distance(p: Vec, a: Vec, b: Vec) -> float:
    ab = sub(b, a)
    L2 = dot(ab, ab)
    if L2 < 1e-12:
        return norm(sub(p, a))
    t = max(0.0, min(1.0, dot(sub(p, a), ab) / L2))
    return norm(sub(p, add(a, scale(ab, t))))


def path_clear(a: Vec, b: Vec, obstacles: Iterable[Vec], clearance: float = 2 * R) -> bool:
    """True if a ball of radius R can travel a->b without touching any obstacle ball."""
    return all(point_segment_distance(o, a, b) >= clearance - 1e-4 for o in obstacles)


def ghost_ball(obj: Vec, target: Vec) -> Vec:
    """Where the cue ball's center must be at impact to send `obj` toward `target`."""
    d = unit(sub(target, obj))
    return sub(obj, scale(d, 2 * R))


def cut_angle_deg(cue: Vec, obj: Vec, target: Vec) -> float:
    ghost = ghost_ball(obj, target)
    return angle_between_deg(sub(ghost, cue), sub(target, obj))


# ------------------------------------------------------------------ banks

# Each cushion as the line the *ball center* bounces on, plus pockets that sit on it.
@dataclass(frozen=True, slots=True)
class Cushion:
    name: str
    axis: str  # "x" or "y": which coordinate is constant
    value: float
    pockets_on_rail: tuple[str, ...]


def cushions(width: float, length: float) -> list[Cushion]:
    return [
        Cushion("left", "x", R, ("lb", "lc", "lt")),
        Cushion("right", "x", width - R, ("rb", "rc", "rt")),
        Cushion("bottom", "y", R, ("lb", "rb")),
        Cushion("top", "y", length - R, ("lt", "rt")),
    ]


def mirror(p: Vec, c: Cushion) -> Vec:
    if c.axis == "x":
        return (2 * c.value - p[0], p[1])
    return (p[0], 2 * c.value - p[1])


def bank_point(obj: Vec, pocket: Vec, c: Cushion) -> Vec | None:
    """Mirror-law contact point of the object ball's center on cushion `c`."""
    m = mirror(pocket, c)
    d = sub(m, obj)
    if c.axis == "x":
        if abs(d[0]) < 1e-9:
            return None
        t = (c.value - obj[0]) / d[0]
    else:
        if abs(d[1]) < 1e-9:
            return None
        t = (c.value - obj[1]) / d[1]
    if not 0 < t < 1:
        return None
    return add(obj, scale(d, t))


# ------------------------------------------------------------------ shot ease


def shot_ease(
    cue: Vec,
    obj: Vec,
    pocket: Vec,
    others: list[Vec],
    max_cut: float = 75.0,
) -> float:
    """Heuristic 0..1 'how easy is this pot' used to value cue-ball position.

    Combines cut angle, distances and blocking. Calibrated so a short straight-in shot
    is ~0.9 and a long thin cut is ~0.1. `others` must exclude the cue and object ball.
    """
    ghost = ghost_ball(obj, pocket)
    if norm(sub(ghost, cue)) < 0.5 * R:
        return 0.0
    if not path_clear(cue, ghost, others) or not path_clear(obj, pocket, others):
        return 0.0
    cut = cut_angle_deg(cue, obj, pocket)
    if cut > max_cut:
        return 0.0
    d_cue = norm(sub(ghost, cue))
    d_obj = norm(sub(pocket, obj))
    # Required aim precision shrinks with distance and with cos(cut).
    cut_term = math.cos(math.radians(cut)) ** 1.5
    dist_term = 1.0 / (1.0 + (d_cue / 1.4) ** 2) * 1.0 / (1.0 + (d_obj / 1.6) ** 2)
    # Cue ball sitting almost on the object ball makes stroking awkward.
    close_pen = 0.6 if d_cue < 3 * R else 1.0
    return max(0.0, min(1.0, 1.15 * cut_term * dist_term * close_pen))


def rail_proximity(p: Vec, width: float, length: float) -> float:
    """Distance from a ball center to the nearest cushion line (0 = frozen)."""
    return min(p[0] - R, width - R - p[0], p[1] - R, length - R - p[1])
