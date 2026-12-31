"""Shared data contract between the vision pipeline, the shot engine and the frontend.

Coordinate frame (matches pooltool): meters, origin at the "lb" corner of the
playing surface (cushion noses), x across the short side (0..width), y along the long
side (0..length). Ball id 0 is the cue ball, 1-7 solids, 8 the eight ball, 9-15 stripes.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

BALL_RADIUS = 0.028575  # m (2.25 in diameter)


class TableSize(str, Enum):
    seven = "7ft"
    eight = "8ft"
    nine = "9ft"


# Playing-surface dimensions (cushion nose to cushion nose), meters: (width, length).
TABLE_DIMENSIONS: dict[TableSize, tuple[float, float]] = {
    TableSize.seven: (0.9906, 1.9812),  # 39 x 78 in
    TableSize.eight: (1.1176, 2.2352),  # 44 x 88 in
    TableSize.nine: (1.2700, 2.5400),  # 50 x 100 in
}

PocketId = Literal["lb", "lc", "lt", "rb", "rc", "rt"]
POCKET_IDS: tuple[PocketId, ...] = ("lb", "lc", "lt", "rb", "rc", "rt")
# Names as the player sees them in the canonical view: the table is drawn landscape with
# table +y -> screen right and table +x -> screen DOWN. (That is a proper rotation of the
# table frame; +x -> up would mirror the user's photo.)
POCKET_NAMES: dict[str, str] = {
    "lb": "top-left corner",
    "lc": "top side",
    "lt": "top-right corner",
    "rb": "bottom-left corner",
    "rc": "bottom side",
    "rt": "bottom-right corner",
}


# 8-ball only cares about cue / 8 / solid / stripe (+ colour for display), so user-facing
# text names balls by colour and type. Internal ids stay 0-15: in a standard set colour +
# type determines the number, and 9-ball (lowest number first) will need them.
BALL_COLOURS = {1: "yellow", 2: "blue", 3: "red", 4: "purple", 5: "orange", 6: "green", 7: "maroon"}


def ball_label(ball_id: int, colour: str | None = None) -> str:
    if ball_id == 0:
        return "cue ball"
    if ball_id == 8:
        return "8-ball"
    colour = colour or BALL_COLOURS[ball_id if ball_id < 8 else ball_id - 8]
    return f"{colour} {'solid' if ball_id < 8 else 'stripe'}"


class PlayerGroup(str, Enum):
    open = "open"
    solids = "solids"
    stripes = "stripes"


class SkillLevel(str, Enum):
    beginner = "beginner"
    intermediate = "intermediate"
    advanced = "advanced"


class BallFlag(str, Enum):
    occluded = "occluded"
    in_jaws = "in_jaws"
    frozen_rail = "frozen_rail"
    low_confidence = "low_confidence"


class Ball(BaseModel):
    id: int = Field(ge=0, le=15)
    x: float
    y: float
    confidence: float = Field(default=1.0, ge=0, le=1)
    sigma_mm: float = Field(default=0.0, ge=0, description="1-sigma position uncertainty")
    source: Literal["detected", "edited", "manual"] = "manual"
    flags: list[BallFlag] = Field(default_factory=list)
    colour: Literal["yellow", "blue", "red", "purple", "orange", "green", "maroon"] | None = Field(
        default=None,
        description="observed colour when it differs from the id's standard colour (non-standard "
        "sets, duplicates). Appearance only: 8-ball rules use cue / 8 / solid / stripe.",
    )


class TableSpec(BaseModel):
    size: TableSize = TableSize.nine
    cloth_color: str = Field(default="#1f6fa8", description="hex, used for rendering only")

    @property
    def width(self) -> float:
        return TABLE_DIMENSIONS[self.size][0]

    @property
    def length(self) -> float:
        return TABLE_DIMENSIONS[self.size][1]


class Warning_(BaseModel):
    code: str
    message: str
    ball_id: int | None = None
    image_index: int | None = None


class TableState(BaseModel):
    spec: TableSpec = Field(default_factory=TableSpec)
    balls: list[Ball]
    player_group: PlayerGroup = PlayerGroup.open
    warnings: list[Warning_] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_layout(self) -> "TableState":
        ids = [b.id for b in self.balls]
        if len(ids) != len(set(ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"Duplicate balls: {dupes}")
        if 0 not in ids:
            raise ValueError("The cue ball is missing")
        w, l = self.spec.width, self.spec.length
        r = BALL_RADIUS
        tol = 0.002  # 2 mm slack for detection noise
        for b in self.balls:
            if not (r - tol <= b.x <= w - r + tol and r - tol <= b.y <= l - r + tol):
                raise ValueError(f"Ball {b.id} is off the playing surface")
        for i, a in enumerate(self.balls):
            for b in self.balls[i + 1 :]:
                if (a.x - b.x) ** 2 + (a.y - b.y) ** 2 < (2 * r - tol) ** 2:
                    raise ValueError(f"Balls {a.id} and {b.id} overlap")
        return self

    def ball(self, ball_id: int) -> Ball | None:
        return next((b for b in self.balls if b.id == ball_id), None)


# --------------------------------------------------------------------------- shots


class ShotType(str, Enum):
    direct = "direct"
    bank = "bank"  # object ball off a cushion
    kick = "kick"  # cue ball off one or two cushions before contact
    combo = "combo"  # cue ball -> ball A -> called ball B
    kiss = "kiss"  # called ball glances off another ball into the pocket
    safety = "safety"  # no pot intended: leave the opponent nothing


class ShotParams(BaseModel):
    """Cue-stick parameters as pooltool uses them."""

    phi_deg: float = Field(description="aim direction of the cue stick, degrees CCW from +x")
    speed_mps: float = Field(gt=0, description="cue stick speed at impact")
    tip_a: float = Field(ge=-0.6, le=0.6, description="side english, ball radii, + = right")
    tip_b: float = Field(ge=-0.6, le=0.6, description="vertical offset, ball radii, + = follow")
    elevation_deg: float = Field(default=0.0, ge=0, le=60)


class HumanCues(BaseModel):
    """The same shot expressed in terms a player can actually execute."""

    target_ball: int
    pocket: str
    pocket_name: str
    cut_angle_deg: float
    ghost_ball: tuple[float, float]
    contact_point: tuple[float, float] = Field(description="point on the object ball to strike")
    tip_clock: str = Field(description='e.g. "6 o\'clock, 1 tip" or "center"')
    tip_summary: str = Field(description='e.g. "draw", "follow with right english"')
    speed_level: int = Field(ge=1, le=7, description="1 = barely rolls, 7 = break speed")
    speed_label: str
    elevation_note: str


class BallTrack(BaseModel):
    """Per-ball replay data. Static balls carry a single frame."""

    id: int
    # each row: x, y, qx, qy, qz, qw  (quaternion = ball orientation for rolling)
    frames: list[list[float]]
    pocketed_at: float | None = None
    pocket: str | None = None


class TrajectoryEvent(BaseModel):
    t: float
    kind: Literal["cue", "ball_ball", "cushion", "pocket"]
    balls: list[int]
    x: float
    y: float
    pocket: str | None = None
    # exact position of every ball involved at the moment of contact: [id, x, y]
    pos: list[tuple[int, float, float]] = []


class Trajectory(BaseModel):
    fps: int
    duration: float
    tracks: list[BallTrack]
    events: list[TrajectoryEvent]


class Outcome(BaseModel):
    potted: list[int]
    target_potted: bool
    first_contact: int | None
    cue_final: tuple[float, float] | None
    scratch: bool
    foul: str | None
    game_result: Literal["continue", "win", "loss"] = "continue"


class Shot(BaseModel):
    rank: int
    type: ShotType
    target_ball: int = Field(description="called ball (pots) / first ball to hit (safety)")
    pocket: str = Field(description='pocket id, "" for a safety')
    via_ball: int | None = Field(default=None, description="combo: the ball the cue ball hits first")
    aim_path: list[tuple[float, float]] = Field(
        default_factory=list, description="cue ball's intended path to contact: cue, rail points (kicks), ghost"
    )
    params: ShotParams
    cues: HumanCues
    p_make: float = Field(ge=0, le=1)
    scratch_risk: float = Field(ge=0, le=1)
    position_value: float = Field(ge=0, le=1, description="ease of the next shot, 0..1")
    difficulty: Literal["easy", "medium", "hard", "very hard"]
    score: float
    cb_spread: list[tuple[float, float]] = Field(
        default_factory=list, description="sampled cue-ball resting spots (Monte Carlo)"
    )
    next_shot: str | None = Field(default=None, description="best follow-up, human readable")
    outcome: Outcome
    trajectory: Trajectory
    explanation: str = ""
    explanation_source: Literal["claude", "template"] = "template"
    notes: list[str] = Field(default_factory=list)


class ShotCall(BaseModel):
    """A player's own call, for training: this ball into this pocket (pocket "" = play safe)."""

    target: int = Field(ge=0, le=15)
    pocket: str = ""


class ShotRequest(BaseModel):
    table: TableState
    skill: SkillLevel = SkillLevel.intermediate
    max_shots: int = Field(default=4, ge=1, le=8)
    explain: bool = True
    call: ShotCall | None = Field(default=None, description="training: also evaluate the player's own call")


class CallVerdict(BaseModel):
    shot: Shot | None = Field(description="best way to play the player's call (None if it can't work)")
    rank: int | None = Field(description="where it would rank among the engine's options (1 = the best)")
    legal: bool
    message: str


class ShotResponse(BaseModel):
    shots: list[Shot]
    legal_targets: list[int]
    message: str | None = None
    elapsed_ms: int
    verdict: CallVerdict | None = None
