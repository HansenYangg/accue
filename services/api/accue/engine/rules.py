"""Game rules. Only 8-ball for the MVP, behind a small interface so 9-ball etc. can be
added without touching the search code."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from accue.physics.sim import SimResult
from accue.schemas import Outcome, PlayerGroup, ball_label

SOLIDS = frozenset(range(1, 8))
STRIPES = frozenset(range(9, 16))
EIGHT = 8


@dataclass(slots=True)
class ShotContext:
    """What the shooter is allowed / trying to do on this shot."""

    on_table: frozenset[int]
    player_group: PlayerGroup


class RuleSet(Protocol):
    name: str

    def legal_targets(self, ctx: ShotContext) -> list[int]: ...

    def judge(self, ctx: ShotContext, target: int, pocket: str, sim: SimResult) -> Outcome: ...

    def group_after(self, ctx: ShotContext, potted_target: int) -> PlayerGroup: ...


def group_balls(group: PlayerGroup) -> frozenset[int]:
    if group == PlayerGroup.solids:
        return SOLIDS
    if group == PlayerGroup.stripes:
        return STRIPES
    return SOLIDS | STRIPES


class EightBall:
    """WPA-style 8-ball, called pocket. Simplifications for the MVP: no break shots,
    no ball-in-hand placement suggestions, open table means any non-8 ball is legal."""

    name = "8-ball"

    def legal_targets(self, ctx: ShotContext) -> list[int]:
        balls = ctx.on_table - {0}
        own = group_balls(ctx.player_group) & balls
        if ctx.player_group == PlayerGroup.open:
            return sorted(own) if own else ([EIGHT] if EIGHT in balls else [])
        if own:
            return sorted(own)
        return [EIGHT] if EIGHT in balls else []

    def group_after(self, ctx: ShotContext, potted_target: int) -> PlayerGroup:
        if ctx.player_group != PlayerGroup.open:
            return ctx.player_group
        if potted_target in SOLIDS:
            return PlayerGroup.solids
        if potted_target in STRIPES:
            return PlayerGroup.stripes
        return PlayerGroup.open

    def judge(self, ctx: ShotContext, target: int, pocket: str, sim: SimResult) -> Outcome:
        legal = set(self.legal_targets(ctx))
        scratch = 0 in sim.potted
        foul: str | None = None
        if sim.first_contact is None:
            foul = "no ball contacted"
        elif sim.first_contact not in legal:
            foul = f"hit the {ball_label(sim.first_contact)} first"
        elif scratch:
            foul = "scratch"
        elif not sim.potted and not sim.cushion_after_contact:
            foul = "no rail after contact"

        target_potted = sim.potted.get(target) == pocket
        game_result = "continue"
        if EIGHT in sim.potted:
            shooting_eight = target == EIGHT
            if shooting_eight and target_potted and foul is None:
                game_result = "win"
            else:
                game_result = "loss"

        return Outcome(
            potted=sorted(sim.potted),
            target_potted=target_potted and foul is None and game_result != "loss",
            first_contact=sim.first_contact,
            cue_final=sim.final.get(0),
            scratch=scratch,
            foul=foul,
            game_result=game_result,
        )


RULES: dict[str, RuleSet] = {"8-ball": EightBall()}
