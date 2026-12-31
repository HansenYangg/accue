"""Safety search: when no pot is good enough, find the stroke that hits a legal ball,
draws no foul, and leaves the opponent the hardest possible next shot.

Strokes are sampled over contact thickness (full ball to a feather), speed and spin, plus
one-rail kick safeties; each is simulated, judged for fouls, and scored by the opponent's
best next shot from where the balls actually stop. The best few get a Monte Carlo pass."""

from __future__ import annotations

import math

import numpy as np

from accue.engine import geometry as g
from accue.engine.geometry import R
from accue.engine.rules import EightBall, ShotContext
from accue.physics.sim import Layout, pocket_centers, simulate_shot
from accue.schemas import PlayerGroup, SkillLevel

RULES = EightBall()
THICKNESS = (-0.9, -0.75, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.75, 0.9)  # lateral contact offset / 2R
SAFETY_SPEEDS = (0.65, 1.0, 1.45, 2.1, 3.0)
SAFETY_TIPS = ((0.0, 0.0), (0.0, -0.35), (0.0, 0.3))
MC_SAMPLES = 24
NOISE = {
    SkillLevel.beginner: (0.50, 0.10, 0.07),
    SkillLevel.intermediate: (0.22, 0.06, 0.045),
    SkillLevel.advanced: (0.14, 0.035, 0.025),
}


def opponent_group(group: PlayerGroup, potted_any: bool) -> PlayerGroup:
    if group == PlayerGroup.solids:
        return PlayerGroup.stripes
    if group == PlayerGroup.stripes:
        return PlayerGroup.solids
    return PlayerGroup.open


def opponent_ease(final: Layout, opp: PlayerGroup, size: str) -> float:
    """How good is the opponent's best direct pot from the leave (0 = nothing, 1 = hanger).
    Having no clear shot at all is the ideal safety; ball-in-hand (we scratched) is the worst."""
    cue = final.get(0)
    if cue is None:
        return 1.0
    ctx = ShotContext(on_table=frozenset(final), player_group=opp)
    targets = RULES.legal_targets(ctx)
    if not targets:
        return 0.0
    pockets = pocket_centers(size)
    best = 0.0
    second = 0.0
    for t in targets:
        others = [p for i, p in final.items() if i not in (0, t)]
        e = max(g.shot_ease(cue, final[t], pc, others) for pc in pockets.values())
        if e > best:
            best, second = e, best
        elif e > second:
            second = e
        # even with no pot, an easy *hit* on a legal ball lets them play safe back
    hittable = any(g.path_clear(cue, final[t], [p for i, p in final.items() if i not in (0, t)]) for t in targets)
    return max(0.0, min(1.0, best + 0.25 * second + (0.0 if hittable else -0.05)))


def _aims(cue: g.Vec, obj: g.Vec, others: list[g.Vec], width: float, length: float) -> list[tuple[float, str, float]]:
    """Cue-stick headings (heading, route, thickness) for thin-to-full contacts on `obj`,
    direct and off one rail."""
    out: list[tuple[float, str, float]] = []
    d = g.norm(g.sub(obj, cue))
    base = g.heading_deg(g.sub(obj, cue))
    if d > 2 * R and g.path_clear(cue, obj, others, clearance=2 * R):
        for f in THICKNESS:
            off = max(-0.999, min(0.999, f * 2 * R / d))
            out.append((base + math.degrees(math.asin(off)), "direct", f))
    for c in g.cushions(width, length):  # one-rail kick at the ball's centre (and a touch either side)
        m = g.mirror(obj, c)
        dd = g.sub(m, cue)
        if c.axis == "x":
            if abs(dd[0]) < 1e-9:
                continue
            t = (c.value - cue[0]) / dd[0]
        else:
            if abs(dd[1]) < 1e-9:
                continue
            t = (c.value - cue[1]) / dd[1]
        if not 0 < t < 1:
            continue
        hit = g.add(cue, g.scale(dd, t))
        if not (g.path_clear(cue, hit, others + [obj]) and g.path_clear(hit, obj, others)):
            continue
        h = g.heading_deg(dd)
        for k in (-0.4, 0.0, 0.4):
            out.append((h + k, f"kick:{c.name}", 0.5))
    return out


def safety_job(layout: Layout, size: str, target: int, on_table: list[int], group: str, v0: float,
               width: float, length: float) -> list[dict]:
    ctx = ShotContext(on_table=frozenset(on_table), player_group=PlayerGroup(group))
    opp = opponent_group(ctx.player_group, False)
    cue, obj = layout[0], layout[target]
    others = [p for i, p in layout.items() if i not in (0, target)]
    out = []
    legal = RULES.legal_targets(ctx)

    def stroke(phi: float, route: str, thick: float, a: float, b: float) -> dict | None:
        sim = simulate_shot(layout, size, phi, v0, a, b)
        o = RULES.judge(ctx, target, "", sim)
        if o.foul or o.game_result == "loss" or sim.first_contact not in legal:
            return None
        if any(p != 0 and p in legal for p in sim.potted):
            return None  # that's a pot, the pot search covers it
        return {"phi": phi, "v0": v0, "a": a, "b": b, "theta": 0.0, "target": target, "route": route,
                "thick": thick, "ease": opponent_ease(sim.final, opp, size), "cue_final": sim.final.get(0)}

    # coarse to fine: every aim with a centre-ball hit, then spin on the most promising aims. When
    # centre ball barely works (hidden balls: kicks that need spin), spin is tried on every aim.
    aims = _aims(cue, obj, others, width, length)
    centre = [(v, aim) for aim in aims if (v := stroke(*aim, 0.0, 0.0))]
    out.extend(v for v, _ in centre)
    centre.sort(key=lambda va: va[0]["ease"] + 0.2 * abs(va[0]["thick"]))
    spin_aims = [aim for _, aim in centre[:3]] if len(centre) >= 3 else aims
    for aim in spin_aims:
        for a, b in SAFETY_TIPS[1:]:
            if (v := stroke(*aim, a, b)):
                out.append(v)
    out.sort(key=lambda v: v["ease"] + 0.2 * abs(v["thick"]))  # thin hits are fragile
    return out[:4]


def safety_mc_job(layout: Layout, size: str, variant: dict, on_table: list[int], group: str, skill: str, seed: int) -> dict:
    ctx = ShotContext(on_table=frozenset(on_table), player_group=PlayerGroup(group))
    opp = opponent_group(ctx.player_group, False)
    s_phi, s_v, s_tip = NOISE[SkillLevel(skill)]
    rng = np.random.default_rng(seed)
    fouls = 0
    eases = []
    spread = []
    for _ in range(MC_SAMPLES):
        phi = variant["phi"] + rng.normal(0, s_phi)
        v0 = max(0.3, variant["v0"] * (1 + rng.normal(0, s_v)))
        a = variant["a"] + rng.normal(0, s_tip)
        b = variant["b"] + rng.normal(0, s_tip)
        sim = simulate_shot(layout, size, phi, v0, a, b)
        o = RULES.judge(ctx, variant["target"], "", sim)
        if o.foul or o.game_result == "loss":
            fouls += 1
            eases.append(1.0)  # a foul gives ball in hand
        else:
            eases.append(opponent_ease(sim.final, opp, size))
        if o.cue_final is not None:
            spread.append((round(o.cue_final[0], 4), round(o.cue_final[1], 4)))
    return {**variant, "foul_rate": fouls / MC_SAMPLES, "mean_ease": float(np.mean(eases)), "spread": spread}


def safety_score(foul_rate: float, mean_ease: float) -> float:
    """Comparable with pot scores (planner): a lock-tight safety ~ a 55-60% pot with no leave."""
    return 0.6 * (1 - mean_ease) * (1 - foul_rate) - 0.3 * foul_rate
