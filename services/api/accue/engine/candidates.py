"""Enumerate geometrically plausible shots: target ball x pocket x {direct, bank, kick, combo}.

These are cheap mirror-law/ghost-ball proposals. Physics (pooltool) later refines the aim
and decides whether a candidate actually works."""

from __future__ import annotations

import math
from dataclasses import dataclass

from accue.engine import geometry as g
from accue.engine.geometry import R
from accue.physics.sim import Layout, pocket_centers
from accue.schemas import ShotType, ball_label

MAX_CUT_DEG = 80.0
SIDE_POCKETS = {"lc", "rc"}
BANK_PRIOR = 0.55  # banks are inherently less reliable than direct pots


@dataclass(slots=True)
class Candidate:
    type: ShotType
    target: int
    pocket: str
    aim_point: tuple[float, float]  # where the object ball should travel first
    ghost: tuple[float, float]
    cut_deg: float
    phi0: float  # ghost-ball aim heading for the cue stick, degrees
    prior: float  # geometric ease, 0..1, used to prioritise search
    bank_point: tuple[float, float] | None = None
    elevation_deg: float = 0.0
    notes: tuple[str, ...] = ()
    via: int | None = None  # combo: the ball the cue ball hits first
    kick_points: tuple[tuple[float, float], ...] = ()  # kick: where the cue ball meets the rails

    @property
    def first_contact(self) -> int:
        return self.via if self.via is not None else self.target


def _side_pocket_ok(pocket: str, travel: g.Vec) -> bool:
    """Side pockets reject shallow approach angles (ball rattles the jaw)."""
    if pocket not in SIDE_POCKETS:
        return True
    normal = (-1.0, 0.0) if pocket == "lc" else (1.0, 0.0)
    return g.angle_between_deg(travel, normal) <= 62.0


def _required_elevation(cue: g.Vec, phi: float, others: list[g.Vec], width: float, length: float) -> tuple[float, str | None]:
    """Cue elevation needed to clear balls (or the rail) directly behind the cue ball."""
    d = (math.cos(math.radians(phi)), math.sin(math.radians(phi)))
    back = g.sub(cue, g.scale(d, 0.4))
    worst = 0.0
    note = None
    for o in others:
        along = g.dot(g.sub(cue, o), d)  # positive when o is behind the cue ball
        if along <= R or g.point_segment_distance(o, cue, back) > R + 0.008:
            continue
        # shaft must pass over a ball of height 2R at horizontal distance `along`
        need = math.degrees(math.atan2(R + 0.012, along - R))
        if need > worst:
            worst, note = need, "cue elevated to clear a ball behind the cue ball"
    # distance to the cushion directly behind the cue ball
    dist_rail = math.inf
    if d[0] > 1e-6:
        dist_rail = min(dist_rail, (cue[0] - R) / d[0])
    if d[0] < -1e-6:
        dist_rail = min(dist_rail, (width - R - cue[0]) / -d[0])
    if d[1] > 1e-6:
        dist_rail = min(dist_rail, (cue[1] - R) / d[1])
    if d[1] < -1e-6:
        dist_rail = min(dist_rail, (length - R - cue[1]) / -d[1])
    if dist_rail < 0.03 and worst < 8.0:
        worst, note = 8.0, "cue ball is near the rail: shoot slightly down over the cushion"
    return round(worst, 1), note


def generate(layout: Layout, targets: list[int], width: float, length: float, size: str) -> list[Candidate]:
    cue = layout[0]
    pockets = pocket_centers(size)
    cushions = g.cushions(width, length)
    out: list[Candidate] = []

    for t in targets:
        obj = layout[t]
        others_all = [p for i, p in layout.items() if i not in (0, t)]
        for pid, pc in pockets.items():
            # ---------- direct
            ghost = g.ghost_ball(obj, pc)
            on_table = R <= ghost[0] <= width - R and R <= ghost[1] <= length - R
            cut = g.cut_angle_deg(cue, obj, pc)
            if (
                on_table
                and cut <= MAX_CUT_DEG
                and _side_pocket_ok(pid, g.sub(pc, obj))
                and g.path_clear(cue, ghost, others_all)
                and g.path_clear(obj, pc, others_all)
            ):
                prior = g.shot_ease(cue, obj, pc, others_all, max_cut=MAX_CUT_DEG)
                phi0 = g.heading_deg(g.sub(ghost, cue))
                elev, note = _required_elevation(cue, phi0, others_all + [obj], width, length)
                out.append(
                    Candidate(
                        type=ShotType.direct,
                        target=t,
                        pocket=pid,
                        aim_point=pc,
                        ghost=ghost,
                        cut_deg=cut,
                        phi0=phi0,
                        prior=max(prior, 0.02),
                        elevation_deg=elev,
                        notes=(note,) if note else (),
                    )
                )

            # ---------- one-rail bank
            for c in cushions:
                if pid in c.pockets_on_rail:
                    continue
                bp = g.bank_point(obj, pc, c)
                if bp is None:
                    continue
                along = bp[1] if c.axis == "x" else bp[0]
                limit = length if c.axis == "x" else width
                if along < 0.12 or along > limit - 0.12:
                    continue  # too close to a corner pocket jaw
                if any(g.norm(g.sub(bp, p)) < 0.15 for p in pockets.values()):
                    continue
                ghost = g.ghost_ball(obj, bp)
                if not (R <= ghost[0] <= width - R and R <= ghost[1] <= length - R):
                    continue
                cut = g.cut_angle_deg(cue, obj, bp)
                if cut > 60.0:
                    continue
                if not (
                    g.path_clear(cue, ghost, others_all)
                    and g.path_clear(obj, bp, others_all)
                    and g.path_clear(bp, pc, others_all + [cue])
                    and _side_pocket_ok(pid, g.sub(pc, bp))
                ):
                    continue
                travel = g.norm(g.sub(bp, obj)) + g.norm(g.sub(pc, bp))
                prior = BANK_PRIOR * math.cos(math.radians(cut)) ** 1.5 / (1 + (travel / 1.6) ** 2)
                phi0 = g.heading_deg(g.sub(ghost, cue))
                elev, note = _required_elevation(cue, phi0, others_all + [obj], width, length)
                out.append(
                    Candidate(
                        type=ShotType.bank,
                        target=t,
                        pocket=pid,
                        aim_point=bp,
                        ghost=ghost,
                        cut_deg=cut,
                        phi0=phi0,
                        prior=max(prior, 0.01),
                        bank_point=bp,
                        elevation_deg=elev,
                        notes=(f"bank off the {c.name} cushion",) + ((note,) if note else ()),
                    )
                )

    out.sort(key=lambda c: c.prior, reverse=True)
    return out


# ------------------------------------------------------------------ kicks & combos
KICK_PRIOR = 0.35
COMBO_PRIOR = 0.4


def _point_on_cushion(p: g.Vec, c: g.Cushion, width: float, length: float, pockets: dict) -> bool:
    along = p[1] if c.axis == "x" else p[0]
    limit = length if c.axis == "x" else width
    if not (0.08 < along < limit - 0.08):
        return False
    return all(g.norm(g.sub(p, q)) > 0.11 for q in pockets.values())


def _cushion_hit(a: g.Vec, b_mirror: g.Vec, c: g.Cushion) -> g.Vec | None:
    """Where the straight line a -> (mirrored point) crosses cushion line c."""
    d = g.sub(b_mirror, a)
    if c.axis == "x":
        if abs(d[0]) < 1e-9:
            return None
        t = (c.value - a[0]) / d[0]
    else:
        if abs(d[1]) < 1e-9:
            return None
        t = (c.value - a[1]) / d[1]
    if not 0 < t < 1:
        return None
    return g.add(a, g.scale(d, t))


def generate_kicks(layout: Layout, targets: list[int], width: float, length: float, size: str, two_rail: bool = True) -> list[Candidate]:
    """Cue ball off one (or two) cushions into the ghost-ball spot: the shots for when
    every direct line to a legal ball is blocked."""
    cue = layout[0]
    pockets = pocket_centers(size)
    cushions = g.cushions(width, length)
    out: list[Candidate] = []
    for t in targets:
        obj = layout[t]
        others_all = [p for i, p in layout.items() if i not in (0, t)]
        for pid, pc in pockets.items():
            ghost = g.ghost_ball(obj, pc)
            if not (R <= ghost[0] <= width - R and R <= ghost[1] <= length - R):
                continue
            if not g.path_clear(obj, pc, others_all) or not _side_pocket_ok(pid, g.sub(pc, obj)):
                continue
            routes: list[tuple[g.Cushion, ...]] = [(c,) for c in cushions]
            if two_rail:
                routes += [(c1, c2) for c1 in cushions for c2 in cushions if c1.name != c2.name]
            for route in routes:
                # mirror the ghost back through the rails in reverse order, aim at the image
                m = ghost
                for c in reversed(route):
                    m = g.mirror(m, c)
                pts: list[g.Vec] = []
                start = cue
                ok = True
                target_img = m
                for k, c in enumerate(route):
                    hit = _cushion_hit(start, target_img, c)
                    if hit is None or not _point_on_cushion(hit, c, width, length, pockets):
                        ok = False
                        break
                    pts.append(hit)
                    # unfold: the rest of the path continues toward the ghost mirrored through the remaining rails
                    rest = ghost
                    for c2 in reversed(route[k + 1 :]):
                        rest = g.mirror(rest, c2)
                    start, target_img = hit, rest
                if not ok:
                    continue
                legs = [cue, *pts, ghost]
                if not all(g.path_clear(a, b, others_all + [obj] if b != ghost else others_all) for a, b in zip(legs, legs[1:])):
                    continue
                arrive = g.sub(ghost, pts[-1])
                cut = g.angle_between_deg(arrive, g.sub(pc, obj))
                if cut > 65:
                    continue
                travel = sum(g.norm(g.sub(b, a)) for a, b in zip(legs, legs[1:]))
                prior = KICK_PRIOR / len(route) * math.cos(math.radians(cut)) ** 1.5 / (1 + (travel / 2.2) ** 2)
                phi0 = g.heading_deg(g.sub(pts[0], cue))
                names = " then ".join(c.name for c in route)
                out.append(Candidate(
                    type=ShotType.kick, target=t, pocket=pid, aim_point=pc, ghost=ghost, cut_deg=cut,
                    phi0=phi0, prior=max(prior, 0.005), kick_points=tuple(pts),
                    notes=(f"kick off the {names} cushion" + ("s" if len(route) > 1 else ""),),
                ))
    out.sort(key=lambda c: c.prior, reverse=True)
    return out


def generate_combos(layout: Layout, firsts: list[int], called: list[int], width: float, length: float, size: str) -> list[Candidate]:
    """Cue ball -> ball A -> ball B into a pocket (A must be a legal first contact)."""
    cue = layout[0]
    pockets = pocket_centers(size)
    out: list[Candidate] = []
    for a in firsts:
        A = layout[a]
        for b in called:
            if b == a or b == 8:
                continue
            B = layout[b]
            if g.norm(g.sub(A, B)) > 1.0:
                continue
            others = [p for i, p in layout.items() if i not in (0, a, b)]
            for pid, pc in pockets.items():
                gB = g.ghost_ball(B, pc)
                gA = g.ghost_ball(A, gB)
                if not (R <= gA[0] <= width - R and R <= gA[1] <= length - R):
                    continue
                cut_b = g.angle_between_deg(g.sub(gB, A), g.sub(pc, B))
                cut_a = g.cut_angle_deg(cue, A, gB)
                if cut_a > 55 or cut_b > 45 or not _side_pocket_ok(pid, g.sub(pc, B)):
                    continue
                if not (g.path_clear(cue, gA, others + [B]) and g.path_clear(A, gB, others) and g.path_clear(B, pc, others + [A])):
                    continue
                d = g.norm(g.sub(gA, cue)) + g.norm(g.sub(gB, A)) + g.norm(g.sub(pc, B))
                prior = COMBO_PRIOR * math.cos(math.radians(cut_a)) ** 1.5 * math.cos(math.radians(cut_b)) ** 2 / (1 + (d / 1.8) ** 2)
                out.append(Candidate(
                    type=ShotType.combo, target=b, pocket=pid, aim_point=pc, ghost=gA, cut_deg=cut_a,
                    phi0=g.heading_deg(g.sub(gA, cue)), prior=max(prior, 0.005), via=a,
                    notes=(f"combination: play the {ball_label(a)} into the {ball_label(b)}",),
                ))
    out.sort(key=lambda c: c.prior, reverse=True)
    return out


def generate_two_rail_banks(layout: Layout, targets: list[int], width: float, length: float, size: str) -> list[Candidate]:
    """Object ball off two cushions into the pocket (mirror the pocket twice). Rarely the
    best shot, but sometimes the only pot left: exactly the kind of shot people don't see."""
    cue = layout[0]
    pockets = pocket_centers(size)
    cushions = g.cushions(width, length)
    out: list[Candidate] = []
    for t in targets:
        obj = layout[t]
        others = [p for i, p in layout.items() if i not in (0, t)]
        for pid, pc in pockets.items():
            for c1 in cushions:
                for c2 in cushions:
                    if c1.name == c2.name or pid in c2.pockets_on_rail:
                        continue
                    m = g.mirror(g.mirror(pc, c2), c1)
                    h1 = _cushion_hit(obj, m, c1)
                    if h1 is None or not _point_on_cushion(h1, c1, width, length, pockets):
                        continue
                    h2 = _cushion_hit(h1, g.mirror(pc, c2), c2)
                    if h2 is None or not _point_on_cushion(h2, c2, width, length, pockets):
                        continue
                    ghost = g.ghost_ball(obj, h1)
                    if not (R <= ghost[0] <= width - R and R <= ghost[1] <= length - R):
                        continue
                    cut = g.cut_angle_deg(cue, obj, h1)
                    if cut > 50:
                        continue
                    legs = [(cue, ghost, others), (obj, h1, others), (h1, h2, others + [cue]), (h2, pc, others + [cue])]
                    if not all(g.path_clear(a, b, o) for a, b, o in legs) or not _side_pocket_ok(pid, g.sub(pc, h2)):
                        continue
                    travel = g.norm(g.sub(h1, obj)) + g.norm(g.sub(h2, h1)) + g.norm(g.sub(pc, h2))
                    prior = 0.25 * BANK_PRIOR * math.cos(math.radians(cut)) ** 1.5 / (1 + (travel / 2.0) ** 2)
                    out.append(Candidate(
                        type=ShotType.bank, target=t, pocket=pid, aim_point=h1, ghost=ghost, cut_deg=cut,
                        phi0=g.heading_deg(g.sub(ghost, cue)), prior=max(prior, 0.003), bank_point=h1,
                        notes=(f"two-rail bank: off the {c1.name} then {c2.name} cushion",),
                    ))
    out.sort(key=lambda c: c.prior, reverse=True)
    return out


def generate_kisses(layout: Layout, targets: list[int], width: float, length: float, size: str) -> list[Candidate]:
    """Kiss (carom) shots: the called ball glances off another ball and deflects into the
    pocket. A sliding object ball leaves a collision along the tangent line (90 degree
    rule), so the contact point on the kissing ball is where that tangent points at the pocket."""
    cue = layout[0]
    pockets = pocket_centers(size)
    out: list[Candidate] = []
    for t in targets:
        T = layout[t]
        for k, K in layout.items():
            if k in (0, t) or g.norm(g.sub(K, T)) > 0.9:
                continue
            others = [p for i, p in layout.items() if i not in (0, t, k)]
            for pid, pc in pockets.items():
                for sign in (1.0, -1.0):
                    # solve for contact centre P (T's centre at impact): n = (K - P)/2R must be
                    # perpendicular to the outgoing direction P -> pocket
                    u = g.unit(g.sub(pc, K))
                    P = K
                    for _ in range(3):
                        n = (-u[1] * sign, u[0] * sign)
                        P = g.sub(K, g.scale(n, 2 * R))
                        u = g.unit(g.sub(pc, P))
                    n = g.unit(g.sub(K, P))
                    d_in = g.unit(g.sub(P, T))
                    along = g.dot(d_in, n)
                    if along < 0.15 or along > 0.75:  # must actually hit K, but glance (not stop dead)
                        continue
                    v_out = g.sub(d_in, g.scale(n, along))
                    if g.dot(g.unit(v_out), u) < 0.97:
                        continue
                    ghost = g.ghost_ball(T, P)
                    if not (R <= ghost[0] <= width - R and R <= ghost[1] <= length - R):
                        continue
                    cut = g.cut_angle_deg(cue, T, P)
                    if cut > 50 or not _side_pocket_ok(pid, g.sub(pc, P)):
                        continue
                    if not (g.path_clear(cue, ghost, others + [K]) and g.path_clear(T, P, others)
                            and g.path_clear(P, pc, others + [cue])):
                        continue
                    travel = g.norm(g.sub(P, T)) + g.norm(g.sub(pc, P))
                    prior = 0.3 * math.cos(math.radians(cut)) ** 1.5 * (1 - abs(along - 0.4)) / (1 + (travel / 1.6) ** 2)
                    out.append(Candidate(
                        type=ShotType.kiss, target=t, pocket=pid, aim_point=P, ghost=ghost, cut_deg=cut,
                        phi0=g.heading_deg(g.sub(ghost, cue)), prior=max(prior, 0.003),
                        notes=(f"kiss shot: the {ball_label(t)} glances off the {ball_label(k)}",),
                    ))
    out.sort(key=lambda c: c.prior, reverse=True)
    return out
