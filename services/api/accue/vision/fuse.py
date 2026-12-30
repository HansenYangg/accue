"""Combine several images of the same position into one, or explain why they disagree."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from accue.schemas import BALL_RADIUS

R = BALL_RADIUS
MATCH_TOL = 0.035  # m: same ball seen in two photos must agree within ~1.2 ball radii


@dataclass(slots=True)
class Obs:
    id: int
    x: float
    y: float
    sigma: float  # m
    confidence: float
    colour: str | None = None


@dataclass(slots=True)
class FuseResult:
    balls: list[Obs]
    conflict_images: list[int]
    conflict_balls: list[int]
    rotated: list[bool]  # per image: was it rotated 180 degrees to align with the reference
    missing: dict[int, list[int]]  # ball id -> image indices where it wasn't seen


def _rot180(o: Obs, w: float, l: float) -> Obs:
    return Obs(o.id, w - o.x, l - o.y, o.sigma, o.confidence, o.colour)


def _residuals(ref: dict[int, Obs], obs: dict[int, Obs]) -> list[tuple[int, float]]:
    return [(i, math.hypot(ref[i].x - o.x, ref[i].y - o.y)) for i, o in obs.items() if i in ref]


def _position_match_cost(ref: list[Obs], obs: list[Obs]) -> float:
    """Identity-free alignment score (median nearest-neighbour distance)."""
    if not ref or not obs:
        return math.inf
    A = np.array([(o.x, o.y) for o in ref])
    B = np.array([(o.x, o.y) for o in obs])
    D = np.linalg.norm(A[:, None] - B[None], axis=2)
    r, c = linear_sum_assignment(D)
    return float(np.median(D[r, c]))


def fuse(per_image: list[list[Obs]], width: float, length: float) -> FuseResult:
    ref_idx = max(range(len(per_image)), key=lambda i: (len(per_image[i]), sum(o.confidence for o in per_image[i])))
    ref = {o.id: o for o in per_image[ref_idx]}
    aligned: list[dict[int, Obs]] = []
    rotated: list[bool] = []
    conflict_images: set[int] = set()
    conflict_balls: set[int] = set()

    for k, obs_list in enumerate(per_image):
        if k == ref_idx:
            aligned.append(ref)
            rotated.append(False)
            continue
        plain = {o.id: o for o in obs_list}
        flipped = {o.id: _rot180(o, width, length) for o in obs_list}
        res_p = _residuals(ref, plain)
        res_f = _residuals(ref, flipped)
        if len(res_p) >= 2:
            use_flip = np.median([d for _, d in res_f]) < np.median([d for _, d in res_p])
        else:
            use_flip = _position_match_cost(list(ref.values()), list(flipped.values())) < _position_match_cost(
                list(ref.values()), list(plain.values())
            )
        cur = flipped if use_flip else plain
        rotated.append(bool(use_flip))
        aligned.append(cur)

        bad = [i for i, d in _residuals(ref, cur) if d > max(MATCH_TOL, 3 * math.hypot(ref[i].sigma, cur[i].sigma))]
        only_here = set(cur) - set(ref)
        only_ref = set(ref) - set(cur)
        if bad or len(only_here) + len(only_ref) >= 3:
            conflict_images.update({ref_idx, k})
            conflict_balls.update(bad)
            if len(only_here) + len(only_ref) >= 3:
                conflict_balls.update(only_here | only_ref)

    missing: dict[int, list[int]] = {}
    all_ids = set().union(*[set(a) for a in aligned])
    fused: list[Obs] = []
    for i in sorted(all_ids):
        seen = [a[i] for a in aligned if i in a]
        missing_in = [k for k, a in enumerate(aligned) if i not in a]
        if missing_in:
            missing[i] = missing_in
        wts = np.array([o.confidence / max(o.sigma, 1e-3) ** 2 for o in seen])
        x = float(np.sum(wts * [o.x for o in seen]) / wts.sum())
        y = float(np.sum(wts * [o.y for o in seen]) / wts.sum())
        sigma = float(1 / math.sqrt(np.sum([1 / max(o.sigma, 1e-3) ** 2 for o in seen])))
        conf = float(1 - np.prod([1 - o.confidence for o in seen]))
        colour = max(seen, key=lambda o: o.confidence).colour
        fused.append(Obs(i, x, y, sigma, min(conf, 0.999), colour))
    return FuseResult(fused, sorted(conflict_images), sorted(conflict_balls), rotated, missing)


def separate_overlaps(balls: list[Obs], width: float, length: float, iters: int = 20) -> list[Obs]:
    """Push apart pairs closer than 2R (detection noise) so the layout is physically valid.
    Balls within a few mm of touching are snapped to exactly touching (a frozen pair)."""
    pts = np.array([(b.x, b.y) for b in balls], np.float64)
    for _ in range(iters):
        moved = False
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = pts[j] - pts[i]
                dist = float(np.hypot(*d))
                if dist < 2 * R + 1e-4:
                    u = d / dist if dist > 1e-9 else np.array([1.0, 0.0])
                    push = (2 * R + 2e-4 - dist) / 2
                    pts[i] -= u * push
                    pts[j] += u * push
                    moved = True
        pts[:, 0] = np.clip(pts[:, 0], R, width - R)
        pts[:, 1] = np.clip(pts[:, 1], R, length - R)
        if not moved:
            break
    return [Obs(b.id, float(p[0]), float(p[1]), b.sigma, b.confidence, b.colour) for b, p in zip(balls, pts)]
