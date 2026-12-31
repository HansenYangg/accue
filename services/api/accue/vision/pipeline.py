"""images -> table reconstruction (per-image results, fused layout, conflicts, warnings)."""

from __future__ import annotations

import logging
import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from accue.physics.sim import pocket_centers, pocket_radii
from accue.schemas import BALL_RADIUS, TABLE_DIMENSIONS, Ball, BallFlag, PlayerGroup, TableSize, TableSpec, Warning_
from accue.vision import balls as balls_mod
from accue.vision import claude_vision, identify
from accue.vision.errors import VisionError
from accue.vision.fuse import _rot180, Obs, fuse, separate_overlaps
from accue.vision.ingest import LoadedImage, load
from accue.vision.table import ImageGeometry, cloth_region, fit_cloth, fit_geometry, outer_quad, outer_quad_from_play, to_lab

log = logging.getLogger("accue.vision")
R = BALL_RADIUS
MAX_IMAGES = 6
MAX_FILE_BYTES = 15 * 2**20
LOW_CONFIDENCE = 0.6
MIN_IDENTITY_CONF = 0.0  # 0.03 trimmed phantoms but lost real balls (eval 2026-12-30): a missed ball is worse


class ImageBall(BaseModel):
    id: int
    x: float
    y: float
    confidence: float
    u: float = Field(description="ball centre in original image px")
    v: float
    r: float = Field(description="apparent radius in original image px")


class ImageResult(BaseModel):
    index: int
    ok: bool
    error_code: str | None = None
    error: str | None = None
    width: int = 0
    height: int = 0
    mode: Literal["photo", "screenshot"] = "photo"
    tilt_deg: float = 0.0
    play_corners: list[tuple[float, float]] = Field(default_factory=list, description="original px")
    balls: list[ImageBall] = Field(default_factory=list)
    rotated_180: bool = False


class DraftTable(BaseModel):
    """Like TableState but may be incomplete (e.g. no cue ball found): the user fixes it."""

    spec: TableSpec
    balls: list[Ball]
    player_group: PlayerGroup = PlayerGroup.open
    warnings: list[Warning_] = Field(default_factory=list)


class Conflict(BaseModel):
    images: list[int]
    balls: list[int]
    message: str


class ReconstructResponse(BaseModel):
    table: DraftTable | None
    images: list[ImageResult]
    conflict: Conflict | None = None
    size_confidence: float = 0.0


def _choose_size(ratio: float, assumed: TableSize) -> TableSize:
    true_w = TABLE_DIMENSIONS[assumed][0] / ratio
    return min(TableSize, key=lambda s: abs(TABLE_DIMENSIONS[s][0] - true_w))


def _locate_table(img: LoadedImage):
    lab = to_lab(img.bgr)
    cloth = fit_cloth(img.bgr, lab)
    try:
        return outer_quad(cloth_region(lab, cloth, img.index), img.index), cloth
    except VisionError as e:
        if e.code in ("no_table", "table_not_rectangular"):
            verdict = claude_vision.classify(img.bgr)
            if verdict is not None and not verdict["is_pool_table"]:
                raise VisionError(
                    "not_pool",
                    f"Image {img.index + 1} doesn't look like a pool table. {verdict['reason']}",
                    img.index,
                ) from e
            if verdict is not None and not verdict["whole_table_visible"]:
                raise VisionError(
                    "table_cut_off",
                    f"Part of the table is out of frame in image {img.index + 1}. Step back so all six pockets are visible.",
                    img.index,
                ) from e
        raise


def _upside_down(geo: ImageGeometry) -> bool:
    """True if, in this image, the table's +x points up the image and +y points left: the layout
    would appear rotated 180 degrees relative to the photo."""
    w, l = geo.width, geo.length
    pts = np.array([[w, l / 2], [0.0, l / 2], [w / 2, l], [w / 2, 0.0]])
    uv = balls_mod._apply(geo.H_ref2img, pts)
    down = uv[0] - uv[1]   # image direction of table +x
    right = uv[2] - uv[3]  # image direction of table +y
    return float(down[1] + right[0]) < 0


def _rectilinear(quad: np.ndarray, tol_deg: float = 6.0, tol_ratio: float = 0.9) -> bool:
    """Opposite sides about equal and corners about square: a top-down, distortion-free view."""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    for i in (0, 1):
        a, b = sides[i], sides[i + 2]
        if min(a, b) / max(a, b, 1e-9) < tol_ratio:
            return False
    for i in range(4):
        u = q[(i + 1) % 4] - q[i]
        v = q[i - 1] - q[i]
        cos = abs(float(u @ v)) / max(1e-9, np.linalg.norm(u) * np.linalg.norm(v))
        if cos > np.sin(np.radians(tol_deg)):
            return False
    return True


def _analyse(img: LoadedImage, corners: list | None = None) -> tuple[ImageResult, list[Obs], ImageGeometry, float]:
    if corners is not None:
        # the user placed the playing-surface corners: trust them over our outline fit
        lab = to_lab(img.bgr)
        cloth = fit_cloth(img.bgr, lab)
        play = np.asarray(corners, np.float64).reshape(4, 2) * img.scale
        quad = outer_quad_from_play(play, TableSize.nine)
    else:
        quad, cloth = _locate_table(img)
    manual = corners is not None
    # a flat (orthographic) view only if the file looks like a screenshot AND the table outline is
    # actually rectangular: a trapezoid means perspective (a photo, a screenshot of a photo, a 3D game)
    orthographic = img.likely_screenshot and _rectilinear(quad)
    geo = fit_geometry(img.bgr, img.index, TableSize.nine, img.focal_px, orthographic, quad=quad, cloth=cloth, refine_nose=not manual)
    dets = balls_mod.detect(img.bgr, geo, cloth)
    ratio, size_conf = balls_mod.infer_size(dets, geo)
    size = _choose_size(ratio, TableSize.nine) if size_conf > 0.25 else TableSize.nine
    if size != geo.size:
        # (outer quad from manual corners was built for 9ft; rebuild it for the inferred size)
        if manual:
            quad = outer_quad_from_play(np.asarray(corners, np.float64).reshape(4, 2) * img.scale, size)
        geo = fit_geometry(img.bgr, img.index, size, img.focal_px, orthographic, quad=quad, cloth=cloth, refine_nose=not manual)
        dets = balls_mod.detect(img.bgr, geo, cloth)

    if not dets:
        verdict = claude_vision.classify(img.bgr)
        if verdict is not None and not verdict["is_pool_table"]:
            raise VisionError("not_pool", f"Image {img.index + 1} doesn't look like a pool game. {verdict['reason']}", img.index)
        raise VisionError("no_balls", f"No balls found on the table in image {img.index + 1}.", img.index)

    M = identify.likelihoods(dets, cloth)
    # joint assignment (each standard ball at most once) measured better than type-first
    # (identify.assign_typed) on standard sets; observed colours still drive the display
    assigned = identify.assign(dets, M)
    weak = [i for i, _, conf in assigned if conf < LOW_CONFIDENCE]
    if weak:
        sheet = identify.contact_sheet(dets, weak)
        labels = claude_vision.label_crops(sheet, len(weak))
        if labels:
            M2 = identify.apply_claude_labels(M, {weak[k]: v for k, v in labels.items() if k < len(weak)})
            assigned = identify.assign(dets, M2)

    identify.likelihoods(dets, cloth)  # refresh per-detection features for the observed colours
    feats = list(identify.LAST_FEATURES)
    to_orig = 1.0 / img.scale
    obs: list[Obs] = []
    iballs: list[ImageBall] = []
    tilt = geo.tilt_deg
    w_, l_ = geo.width, geo.length
    for di, bid, conf in assigned:
        d = dets[di]
        on_rail = min(d.xy[0] - R, w_ - R - d.xy[0], d.xy[1] - R, l_ - R - d.xy[1]) < 0.004
        if (on_rail and conf < 0.05) or conf < MIN_IDENTITY_CONF:  # blobs no ball identity explains
            continue
        m_per_px = R / max(d.img_radius, 1.0)
        sigma = 0.7 * m_per_px + 0.003 * math.tan(math.radians(min(tilt, 75)))
        colour = identify.observed_colour(feats[di], bid) if di < len(feats) else None
        obs.append(Obs(bid, d.xy[0], d.xy[1], sigma, conf, colour))
        iballs.append(
            ImageBall(
                id=bid, x=round(d.xy[0], 4), y=round(d.xy[1], 4), confidence=round(conf, 3),
                u=round(d.img_uv[0] * to_orig, 1), v=round(d.img_uv[1] * to_orig, 1), r=round(d.img_radius * to_orig, 1),
            )
        )
    res = ImageResult(
        index=img.index, ok=True, width=img.original_size[0], height=img.original_size[1],
        mode="screenshot" if orthographic else "photo", tilt_deg=round(tilt, 1),
        play_corners=[(round(float(u) * to_orig, 1), round(float(v) * to_orig, 1)) for u, v in geo.play_quad],
        balls=iballs,
    )
    return res, obs, geo, size_conf


def _flags(o: Obs, w: float, l: float, size: str) -> list[BallFlag]:
    flags = []
    if o.confidence < LOW_CONFIDENCE:
        flags.append(BallFlag.low_confidence)
    if min(o.x - R, w - R - o.x, o.y - R, l - R - o.y) < 0.004:
        flags.append(BallFlag.frozen_rail)
    for pid, (px, py) in pocket_centers(size).items():
        if math.hypot(o.x - px, o.y - py) < pocket_radii(size)[pid] + R * 0.6:
            flags.append(BallFlag.in_jaws)
            break
    return flags


def reconstruct(blobs: list[bytes], corners: list | None = None) -> ReconstructResponse:
    """corners: optional per-image playing-surface corners [[u, v] x4] in original px (or None)."""
    images = [load(b, i) for i, b in enumerate(blobs)]
    corners = corners or [None] * len(images)
    results: list[ImageResult] = []
    per_obs: list[list[Obs]] = []
    geos: list[ImageGeometry] = []
    size_votes: list[tuple[TableSize, float]] = []
    errors: list[VisionError] = []
    for img in images:
        try:
            res, obs, geo, size_conf = _analyse(img, corners[img.index] if img.index < len(corners) else None)
        except VisionError as e:
            if len(images) == 1:
                raise
            errors.append(e)
            results.append(ImageResult(index=img.index, ok=False, error_code=e.code, error=e.message))
            continue
        results.append(res)
        per_obs.append(obs)
        geos.append(geo)
        size_votes.append((geo.size, size_conf))

    if not per_obs:
        raise errors[0]

    size = max(size_votes, key=lambda sv: sv[1])[0]
    if any(g.size != size for g in geos):
        # rare: images disagree on table size; positions from other sizes can't be fused
        keep = [i for i, g in enumerate(geos) if g.size == size]
        per_obs = [per_obs[i] for i in keep]
    w, l = TABLE_DIMENSIONS[size]

    # A table looks the same turned around, so the image alone leaves a 180-degree ambiguity in the
    # table frame. Pick the one that matches the photo: the rail nearest the camera at the bottom of
    # the screen and the photo's left on the left (screen down = table +x, screen right = +y).
    g0 = geos[0]
    if _upside_down(g0):
        per_obs[0] = [_rot180(o, g0.width, g0.length) for o in per_obs[0]]

    fused = fuse(per_obs, w, l)
    ok_results = [r for r in results if r.ok]
    for r, rot in zip(ok_results, fused.rotated):
        r.rotated_180 = rot
    conflict = None
    if fused.conflict_images:
        ids = ", ".join(str(b) for b in fused.conflict_balls) or "several balls"
        conflict = Conflict(
            images=[ok_results[i].index for i in fused.conflict_images if i < len(ok_results)],
            balls=fused.conflict_balls,
            message=f"These images don't seem to show the same position (ball {ids} moved). "
            "Choose the image to use, or remove the one that doesn't belong.",
        )

    balls_obs = separate_overlaps(fused.balls, w, l)
    warnings: list[Warning_] = [Warning_(code=e.code, message=e.message, image_index=e.image_index) for e in errors]
    ids = {o.id for o in balls_obs}
    if 0 not in ids:
        warnings.append(Warning_(code="no_cue_ball", message="The cue ball wasn't found. Tap the table to place it."))
    if len(balls_obs) > 16:
        balls_obs = sorted(balls_obs, key=lambda o: -o.confidence)[:16]
    for o in balls_obs:
        if o.confidence < LOW_CONFIDENCE:
            warnings.append(Warning_(code="low_confidence", message=f"Not sure about ball {o.id}; please check it.", ball_id=o.id))
    for bid, where in fused.missing.items():
        if len(per_obs) > 1:
            warnings.append(
                Warning_(code="partly_seen", message=f"Ball {bid} was only visible in some images.", ball_id=bid)
            )
    tilts = [r.tilt_deg for r in ok_results]
    if tilts and min(tilts) > 55:
        warnings.append(
            Warning_(code="low_angle", message="Photos are taken from a low angle. A higher, more top-down shot is more precise.")
        )

    lab_cloth = None
    try:
        lab_cloth = fit_cloth(images[ok_results[0].index].bgr, to_lab(images[ok_results[0].index].bgr)).hex
    except Exception:  # cosmetic only
        pass

    table = DraftTable(
        spec=TableSpec(size=size, cloth_color=lab_cloth or "#1f6fa8"),
        balls=[
            Ball(
                id=o.id, x=round(o.x, 4), y=round(o.y, 4), confidence=round(o.confidence, 3),
                sigma_mm=round(o.sigma * 1000, 1), source="detected", flags=_flags(o, w, l, size.value), colour=o.colour,
            )
            for o in sorted(balls_obs, key=lambda o: o.id)
        ],
        warnings=warnings,
    )
    return ReconstructResponse(
        table=table, images=results, conflict=conflict, size_confidence=round(max(c for _, c in size_votes), 2)
    )
