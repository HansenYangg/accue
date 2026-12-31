"""Assign ball identities (0-15) to detections.

CV features give a likelihood for every (detection, identity) pair; a Hungarian assignment
enforces "each ball at most once"; low-confidence detections can be re-checked by Claude on
a single contact sheet of crops. Positions never come from Claude, only labels."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from accue.vision.balls import Detection
from accue.vision.table import ClothModel

# Typical ball colours (sRGB) under neutral light. 1-7 solids; stripes 9-15 share them.
_REF_RGB = {
    1: (235, 185, 25),  # yellow
    2: (25, 65, 170),  # blue
    3: (205, 35, 35),  # red
    4: (90, 40, 135),  # purple
    5: (240, 115, 25),  # orange
    6: (20, 120, 65),  # green
    7: (125, 35, 35),  # maroon
}
COLOR_NAMES = {1: "yellow", 2: "blue", 3: "red", 4: "purple", 5: "orange", 6: "green", 7: "maroon"}


def _rgb_to_lab(rgb) -> np.ndarray:
    px = np.array([[rgb]], np.float32) / 255.0
    return cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[0, 0]


_REF_LAB = {k: _rgb_to_lab(v) for k, v in _REF_RGB.items()}
COLOR_SIGMA = 16.0


@dataclass(slots=True)
class Features:
    white: float  # share of the whole silhouette that is white
    ring_white: float  # share of the outer ring that is white: stripes' caps live there
    dark: float
    color_lab: np.ndarray | None
    color_probs: dict[int, float]
    core_white: float = 0.0  # share of the centre that is white: a solid's number circle
    mid_white: float = 0.0  # share of the band between centre and rim that is white (stripe caps seen face-on)


def _white(lab: np.ndarray) -> np.ndarray:
    # white = low chroma at moderate lightness; ball shading darkens the limb, so no
    # high-L requirement (that's what made stripe caps read as colour before)
    # bright balls pick up the cloth's colour in reflections, so allow more chroma when bright
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    return ((chroma < 20) & (lab[..., 0] > 40)) | ((chroma < 32) & (lab[..., 0] > 70))


def _crop_lab(det: Detection) -> tuple[np.ndarray, np.ndarray]:
    crop = cv2.cvtColor(det.crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    h, w = crop.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - w / 2 + 0.5, yy - h / 2 + 0.5) / (det.img_radius + 1e-6)
    return crop, rr


def illuminant_cast(dets: list[Detection]) -> tuple[float, float, float] | None:
    """(a*, b*, L) tint of the room light, or None when the light is about neutral.

    The white parts of balls (cue ball, stripe caps, number circles) are the brightest areas on
    any ball, so the least-coloured ball highlight in the image shows the light's colour. Warm
    bulbs make every white read as cream (b* of +30..+45), which otherwise fails the white test:
    the cue ball looks yellow and every stripe looks solid."""
    best = None
    for d in dets:
        if d.crop is None or d.crop.size == 0:
            continue
        crop, rr = _crop_lab(d)
        px = crop[rr < 0.85]
        if len(px) < 20 or float(np.median(px[:, 0])) < 45:
            continue  # a dark ball's only bright pixels are specular glints, not a white surface
        px = px[px[:, 0] < 97]  # clipped highlights read neutral whatever the light's colour
        if len(px) < 20:
            continue
        hi = px[px[:, 0] >= np.quantile(px[:, 0], 0.85)]
        a, b, L = float(np.median(hi[:, 1])), float(np.median(hi[:, 2])), float(np.median(hi[:, 0]))
        if L < 55:
            continue  # not a white surface
        c = math.hypot(a, b)
        if best is None or c < best[0]:
            best = (c, a, b, L)
    # mild tints are just cloth reflections in the cue ball; a real light cast is strong (warm bulbs 25-45)
    if best is None or best[0] < 18 or best[0] > 50:
        return None
    a, b = best[1], best[2]
    # real light sources sit near the black-body locus: warm = yellow-orange (a* slightly positive),
    # cool daylight = bluish. A greenish-yellow "white" is a yellow ball's highlight, not the light.
    plausible = (b > 0 and -0.15 * b <= a <= 0.45 * b) or (b < 0 and abs(a) <= 8.0)
    return (a, b, best[3]) if plausible else None


def features(det: Detection, cloth: ClothModel | None = None, cast: tuple[float, float, float] | None = None) -> Features:
    if det.crop is None or det.crop.size == 0:
        return Features(0, 0, 0, None, {k: 1 / 7 for k in _REF_LAB})
    crop, rr = _crop_lab(det)
    h, w = crop.shape[:2]
    # cloth showing at the rim (a slightly generous radius estimate) is background, not ball:
    # left in, it dilutes every share (a cue ball with a ring of red felt stops reading as white)
    bg = (cloth.distance(crop) < 2.5) & (rr > 0.65) if cloth is not None else np.zeros(rr.shape, bool)
    if cast is not None:
        # remove the light's tint, in proportion to brightness (it's a property of the light)
        k = np.clip(crop[..., 0] / max(cast[2], 1e-3), 0.0, 1.2)
        crop[..., 1] -= cast[0] * k
        crop[..., 2] -= cast[1] * k
    inside = (rr < 0.92) & ~bg
    ring = (rr > 0.55) & inside
    wmask = _white(crop)
    white = float(wmask[inside].mean()) if inside.any() else 0.0
    ring_white = float(wmask[ring].mean()) if ring.any() else 0.0
    centre = rr < 0.45
    core_white = float(wmask[centre].mean()) if centre.any() else 0.0
    mid = (rr >= 0.45) & inside
    mid_white = float(wmask[mid].mean()) if mid.any() else 0.0

    # colour/darkness from the ball's own pixels in the image, cloth-like pixels removed
    core = rr < 0.8
    px = crop[core]
    if cloth is not None and len(px):
        px = px[cloth.distance(px[None])[0] > 3.0]
    if len(px) < 10:
        return Features(white, ring_white, 0, None, {k: 1 / 7 for k in _REF_LAB}, core_white, mid_white)
    L, a, b = px[:, 0], px[:, 1], px[:, 2]
    chroma = np.hypot(a, b)
    is_dark = ((chroma < 16) & (L < 38)) | ((chroma < 26) & (L < 24))  # dark grey 8s, tinted blacks
    dark = float(is_dark.mean())
    colored = (~_white(px[None])[0]) & (~is_dark) & (chroma > 12)
    color_lab = None
    probs = {k: 1 / 7 for k in _REF_LAB}
    if colored.sum() >= max(6, 0.08 * len(px)):
        color_lab = np.median(px[colored], axis=0)
        logits = {}
        for k, ref in _REF_LAB.items():
            d = (color_lab - ref) * np.array([0.6, 1.0, 1.0])
            logits[k] = -float(d @ d) / (2 * COLOR_SIGMA**2)
        m = max(logits.values())
        z = sum(math.exp(v - m) for v in logits.values())
        probs = {k: math.exp(v - m) / z for k, v in logits.items()}
    return Features(white, ring_white, dark, color_lab, probs, core_white, mid_white)


def type_probs(f: Features) -> dict[str, float]:
    """Soft rules -> P(cue), P(eight), P(solid), P(stripe). Thresholds from eval/ data:
    solids' outer ring is <=~0.19 white (number circle), stripes' >=~0.25 (caps)."""
    cue = _sig((f.white - 0.80) / 0.05)
    eight = _sig((f.dark - 0.3) / 0.07) * (1 - _sig((f.white - 0.5) / 0.08))
    # stripes put white at the rim (caps); solids put it in the middle (number circle)
    stripe_evidence = _sig((f.ring_white - 0.22) / 0.03)
    rest = max(1e-6, 1 - cue - eight)
    stripe = rest * stripe_evidence
    solid = rest * (1 - stripe_evidence)
    tot = cue + eight + solid + stripe
    return {"cue": cue / tot, "eight": eight / tot, "solid": solid / tot, "stripe": stripe / tot}


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


LAST_FEATURES: list[Features] = []  # features of the last likelihoods() call, by detection index


def observed_colour(f: Features, ball_id: int) -> str | None:
    """The colour this ball actually shows, when confidently different from its id's colour."""
    if ball_id in (0, 8) or f.color_lab is None:
        return None
    k = max(f.color_probs, key=f.color_probs.get)
    std = ball_id if ball_id < 8 else ball_id - 8
    return COLOR_NAMES[k] if k != std and f.color_probs[k] > 0.6 else None


def likelihoods(dets: list[Detection], cloth: ClothModel | None = None) -> np.ndarray:
    """(n_dets, 16) matrix of identity likelihoods."""
    if not dets:
        return np.zeros((0, 16))
    M = np.zeros((len(dets), 16))
    LAST_FEATURES.clear()
    cast = illuminant_cast(dets)
    for i, d in enumerate(dets):
        f = features(d, cloth, cast)
        LAST_FEATURES.append(f)
        tp = type_probs(f)
        M[i, 0] = tp["cue"]
        M[i, 8] = tp["eight"]
        for k in range(1, 8):
            M[i, k] = tp["solid"] * f.color_probs[k]
            M[i, k + 8] = tp["stripe"] * f.color_probs[k]
    _rescue_cue(M, cloth)
    return M


def _rescue_cue(M: np.ndarray, cloth: ClothModel | None) -> None:
    """A shiny white ball's lower half mirrors the cloth, so on bright cloth (red, green) the cue
    ball's rim reads as coloured and it fails the plain white test. When nothing looks like a cue
    ball, take the ball with a fully white centre, mostly white overall, whose only colour is the
    cloth's own hue (reflections). A solid with its number up fails that: its colour is its own."""
    if len(M) == 0 or M[:, 0].max() >= 0.3:
        return
    cloth_hue = math.atan2(float(cloth.mean[2]), float(cloth.mean[1])) if cloth is not None else None
    best, best_score = -1, 0.0
    for i, f in enumerate(LAST_FEATURES):
        if f.core_white < 0.85 or f.white < 0.42 or f.dark > 0.2:
            continue
        if f.color_lab is not None and cloth_hue is not None:
            hue = math.atan2(float(f.color_lab[2]), float(f.color_lab[1]))
            gap = abs((hue - cloth_hue + math.pi) % (2 * math.pi) - math.pi)
            if gap > math.radians(28):
                continue  # its colour isn't a cloth reflection: a real coloured ball
        score = f.white + 0.5 * f.core_white
        if score > best_score:
            best, best_score = i, score
    if best >= 0:
        row = M[best]
        row[0] = max(row[0], 0.85 * max(row.sum(), 1e-6) / max(1e-6, 1 - 0.85))


def assign(dets: list[Detection], M: np.ndarray) -> list[tuple[int, int, float]]:
    """Hungarian assignment. Returns (detection index, ball id, confidence) for kept balls.
    Weak detections may be left unassigned (treated as false positives)."""
    n = len(dets)
    if n == 0:
        return []
    cost = -np.log(M + 1e-6)
    # dummy "not a ball" columns: cheap for weak detections, expensive for strong ones
    drop = np.full((n, n), 1e6)
    for i, d in enumerate(dets):
        # a confident ball with a doubtful colour beats a lost ball: strong detections are costly to drop
        drop[i, i] = -math.log(max(1e-6, (1 - d.strength) ** 2 * 0.05))
    rows, cols = linear_sum_assignment(np.c_[cost, drop])
    out = []
    for r, c in zip(rows, cols):
        if c >= 16:
            continue
        post = M[r, c] / (M[r].sum() + 1e-9)
        out.append((int(r), int(c), float(np.clip(post, 0, 1))))
    return out


def assign_typed(dets: list[Detection], feats: list[Features]) -> list[tuple[int, int, float]]:
    """Type-first assignment. 8-ball rules only need cue / 8 / solid / stripe, so each ball's
    type comes from its own evidence and never gets pushed around by another detection.
    Exactly one cue ball and one 8-ball are chosen (the most likely); the remaining balls get
    numbers within their type by colour preference (Hungarian), purely so ids stay unique."""
    n = len(dets)
    if n == 0:
        return []
    tps = [type_probs(f) for f in feats]
    keep = [i for i in range(n) if dets[i].strength >= 0.35]
    out: list[tuple[int, int, float]] = []
    taken: set[int] = set()

    def pick(kind: str, ball_id: int, min_p: float):
        cands = [i for i in keep if i not in taken]
        if not cands:
            return
        i = max(cands, key=lambda k: tps[k][kind] * (0.5 + 0.5 * dets[k].strength))
        if tps[i][kind] >= min_p:
            taken.add(i)
            out.append((i, ball_id, float(tps[i][kind])))

    pick("cue", 0, 0.25)
    pick("eight", 8, 0.25)
    groups = {"solid": [], "stripe": []}
    for i in keep:
        if i in taken:
            continue
        groups["solid" if tps[i]["solid"] >= tps[i]["stripe"] else "stripe"].append(i)
    # overflow (more than 7 of one type) spills into the other type's ids
    while len(groups["solid"]) > 7:
        groups["stripe"].append(min(groups["solid"], key=lambda k: tps[k]["solid"]))
        groups["solid"].remove(groups["stripe"][-1])
    while len(groups["stripe"]) > 7:
        groups["solid"].append(min(groups["stripe"], key=lambda k: tps[k]["stripe"]))
        groups["stripe"].remove(groups["solid"][-1])
    for kind, base in (("solid", 0), ("stripe", 8)):
        idx = groups[kind]
        if not idx:
            continue
        cost = np.array([[-math.log(feats[i].color_probs[c] + 1e-6) for c in range(1, 8)] for i in idx])
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            i = idx[r]
            tp = max(tps[i]["solid"], tps[i]["stripe"]) / max(1e-6, tps[i]["solid"] + tps[i]["stripe"])
            out.append((i, base + c + 1, float(np.clip(tp * (0.4 + 0.6 * max(feats[i].color_probs.values())), 0, 1))))
    return out


def apply_claude_labels(M: np.ndarray, labels: dict[int, tuple[int, str]]) -> np.ndarray:
    """Fold Claude's crop labels into the likelihood matrix. label -1 = not a ball."""
    M = M.copy()
    boost = {"high": 12.0, "medium": 4.0, "low": 1.5}
    for i, (ball, conf) in labels.items():
        if i >= len(M):
            continue
        if ball == -1:
            if conf == "high":
                M[i, :] *= 0.01
            continue
        if 0 <= ball <= 15:
            M[i, :] *= 0.6
            M[i, ball] = max(M[i, ball], 0.05) * boost.get(conf, 1.5) / 0.6
    return M


def contact_sheet(dets: list[Detection], indices: list[int], tile: int = 112) -> np.ndarray:
    cols = min(6, len(indices)) or 1
    rows = math.ceil(len(indices) / cols)
    sheet = np.full((rows * (tile + 22), cols * tile, 3), 255, np.uint8)
    for k, i in enumerate(indices):
        r, c = divmod(k, cols)
        crop = dets[i].crop
        if crop is None or crop.size == 0:
            continue
        img = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_CUBIC)
        y0 = r * (tile + 22)
        sheet[y0 : y0 + tile, c * tile : (c + 1) * tile] = img
        cv2.putText(sheet, f"#{k}", (c * tile + 4, y0 + tile + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return sheet
