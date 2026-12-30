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


def _white(lab: np.ndarray) -> np.ndarray:
    # white = low chroma at moderate lightness; ball shading darkens the limb, so no
    # high-L requirement (that's what made stripe caps read as colour before)
    # bright balls pick up the cloth's colour in reflections, so allow more chroma when bright
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    return ((chroma < 20) & (lab[..., 0] > 40)) | ((chroma < 32) & (lab[..., 0] > 70))


def features(det: Detection, cloth: ClothModel | None = None) -> Features:
    if det.crop is None or det.crop.size == 0:
        return Features(0, 0, 0, None, {k: 1 / 7 for k in _REF_LAB})
    crop = cv2.cvtColor(det.crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    h, w = crop.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - w / 2 + 0.5, yy - h / 2 + 0.5) / (det.img_radius + 1e-6)
    inside = rr < 0.92
    ring = (rr > 0.55) & inside
    wmask = _white(crop)
    white = float(wmask[inside].mean()) if inside.any() else 0.0
    ring_white = float(wmask[ring].mean()) if ring.any() else 0.0
    centre = rr < 0.45
    core_white = float(wmask[centre].mean()) if centre.any() else 0.0

    # colour/darkness from the ball's own pixels in the image, cloth-like pixels removed
    core = rr < 0.8
    px = crop[core]
    if cloth is not None and len(px):
        px = px[cloth.distance(px[None])[0] > 3.0]
    if len(px) < 10:
        return Features(white, ring_white, 0, None, {k: 1 / 7 for k in _REF_LAB}, core_white)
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
    return Features(white, ring_white, dark, color_lab, probs, core_white)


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
    for i, d in enumerate(dets):
        f = features(d, cloth)
        LAST_FEATURES.append(f)
        tp = type_probs(f)
        M[i, 0] = tp["cue"]
        M[i, 8] = tp["eight"]
        for k in range(1, 8):
            M[i, k] = tp["solid"] * f.color_probs[k]
            M[i, k + 8] = tp["stripe"] * f.color_probs[k]
    return M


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
