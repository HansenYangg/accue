"""Find the table, fit its geometry, and build the image <-> table-frame mapping.

Key physical facts this relies on:
  * Cushion tops are covered with the same cloth as the bed, so the cloth region in the
    image ends at the *wooden rail*: its outline is the playing surface grown by one
    cushion width (~5 cm), and it lies at cushion height (~3.7 cm), not on the bed.
  * The homography we fit therefore maps the plane z = CUSHION_HEIGHT. Ball centres sit
    at z = R, so for perspective photos we recover the camera pose and intersect each
    ball's viewing ray with z = R (see `ImageGeometry.image_to_table`).
  * Side pockets sit at the middle of the long rails: that's how we tell long from short
    sides, independent of perspective foreshortening.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from accue.schemas import BALL_RADIUS, TABLE_DIMENSIONS, TableSize
from accue.vision.errors import VisionError

CUSHION_WIDTH = 0.0508  # nose to rail, m
CUSHION_HEIGHT = 0.0366  # nose height above the bed, m
RECT_MARGIN = 0.09  # m of rail shown around the outer cloth edge in rectified images


# ------------------------------------------------------------------ colour model


@dataclass(slots=True)
class ClothModel:
    mean: np.ndarray  # Lab (L 0-100)
    inv_cov: np.ndarray
    inv_cov_ab: np.ndarray  # chroma-only model: cushion tops differ from the bed mainly in L
    hex: str

    def distance(self, lab: np.ndarray) -> np.ndarray:
        d = lab.reshape(-1, 3) - self.mean
        m = np.einsum("ij,jk,ik->i", d, self.inv_cov, d)
        return np.sqrt(np.maximum(m, 0)).reshape(lab.shape[:2])

    def outline_mask(self, lab: np.ndarray, loose: bool = False) -> np.ndarray:
        """Loose cloth test for finding the table outline. Cushion tops and faces are the
        same cloth under different light: shading scales chroma, so test the chroma
        *direction* (hue) and a broad range of lightness/saturation."""
        L = lab[..., 0]
        a, b = lab[..., 1], lab[..., 2]
        ca, cb = float(self.mean[1]), float(self.mean[2])
        chroma = math.hypot(ca, cb)
        if chroma < 10:  # grey cloth: hue is meaningless, lean on lightness + low chroma
            return (np.hypot(a, b) < 12) & (L > 0.65 * self.mean[0]) & (L < 1.35 * self.mean[0] + 4)
        ua, ub = ca / chroma, cb / chroma
        along = a * ua + b * ub
        perp = np.abs(a * ub - b * ua)
        # a lamp hotspot: clearly brighter than the felt, and as a camera channel clips the hue
        # drifts (blue -> cyan, red -> orange); still colourful, so white/grey floors don't pass
        hot = (
            (L > self.mean[0] + 8) & (L < 97)
            & (np.hypot(a, b) > 0.3 * chroma)
            & (along > 0.2 * chroma)
            & (perp < 1.2 * np.maximum(along, 1e-3))  # within ~50 degrees of the felt's hue
        )
        if loose:
            # vignetting / lamp fall-off darken the cloth's edges: shading scales lightness AND
            # chroma but keeps the hue. Only used to grow a strict region (hysteresis).
            return hot | (
                (along > np.maximum(4.0, 0.22 * chroma)) & (along < 1.7 * chroma)
                & (perp < np.maximum(3.0, 0.2 * along))  # tight hue: red felt vs brown wood
                & (L > 0.18 * self.mean[0]) & (L < 2.1 * self.mean[0] + 15)
            )
        # (upper lightness generous: a lamp hotspot is the same hue, much brighter; hue keeps
        # floors and walls out)
        return hot | (
            (along > 0.4 * chroma) & (along < 1.7 * chroma)
            & (perp < np.maximum(6.0, 0.35 * along))
            & (L > 0.35 * self.mean[0]) & (L < 1.85 * self.mean[0] + 12)
        )


def to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def fit_cloth(bgr: np.ndarray, lab: np.ndarray) -> ClothModel:
    h, w = lab.shape[:2]
    # Sample a central window; the table nearly always covers the image centre.
    win = lab[h // 5 : h - h // 5, w // 6 : w - w // 6]
    step = max(1, int(math.sqrt(win.shape[0] * win.shape[1] / 40000)))
    samples = win[::step, ::step].reshape(-1, 3).astype(np.float32)
    feats = samples * np.array([0.5, 1.0, 1.0], np.float32)  # lighting varies L most
    k = 5
    # many restarts (the most compact clustering wins) make the result independent of the random
    # start, and a fixed seed makes it exactly repeatable: the same image always reads the same way
    cv2.setRNGSeed(20261231)
    _, labels, centers = cv2.kmeans(
        feats, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.ravel()
    # The cloth is enclosed by rails; floors and walls run off the image edge. Measure how
    # much of the image border each colour cluster owns.
    small = cv2.resize(lab, (160, max(1, int(160 * h / w))), interpolation=cv2.INTER_AREA)
    sf = small.reshape(-1, 3) * np.array([0.5, 1.0, 1.0], np.float32)
    d2 = ((sf[:, None, :] - centers[None]) ** 2).sum(-1)
    nearest = np.argmin(d2, axis=1)
    nearest[np.min(d2, axis=1) > 12.0**2] = -1  # only pixels that actually match a cluster
    nearest = nearest.reshape(small.shape[:2])
    border = np.r_[nearest[0], nearest[-1], nearest[:, 0], nearest[:, -1]]
    best, best_score = 0, -1.0
    for i in range(k):
        n = int((labels == i).sum())
        c = centers[i] / np.array([0.5, 1.0, 1.0])
        chroma = float(np.hypot(c[1], c[2]))
        border_frac = float(np.mean(border == i))
        # cloth: big, reasonably saturated, not near-black/blown-out, not running off-frame
        score = n * (1.0 + chroma / 15.0) * (0.2 if c[0] < 12 or c[0] > 92 else 1.0) * (1 - border_frac) ** 2
        if score > best_score:
            best, best_score = i, score
    pts = samples[labels == best]
    mean = pts.mean(axis=0)
    cov = np.cov(pts.T) + np.diag([4.0, 1.0, 1.0])
    cov[0, 0] *= 4.0  # tolerate light fall-off across the bed
    # Robust refit on pixels near the cluster (removes leakage from neighbours).
    d = pts - mean
    m = np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)
    core = pts[m < 9.0]
    if len(core) > 200:
        mean = core.mean(axis=0)
        cov = np.cov(core.T) + np.diag([4.0, 1.0, 1.0])
        cov[0, 0] *= 4.0
    rgb = cv2.cvtColor(mean.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB)[0, 0]
    hexcol = "#" + "".join(f"{int(np.clip(c, 0, 1) * 255):02x}" for c in rgb)
    ab = core if len(core) > 200 else pts
    cov_ab = np.cov(ab[:, 1:].T) * 1.5 + np.eye(2) * 2.0
    return ClothModel(mean=mean, inv_cov=np.linalg.inv(cov), inv_cov_ab=np.linalg.inv(cov_ab), hex=hexcol)


# ------------------------------------------------------------------ outline


def cloth_region(lab: np.ndarray, cloth: ClothModel, index: int) -> np.ndarray:
    h, w = lab.shape[:2]
    mask = cloth.outline_mask(lab).astype(np.uint8) * 255
    k = 3  # small: far cushion tops can be only a few px wide in oblique views
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # Pick the component *before* closing: closing can bridge a thin far rail and merge
    # a similar-coloured floor into the table.
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        raise VisionError("no_table", f"No pool table found in image {index + 1}.", index)

    # the cloth colour was sampled from the image centre, so the table is the component that
    # covers the centre most (a similar-coloured floor wins on raw area, not on centrality)
    cy0, cy1, cx0, cx1 = h // 4, h - h // 4, w // 4, w - w // 4
    centre_counts = np.bincount(lbl[cy0:cy1, cx0:cx1].ravel(), minlength=n)

    def comp_score(j: int) -> float:
        x, y, cw_, ch_, area = stats[j]
        edges = int(x <= 1) + int(y <= 1) + int(x + cw_ >= w - 1) + int(y + ch_ >= h - 1)  # ints: np.bool_ + np.bool_ is OR
        return (area + 3.0 * centre_counts[j]) * (0.15 if edges >= 3 else 1.0)

    best = max(range(1, n), key=comp_score)
    region = (lbl == best).astype(np.uint8) * 255
    # a player's arm or cue can split the cloth in two: re-join cloth pieces that sit within
    # an arm's width of the chosen one (pieces running off the image edge are floor, not cloth)
    gap = max(5, int(min(h, w) * 0.08)) | 1
    near = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap)))
    for j in np.unique(lbl[near > 0]):
        if j in (0, best):
            continue
        x, y, cw_, ch_, area = stats[j]
        edges = int(x <= 1) + int(y <= 1) + int(x + cw_ >= w - 1) + int(y + ch_ >= h - 1)
        if edges == 0 and area > 0.004 * h * w:
            # accept the join only if the result is still one solid rectangle-ish blob (two
            # halves of a table split by an arm); a floor wrapping around the table is hollow
            trial = region | (lbl == j).astype(np.uint8) * 255
            pts = cv2.findNonZero(trial)
            hull_area = cv2.contourArea(cv2.convexHull(pts)) if pts is not None else 0
            if hull_area > 0 and cv2.countNonZero(trial) / hull_area > 0.82:
                region = trial
    # hysteresis: let the loose (shading-tolerant) mask extend the region, but only nearby,
    # so dark vignetted edges come back without leaking across a similar-hued floor
    reach = max(5, int(min(h, w) * 0.06)) | 1
    near = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    grow = (cloth.outline_mask(lab, loose=True) & (near > 0)).astype(np.uint8) * 255
    n2, lbl2, _, _ = cv2.connectedComponentsWithStats(region | grow, 8)
    keep = np.unique(lbl2[region > 0])
    region = np.isin(lbl2, keep[keep > 0]).astype(np.uint8) * 255
    big = max(5, int(min(h, w) * 0.03)) | 1
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (big, big)))
    if cv2.countNonZero(region) < 0.06 * h * w:
        raise VisionError(
            "no_table", f"No pool table found in image {index + 1} (or it's too small in the frame).", index
        )
    # fill holes (balls, cue stick, chalk)
    ff = region.copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    return region | cv2.bitwise_not(ff)


def _line_intersection(l1, l2) -> np.ndarray:
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]])
    t = np.linalg.solve(A, np.array([x2 - x1, y2 - y1]))
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def outer_quad(region: np.ndarray, index: int) -> np.ndarray:
    """4 sub-pixel corners of the cloth outline, ordered visually counter-clockwise."""
    h, w = region.shape
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)

    on_border = np.mean(
        (hull[:, 0, 0] <= 2) | (hull[:, 0, 0] >= w - 3) | (hull[:, 0, 1] <= 2) | (hull[:, 0, 1] >= h - 3)
    )
    peri = cv2.arcLength(hull, True)
    # Corner pockets chamfer the outline's corners, so a 4-vertex approximation cuts across
    # them. Instead take the 4 longest edges of a finer approximation (the rails) and
    # intersect them.
    quad = None
    for eps in (0.003, 0.006, 0.01, 0.02):
        approx = cv2.approxPolyDP(hull, eps * peri, True)[:, 0, :].astype(np.float64)
        if len(approx) < 4:
            continue
        edges = [(np.linalg.norm(approx[(i + 1) % len(approx)] - approx[i]), i) for i in range(len(approx))]
        top4 = sorted(i for _, i in sorted(edges, reverse=True)[:4])
        if sum(L for L, _ in sorted(edges, reverse=True)[:4]) < 0.6 * peri:
            continue
        lines = []
        for i in top4:
            a, b = approx[i], approx[(i + 1) % len(approx)]
            u = (b - a) / np.linalg.norm(b - a)
            lines.append((u[0], u[1], a[0], a[1]))
        try:
            cand = np.array([_line_intersection(lines[i - 1], lines[i]) for i in range(4)])
        except np.linalg.LinAlgError:
            continue
        if cv2.isContourConvex(cand.astype(np.float32)) and cv2.contourArea(cand.astype(np.float32)) > 0.5 * cv2.contourArea(hull):
            quad = cand
            break
    if quad is None:
        raise VisionError(
            "table_not_rectangular",
            f"Couldn't find the four edges of the table in image {index + 1}. "
            "Make sure the whole table is visible and not heavily obstructed.",
            index,
        )
    # the outline's corners are extrapolated rail intersections at the *outer* edge of the cushion
    # tops: they can sit on or just past the frame while the playing surface (and every pocket) is
    # in view. Only clearly-outside corners, or an outline running along the border, mean cut off.
    mx, my = 0.04 * w, 0.04 * h
    outside = [i for i, (x, y) in enumerate(quad) if x < -mx or x > w - 1 + mx or y < -my or y > h - 1 + my]

    def side(p) -> str | None:
        x, y = p
        return "l" if x <= 4 else "r" if x >= w - 5 else "t" if y <= 4 else "b" if y >= h - 5 else None

    # a whole table edge running along the frame means the frame cut the table there
    along_border = any(side(quad[i]) is not None and side(quad[i]) == side(quad[(i + 1) % 4]) for i in range(4))
    if outside or along_border or on_border > 0.3:
        raise VisionError(
            "table_cut_off",
            f"The table is cut off in image {index + 1}. All four corners and six pockets must be in frame.",
            index,
        )

    # refine each side with a robust line fit to contour points near it
    pts = contour[:, 0, :].astype(np.float64)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        ab = b - a
        L = np.linalg.norm(ab)
        u = ab / L
        rel = pts - a
        t = rel @ u / L
        dist = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        sel = pts[(t > 0.1) & (t < 0.9) & (dist < max(3.0, 0.012 * L))]
        if len(sel) < 20:
            lines.append((u[0], u[1], a[0], a[1]))
            continue
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((vx, vy, x0, y0))
    refined = np.array([_line_intersection(lines[i - 1], lines[i]) for i in range(4)])
    if np.max(np.linalg.norm(refined - quad, axis=1)) < 0.05 * peri:
        quad = refined

    # visually counter-clockwise in a y-down image == negative shoelace area
    area = 0.5 * np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) - np.roll(quad[:, 0], -1) * quad[:, 1])
    if area > 0:
        quad = quad[::-1].copy()
    return quad


# ------------------------------------------------------------------ geometry


@dataclass(slots=True)
class Camera:
    K: np.ndarray
    R: np.ndarray  # world -> camera rotation
    t: np.ndarray
    center: np.ndarray  # camera centre in table frame (z relative to reference plane)


@dataclass
class ImageGeometry:
    size: TableSize
    H_img2ref: np.ndarray  # image px -> table frame (m) on the reference plane z = CUSHION_HEIGHT
    camera: Camera | None  # None for orthographic (screenshots / straight top-down)
    outer_quad: np.ndarray
    play_quad: np.ndarray  # playing-surface corners in image px
    px_per_m: float
    cushion_width: float
    tilt_deg: float  # camera tilt from vertical (0 = straight down)
    orientation_confidence: float

    @property
    def width(self) -> float:
        return TABLE_DIMENSIONS[self.size][0]

    @property
    def length(self) -> float:
        return TABLE_DIMENSIONS[self.size][1]

    @property
    def H_ref2img(self) -> np.ndarray:
        return np.linalg.inv(self.H_img2ref)

    def rect_transform(self) -> tuple[np.ndarray, tuple[int, int]]:
        """Table frame (m) -> rectified image px. The rectified image is drawn landscape-free:
        u = (x + m) s,  v = (l + m - y) s, which keeps visual handedness (no mirroring)."""
        s, m = self.px_per_m, self.cushion_width + RECT_MARGIN
        T = np.array([[s, 0, m * s], [0, -s, (self.length + m) * s], [0, 0, 1.0]])
        size = (int(round((self.width + 2 * m) * s)), int(round((self.length + 2 * m) * s)))
        return T, size

    def rectify(self, bgr: np.ndarray) -> np.ndarray:
        T, size = self.rect_transform()
        return cv2.warpPerspective(bgr, T @ self.H_img2ref, size, flags=cv2.INTER_LINEAR)

    def rect_to_table(self, uv: np.ndarray) -> np.ndarray:
        T, _ = self.rect_transform()
        return _apply(np.linalg.inv(T), uv)

    def table_to_image(self, xy: np.ndarray, z: float = BALL_RADIUS) -> np.ndarray:
        """Project table points at height z (default: ball centres) into the image."""
        if self.camera is None:
            return _apply(self.H_ref2img, xy)
        c = self.camera
        P = np.c_[xy, np.full(len(xy), z - CUSHION_HEIGHT)]
        cam = (c.R @ P.T).T + c.t
        uv = (c.K @ cam.T).T
        return uv[:, :2] / uv[:, 2:3]

    def image_to_table(self, uv: np.ndarray, z: float = BALL_RADIUS) -> np.ndarray:
        """Back-project image points that are known to lie at height z (ball centres)."""
        ref = _apply(self.H_img2ref, uv)
        if self.camera is None:
            return ref
        dz = z - CUSHION_HEIGHT
        C = self.camera.center
        # the ray through the image point hits the reference plane at `ref`; walk along it
        out = np.empty_like(ref)
        for i, (x, y) in enumerate(ref):
            P0 = np.array([x, y, 0.0])
            d = P0 - C
            s = dz / d[2] if abs(d[2]) > 1e-9 else 0.0
            out[i] = (P0 + s * d)[:2]
        return out


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _homography(quad: np.ndarray, start: int, w: float, l: float, cw: float) -> np.ndarray:
    dst = np.array([[-cw, -cw], [w + cw, -cw], [w + cw, l + cw], [-cw, l + cw]], np.float64)
    src = np.roll(quad, -start, axis=0)
    H, _ = cv2.findHomography(src, dst, 0)
    return H


def _pocket_darkness(bgr_small: np.ndarray, H: np.ndarray, sx: float, w: float, l: float) -> float:
    """Brightness at short-rail midpoints minus at expected side-pocket mouths."""
    Hinv = np.linalg.inv(H)
    gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hh, ww = gray.shape

    def mean_at(x: float, y: float, r: float = 0.035) -> float:
        ring = [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        uv = _apply(Hinv, np.array([(x, y)] + ring)) * sx
        vals = [gray[int(v), int(u)] for u, v in uv if 0 <= u < ww and 0 <= v < hh]
        return float(np.mean(vals)) if vals else 128.0

    side = 0.5 * (mean_at(-0.045, l / 2) + mean_at(w + 0.045, l / 2))
    short = 0.5 * (mean_at(w / 2, -0.045) + mean_at(w / 2, l + 0.045))
    return short - side


def _estimate_focal(H_ref2img: np.ndarray, img_w: int, img_h: int) -> float | None:
    """Focal length from the plane homography's orthogonality constraint (zero skew,
    square pixels, centred principal point). Unstable for near-fronto-parallel views."""
    C = np.array([[1, 0, -img_w / 2], [0, 1, -img_h / 2], [0, 0, 1.0]])
    Hc = C @ H_ref2img
    h1, h2 = Hc[:, 0], Hc[:, 1]
    num = -(h1[0] * h2[0] + h1[1] * h2[1])
    den = h1[2] * h2[2]
    cands = []
    if abs(den) > 1e-12:
        f2 = num / den
        if f2 > 0:
            cands.append(math.sqrt(f2))
    den2 = h1[2] ** 2 - h2[2] ** 2
    if abs(den2) > 1e-12:
        f2 = -((h1[0] ** 2 + h1[1] ** 2) - (h2[0] ** 2 + h2[1] ** 2)) / den2
        if f2 > 0:
            cands.append(math.sqrt(f2))
    size = max(img_w, img_h)
    # The constraint assumes the optical centre is the image centre, which breaks for cropped photos
    # (and is ill-conditioned for gentle views): the same scene cropped two ways gave 2.4x and 0.64x.
    # Real phone/camera photos sit around 0.5-1.3x the long side; outside that, use a typical lens.
    TYPICAL = 0.8
    good = [f for f in cands if 0.5 * size <= f <= 1.3 * size]
    if not good:
        return TYPICAL * size
    return float(min(good, key=lambda f: abs(f / size - TYPICAL)))


def _camera_from_h(H_ref2img: np.ndarray, f: float, img_w: int, img_h: int) -> Camera:
    K = np.array([[f, 0, img_w / 2], [0, f, img_h / 2], [0, 0, 1.0]])
    B = np.linalg.inv(K) @ H_ref2img
    lam = 2.0 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
    r1, r2, t = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
    if t[2] < 0:  # table must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    R = np.c_[r1, r2, np.cross(r1, r2)]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    center = -R.T @ t
    return Camera(K=K, R=R, t=t, center=center)


def _refine_cushion_width(bgr: np.ndarray, geo: ImageGeometry, cloth: ClothModel | None) -> float:
    """Where does the playing surface start, measured inward from the outer cloth edge?

    Real tables: cushion tops are the same cloth as the bed, so the bed look starts right at
    the outer edge and we keep the standard 5.08 cm inset. Game screenshots (and some tables)
    draw cushions as a distinct darker band: there the bed look starts further in, and that
    offset *is* the cushion nose. Median over the four sides."""
    if cloth is None:
        return geo.cushion_width
    rect = geo.rectify(bgr)
    bedlike = cloth.distance(to_lab(rect)) < 2.5
    T, _ = geo.rect_transform()
    w, l, cw0 = geo.width, geo.length, geo.cushion_width
    sides = [
        ("y", -cw0, +1, [(0.15, w - 0.15)]),
        ("y", l + cw0, -1, [(0.15, w - 0.15)]),
        ("x", -cw0, +1, [(0.15, l / 2 - 0.15), (l / 2 + 0.15, l - 0.15)]),
        ("x", w + cw0, -1, [(0.15, l / 2 - 0.15), (l / 2 + 0.15, l - 0.15)]),
    ]
    step = 1.0 / geo.px_per_m
    offsets = np.arange(-0.01, 0.14, step)
    found = []
    Hh, Ww = bedlike.shape
    for axis, outer, sign, spans in sides:
        along = np.concatenate([np.linspace(a0, a1, 60) for a0, a1 in spans])
        coord = outer + sign * offsets  # (n_off,)
        A, C = np.meshgrid(along, coord)  # (n_off, n_along)
        pts = np.c_[A.ravel(), C.ravel()] if axis == "y" else np.c_[C.ravel(), A.ravel()]
        uv = np.round(_apply(T, pts)).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < Ww) & (uv[:, 1] >= 0) & (uv[:, 1] < Hh)
        vals = np.zeros(len(uv))
        vals[ok] = bedlike[uv[ok, 1], uv[ok, 0]]
        prof = vals.reshape(A.shape).mean(axis=1)
        win = max(2, int(0.02 / step))
        for k in range(len(prof) - win):
            if np.all(prof[k : k + win] > 0.6):  # bed from here on (for >= 2 cm)
                found.append(float(offsets[k]))
                break
    # trust a measured nose only when the sides agree (a real cushion has one width)
    if len(found) < 3 or np.ptp(found) > 0.012:
        return cw0
    nose = float(np.median(found))
    if nose < 0.015:  # bed look starts at the outer edge: cushion tops are bed cloth
        return cw0
    return float(np.clip(nose, 0.02, 0.12))


def outer_quad_from_play(play: np.ndarray, size: TableSize) -> np.ndarray:
    """User-placed playing-surface corners (cushion noses, image px, any order) -> the outer
    cloth quad the rest of the geometry expects (nose line pushed out by a cushion width)."""
    play = np.asarray(play, np.float64).reshape(4, 2)
    c = play.mean(axis=0)
    order = np.argsort(-np.arctan2(play[:, 1] - c[1], play[:, 0] - c[0]))  # visually CCW in y-down
    play = play[order]
    sides = [np.linalg.norm(play[(i + 1) % 4] - play[i]) for i in range(4)]
    if sides[0] + sides[2] > sides[1] + sides[3]:  # make the first edge a short side
        play = np.roll(play, -1, axis=0)
    w, l = TABLE_DIMENSIONS[size]
    H, _ = cv2.findHomography(play, np.array([[0, 0], [w, 0], [w, l], [0, l]], np.float64), 0)
    cw = CUSHION_WIDTH
    outer = np.array([[-cw, -cw], [w + cw, -cw], [w + cw, l + cw], [-cw, l + cw]], np.float64)
    return _apply(np.linalg.inv(H), outer)


def fit_geometry(
    bgr: np.ndarray, index: int, size: TableSize, focal_px: float | None, orthographic: bool,
    quad: np.ndarray | None = None, cloth: ClothModel | None = None, refine_nose: bool = True,
) -> ImageGeometry:
    lab = to_lab(bgr)
    if cloth is None:
        cloth = fit_cloth(bgr, lab)
    if quad is None:
        quad = outer_quad(cloth_region(lab, cloth, index), index)
    w, l = TABLE_DIMENSIONS[size]
    cw = CUSHION_WIDTH
    h_img, w_img = bgr.shape[:2]

    sx = min(1.0, 800 / max(h_img, w_img))
    small = cv2.resize(bgr, None, fx=sx, fy=sx, interpolation=cv2.INTER_AREA) if sx < 1 else bgr
    scored = []
    for start in (0, 1):
        H = _homography(quad, start, w, l, cw)
        scored.append((_pocket_darkness(small, H, sx, w, l), start, H))
    scored.sort(reverse=True)
    best_score, start, H = scored[0]
    margin = best_score - scored[1][0]
    orient_conf = float(np.clip(abs(margin) / 30.0, 0.0, 1.0))
    # Near top-down, the outline's proportions say which sides are long (2:1), and that
    # beats pocket darkness (games draw white nets in pockets). Under strong perspective
    # foreshortening hides the ratio, so pockets decide there.
    sides = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
    pair_a, pair_b = sides[0] + sides[2], sides[1] + sides[3]
    ratio = max(pair_a, pair_b) / max(1e-6, min(pair_a, pair_b))
    if ratio > 1.4 or margin < 8:
        start = 0 if pair_a < pair_b else 1  # first edge of the quad must be a short side
        H = _homography(quad, start, w, l, cw)
        orient_conf = max(orient_conf, float(np.clip((ratio - 1.2) / 0.5, 0, 1)))

    out_long = max(np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4))
    px_per_m = float(np.clip(out_long / (l + 2 * cw) * 1.1, 250, 650))

    H_ref2img = np.linalg.inv(H)
    camera = None
    tilt = 0.0
    if not orthographic:
        f = _estimate_focal(H_ref2img, w_img, h_img) or focal_px or 0.75 * max(w_img, h_img)
        camera = _camera_from_h(H_ref2img, f, w_img, h_img)
        tilt = math.degrees(math.acos(min(1.0, abs(camera.R[2, 2]))))

    geo = ImageGeometry(
        size=size, H_img2ref=H, camera=camera, outer_quad=np.roll(quad, -start, axis=0),
        play_quad=np.zeros((4, 2)), px_per_m=px_per_m, cushion_width=cw, tilt_deg=tilt,
        orientation_confidence=orient_conf,
    )
    cw_ref = _refine_cushion_width(bgr, geo, cloth) if refine_nose else cw
    if abs(cw_ref - cw) > 1e-4:
        H = _homography(quad, start, w, l, cw_ref)
        geo.H_img2ref = H
        geo.cushion_width = cw_ref
        if camera is not None:
            f = float(camera.K[0, 0])
            geo.camera = _camera_from_h(np.linalg.inv(H), f, w_img, h_img)
    geo.play_quad = _apply(geo.H_ref2img, np.array([[0, 0], [w, 0], [w, l], [0, l]], np.float64))
    return geo
