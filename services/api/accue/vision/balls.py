"""Ball detection on the rectified (top-down) image.

Two complementary detectors, merged:
  * colour: pixels that don't look like cloth -> distance transform -> one peak per ball
    (the distance transform splits touching / clustered balls cleanly);
  * edges: Hough circles with the radius fixed by the known ball size, which catches balls
    whose colour is close to the cloth (green 6 on green cloth, blue 2 on blue cloth).
Positions are then refined in the original image and back-projected to ball-centre height.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import math

import numpy as np

from accue.physics.sim import pocket_centers, pocket_radii
from accue.schemas import BALL_RADIUS
from accue.vision.table import ClothModel, ImageGeometry, to_lab

R = BALL_RADIUS
EDGE_RADIUS_BIAS = 0.91
LOCAL_LIGHT_THRESHOLD = 6.0
MIN_BALL_CONTRAST = 12.0
MIN_BALL_CONTRAST_UNEVEN = 20.0  # Lab dE between a ball's core and the cloth around it (real balls >= ~30)  # std of local cloth lightness (Lab L) that triggers local mode
LAST_LIGHT_VARIATION = [0.0]


@dataclass(slots=True)
class Detection:
    xy: tuple[float, float]  # table frame, ball centre (height corrected)
    img_uv: tuple[float, float]  # ball centre in working image px
    img_radius: float  # apparent radius in working image px
    rect_radius: float  # inscribed radius in the rectified image, px
    strength: float  # 0..1, how ball-like the detection is
    source: str  # "colour" | "edge"
    fit_ratio: float | None = None  # fitted / expected apparent radius (table-size evidence)
    isolated: bool = True  # round, filled and mostly surrounded by cloth
    off_table: float = 0.0  # share of the surrounding ring beyond the cushion noses
    fitted: bool = False  # a clean circular edge was found around it
    pixels: np.ndarray = field(repr=False, default=None)  # Lab pixels inside the ball (rectified)
    crop: np.ndarray = field(repr=False, default=None)  # BGR crop from the working image


def _play_box(geo: ImageGeometry) -> tuple[int, int, int, int]:
    T, (W, H) = geo.rect_transform()
    pad = 0.035  # generous: balls frozen to a cushion must survive a slightly-off nose estimate
    (u0, v1), (u1, v0) = (T @ [-pad, -pad, 1])[:2], (T @ [geo.width + pad, geo.length + pad, 1])[:2]
    return int(max(0, u0)), int(max(0, v0)), int(min(W, u1)), int(min(H, v1))


STICK_FILTER = True
DEDUPE = True
EDGE_BAND = True
STRONG_PASS = True  # high-threshold candidates for balls touching a cushion
SHADED_FILTER = True  # drop shaded-cushion blobs next to rails
TRACE: list | None = None  # set to [] to record (stage, image positions) for debugging (eval/)


def _trace(stage: str, pts) -> None:
    if TRACE is not None:
        TRACE.append((stage, [tuple(round(float(c), 1) for c in p) for p in pts]))


def detect(bgr: np.ndarray, geo: ImageGeometry, cloth: ClothModel) -> list[Detection]:
    rect = geo.rectify(bgr)
    lab = to_lab(rect)
    s = geo.px_per_m
    r_px = R * s
    u0, v0, u1, v1 = _play_box(geo)

    play = np.zeros(lab.shape[:2], np.uint8)
    play[v0:v1, u0:u1] = 1
    dist = _local_cloth_distance(rect, lab, r_px, play > 0, cloth)
    # Balls cover a few percent of the cloth at most. If far more reads as "not cloth", the global
    # cloth model doesn't fit this felt's lighting (one end lit differently): go local.
    if play.any() and float(np.mean(dist[play > 0] > 4.0)) > 0.12:
        dist = _local_cloth_distance(rect, lab, r_px, play > 0, cloth, force=True)
        LAST_LIGHT_VARIATION[0] = max(LAST_LIGHT_VARIATION[0], LOCAL_LIGHT_THRESHOLD)  # treat as uneven light

    mask = ((dist > 4.0) & (play > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # fill pinholes inside balls (highlights / number circles that happen to match cloth)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    # Illustrations and some games draw balls bigger (or smaller) than real scale. Measure the
    # typical blob radius and use it when it clearly disagrees with the physical size.
    scale = _ball_scale(mask, dt, r_px)
    r_px *= scale
    k = max(3, int(r_px * 1.2) | 1)
    peaks = (dt == cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))) & (dt >= 0.55 * r_px)
    ys, xs = np.nonzero(peaks)
    order = np.argsort(-dt[ys, xs])
    centers: list[tuple[float, float, float, str]] = []
    acc = np.empty((0, 2))
    lim = (1.5 * r_px) ** 2
    for i in order:
        u, v, val = float(xs[i]), float(ys[i]), float(dt[ys[i], xs[i]])
        if val > 1.6 * r_px:  # far too fat to be a ball (a hand, a cue butt, a chalk cube cluster)
            continue
        if len(acc) == 0 or np.min((acc[:, 0] - u) ** 2 + (acc[:, 1] - v) ** 2) > lim:
            centers.append((u, v, val, "colour"))
            acc = np.vstack([acc, [u, v]])

    # Strongly off-cloth balls (black, white, blue on red...) as clean blobs from a high threshold:
    # a ball touching a shaded cushion merges with it in the normal mask, and the merged blob's peak
    # drifts onto the cushion. Shaded felt never gets this far from the cloth colour.
    mask_hi = ((dist > 14.0) & (play > 0)).astype(np.uint8) * 255
    mask_hi = cv2.morphologyEx(mask_hi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    dt_hi = cv2.distanceTransform(mask_hi, cv2.DIST_L2, 5)
    peaks_hi = (dt_hi == cv2.dilate(dt_hi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))) & (dt_hi >= 0.6 * r_px) & (dt_hi <= 1.3 * r_px)
    # Edge detectors for low-contrast balls (green 6 on green cloth, blue 2 on blue cloth):
    # Hough circles on brightness AND on the cloth-distance map (which shows any hue shift).
    gray = cv2.GaussianBlur(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY), (0, 0), 1.0)
    dmap = cv2.GaussianBlur(np.clip(dist * 25, 0, 255).astype(np.uint8), (0, 0), 1.0)
    L = lab[..., 0]
    found = []
    for src_img in (gray, dmap):
        c = cv2.HoughCircles(
            src_img, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=1.6 * r_px, param1=150, param2=0.80,
            minRadius=int(0.8 * r_px), maxRadius=int(1.35 * r_px) + 1,
        )
        if c is not None:
            found.extend(c[0])
    for u, v, rr in found:
        if not (u0 <= u < u1 and v0 <= v < v1):
            continue
        if any((u - cu) ** 2 + (v - cv) ** 2 < (1.3 * r_px) ** 2 for cu, cv, _, _ in centers):
            continue
        inner = dist[_disc(dist.shape, u, v, 0.8 * rr)]
        core_L = L[_disc(L.shape, u, v, 0.55 * rr)]
        if inner.size == 0 or core_L.size == 0:
            continue
        # a real ball differs from cloth somewhere inside AND is shaded (not a flat patch)
        if np.median(inner) < 1.8 or (np.std(core_L) < 4.0 and np.median(inner) < 3.0):
            continue
        centers.append((float(u), float(v), float(rr), "edge"))

    def _img(cs):
        Tq, _ = geo.rect_transform()
        Tqi = np.linalg.inv(Tq)
        out = []
        for c in cs:
            p = Tqi @ [c[0], c[1], 1.0]
            out.append(_apply(geo.H_ref2img, np.array([[p[0] / p[2], p[1] / p[2]]]))[0])
        return out
    _trace("candidates", _img(centers))
    Tn, _ = geo.rect_transform()
    Tn_inv = np.linalg.inv(Tn)

    def near_rail(c) -> bool:
        # a frozen ball's centre sits one radius off the cushion nose; allow some slack (more for
        # strong, clean blobs, which can't be cushion strips)
        p = Tn_inv @ [c[0], c[1], 1.0]
        x, y = p[0] / p[2], p[1] / p[2]
        slack = 2.2 * R if c[3] == "strong" else 1.7 * R
        return min(x - R, geo.width - R - x, y - R, geo.length - R - y) < slack

    for v_, u_ in zip(*np.nonzero(peaks_hi)) if STRONG_PASS else ():
        u, v = float(u_), float(v_)
        c_ = (u, v, float(dt_hi[v_, u_]), "strong")
        # added after the edge pass (so it never blocks an edge detection) and only next to a rail
        if near_rail(c_) and all((u - cu) ** 2 + (v - cv) ** 2 > (0.8 * r_px) ** 2 for cu, cv, _, _ in centers):
            centers.append(c_)


    centers = [c for c in centers if not _is_overlay_ring(c, dist, L, r_px)]
    _trace("after rings", _img(centers))
    centers = _drop_intruders(centers, mask, r_px, (u0, v0, u1, v1), crisp=geo.camera is None, near_rail=near_rail,
                              mask_hi=mask_hi, edge_band=int(0.035 * s + 0.25 * r_px) if EDGE_BAND else 0)
    # a strong candidate and the drifted peak of the same merged blob: keep the strong one
    strong = [c for c in centers if c[3] == "strong"]
    centers = [c for c in centers if c[3] == "strong" or all((c[0] - s_[0]) ** 2 + (c[1] - s_[1]) ** 2 > (1.6 * r_px) ** 2 for s_ in strong)]
    _trace("after rings/intruders", _img(centers))

    # the true playing surface (nose to nose), for "is this blob on the cushion line?"
    Tp, _ = geo.rect_transform()
    a, b = Tp @ [0, 0, 1], Tp @ [geo.width, geo.length, 1]  # u grows with x, v shrinks with y
    play_strict = np.zeros(mask.shape, bool)
    play_strict[max(0, int(round(b[1]))) : int(round(a[1])), max(0, int(round(a[0]))) : int(round(b[0]))] = True
    # cheap position filter before the per-ball refinement work
    Tm, _ = geo.rect_transform()
    Tm_inv = np.linalg.inv(Tm)
    def _on_table(c):
        p = Tm_inv @ [c[0], c[1], 1.0]
        x, y = p[0] / p[2], p[1] / p[2]
        return -0.03 <= x <= geo.width + 0.03 and -0.03 <= y <= geo.length + 0.03
    centers = [c for c in centers if _on_table(c)]
    g0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grads = (cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3))

    # refine: centroid of this ball's own pixels (Voronoi split between neighbours)
    dets: list[Detection] = []
    pts_all = np.array([(c[0], c[1]) for c in centers]) if centers else np.zeros((0, 2))
    T, _ = geo.rect_transform()
    Tinv = np.linalg.inv(T)
    for idx, (u, v, val, src) in enumerate(centers):
        yy, xx = _disc(mask.shape, u, v, 1.35 * r_px)
        if len(xx):
            d_self = (xx - u) ** 2 + (yy - v) ** 2
            others = np.delete(pts_all, idx, axis=0)
            if len(others):
                d_other = np.min((xx[:, None] - others[:, 0]) ** 2 + (yy[:, None] - others[:, 1]) ** 2, axis=1)
                keep = d_self <= d_other
                xx, yy = xx[keep], yy[keep]
            sel = mask[yy, xx] > 0 if src == "colour" else np.ones(len(xx), bool)
            if sel.sum() > 0.5 * np.pi * (0.8 * r_px) ** 2:
                u, v = float(xx[sel].mean()), float(yy[sel].mean())
        ref_xy = (Tinv @ [u, v, 1.0])
        ref_xy = ref_xy[:2] / ref_xy[2]
        img_uv = _apply(geo.H_ref2img, ref_xy[None])[0]
        # sub-pixel refinement in the working image, then height correction
        expected_r = _apparent_radius(geo, ref_xy) * scale
        img_uv, img_r, fitted = _refine_in_image(grads, img_uv, geo, ref_xy, scale)
        xy = geo.image_to_table(img_uv[None])[0]
        fill = float(np.mean(mask[_disc(mask.shape, u, v, 0.8 * r_px)] > 0))
        strength = float(np.clip(0.5 * fill + 0.5 * min(1.0, val / r_px), 0, 1)) if src == "colour" else 0.55
        inner = _disc(lab.shape[:2], u, v, 0.75 * r_px)
        dets.append(
            Detection(
                xy=(float(xy[0]), float(xy[1])), img_uv=(float(img_uv[0]), float(img_uv[1])),
                img_radius=img_r, rect_radius=val if src == "colour" else 0.0, strength=strength,
                source=src, fit_ratio=(img_r / expected_r) if fitted and scale == 1.0 else None,
                isolated=_isolated_ball((u, v), mask, r_px, play_strict),
                off_table=_ring_stats((u, v), mask, r_px, play_strict)[2],
                fitted=fitted,
                pixels=lab[inner], crop=_crop(bgr, img_uv, img_r),
            )
        )

    _trace("refined", [d.img_uv for d in dets])
    # A cue stick lying across the cloth: its blob often merges with the player's arm, so the
    # "long and thin" blob test misses it. Locally, though, a stick is a band, a ball is round.
    # (Away from rails only: a ball touching a cushion also sits on a band.)
    def stick_like(d) -> bool:
        if min(d.xy[0] - R, geo.width - R - d.xy[0], d.xy[1] - R, geo.length - R - d.xy[1]) < 1.5 * R:
            return False
        p = T @ [d.xy[0], d.xy[1], 1.0]
        u, v = p[0] / p[2], p[1] / p[2]
        yy, xx = _disc(mask.shape, u, v, 1.8 * r_px)
        on = mask[yy, xx] > 0
        if on.sum() < 10:
            return False
        pts = np.c_[xx[on], yy[on]].astype(np.float64)
        ev, vec = np.linalg.eigh(np.cov(pts.T))
        if not (ev[1] / max(ev[0], 1e-6) > 3.2 and on.mean() < 0.75):
            return False  # round enough: a ball
        # elongated: a stick runs straight through and keeps going on BOTH sides; a pair of touching
        # balls stops just past the second ball on one side
        ax = vec[:, 1]

        def continues(sign: int) -> bool:
            cu, cv = u + sign * 3.2 * r_px * ax[0], v + sign * 3.2 * r_px * ax[1]
            yy2, xx2 = _disc(mask.shape, cu, cv, 0.5 * r_px)
            return len(xx2) > 0 and float(np.mean(mask[yy2, xx2] > 0)) > 0.4
        return continues(1) and continues(-1)
    if STICK_FILTER:
        dets = [d for d in dets if not stick_like(d)]
    _trace("stick", [d.img_uv for d in dets])

    # keep only balls whose centre is on the playing surface
    w, l = geo.width, geo.length
    tol = 0.03
    dets = [d for d in dets if R - tol <= d.xy[0] <= w - R + tol and R - tol <= d.xy[1] <= l - R + tol]
    _trace('on surface', [d.img_uv for d in dets])
    # beyond the nose line only solid, ball-shaped blobs count (not net/diamond graphics)
    dets = [d for d in dets if (R <= d.xy[0] <= w - R and R <= d.xy[1] <= l - R) or d.strength >= 0.75]
    _trace('beyond nose', [d.img_uv for d in dets])
    # a dark blob deep inside a pocket is the hole itself, not a ball in the jaws
    pk = pocket_centers(geo.size.value)
    pr = pocket_radii(geo.size.value)
    dets = [d for d in dets if all(np.hypot(d.xy[0] - c[0], d.xy[1] - c[1]) > 0.6 * pr[k] for k, c in pk.items())]
    _trace('pocket hole', [d.img_uv for d in dets])
    # near a pocket, only round blobs mostly surrounded by cloth are balls (liners, nets and
    # the hole itself always run into the rail)
    def near_pocket(d):
        return any(np.hypot(d.xy[0] - c[0], d.xy[1] - c[1]) < pr[k] + 1.2 * R for k, c in pk.items())
    dets = [d for d in dets if not near_pocket(d) or d.isolated]
    _trace('near pocket', [d.img_uv for d in dets])
    # a ball's centre is >= 1 radius inside the nose, so at most ~30% of its ring is off-table
    dets = [d for d in dets if d.off_table < 0.5]
    _trace('off table', [d.img_uv for d in dets])
    # balls have a clean circular silhouette; rail strips, arms and gloves don't
    dets = [d for d in dets if d.fitted or d.strength >= 0.9]
    _trace('circle fit', [d.img_uv for d in dets])
    # A ball is clearly not cloth somewhere inside: a colour, white, or black. A blob only
    # marginally off the cloth colour (a shaded cushion strip, a fold of felt) isn't a ball.
    img_lab = to_lab(bgr)

    def ball_contrast(d) -> float:
        """75th-percentile colour difference (Lab dE) between the ball's core and the cloth
        right around it: robust to lighting and to balls of the cloth's own hue."""
        r = max(d.img_radius, 2.0)
        u, v = d.img_uv
        R2 = int(2.6 * r) + 2
        y0, x0 = max(0, int(v) - R2), max(0, int(u) - R2)
        win = img_lab[y0 : int(v) + R2, x0 : int(u) + R2]
        if win.size == 0:
            return 0.0
        yy, xx = np.mgrid[y0 : y0 + win.shape[0], x0 : x0 + win.shape[1]]
        rr = np.hypot(xx - u, yy - v) / r
        core, ann = win[rr < 0.7], win[(rr > 1.7) & (rr < 2.5)]
        if len(core) == 0 or len(ann) == 0:
            return 0.0
        return float(np.percentile(np.linalg.norm(core - np.median(ann, axis=0), axis=1), 75))
    # uneven lighting (real photos) breeds shaded-felt false blobs: be stricter there
    min_contrast = MIN_BALL_CONTRAST_UNEVEN if LAST_LIGHT_VARIATION[0] >= LOCAL_LIGHT_THRESHOLD else MIN_BALL_CONTRAST
    dets = [d for d in dets if ball_contrast(d) >= min_contrast]
    _trace('contrast', [d.img_uv for d in dets])
    # Next to a rail, a blob that is only *darker cloth* (the felt's own hue, nothing brighter than
    # the felt) is the shaded cushion face, not a ball: balls differ in hue (black, blue, white) or
    # carry bright highlights and white parts (number circles, stripe caps).
    cloth_hue = math.atan2(float(cloth.mean[2]), float(cloth.mean[1]))
    cloth_chroma = math.hypot(float(cloth.mean[1]), float(cloth.mean[2]))

    def shaded_cushion(d) -> bool:
        if min(d.xy[0] - R, w - R - d.xy[0], d.xy[1] - R, l - R - d.xy[1]) > 1.3 * R or cloth_chroma < 15:
            return False
        r = max(d.img_radius, 2.0)
        u, v = d.img_uv
        R2 = int(2.6 * r) + 2
        y0, x0 = max(0, int(v) - R2), max(0, int(u) - R2)
        win = img_lab[y0 : int(v) + R2, x0 : int(u) + R2]
        if win.size == 0:
            return False
        yy, xx = np.mgrid[y0 : y0 + win.shape[0], x0 : x0 + win.shape[1]]
        rr = np.hypot(xx - u, yy - v) / r
        core, ann = win[rr < 0.7], win[(rr > 1.7) & (rr < 2.5)]
        if len(core) < 6 or len(ann) < 6:
            return False
        a, b = float(np.median(core[:, 1])), float(np.median(core[:, 2]))
        gap = abs((math.atan2(b, a) - cloth_hue + math.pi) % (2 * math.pi) - math.pi)
        same_hue = gap < math.radians(25) and math.hypot(a, b) > 0.45 * cloth_chroma
        nothing_bright = float(np.percentile(core[:, 0], 90)) <= float(np.median(ann[:, 0])) + 6
        return same_hue and nothing_bright
    if SHADED_FILTER:
        dets = [d for d in dets if not shaded_cushion(d)]
    _trace('shaded cushion', [d.img_uv for d in dets])
    # Balls without a clean circle fit fall back on the geometry's predicted radius, which inherits
    # any error in the estimated camera. Calibrate it on this image's well-fitted balls, so crops
    # (and the colour read from them) don't swallow a ring of cloth.
    ratios = [d.fit_ratio for d in dets if d.fitted and d.fit_ratio]
    if len(ratios) >= 2:
        k = float(np.clip(np.median(ratios), 0.6, 1.4))
        if abs(k - 1) > 0.08:
            for d in dets:
                if not d.fitted:
                    d.img_radius *= k
                    d.crop = _crop(bgr, np.asarray(d.img_uv), d.img_radius)
    for d in dets:  # clamp tiny overshoots from noise onto the legal area
        d.xy = (min(max(d.xy[0], R), w - R), min(max(d.xy[1], R), l - R))
    # Two real balls can't overlap (touching centres are 2 radii apart): detections closer than
    # that are the same ball found by two detectors. Keep the most complete one (an offset
    # fragment of a ball measures smaller), then the circle-fitted, then the stronger.
    dets.sort(key=lambda d: (-round(d.img_radius, 1), -int(d.fitted), -d.strength))
    kept: list[Detection] = []
    for d in dets:
        if not DEDUPE or all(math.hypot(d.img_uv[0] - k.img_uv[0], d.img_uv[1] - k.img_uv[1]) > 1.3 * max(d.img_radius, k.img_radius) for k in kept):
            kept.append(d)
    _trace("dedupe", [d.img_uv for d in kept])
    kept.sort(key=lambda d: -d.strength)
    return kept


def _local_cloth_distance(rect: np.ndarray, lab: np.ndarray, r_px: float, play: np.ndarray, cloth: ClothModel,
                          force: bool = False) -> np.ndarray:
    """Distance of every pixel from the *local* cloth colour. A large median filter removes
    balls but keeps lighting (vignetting, lamp fall-off, a player's shadow), so balls stand
    out against whatever the cloth looks like right next to them."""
    h, w = rect.shape[:2]
    f = 4
    # off-table pixels (rails, pockets) would drag the local estimate dark: fill with cloth
    filled = rect.copy()
    mean_bgr = cv2.cvtColor(cloth.mean.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_LAB2BGR)[0, 0]
    filled[~play] = np.clip(mean_bgr * 255, 0, 255).astype(np.uint8)
    small = cv2.resize(filled, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    k = min(99, max(5, int(r_px * 8 / f)) | 1)
    bg = cv2.resize(cv2.medianBlur(small, k), (w, h), interpolation=cv2.INTER_LINEAR)
    bg_lab = to_lab(bg)
    # only worth it when the cloth's lighting is really uneven (vignetting, a player's shadow);
    # on evenly lit tables the global model separates balls better
    variation = float(np.std(bg_lab[..., 0][play])) if play.any() else 0.0
    LAST_LIGHT_VARIATION[0] = variation
    if variation < LOCAL_LIGHT_THRESHOLD and not force:
        return cloth.distance(lab)
    d = lab - bg_lab
    sel = play & (np.abs(d).sum(-1) < 12)
    if sel.sum() < 500:
        return cloth.distance(lab)
    cov = np.cov(d[sel].T) + np.diag([1.5, 0.6, 0.6])
    cov[0, 0] *= 2.0  # brightness varies more than hue across a felt
    dd = d.reshape(-1, 3)
    m = np.einsum("ij,jk,ik->i", dd, np.linalg.inv(cov), dd)
    return np.sqrt(np.maximum(m, 0)).reshape(h, w)


def _ball_scale(mask: np.ndarray, dt: np.ndarray, r_px: float) -> float:
    """Ratio of drawn to physical ball radius, from round, isolated blobs (1.0 if unsure)."""
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    radii = []
    for j in range(1, n):
        x, y, w, h, area = stats[j]
        if area < 12 or not (0.75 < w / max(h, 1) < 1.33):
            continue
        r_fit = 0.25 * (w + h)
        if area < 0.6 * np.pi * r_fit * r_fit:  # not a filled disc
            continue
        radii.append(float(dt[y : y + h, x : x + w].max()))
    radii = [r for r in radii if 0.45 * r_px < r < 3.2 * r_px]
    if len(radii) < 3:
        return 1.0
    est = (float(np.median(radii)) + 0.5) / r_px  # distance transform reads ~0.5 px low
    # only for clearly non-physical drawings (cartoons ~2x); shadows alone inflate blobs ~30%
    return est if (est > 1.5 or est < 0.7) else 1.0


def _is_overlay_ring(c, dist: np.ndarray, L: np.ndarray, r_px: float) -> bool:
    """Game UIs draw hollow 'ghost ball' aiming rings: a bright outline around plain cloth.
    A real ball's core is not flat cloth."""
    u, v = c[0], c[1]
    core = _disc(dist.shape, u, v, 0.5 * r_px)
    if len(core[0]) == 0:
        return False
    # (no flatness test: the game's aim line often runs through the ring's middle)
    return bool(np.mean(dist[core] < 2.5) > 0.6)


def _drop_intruders(centers, mask: np.ndarray, r_px: float, box: tuple[int, int, int, int], crisp: bool = False,
                    near_rail=None, mask_hi: np.ndarray | None = None, edge_band: int = 0):
    """Hands, arms, cue sticks and game cue graphics: big or long non-cloth blobs, often
    entering from the table edge. Peaks inside such a blob are dropped unless they are
    themselves clearly a ball (round, and mostly surrounded by cloth), e.g. the cue ball
    touching the cue tip."""
    k = max(3, int(1.2 * r_px)) | 1
    # Shaded cushion faces form a ring of "not cloth" along the rails (in the top-down view they
    # project a little inside the nose). Ignore that band when judging blobs, or every ball near a
    # rail joins one giant edge-touching blob and looks like an intruder. Real intruders (arms,
    # sticks) reach far beyond it.
    mask_c = mask
    if edge_band > 0:
        mask_c = mask.copy()
        x0, y0, x1, y1 = box
        mask_c[y0 : y0 + edge_band, :] = 0
        mask_c[max(y0, y1 - edge_band) : y1, :] = 0
        mask_c[:, x0 : x0 + edge_band] = 0
        mask_c[:, max(x0, x1 - edge_band) : x1] = 0
    fat = cv2.morphologyEx(mask_c, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(fat, 8)
    nf, lbl_full, stats_full, _ = cv2.connectedComponentsWithStats(mask_c, 8)
    ball_area = np.pi * r_px * r_px
    members: dict[int, list[int]] = {}
    for i, (u, v, _, _) in enumerate(centers):
        j = lbl[min(lbl.shape[0] - 1, int(v)), min(lbl.shape[1] - 1, int(u))]
        if j > 0:
            members.setdefault(int(j), []).append(i)
    suspect: set[int] = set()
    for j, idx in members.items():
        x, y, cw, ch, area = stats[j]
        at_edge = x <= box[0] + 1 or y <= box[1] + 1 or x + cw >= box[2] - 1 or y + ch >= box[3] - 1
        per_peak = area / (len(idx) * ball_area)
        if (at_edge and area > 3.0 * ball_area and per_peak > 2.2) or (crisp and per_peak > 2.6):
            suspect.update(idx)
    # long thin blobs (a cue stick lying on the cloth); shape measured once per blob
    long_thin: dict[int, bool] = {}
    hugs: dict[int, bool] = {}
    crossing: set[int] = set()
    for i, (u, v, _, _) in enumerate(centers):
        j = int(lbl_full[min(lbl_full.shape[0] - 1, int(v)), min(lbl_full.shape[1] - 1, int(u))])
        if j <= 0:
            continue
        if j not in long_thin:
            x, y, cw, ch, area = stats_full[j]
            if max(cw, ch) < 5 * r_px:  # too short to be a stick: skip the expensive fit
                long_thin[j] = False
            else:
                ys, xs = np.nonzero(lbl_full[y : y + ch, x : x + cw] == j)
                (_, _), (a, b), _ = cv2.minAreaRect(np.c_[xs, ys].astype(np.float32))
                long_thin[j] = bool(max(a, b) > 5 * r_px and max(a, b) / max(min(a, b), 1) > 3.5)
                # a strip hugging the table edge is a shaded cushion (balls frozen to it are real);
                # one crossing the cloth is a cue stick or an arm
                band = 3.5 * r_px
                hugs[j] = bool((cw >= ch and (y - box[1] < band or box[3] - (y + ch) < band))
                               or (ch > cw and (x - box[0] < band or box[2] - (x + cw) < band)))
        if long_thin[j]:
            suspect.add(i)
            if not hugs.get(j, False):
                crossing.add(i)
    keep = []
    for i, c in enumerate(centers):
        rail_ok = near_rail is not None and near_rail(c) and i not in crossing and _rail_ball(c, mask, r_px)
        if c[3] == "strong" and mask_hi is not None:
            # only for balls touching a cushion (mid-table balls separate fine in the normal mask);
            # judged on its own clean blob, and never part of a cue stick crossing the cloth
            if near_rail is not None and near_rail(c) and i not in crossing and _isolated_ball(c, mask_hi, r_px):
                keep.append(c)
            continue
        if i in suspect and not _isolated_ball(c, mask, r_px) and not rail_ok:
            continue
        keep.append(c)
    return keep


def _rail_ball(c, mask: np.ndarray, r_px: float) -> bool:
    """A ball frozen to a cushion: its blob merges with the cushion's shading strip, so it looks
    like an edge-touching intruder and isn't surrounded by cloth. It still has a ball-sized round
    core (not fat like a hand, not thin like a strip) and cloth around a good part of it."""
    if c[3] != "colour":
        return False
    val = c[2]  # distance-transform peak: the blob's inscribed radius here
    if not (0.75 * r_px <= val <= 1.5 * r_px):  # merged with a cushion strip it reads fat
        return False
    filled, cloth, _ = _ring_stats(c, mask, r_px)
    # (cushion-strip points also get here; the shaded-cushion check at the end removes those)
    return bool(filled > 0.9 and cloth > 0.28)


def _ring_stats(c, mask: np.ndarray, r_px: float, play: np.ndarray | None = None) -> tuple[float, float, float]:
    """(core filled fraction, cloth fraction of the on-table ring, off-table fraction of the ring)
    for a ring 1.25-1.6 radii around the centre."""
    u, v = c[0], c[1]
    core = _disc(mask.shape, u, v, 0.8 * r_px)
    if len(core[0]) == 0:
        return 0.0, 0.0, 1.0
    outer = _disc(mask.shape, u, v, 1.6 * r_px)
    yy, xx = outer
    keep = (xx - u) ** 2 + (yy - v) ** 2 >= (1.25 * r_px) ** 2
    ring = (yy[keep], xx[keep])
    filled = float(np.mean(mask[core] > 0))
    if len(ring[0]) == 0:
        return filled, 0.0, 1.0
    on = play[ring] if play is not None else np.ones(len(ring[0]), bool)
    off_frac = 1.0 - float(np.mean(on))
    cloth = 1.0 - float(np.mean(mask[ring][on] > 0)) if on.any() else 0.0
    return filled, cloth, off_frac


def _isolated_ball(c, mask: np.ndarray, r_px: float, play: np.ndarray | None = None) -> bool:
    """Round and filled, with cloth around most of it, and not sitting on the cushion line
    (a ball's centre is always at least one radius inside the nose)."""
    filled, cloth, off = _ring_stats(c, mask, r_px, play)
    # off-table ring pixels don't count as cloth: a strip along a cushion isn't "surrounded"
    return bool(filled > 0.8 and cloth * (1 - off) > 0.55 and off < 0.45)


def _disc(shape, u: float, v: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Row/col indices of pixels within r of (u, v). Usable like a boolean mask: a[_disc(...)]."""
    h, w = shape[:2]
    y0, y1 = max(0, int(v - r - 1)), min(h, int(v + r + 2))
    x0, x1 = max(0, int(u - r - 1)), min(w, int(u + r + 2))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    keep = (xx - u) ** 2 + (yy - v) ** 2 <= r * r
    return yy[keep], xx[keep]


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _apparent_radius(geo: ImageGeometry, xy: np.ndarray) -> float:
    c = geo.table_to_image(np.array([xy]))[0]
    ex = geo.table_to_image(np.array([[xy[0] + R, xy[1]], [xy[0], xy[1] + R]]))
    return float(np.mean(np.linalg.norm(ex - c, axis=1)))


def _refine_in_image(grads, uv0: np.ndarray, geo: ImageGeometry, ref_xy: np.ndarray, scale: float = 1.0):
    """Fit the ball's silhouette in the working image (where the pixels are sharpest).
    Uses the radial gradient peak along rays from the coarse centre."""
    r = _apparent_radius(geo, ref_xy) * scale
    if r < 4:
        return uv0, r, False
    gx, gy = grads
    h, w = gx.shape
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rad = np.linspace(0.6 * r, 1.4 * r, 33)
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]
    X = uv0[0] + dx * rad[None]  # (48, 33)
    Y = uv0[1] + dy * rad[None]
    xi, yi = np.round(X).astype(int), np.round(Y).astype(int)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    xi, yi = np.clip(xi, 0, w - 1), np.clip(yi, 0, h - 1)
    g = np.abs(gx[yi, xi] * dx + gy[yi, xi] * dy)
    g[~inside] = 0
    k = np.argmax(g, axis=1)
    rows = np.arange(len(ang))
    good = g[rows, k] > 20
    edge_pts = np.c_[X[rows, k], Y[rows, k]][good]
    if len(edge_pts) < 20:
        return uv0, r, False
    pts = edge_pts.astype(np.float64)
    # algebraic circle fit, then reject outliers (shadows, neighbours) and refit
    for _ in range(2):
        A = np.c_[2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))]
        b = (pts ** 2).sum(axis=1)
        cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
        rad = float(np.sqrt(max(c + cx * cx + cy * cy, 1e-9)))
        res = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - rad)
        keep = res < max(1.0, 2.0 * np.median(res))
        if keep.sum() < 16:
            break
        pts = pts[keep]
    shift = np.hypot(cx - uv0[0], cy - uv0[1])
    if shift > 0.5 * r or not (0.7 * r < rad < 1.4 * r):
        return uv0, r, False  # fit went somewhere implausible; keep the coarse centre
    return np.array([cx, cy]), rad, True


def _crop(bgr: np.ndarray, uv: np.ndarray, r: float) -> np.ndarray:
    h, w = bgr.shape[:2]
    half = int(np.ceil(1.35 * r)) + 1
    x0, y0 = int(uv[0]) - half, int(uv[1]) - half
    out = np.zeros((2 * half, 2 * half, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + 2 * half), min(h, y0 + 2 * half)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = bgr[sy0:sy1, sx0:sx1]
    return out


def infer_size(dets: list[Detection], geo: ImageGeometry) -> tuple[float, float]:
    """Ratio of fitted to expected apparent ball radius (1.0 = the assumed table size is
    right; 1.13 means the real table is one size smaller) and a 0..1 confidence."""
    # The gradient peak sits slightly inside a ball's shaded limb, so fitted radii read low.
    # 0.91 is calibrated on the synthetic set (eval/); re-calibrate on labelled real photos.
    ratios = np.array([d.fit_ratio for d in dets if d.fit_ratio is not None]) / EDGE_RADIUS_BIAS
    if len(ratios) < 3:
        return 1.0, 0.0
    med = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios - med))) / med
    return med, float(np.clip(1.0 - 8 * mad, 0, 1) * min(1.0, len(ratios) / 6))
