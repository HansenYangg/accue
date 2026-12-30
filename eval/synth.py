"""3D-aware synthetic pool-table images with exact ground truth.

Not photoreal, but geometrically honest: a pinhole camera, the bed at z=0, cushion tops
and rails at their real heights, visible cushion faces, and balls drawn as projected
spheres (so the 'ball centre is R above the cloth' effect is present in perspective views).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np

from accue.physics.sim import pocket_centers
from accue.schemas import BALL_RADIUS, TABLE_DIMENSIONS, TableSize
from accue.vision.identify import _REF_RGB

R = BALL_RADIUS
CW = 0.0508
HC = 0.0366
RAIL = 0.13
CLOTHS = [(40, 120, 60), (30, 90, 150), (25, 110, 120), (140, 40, 45), (95, 100, 105), (60, 80, 140)]


@dataclass
class Scene:
    image: np.ndarray  # BGR
    balls: dict[int, tuple[float, float]]
    size: TableSize
    tilt_deg: float
    K: np.ndarray
    Rm: np.ndarray
    t: np.ndarray


def _look_at(eye: np.ndarray, target: np.ndarray, up=np.array([0.0, 0.0, 1.0])):
    z = target - eye
    z /= np.linalg.norm(z)
    if abs(z @ up) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rm = np.vstack([x, y, z])  # world -> camera
    return Rm, -Rm @ eye


def _project(K, Rm, t, P):
    P = np.atleast_2d(P)
    c = (Rm @ P.T).T + t
    uv = (K @ c.T).T
    return uv[:, :2] / uv[:, 2:3], c[:, 2]


def _plane_H(K, Rm, t, z):
    """Homography: table plane at height z (x, y in m) -> image."""
    return K @ np.c_[Rm[:, 0], Rm[:, 1], Rm[:, 2] * z + t]


def random_layout(rng: random.Random, w: float, l: float, n: int) -> dict[int, tuple[float, float]]:
    ids = [0] + rng.sample([i for i in range(1, 16)], n - 1)
    out: dict[int, tuple[float, float]] = {}
    for bid in ids:
        for _ in range(500):
            if out and rng.random() < 0.15:  # sometimes frozen to a neighbour
                ox, oy = rng.choice(list(out.values()))
                a = rng.uniform(0, 2 * math.pi)
                p = (ox + 2.0005 * R * math.cos(a), oy + 2.0005 * R * math.sin(a))
            elif rng.random() < 0.08:  # sometimes frozen to a rail
                p = (R, rng.uniform(0.2, l - 0.2)) if rng.random() < 0.5 else (rng.uniform(0.2, w - 0.2), l - R)
            else:
                p = (rng.uniform(R + 0.01, w - R - 0.01), rng.uniform(R + 0.01, l - R - 0.01))
            if not (R <= p[0] <= w - R and R <= p[1] <= l - R):
                continue
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= 2 * R for q in out.values()):
                out[bid] = p
                break
    return out


def _texture(shape, base, rng, grain=6.0):
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, grain, shape[:2] + (1,))
    return np.clip(np.array(base, np.float32)[None, None, ::-1] + noise, 0, 255).astype(np.uint8)


def render(seed: int, view: str = "auto", size: TableSize | None = None, n_balls: int | None = None) -> Scene:
    rng = random.Random(seed)
    size = size or rng.choice(list(TableSize))
    w, l = TABLE_DIMENSIONS[size]
    n_balls = n_balls or rng.randint(4, 16)
    balls = random_layout(rng, w, l, n_balls)
    cloth = rng.choice(CLOTHS)
    cloth = tuple(int(np.clip(c * rng.uniform(0.85, 1.15), 0, 255)) for c in cloth)
    if view == "photo":  # hard real-world photo: a top or oblique render, then degraded
        base = render(seed, view=rng.choice(["top", "top", "oblique"]), size=size, n_balls=n_balls)
        return _degrade_photo(base, rng)
    if view == "game":  # game tables: green/blue/teal cloth
        return _render_game(rng, seed, balls, size, rng.choice([(40, 120, 60), (30, 90, 150), (25, 110, 120), (35, 125, 85)]))

    portrait = rng.random() < 0.3
    W, H = (1200, 1600) if portrait else (1600, 1200)
    fov = math.radians(rng.uniform(55, 72))
    f = 0.5 * max(W, H) / math.tan(fov / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    center = np.array([w / 2, l / 2, 0.0])
    if view == "auto":
        view = rng.choice(["top", "top", "oblique"])
    span = l + 2 * (CW + RAIL)
    if view == "top":
        dist = span / 2 / math.tan(fov / 2) * rng.uniform(1.12, 1.3)
        tilt = math.radians(rng.uniform(0, 12))
    else:
        dist = span / 2 / math.tan(fov / 2) * rng.uniform(1.05, 1.25)
        tilt = math.radians(rng.uniform(25, 55))
    yaw = rng.uniform(0, 2 * math.pi) if view == "oblique" else rng.choice([0, math.pi / 2, math.pi, 1.5 * math.pi]) + rng.uniform(-0.1, 0.1)
    eye = center + dist * np.array([math.sin(tilt) * math.cos(yaw), math.sin(tilt) * math.sin(yaw), math.cos(tilt)])
    target = center + np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0])
    # up vector aligned with the long axis keeps the table filling the frame
    up = np.array([0.0, 1.0, 0.0]) if (not portrait) ^ (abs(math.cos(yaw)) > 0.7) else np.array([1.0, 0.0, 0.0])
    Rm, t = _look_at(eye, target, up)
    # nudge so the whole table is in frame: shrink until it fits
    corners = np.array([[x, y, 0.04] for x in (-CW - RAIL, w + CW + RAIL) for y in (-CW - RAIL, l + CW + RAIL)])
    for _ in range(30):
        uv, _ = _project(K, Rm, t, corners)
        if uv[:, 0].min() > 20 and uv[:, 1].min() > 20 and uv[:, 0].max() < W - 20 and uv[:, 1].max() < H - 20:
            break
        eye = center + (eye - center) * 1.07
        Rm, t = _look_at(eye, target, up)

    img = _texture((H, W, 3), rng.choice([(40, 38, 36), (70, 60, 50), (25, 28, 32), (120, 110, 100)]), rng, 10)

    def warp(tex_bgr, z, x0, y0, x1, y1, s=900):
        """Paste a top-down texture covering [x0,x1]x[y0,y1] at height z."""
        tw, th = tex_bgr.shape[1], tex_bgr.shape[0]
        A = np.array([[(x1 - x0) / tw, 0, x0], [0, (y1 - y0) / th, y0], [0, 0, 1.0]])
        Hm = _plane_H(K, Rm, t, z) @ A
        out = cv2.warpPerspective(tex_bgr, Hm, (W, H), flags=cv2.INTER_LINEAR)
        m = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST)
        img[m > 0] = out[m > 0]

    s = 900  # texture px per metre
    def tex_rect(x0, y0, x1, y1, color, grain=5.0):
        return _texture((int((y1 - y0) * s), int((x1 - x0) * s), 3), color, rng, grain)

    pockets = pocket_centers(size.value)
    wood = rng.choice([(70, 40, 20), (45, 28, 18), (110, 70, 40), (30, 30, 30)])

    # rails (outer ring) at z = HC + 0.005
    rail_tex = tex_rect(-CW - RAIL, -CW - RAIL, w + CW + RAIL, l + CW + RAIL, wood, 8)
    warp(rail_tex, HC + 0.005, -CW - RAIL, -CW - RAIL, w + CW + RAIL, l + CW + RAIL)
    # bed at z = 0 with a light fall-off
    bed = tex_rect(0, 0, w, l, cloth, 4).astype(np.float32)
    yy, xx = np.mgrid[0 : bed.shape[0], 0 : bed.shape[1]]
    fall = 1.0 - 0.18 * (((xx / bed.shape[1] - 0.5) ** 2 + (yy / bed.shape[0] - 0.5) ** 2) * 2)
    bed = np.clip(bed * fall[..., None], 0, 255).astype(np.uint8)
    # ball shadows on the bed (light from above, slight offset)
    light_off = np.array([rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01)])
    for (bx, by) in balls.values():
        cx, cy = int((bx + light_off[0]) * s), int((by + light_off[1]) * s)
        cv2.circle(bed, (cx, cy), int(R * s * 1.05), tuple(int(c * 0.45) for c in cloth[::-1]), -1, cv2.LINE_AA)
    warp(bed, 0.0, 0, 0, w, l)
    # cushion faces (visible ones) as quads between z=0 and z=HC along each nose
    face_col = tuple(int(c * 0.72) for c in cloth[::-1])
    for (a, b) in [((0, 0), (w, 0)), ((w, 0), (w, l)), ((w, l), (0, l)), ((0, l), (0, 0))]:
        quad = np.array([[a[0], a[1], 0], [b[0], b[1], 0], [b[0], b[1], HC], [a[0], a[1], HC]])
        uv, _ = _project(K, Rm, t, quad)
        cv2.fillConvexPoly(img, uv.astype(np.int32), face_col, cv2.LINE_AA)
    # cushion tops at z = HC: a frame of cloth around the bed (drawn as 4 strips)
    top_col = tuple(int(c * 1.06) for c in cloth)
    for x0, y0, x1, y1 in [(-CW, -CW, w + CW, 0), (-CW, l, w + CW, l + CW), (-CW, 0, 0, l), (w, 0, w + CW, l)]:
        warp(tex_rect(x0, y0, x1, y1, top_col, 4), HC, x0, y0, x1, y1)
    # pockets: dark holes through the cushion layer
    for pid, (px, py) in pockets.items():
        ring = np.array([[px + 0.06 * math.cos(a), py + 0.06 * math.sin(a), HC] for a in np.linspace(0, 2 * math.pi, 40)])
        uv, _ = _project(K, Rm, t, ring)
        cv2.fillPoly(img, [uv.astype(np.int32)], (12, 12, 12), cv2.LINE_AA)
    # diamonds on rails
    for k in range(1, 8):
        for x in (-CW - RAIL / 2, w + CW + RAIL / 2):
            uv, _ = _project(K, Rm, t, np.array([[x, l * k / 8, HC + 0.006]]))
            cv2.circle(img, tuple(int(c) for c in uv[0]), 3, (220, 220, 225), -1, cv2.LINE_AA)

    # balls: projected spheres, far to near
    order = sorted(balls.items(), key=lambda kv: -_project(K, Rm, t, np.array([[*kv[1], R]]))[1][0])
    for bid, (bx, by) in order:
        uv, depth = _project(K, Rm, t, np.array([[bx, by, R]]))
        cu, cv_ = uv[0]
        r = f * R / depth[0]
        _draw_ball(img, bid, cu, cv_, r, rng)

    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.1))
    img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.15) + np.random.default_rng(seed).normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(80, 95)])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    tilt_deg = math.degrees(math.acos(min(1, abs(Rm[2, 2]))))
    return Scene(img, balls, size, tilt_deg, K, Rm, t)


def _draw_ball(img, bid, cu, cv_, r, rng):
    r_i = max(2, int(round(r)))
    pad = r_i + 3
    x0, y0 = int(cu) - pad, int(cv_) - pad
    size = 2 * pad + 1
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx, dy = (xx + x0 - cu) / r, (yy + y0 - cv_) / r
    rr = np.sqrt(dx * dx + dy * dy)
    inside = rr <= 1.0
    if bid == 0:
        base = np.full((size, size, 3), 238, np.float32)
    elif bid == 8:
        base = np.full((size, size, 3), 18, np.float32)
    else:
        col = np.array(_REF_RGB[bid if bid < 8 else bid - 8], np.float32)[::-1] * rng.uniform(0.85, 1.1)
        base = np.empty((size, size, 3), np.float32)
        base[:] = col
        if bid > 8:  # stripe: coloured band, white caps
            ang = rng.uniform(0, math.pi)
            off = rng.uniform(-0.35, 0.35)
            band = np.abs(dx * math.cos(ang) + dy * math.sin(ang) - off) < 0.5
            base[~band] = 238
        else:  # number circle
            ox, oy = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4)
            base[np.hypot(dx - ox, dy - oy) < 0.38] = 238
    shade = np.clip(1.05 - 0.45 * rr**2, 0, 1)[..., None]
    spec = np.exp(-(((dx + 0.35) ** 2 + (dy + 0.35) ** 2) / 0.02))[..., None] * 200
    ball = np.clip(base * shade + spec, 0, 255)
    alpha = np.clip((1.0 - rr) * r, 0, 1)[..., None]  # 1px anti-aliased edge
    H, W = img.shape[:2]
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + size), min(H, y0 + size)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    region = img[sy0:sy1, sx0:sx1].astype(np.float32)
    a = alpha[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
    b = ball[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
    img[sy0:sy1, sx0:sx1] = (region * (1 - a) + b * a).astype(np.uint8)


# ------------------------------------------------------------------ mobile-game screenshots


def _render_game(rng: random.Random, seed: int, balls, size: TableSize, cloth) -> Scene:
    """Top-down game screenshot in the style of popular mobile pool games: thick darker
    cushions with a shadow line at the nose, red wood rails, netted pockets, a cue stick
    and gloved hand, an aim line and a hollow ghost-ball ring. Orthographic, PNG-like."""
    w, l = TABLE_DIMENSIONS[size]
    W, H = 1280, 720
    s = rng.uniform(0.88, 0.97) * min(W / (l + 2 * (CW + 0.09)), H / (w + 2 * (CW + 0.09)))
    ox = (W - l * s) / 2 + rng.uniform(-10, 10)
    oy = (H - w * s) / 2 + rng.uniform(-6, 6)

    def P(x, y):  # table (x, y) -> image px; long axis horizontal, +x down (no mirroring)
        return (ox + y * s, oy + x * s)

    def ip(pt):
        return (int(round(pt[0])), int(round(pt[1])))

    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (40, 28, 18)
    rail = rng.choice([(40, 30, 120), (30, 45, 90), (35, 35, 40)])  # BGR: red wood / brown / black
    cw_g = CW * rng.uniform(1.0, 1.35)  # game cushions look thicker
    m = cw_g + 0.09
    cv2.rectangle(img, ip(P(-m, -m)), ip(P(w + m, l + m)), rail, -1, cv2.LINE_AA)
    cloth_bgr = tuple(int(c) for c in cloth[::-1])
    cush = tuple(int(c * 0.72) for c in cloth_bgr)
    cv2.rectangle(img, ip(P(-cw_g, -cw_g)), ip(P(w + cw_g, l + cw_g)), cush, -1, cv2.LINE_AA)
    bed = _texture((int(w * s) + 1, int(l * s) + 1, 3), cloth, rng, 3)
    yy, xx = np.mgrid[0 : bed.shape[0], 0 : bed.shape[1]]
    fall = 1.05 - 0.2 * (((xx / bed.shape[1] - 0.5) ** 2 + (yy / bed.shape[0] - 0.5) ** 2) * 2)
    bed = np.clip(bed * fall[..., None], 0, 255).astype(np.uint8)
    x0, y0 = ip(P(0, 0))
    img[y0 : y0 + bed.shape[0], x0 : x0 + bed.shape[1]] = bed[: H - y0, : W - x0]
    # dark shadow line along the cushion noses
    cv2.rectangle(img, ip(P(0, 0)), ip(P(w, l)), tuple(int(c * 0.45) for c in cloth_bgr), max(2, int(0.006 * s)), cv2.LINE_AA)
    for k in range(1, 8):
        if k != 4:
            for x in (-cw_g - 0.045, w + cw_g + 0.045):
                cv2.circle(img, ip(P(x, l * k / 8)), 3, (235, 235, 235), -1, cv2.LINE_AA)
    for (px, py) in pocket_centers(size.value).values():
        c = ip(P(px, py))
        r = int(0.058 * s)
        cv2.circle(img, c, r, (10, 10, 10), -1, cv2.LINE_AA)
        for d in range(-r, r, max(3, r // 4)):  # white net mesh
            cv2.line(img, (c[0] + d, c[1] - r), (c[0] + d + r, c[1] + r), (200, 200, 200), 1, cv2.LINE_AA)
            cv2.line(img, (c[0] + d + r, c[1] - r), (c[0] + d, c[1] + r), (200, 200, 200), 1, cv2.LINE_AA)
        cv2.circle(img, c, r, (10, 10, 10), max(2, r // 5), cv2.LINE_AA)

    for bid, (bx, by) in balls.items():  # soft shadows
        cv2.circle(img, ip(P(bx + 0.006, by + 0.006)), int(R * s * 1.05), tuple(int(c * 0.6) for c in cloth_bgr), -1, cv2.LINE_AA)
    for bid, (bx, by) in balls.items():
        u, v = P(bx, by)
        _draw_ball(img, bid, u, v, R * s, rng)

    # aim line + ghost ring towards a random object ball
    cue = balls[0]
    others = [b for b in balls if b != 0]
    if others and rng.random() < 0.85:
        tx, ty = balls[rng.choice(others)]
        d = np.array([tx - cue[0], ty - cue[1]])
        d /= np.linalg.norm(d) + 1e-9
        ghost = (tx - d[0] * 2 * R, ty - d[1] * 2 * R)
        cv2.line(img, ip(P(*cue)), ip(P(*ghost)), (245, 245, 245), 2, cv2.LINE_AA)
        cv2.circle(img, ip(P(*ghost)), int(R * s), (245, 245, 245), 2, cv2.LINE_AA)
        # cue stick + hand behind the cue ball
        back = (cue[0] - d[0] * 1.3, cue[1] - d[1] * 1.3)
        tip = (cue[0] - d[0] * 0.035, cue[1] - d[1] * 0.035)
        cv2.line(img, ip(P(*tip)), ip(P(*back)), (150, 190, 220), max(3, int(0.012 * s)), cv2.LINE_AA)
        mid = (cue[0] - d[0] * 0.45, cue[1] - d[1] * 0.45)
        cv2.line(img, ip(P(*mid)), ip(P(*back)), (25, 25, 30), max(4, int(0.02 * s)), cv2.LINE_AA)
        hand = (cue[0] - d[0] * 0.3, cue[1] - d[1] * 0.3)
        cv2.ellipse(img, ip(P(*hand)), (int(0.06 * s), int(0.035 * s)), float(np.degrees(np.arctan2(d[0], d[1]))), 0, 360, (30, 30, 35), -1, cv2.LINE_AA)

    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    return Scene(img, balls, size, 0.0, np.eye(3), np.eye(3), np.zeros(3))


def _degrade_photo(scene: Scene, rng: random.Random) -> Scene:
    """Make a clean render look like a phone photo of a real table: uneven lamp light,
    a player's arm and cue reaching in, white balance, blur and noise."""
    img = scene.image.astype(np.float32)
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # three lamp pools along the long image axis + strong vignette
    light = np.zeros((H, W), np.float32)
    horizontal = W >= H
    for k in (-1, 0, 1):
        cx = W / 2 + (k * W / 3.2 if horizontal else 0)
        cy = H / 2 + (0 if horizontal else k * H / 3.2)
        light += np.exp(-(((xx - cx) / (W * 0.28)) ** 2 + ((yy - cy) / (H * 0.38)) ** 2))
    light = 0.55 + 0.6 * light / light.max()
    vig = 1 - 0.45 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    img *= (light * np.clip(vig, 0.3, 1))[..., None]
    # white balance drift
    img *= np.array([rng.uniform(0.85, 1.1), rng.uniform(0.95, 1.05), rng.uniform(0.9, 1.18)], np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    # a player's arm + cue reaching in from an image edge, toward the cue ball
    if rng.random() < 0.7:
        uv = _project(scene.K, scene.Rm, scene.t, np.array([[*scene.balls[0], R]]))[0][0]
        edge = rng.choice(["bottom", "right", "left"])
        start = {"bottom": (rng.uniform(0.3, 0.9) * W, H + 40), "right": (W + 40, rng.uniform(0.4, 0.9) * H),
                 "left": (-40, rng.uniform(0.4, 0.9) * H)}[edge]
        d = np.array(uv) - np.array(start)
        d /= np.linalg.norm(d) + 1e-9
        tip = np.array(uv) - d * rng.uniform(14, 40)
        cv2.line(img, tuple(int(c) for c in start), tuple(int(c) for c in tip), (150, 185, 215), rng.randint(5, 8), cv2.LINE_AA)
        hand = np.array(start) + d * rng.uniform(0.35, 0.6) * np.linalg.norm(np.array(uv) - np.array(start))
        skin = tuple(int(c) for c in rng.choice([(140, 170, 210), (90, 120, 160), (40, 40, 45)]))
        cv2.line(img, tuple(int(c) for c in start), tuple(int(c) for c in hand), skin, rng.randint(40, 70), cv2.LINE_AA)
        cv2.ellipse(img, tuple(int(c) for c in hand), (32, 20), float(np.degrees(np.arctan2(d[1], d[0]))), 0, 360, skin, -1, cv2.LINE_AA)
    if rng.random() < 0.5:  # slight motion blur
        k = rng.randint(3, 6)
        kern = np.zeros((k, k), np.float32)
        kern[k // 2, :] = 1.0 / k
        img = cv2.filter2D(img, -1, kern)
    img = np.clip(img.astype(np.float32) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 90)])
    return Scene(cv2.imdecode(buf, cv2.IMREAD_COLOR), scene.balls, scene.size, scene.tilt_deg, scene.K, scene.Rm, scene.t)
