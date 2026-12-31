"""Robustness check: every labelled real image, re-run under everyday variations (resize, JPEG,
brightness, slight crop). A solid pipeline gives the same answer each time.
usage: consistency.py [name-substring]"""
import json, sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from accue.schemas import ball_label  # noqa: E402
from accue.vision.errors import VisionError  # noqa: E402
from accue.vision.pipeline import reconstruct  # noqa: E402

REAL = Path(__file__).resolve().parent / "real"


def kind(i):
    return "cue" if i == 0 else "8" if i == 8 else ("solid" if i < 8 else "stripe")


def variants(img):
    h, w = img.shape[:2]
    out = {"original": (img, 1.0, 0, 0)}
    for s in (0.7, 1.4):
        out[f"scale {s}"] = (cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), s, 0, 0)
    for q in (60, 85):
        out[f"jpeg {q}"] = (cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1), 1.0, 0, 0)
    for g in (0.8, 1.2):
        out[f"bright {g}"] = (np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8), 1.0, 0, 0)
    dx, dy = int(0.03 * w), int(0.03 * h)
    out["crop 3%"] = (img[dy : h - dy, dx : w - dx], 1.0, dx, dy)
    return out


def score(im_bytes, truth, s, dx, dy):
    try:
        r = reconstruct([im_bytes])
    except VisionError as e:
        return None, e.code
    im = r.images[0]
    col = {b.id: b.colour for b in r.table.balls}
    used, right = set(), 0
    for t in truth:
        tu, tv = t["u"] * s - dx * 1.0, t["v"] * s - dy * 1.0
        if dx or dy:
            tu, tv = t["u"] - dx, t["v"] - dy
        cands = [(np.hypot(b.u - tu, b.v - tv), j, b) for j, b in enumerate(im.balls) if j not in used]
        if not cands:
            continue
        d, j, b = min(cands)
        if d < max(6 * s, 0.9 * b.r):
            used.add(j)
            got = ball_label(b.id, col.get(b.id)).split()[0]
            right += kind(b.id) == t["kind"] and (t["kind"] in ("cue", "8") or not t.get("color") or got in t["color"])
    extras = [(round(b.u), round(b.v)) for j, b in enumerate(im.balls) if j not in used]
    return (len(used), right, len(im.balls) - len(used), extras), None


if __name__ == "__main__":
    flt = sys.argv[1] if len(sys.argv) > 1 else ""
    total = {"runs": 0, "perfect": 0}
    for label in sorted(REAL.glob("*.json")):
        if flt not in label.stem:
            continue
        image = next(p for p in REAL.iterdir() if p.stem == label.stem and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
        truth = json.loads(label.read_text())["balls"]
        img = cv2.imdecode(np.fromfile(str(image), np.uint8), 1)
        print(f"{label.stem[:34]} ({len(truth)} balls)")
        for name, (v, s, dx, dy) in variants(img).items():
            res, err = score(cv2.imencode(".png", v)[1].tobytes(), truth, s, dx, dy)
            total["runs"] += 1
            if err:
                print(f"   {name:12} ERROR {err}")
                continue
            found, right, extra, where = res
            ok = found == len(truth) and extra == 0
            total["perfect"] += ok and right == len(truth)
            print(f"   {name:12} found {found}/{len(truth)}  right {right}  extra {extra}{'' if ok else '   <-- ' + str(where)}")
    print(f"perfect runs {total['perfect']}/{total['runs']}")
