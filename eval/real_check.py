"""Run the pipeline on eval/real images and draw what it found (eval/out/real/)."""
import os, sys, json
from pathlib import Path
os.environ.setdefault("ACCUE_DISABLE_CLAUDE", "1")
import cv2, numpy as np
from accue.vision.errors import VisionError
from accue.vision.pipeline import reconstruct
from accue.schemas import ball_label

REAL = Path(__file__).resolve().parent / "real"
OUT = Path(__file__).resolve().parent / "out" / "real"
OUT.mkdir(parents=True, exist_ok=True)

def kind(i):
    return "cue" if i == 0 else "8" if i == 8 else ("solid" if i < 8 else "stripe")

def main():
    summary = []
    for p in sorted(REAL.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".heic"):
            continue
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        try:
            r = reconstruct([p.read_bytes()])
        except VisionError as e:
            print(f"{p.name}: ERROR {e.code}: {e.message}")
            continue
        im = r.images[0]
        vis = img.copy()
        if im.play_corners:
            cv2.polylines(vis, [np.array(im.play_corners, np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA)
        for b in im.balls:
            c = (int(b.u), int(b.v))
            cv2.circle(vis, c, int(b.r * 1.3), (0, 0, 255) if b.confidence < 0.6 else (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(vis, ball_label(b.id).replace(" solid", "").replace(" stripe", "/s"), (c[0] + 6, c[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / (p.stem[:40] + ".png")), vis)
        col = {b.id: b.colour for b in r.table.balls}
        found = [(ball_label(b.id, col.get(b.id)), round(b.u), round(b.v)) for b in sorted(im.balls, key=lambda b: b.u)]
        print(f"{p.name[:40]}: size {r.table.spec.size.value} tilt {im.tilt_deg} n={len(found)}")
        for f in found:
            print("    ", f)
        gt = p.with_suffix(".json")
        if gt.exists():
            truth = json.loads(gt.read_text())["balls"]
            used, hits, errs = set(), 0, []
            for t in truth:
                best = None
                for j, b in enumerate(im.balls):
                    if j in used:
                        continue
                    d = float(np.hypot(b.u - t["u"], b.v - t["v"]))
                    if best is None or d < best[0]:
                        best = (d, j, b)
                if best and best[0] < max(6, 0.9 * best[2].r):
                    used.add(best[1]); errs.append(best[0] / best[2].r)
                    got = ball_label(best[2].id, col.get(best[2].id)).split()[0]
                    ok = kind(best[2].id) == t["kind"] and (t["kind"] in ("cue", "8") or not t.get("color") or got in t["color"])
                    hits += ok
                    if not ok:
                        print(f"      wrong: ({t['u']},{t['v']}) is {t['kind']} {t.get('color')} -> {ball_label(best[2].id, col.get(best[2].id))}")
            fp = len(im.balls) - len(used)
            missed = [ (t['u'], t['v'], t['kind']) for t in truth if not any(np.hypot(im.balls[j].u - t['u'], im.balls[j].v - t['v']) < max(6, 0.9 * im.balls[j].r) for j in used)]
            extra = [(round(b.u), round(b.v)) for j, b in enumerate(im.balls) if j not in used]
            if missed: print("      missed:", missed)
            if extra: print("      extra:", extra)
            print(f"   GT: found {len(used)}/{len(truth)}  type+colour right {hits}/{len(used)}  extra {fp}  "
                  f"centre err {np.mean(errs) if errs else float('nan'):.2f} ball radii")
            summary.append((p.name[:30], len(used), len(truth), hits, fp))
    for s in summary:
        print("SUMMARY", s)

if __name__ == "__main__":
    main()
