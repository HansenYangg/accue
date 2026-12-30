"""Measure reconstruction accuracy on synthetic scenes.

    python eval/eval_vision.py --n 40 [--view top|oblique|auto] [--save out_dir]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ACCUE_DISABLE_CLAUDE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from accue.schemas import TABLE_DIMENSIONS  # noqa: E402
from accue.vision.errors import VisionError  # noqa: E402
from accue.vision.pipeline import reconstruct  # noqa: E402
from synth import render  # noqa: E402


def kind(i: int) -> str:
    """What 8-ball cares about: cue / 8 / solid / stripe, plus colour for display."""
    return "cue" if i == 0 else "8" if i == 8 else ("solid" if i < 8 else "stripe") + str(i % 8)


def group(i: int) -> str:
    return "cue" if i == 0 else "8" if i == 8 else "solid" if i < 8 else "stripe"


def evaluate(scene, resp):
    gt = scene.balls
    # compare in the true table's metres: a wrong size guess is reported separately
    pw, pl = TABLE_DIMENSIONS[resp.table.spec.size]
    w, l = TABLE_DIMENSIONS[scene.size]
    pred = {b.id: (b.x * w / pw, b.y * l / pl) for b in resp.table.balls}
    best = None
    for flip in (False, True):
        P = {i: ((w - x, l - y) if flip else (x, y)) for i, (x, y) in pred.items()}
        gi, pi = list(gt), list(P)
        if not pi:
            return dict(recall=0, fp=0, errs=[], id_ok=0, group_ok=0, n_gt=len(gt), size_ok=resp.table.spec.size == scene.size)
        D = np.array([[math.dist(gt[a], P[b]) for b in pi] for a in gi])
        r, c = linear_sum_assignment(D)
        matched = [(gi[i], pi[j], D[i, j]) for i, j in zip(r, c) if D[i, j] < 0.04]
        score = (len(matched), -sum(m[2] for m in matched))
        if best is None or score > best[0]:
            best = (score, matched, len(pi))
    _, matched, n_pred = best
    return dict(
        recall=len(matched) / len(gt),
        fp=n_pred - len(matched),
        errs=[m[2] * 1000 for m in matched],
        id_ok=sum(1 for a, b, _ in matched if kind(a) == kind(b)) / max(1, len(matched)),
        group_ok=sum(1 for a, b, _ in matched if group(a) == group(b)) / max(1, len(matched)),
        n_gt=len(gt),
        size_ok=resp.table.spec.size == scene.size,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--view", default="auto")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    if args.save:
        Path(args.save).mkdir(parents=True, exist_ok=True)

    rows, failures = [], []
    t0 = time.time()
    for k in range(args.n):
        seed = args.seed + k
        scene = render(seed, view=args.view)
        ext = ".png" if args.view == "game" else ".jpg"  # game screenshots are PNGs
        ok, buf = cv2.imencode(ext, scene.image)
        if args.save:
            cv2.imwrite(str(Path(args.save) / f"scene_{seed}.jpg"), scene.image)
        try:
            resp = reconstruct([buf.tobytes()])
        except VisionError as e:
            failures.append((seed, e.code, round(scene.tilt_deg)))
            continue
        m = evaluate(scene, resp)
        m["seed"], m["tilt"] = seed, scene.tilt_deg
        rows.append(m)
        e = m["errs"]
        print(
            f"seed {seed} tilt {scene.tilt_deg:4.0f}  balls {m['n_gt']:2d}  recall {m['recall']:.2f}  fp {m['fp']}"
            f"  err mean {np.mean(e) if e else float('nan'):5.1f} mm  max {max(e) if e else float('nan'):5.1f}"
            f"  type+colour {m['id_ok']:.2f}  size {'ok' if m['size_ok'] else 'WRONG'}"
        )
    errs = [x for r in rows for x in r["errs"]]
    print("\n==== summary ====")
    print(f"scenes {args.n}, failed {len(failures)} {failures}")
    if rows:
        print(f"recall {np.mean([r['recall'] for r in rows]):.3f}   false positives/scene {np.mean([r['fp'] for r in rows]):.2f}")
        print(f"position error mean {np.mean(errs):.1f} mm  median {np.median(errs):.1f}  p95 {np.percentile(errs, 95):.1f}  max {np.max(errs):.1f}")
        print(f"type+colour accuracy {np.mean([r['id_ok'] for r in rows]):.3f}   group (cue/8/solid/stripe) {np.mean([r['group_ok'] for r in rows]):.3f}   table size accuracy {np.mean([r['size_ok'] for r in rows]):.2f}")
    print(f"time {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
