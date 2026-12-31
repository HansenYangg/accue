"""Fuzz the two endpoints' cores for unexpected exceptions (anything but a clean VisionError /
validation error would surface to users as a 500)."""
import random, sys, traceback
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from synth import render  # noqa: E402

if __name__ == "__main__":
    from accue.vision.errors import VisionError
    from accue.vision.pipeline import reconstruct
    rng = np.random.default_rng(3)
    blobs = []
    for i in range(6):
        blobs.append(("noise", cv2.imencode(".png", rng.integers(0, 255, (300 + 50 * i, 400, 3), dtype=np.uint8))[1].tobytes()))
    blobs.append(("flat green", cv2.imencode(".jpg", np.full((600, 900, 3), (40, 120, 30), np.uint8))[1].tobytes()))
    blobs.append(("tiny", cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()))
    blobs.append(("huge", cv2.imencode(".jpg", np.full((5000, 7000, 3), 128, np.uint8))[1].tobytes()))
    blobs.append(("corrupt", b"\xff\xd8\xff" + bytes(rng.integers(0, 255, 5000, dtype=np.uint8))))
    blobs.append(("empty", b""))
    for seed in range(1100, 1112):
        view = ["top", "oblique", "game", "photo"][seed % 4]
        im = render(seed, view=view).image
        if seed % 3 == 0:  # crop part of the table away
            im = im[: im.shape[0] // 2]
        blobs.append((f"synth {view} {seed}", cv2.imencode(".png", im)[1].tobytes()))
    bad = 0
    for name, b in blobs:
        try:
            r = reconstruct([b])
            print(f"ok    {name}: {len(r.table.balls) if r.table else 0} balls")
        except VisionError as e:
            print(f"clean {name}: {e.code}")
        except Exception:
            bad += 1
            print(f"CRASH {name}:\n{traceback.format_exc()[-1500:]}")
    # multi-image combos
    for k in range(4):
        pair = [blobs[-1 - k][1], blobs[-5 - k][1]]
        try:
            reconstruct(pair)
            print(f"ok    pair {k}")
        except VisionError as e:
            print(f"clean pair {k}: {e.code}")
        except Exception:
            bad += 1
            print(f"CRASH pair {k}:\n{traceback.format_exc()[-1500:]}")
    print("crashes:", bad)
