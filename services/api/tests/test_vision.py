"""Vision regression tests on synthetic scenes (exact ground truth) + invalid inputs."""

import io
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "eval"))

from synth import render  # noqa: E402

from accue.schemas import TABLE_DIMENSIONS, TableSize  # noqa: E402
from accue.vision.errors import VisionError  # noqa: E402
from accue.vision.pipeline import reconstruct  # noqa: E402


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes()


def _errors_mm(scene, resp):
    pw, pl = TABLE_DIMENSIONS[resp.table.spec.size]
    w, l = TABLE_DIMENSIONS[scene.size]
    best = None
    for flip in (False, True):
        errs, ids = [], 0
        for b in resp.table.balls:
            x, y = b.x * w / pw, b.y * l / pl
            if flip:
                x, y = w - x, l - y
            gid, (gx, gy) = min(scene.balls.items(), key=lambda kv: math.dist(kv[1], (x, y)))
            e = math.dist((gx, gy), (x, y)) * 1000
            errs.append(e)
            if e < 20:  # identity only for detections that are a real ball
                ids += (gid % 8, gid < 8, gid in (0, 8)) == (b.id % 8, b.id < 8, b.id in (0, 8))  # type+colour
        if best is None or np.median(errs) < np.median(best[0]):
            best = (errs, ids)
    return best


@pytest.mark.parametrize(
    "seed,view",
    [(1001, "top"), (1005, "top"), (1007, "top"), (2006, "oblique"), (2019, "oblique"), (3001, "game"), (3004, "game"), (3010, "game")],
)
def test_reconstruction_accuracy(seed, view):
    scene = render(seed, view=view)
    data = cv2.imencode(".png", scene.image)[1].tobytes() if view == "game" else _jpeg(scene.image)
    resp = reconstruct([data])
    assert resp.table is not None
    errs, id_ok = _errors_mm(scene, resp)
    matched = sum(1 for e in errs if e < 20)
    assert matched >= 0.9 * len(scene.balls)
    assert len(resp.table.balls) - matched <= 2  # phantoms
    assert np.median(errs) < 10.0
    assert id_ok >= 0.7 * matched


def test_multi_image_same_position_fuses():
    a = render(1005, view="top")
    b = render(1005, view="oblique")  # same seed -> same layout & table, different camera
    assert a.balls == b.balls
    resp = reconstruct([_jpeg(a.image), _jpeg(b.image)])
    assert resp.conflict is None
    errs, _ = _errors_mm(a, resp)
    assert np.median(errs) < 10.0


def test_multi_image_different_positions_conflict():
    a = render(1005, view="top", size=TableSize.nine)
    b = render(1100, view="top", size=TableSize.nine)
    resp = reconstruct([_jpeg(a.image), _jpeg(b.image)])
    assert resp.conflict is not None
    assert sorted(resp.conflict.images) == [0, 1]


def test_not_an_image():
    with pytest.raises(VisionError) as e:
        reconstruct([b"definitely not an image"])
    assert e.value.code == "unreadable_image"


def test_tiny_image():
    buf = io.BytesIO()
    Image.new("RGB", (100, 80), (20, 120, 60)).save(buf, "PNG")
    with pytest.raises(VisionError) as e:
        reconstruct([buf.getvalue()])
    assert e.value.code == "image_too_small"


def test_no_table_in_noise():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (900, 1200, 3), dtype=np.uint8)
    with pytest.raises(VisionError) as e:
        reconstruct([_jpeg(noise)])
    assert e.value.code in ("no_table", "table_not_rectangular", "table_cut_off", "not_pool")


def test_cropped_table_is_rejected():
    scene = render(1001, view="top")
    h, w = scene.image.shape[:2]
    with pytest.raises(VisionError) as e:
        reconstruct([_jpeg(scene.image[:, : w // 2])])
    assert e.value.code == "table_cut_off"


def test_manual_corners_rescue_bad_outline():
    """Grey cloth on a grey floor fools the outline; user-placed corners must fix it."""
    from synth import _project

    scene = render(4018, view="photo")
    w, l = TABLE_DIMENSIONS[scene.size]
    noses = np.array([[0, 0, 0.0366], [w, 0, 0.0366], [w, l, 0.0366], [0, l, 0.0366]])
    corners = _project(scene.K, scene.Rm, scene.t, noses)[0].tolist()
    resp = reconstruct([_jpeg(scene.image)], [corners])
    errs, _ = _errors_mm(scene, resp)
    near = [e for e in errs if e < 20]
    assert len(near) >= 0.8 * len(scene.balls)
    assert np.median(near) < 10
