"""Regression tests on real images in eval/real/ (hand-labelled pixel centres in <name>.json).

Thresholds lock in current quality; tighten them as accuracy improves."""

import json
from pathlib import Path

import numpy as np
import pytest

from accue.schemas import ball_label
from accue.vision.pipeline import reconstruct

REAL = Path(__file__).resolve().parents[3] / "eval" / "real"
CASES = sorted(p for p in REAL.glob("*.json"))

# name stem -> (min balls found, max extra detections, min correct type+colour)
EXPECT = {
    "360_F_201886235_UPWtcOV6Ff5R5FzODja66Wkfac9jMAgh": (13, 0, 13),
    "billiard-table-with-balls-top-view-surface-covered-with-blue-felt-with-rolling-colored-game-spheres-vector": (7, 0, 4),
    "images": (9, 2, 9),
    # user photo: warm garage light, red cloth, strong perspective, balls frozen to the far rail
    "garage_red": (7, 0, 7),
    # same position, HD: the red stripe shows its band face-on and still reads as a solid
    "garage_red_hd": (7, 0, 6),
}


def kind(i: int) -> str:
    return "cue" if i == 0 else "8" if i == 8 else ("solid" if i < 8 else "stripe")


@pytest.mark.parametrize("label", CASES, ids=lambda p: p.stem[:24])
def test_real_image(label: Path):
    image = next(p for p in REAL.iterdir() if p.stem == label.stem and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    truth = json.loads(label.read_text())["balls"]
    resp = reconstruct([image.read_bytes()])
    im = resp.images[0]
    colours = {b.id: b.colour for b in resp.table.balls}
    used, right = set(), 0
    for t in truth:
        cands = [(np.hypot(b.u - t["u"], b.v - t["v"]), j, b) for j, b in enumerate(im.balls) if j not in used]
        if not cands:
            continue
        d, j, b = min(cands)
        if d < max(6, 0.9 * b.r):
            used.add(j)
            got = ball_label(b.id, colours.get(b.id)).split()[0]
            ok_kind = kind(b.id) == t["kind"]
            ok_col = t["kind"] in ("cue", "8") or not t.get("color") or got in t["color"]
            right += ok_kind and ok_col
            assert d < 0.35 * b.r, f"ball at ({t['u']},{t['v']}) is {d:.1f}px off"
    min_found, max_extra, min_right = EXPECT.get(label.stem, (len(truth), 1, len(truth) - 1))
    assert len(used) >= min_found
    assert len(im.balls) - len(used) <= max_extra
    assert right >= min_right
