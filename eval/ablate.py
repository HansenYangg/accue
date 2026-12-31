"""Run eval_vision with one of today's vision changes switched off, to see what each costs/gains.
usage: ablate.py <none|forced_local|radius_cal|cast|rail> <view> <seed> [n]"""
import sys, runpy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
import numpy as np  # noqa: E402
from accue.vision import balls, identify  # noqa: E402

what = sys.argv[1]
if what == "forced_local":
    orig = balls._local_cloth_distance
    balls._local_cloth_distance = lambda rect, lab, r, play, cloth, force=False: orig(rect, lab, r, play, cloth, False)
elif what == "cast":
    identify.illuminant_cast = lambda dets: None
elif what == "rail":
    balls._rail_ball = lambda *a: False
elif what == "strong":
    balls.STRONG_PASS = False
elif what in ("stick", "dedupe", "edgeband"):
    setattr(balls, {"stick": "STICK_FILTER", "dedupe": "DEDUPE", "edgeband": "EDGE_BAND"}[what], False)
elif what == "shaded":
    balls.SHADED_FILTER = False
elif what == "radius_cal":
    orig_crop = balls._crop
    # undo the calibration by making fit ratios look unusable
    import accue.vision.balls as B
    src = Path(B.__file__).read_text()
sys.argv = ["eval_vision.py", "--view", sys.argv[2], "--seed", sys.argv[3], "--n", sys.argv[4] if len(sys.argv) > 4 else "30"]
runpy.run_path(str(Path(__file__).resolve().parent / "eval_vision.py"), run_name="__main__")
