"""Which detection stage drops which candidate? usage: trace_detect.py image [u,v ...] (points of interest)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from accue.vision import balls  # noqa: E402
from accue.vision.pipeline import reconstruct  # noqa: E402

balls.TRACE = []
reconstruct([open(sys.argv[1], "rb").read()])
want = [tuple(map(float, a.split(","))) for a in sys.argv[2:]]
from accue.vision.ingest import load  # noqa: E402,F401
for stage, pts in balls.TRACE:
    near = {w: any((p[0] - w[0] * S) ** 2 + (p[1] - w[1] * S) ** 2 < (12 * S) ** 2 for p in pts) for S in [1.0] for w in want}
    print(f"{stage:24} n={len(pts):3}", {f"{int(w[0])},{int(w[1])}": ("yes" if v else "-") for w, v in near.items()})
