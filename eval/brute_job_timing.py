import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from engine_scenarios import scenarios  # noqa: E402
from accue.engine import brute  # noqa: E402
from accue.physics.sim import warmup  # noqa: E402
warmup()
st = scenarios()["snookered"]
layout = {b.id: (b.x, b.y) for b in st.balls}
on = sorted(layout)
for stroke in [(1.8, 0, 0), (3.2, 0, 0), (4.6, 0, 0)]:
    t = time.perf_counter()
    o = brute.sweep_job(layout, "9ft", on, st.player_group.value, [i * 6.0 for i in range(60)], stroke, None)
    print(stroke, f"{(time.perf_counter() - t) / 60 * 1000:.1f} ms/sim", len(o["hits"]))
