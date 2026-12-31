import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from fuzz_shots import CASES  # noqa: E402
from accue.engine.safety import SAFETY_SPEEDS, safety_job  # noqa: E402
from accue.physics.sim import warmup, _run  # noqa: E402
import pooltool as pt  # noqa: E402
warmup()
balls, group = CASES["frozen rails"]
on = sorted(balls)
vs = [v for t_ in (1, 2) for v0 in SAFETY_SPEEDS for v in safety_job(balls, "9ft", t_, on, group, v0, 1.27, 2.54)]
rng = np.random.default_rng(0)
worst = []
for v in vs[:12]:
    for _ in range(6):
        phi = v["phi"] + rng.normal(0, 0.22)
        t = time.perf_counter()
        s = _run(balls, "9ft", phi, v["v0"], v["a"], v["b"], 0.0)
        dt = time.perf_counter() - t
        worst.append((dt, len(s.events), round(float(s.t), 1), v["route"], v["v0"], v["target"]))
worst.sort(reverse=True)
for w in worst[:6]:
    print(f"{w[0]:.2f}s events={w[1]} sim_t={w[2]} route={w[3]} v0={w[4]} target={w[5]}")
print("median", round(sorted(x[0] for x in worst)[len(worst)//2], 3))
