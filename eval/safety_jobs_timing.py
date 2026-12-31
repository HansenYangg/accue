import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from fuzz_shots import CASES  # noqa: E402
from accue.engine.safety import SAFETY_SPEEDS, safety_job, safety_mc_job  # noqa: E402
from accue.physics.sim import warmup  # noqa: E402
warmup()
balls, group = CASES[sys.argv[1] if len(sys.argv) > 1 else "frozen rails"]
on = sorted(balls)
best = []
for t_ in (1, 2):
    for v0 in SAFETY_SPEEDS:
        t = time.perf_counter()
        out = safety_job(balls, "9ft", t_, on, group, v0, 1.27, 2.54)
        best += out
        print(f"target {t_} v0 {v0}: {time.perf_counter() - t:.2f}s ({len(out)})")
t = time.perf_counter()
m = safety_mc_job(balls, "9ft", best[0], on, group, "intermediate", 1)
print(f"one MC job: {time.perf_counter() - t:.2f}s")
