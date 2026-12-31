import cProfile, pstats, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from fuzz_shots import CASES  # noqa: E402
from accue.engine.safety import safety_job  # noqa: E402
from accue.physics.sim import warmup  # noqa: E402
warmup()
balls, group = CASES["frozen rails"]
on = sorted(balls)
t = time.perf_counter()
pr = cProfile.Profile(); pr.enable()
out = safety_job(balls, "9ft", 1, on, group, 1.45, 1.27, 2.54)
pr.disable()
print(f"one job {time.perf_counter() - t:.2f}s, {len(out)} results")
pstats.Stats(pr).sort_stats("cumulative").print_stats(14)
