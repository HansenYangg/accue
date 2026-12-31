import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from fuzz_shots import CASES  # noqa: E402


def timed(fn, *a):
    import time as _t
    t = _t.perf_counter(); fn(*a); return _t.perf_counter() - t


if __name__ == "__main__":
    from accue.engine.safety import safety_job
    from accue.engine.search import warm_pool, get_pool
    from accue.physics.sim import warmup
    warm_pool(); warmup()
    balls, group = CASES["frozen rails"]
    args = (balls, "9ft", 1, sorted(balls), group, 2.1, 1.27, 2.54)
    print("local", round(timed(safety_job, *args), 2))
    pool = get_pool()
    print("one in worker", round(pool.submit(timed, safety_job, *args).result(), 2))
    t = time.perf_counter()
    fs = [pool.submit(timed, safety_job, *args) for _ in range(10)]
    print("10 parallel, each:", [round(f.result(), 2) for f in fs], f"wall {time.perf_counter() - t:.2f}s")
