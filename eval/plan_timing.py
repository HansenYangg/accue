"""Where does planning time go? Profiles plan() phases on one fuzz case."""
import sys, time, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from fuzz_shots import CASES  # noqa: E402
from accue.schemas import Ball, ShotRequest, TableSpec, TableState  # noqa: E402

if __name__ == "__main__":
    import accue.engine.planner as P
    from accue.engine import brute, search
    search.warm_pool()
    timings = {}
    def wrap(mod, name):
        fn = getattr(mod, name)
        def w(*a, **k):
            t = time.perf_counter(); r = fn(*a, **k)
            timings[name] = timings.get(name, 0) + time.perf_counter() - t
            return r
        setattr(mod, name, w)
    for name in ["explore_all", "find_safety", "sample_trajectory"]:
        wrap(P, name)
    wrap(brute, "search"); wrap(brute, "escape")
    for case in sys.argv[1:]:
        balls, group = CASES[case]
        st = TableState(spec=TableSpec(size="9ft"), player_group=group, balls=[Ball(id=i, x=x, y=y) for i, (x, y) in balls.items()])
        timings.clear(); t = time.perf_counter()
        r = P.plan(ShotRequest(table=st))
        print(case, f"total {time.perf_counter() - t:.1f}s", {k: round(v, 1) for k, v in timings.items()}, [s.type.value for s in r.shots])
