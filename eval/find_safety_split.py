import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from fuzz_shots import CASES  # noqa: E402

if __name__ == "__main__":
    import accue.engine.planner as P
    from accue.engine.search import warm_pool
    from accue.engine.rules import ShotContext
    from accue.schemas import PlayerGroup, SkillLevel
    warm_pool()
    orig = P._map
    def m(fn, args):
        t = time.perf_counter(); r = orig(fn, args)
        print(f"  _map {fn.__name__} x{len(args)}: {time.perf_counter() - t:.1f}s")
        return r
    P._map = m
    balls, group = CASES["frozen rails"]
    ctx = ShotContext(on_table=frozenset(balls), player_group=PlayerGroup(group))
    t = time.perf_counter()
    P.find_safety(balls, "9ft", ctx, SkillLevel.intermediate, 1.27, 2.54)
    print(f"total {time.perf_counter() - t:.1f}s")
