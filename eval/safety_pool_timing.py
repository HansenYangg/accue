import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from fuzz_shots import CASES  # noqa: E402

if __name__ == "__main__":
    from accue.engine.planner import find_safety
    from accue.engine.rules import ShotContext
    from accue.engine.search import warm_pool, get_pool
    from accue.schemas import PlayerGroup, SkillLevel
    t = time.perf_counter(); warm_pool(); print(f"warm {time.perf_counter() - t:.1f}s workers={get_pool()._max_workers}")
    balls, group = CASES[sys.argv[1] if len(sys.argv) > 1 else "frozen rails"]
    ctx = ShotContext(on_table=frozenset(balls), player_group=PlayerGroup(group))
    for k in range(3):
        t = time.perf_counter()
        find_safety(balls, "9ft", ctx, SkillLevel.intermediate, 1.27, 2.54)
        print(f"run {k}: {time.perf_counter() - t:.1f}s")
