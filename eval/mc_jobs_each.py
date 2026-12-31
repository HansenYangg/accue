import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from fuzz_shots import CASES  # noqa: E402
import accue.engine.planner as P  # noqa: E402
from accue.engine.rules import ShotContext  # noqa: E402
from accue.physics.sim import warmup  # noqa: E402
from accue.schemas import PlayerGroup, SkillLevel  # noqa: E402
warmup()

def serial(fn, args):
    out = []
    for a in args:
        t = time.perf_counter(); out.append(fn(*a))
        if fn.__name__ == "safety_mc_job":
            v = a[2]
            print(f"  mc {time.perf_counter() - t:5.2f}s route={v['route']} v0={v['v0']} a={v['a']} b={v['b']} target={v['target']} thick={v['thick']}")
    return out
P._map = serial
balls, group = CASES["frozen rails"]
ctx = ShotContext(on_table=frozenset(balls), player_group=PlayerGroup(group))
P.find_safety(balls, "9ft", ctx, SkillLevel.intermediate, 1.27, 2.54)
