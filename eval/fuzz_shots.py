"""Edge-case layouts through the planner: any exception here would be a 500 for a user."""
import sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from accue.schemas import BALL_RADIUS as R, Ball, ShotRequest, TableSpec, TableState  # noqa: E402

W, L = 1.27, 2.54
CASES = {
    "frozen rails": ({0: (W / 2, 0.4), 1: (R, 1.0), 2: (W - R, 1.5), 9: (0.6, L - R), 8: (R, L / 2 + 0.3)}, "solids"),
    "in the jaws": ({0: (0.6, 1.0), 3: (R + 0.02, R + 0.02), 11: (W - R - 0.015, L - R - 0.02), 8: (0.3, 2.0)}, "solids"),
    "only the 8": ({0: (0.5, 0.8), 8: (0.7, 1.9)}, "stripes"),
    "8 only, open": ({0: (0.5, 0.8), 8: (0.7, 1.9)}, "open"),
    "touching cue": ({0: (0.6, 1.2), 4: (0.6, 1.2 + 2 * R + 0.0005), 12: (0.6 + 2 * R + 0.0005, 1.2)}, "solids"),
    "cluster": ({0: (0.3, 0.4), **{i: (0.5 + (i % 3) * 2.01 * R, 1.6 + (i // 3) * 2.01 * R) for i in range(1, 10)}}, "open"),
    "far corner": ({0: (R + 0.001, R + 0.001), 5: (W - R - 0.001, L - R - 0.001)}, "solids"),
    "7ft": ({0: (0.4, 0.4), 6: (0.6, 1.4), 14: (0.3, 1.6)}, "solids"),
}

if __name__ == "__main__":
    from accue.engine.planner import plan
    from accue.engine.search import warm_pool
    warm_pool()
    bad = 0
    for name, (balls, group) in CASES.items():
        size = "7ft" if name == "7ft" else "9ft"
        try:
            st = TableState(spec=TableSpec(size=size), player_group=group, balls=[Ball(id=i, x=x, y=y) for i, (x, y) in balls.items()])
        except Exception as e:
            print(f"invalid {name}: {str(e)[:120]}")
            continue
        t = time.perf_counter()
        try:
            r = plan(ShotRequest(table=st))
            top = r.shots[0] if r.shots else None
            print(f"ok    {name} ({time.perf_counter() - t:.1f}s): {len(r.shots)} shots, top={top.type.value if top else None} p={top.p_make if top else 0}")
        except Exception:
            bad += 1
            print(f"CRASH {name}:\n{traceback.format_exc()[-1800:]}")
    print("crashes:", bad)
