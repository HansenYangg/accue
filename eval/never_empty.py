"""Stress test: random cluttered layouts plus absurd training calls. The planner must always
return at least one shot, and every legal call must get a concrete attempt (verdict.shot)."""
import random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))

from accue.schemas import BALL_RADIUS as R, Ball, ShotCall, ShotRequest, TableSpec, TableState  # noqa: E402

W, L = 1.27, 2.54
POCKETS = ["lb", "lc", "lt", "rb", "rc", "rt"]


def layout(seed: int, n: int) -> TableState:
    rng = random.Random(seed)
    ids = [0] + rng.sample([i for i in range(1, 16)], n)
    pts: list[tuple[float, float]] = []
    while len(pts) < len(ids):
        p = (rng.uniform(R + 0.01, W - R - 0.01), rng.uniform(R + 0.01, L - R - 0.01))
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > (2.2 * R) ** 2 for q in pts):
            pts.append(p)
    return TableState(spec=TableSpec(size="9ft"), player_group=rng.choice(["open", "solids", "stripes"]),
                      balls=[Ball(id=i, x=x, y=y) for i, (x, y) in zip(ids, pts)])


if __name__ == "__main__":
    from accue.engine.planner import plan
    from accue.engine.search import warm_pool
    warm_pool()
    n_cases = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    worst = 0.0
    fails = 0
    for seed in range(n_cases):
        st = layout(1000 + seed, 7 + seed % 7)
        t = time.perf_counter()
        r = plan(ShotRequest(table=st))
        dt1 = time.perf_counter() - t
        ok = bool(r.shots)
        # an absurd call: the legal ball furthest from a random pocket
        rng = random.Random(seed)
        pocket = rng.choice(POCKETS)
        tgt = r.legal_targets[-1] if r.legal_targets else None
        dt2, vmsg, vshot = 0.0, "-", None
        if tgt is not None:
            t = time.perf_counter()
            rc = plan(ShotRequest(table=st, call=ShotCall(target=tgt, pocket=pocket)))
            dt2 = time.perf_counter() - t
            vmsg, vshot = rc.verdict.message, rc.verdict.shot
            ok = ok and vshot is not None
        worst = max(worst, dt1, dt2)
        fails += not ok
        top = r.shots[0] if r.shots else None
        print(f"seed {seed}: {'OK ' if ok else 'FAIL'} plan {dt1:4.1f}s top={top.type.value if top else None} "
              f"p={top.p_make if top else 0:.2f} | call {tgt}->{pocket} {dt2:4.1f}s "
              f"{(vshot.type.value + ' p=' + format(vshot.p_make, '.2f')) if vshot else ''} :: {vmsg}")
    print(f"fails={fails}/{n_cases} worst={worst:.1f}s")
