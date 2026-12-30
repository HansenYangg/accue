"""Hard positions for the shot engine: snookers, blocked pockets, combos, kicks.

    python eval/engine_scenarios.py [name ...]
"""

from __future__ import annotations

import math
import os
import sys
import time

os.environ.setdefault("ACCUE_DISABLE_CLAUDE", "1")

from accue.schemas import BALL_RADIUS as R, Ball, ShotRequest, TableSpec, TableState  # noqa: E402

W, L = 1.27, 2.54


def ring(c, ids, start_deg=20, step=60):
    r = 2 * R + 0.002
    return [Ball(id=i, x=c[0] + r * math.cos(math.radians(start_deg + k * step)), y=c[1] + r * math.sin(math.radians(start_deg + k * step))) for k, i in enumerate(ids)]


def scenarios() -> dict[str, TableState]:
    s = {}
    # cue ball wrapped in stripes with one escape lane: kicks and squeezes
    c = (0.6, 1.0)
    s["snookered"] = TableState(spec=TableSpec(size="9ft"), player_group="solids", balls=[
        Ball(id=0, x=c[0], y=c[1]), *ring(c, [9, 10, 11, 12], start_deg=40, step=70),
        Ball(id=1, x=0.3, y=2.2), Ball(id=2, x=1.0, y=0.4), Ball(id=8, x=0.9, y=1.9)])
    # the only solid sits behind the 8 from the cue: kick or combo country
    s["hidden_ball"] = TableState(spec=TableSpec(size="9ft"), player_group="solids", balls=[
        Ball(id=0, x=0.635, y=0.5), Ball(id=8, x=0.635, y=1.2), Ball(id=3, x=0.635, y=1.32),
        Ball(id=12, x=0.2, y=2.3), Ball(id=14, x=1.1, y=2.3)])
    # nothing pottable, must play safe
    s["frozen_mess"] = TableState(spec=TableSpec(size="9ft"), player_group="solids", balls=[
        Ball(id=0, x=0.2, y=0.2),
        Ball(id=4, x=W - R, y=L / 2 + 0.25), Ball(id=12, x=W - R, y=L / 2 + 0.25 + 2 * R + 0.001),
        Ball(id=8, x=0.635, y=1.9), Ball(id=10, x=0.2, y=2.0), Ball(id=11, x=1.0, y=0.9)])
    # easy one for comparison
    s["easy"] = TableState(spec=TableSpec(size="9ft"), player_group="solids", balls=[
        Ball(id=0, x=W - 0.8, y=L - 0.8), Ball(id=1, x=W - 0.4, y=L - 0.4), Ball(id=9, x=0.3, y=0.5)])
    return s


def main():
    from accue.engine.planner import plan
    from accue.engine.search import warm_pool

    warm_pool()
    want = sys.argv[1:] or list(scenarios())
    for name, st in scenarios().items():
        if name not in want:
            continue
        t = time.time()
        r = plan(ShotRequest(table=st, explain=False))
        print(f"\n=== {name}  ({time.time() - t:.1f}s)  {r.message or ''}")
        for s in r.shots:
            via = f" via {s.via_ball}" if s.via_ball is not None else ""
            print(f"  {s.rank}. {s.type.value:6s} {s.target_ball}{via} -> {s.pocket or '-':3s} p={s.p_make:.2f} leave={s.position_value:.2f} score={s.score:.3f}")
            print(f"       {s.explanation}")


if __name__ == "__main__":
    main()
