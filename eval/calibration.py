"""Are the engine's make percentages honest? For random layouts, compare each recommended pot's
predicted p_make with an independent 200-trial Monte Carlo of the exact same stroke."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from never_empty import layout  # noqa: E402


def trials(layout_, size, shot, group, on_table, n, seed):
    from accue.engine.rules import EightBall, ShotContext
    from accue.engine.search import NOISE
    from accue.physics.sim import simulate_shot
    from accue.schemas import PlayerGroup, SkillLevel
    rules = EightBall()
    ctx = ShotContext(on_table=frozenset(on_table), player_group=PlayerGroup(group))
    s_phi, s_v, s_tip = NOISE[SkillLevel.intermediate]
    rng = np.random.default_rng(seed)
    made = 0
    for _ in range(n):
        a = shot["a"] + rng.normal(0, s_tip)
        b = shot["b"] + rng.normal(0, s_tip)
        r = (a * a + b * b) ** 0.5
        if r > 0.6:
            a, b = a * 0.6 / r, b * 0.6 / r
        sim = simulate_shot(layout_, size, shot["phi"] + rng.normal(0, s_phi), max(0.3, shot["v0"] * (1 + rng.normal(0, s_v))), a, b, shot["theta"])
        o = rules.judge(ctx, shot["target"], shot["pocket"], sim)
        made += o.target_potted and o.foul is None and o.game_result != "loss"
    return made


if __name__ == "__main__":
    from accue.engine.planner import plan
    from accue.engine.search import _map, warm_pool
    from accue.schemas import ShotRequest
    warm_pool()
    rows = []
    for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 10):
        st = layout(2000 + seed, 6 + seed % 6)
        r = plan(ShotRequest(table=st, explain=False))
        L = {b.id: (b.x, b.y) for b in st.balls}
        for s in r.shots:
            if s.type.value == "safety":
                continue
            stroke = {"phi": s.params.phi_deg, "v0": s.params.speed_mps, "a": s.params.tip_a, "b": s.params.tip_b,
                      "theta": s.params.elevation_deg, "target": s.target_ball, "pocket": s.pocket}
            made = sum(_map(trials, [(L, "9ft", stroke, st.player_group.value, sorted(L), 25, seed * 100 + k) for k in range(8)]))
            rows.append((s.p_make, made / 200, s.type.value))
            print(f"seed {seed} {s.type.value:6} predicted {s.p_make:.2f}  measured {made / 200:.2f}")
    err = np.array([p - m for p, m, _ in rows])
    print(f"n={len(rows)} mean bias {err.mean():+.3f}  mean |error| {np.abs(err).mean():.3f}  worst {np.abs(err).max():.2f}")
