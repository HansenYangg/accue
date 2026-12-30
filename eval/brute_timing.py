"""Time the brute-force fallback on the 'snookered' scenario (worker pools need a file on Windows)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from engine_scenarios import scenarios  # noqa: E402

if __name__ == "__main__":
    from accue.engine import brute
    from accue.engine.rules import ShotContext
    from accue.engine.search import get_pool, warm_pool
    from accue.schemas import SkillLevel
    warm_pool()
    print("pool:", get_pool())
    st = scenarios()[sys.argv[1] if len(sys.argv) > 1 else "snookered"]
    layout = {b.id: (b.x, b.y) for b in st.balls}
    ctx = ShotContext(on_table=frozenset(layout), player_group=st.player_group)
    t = time.perf_counter()
    out = brute.search(layout, st.spec.size.value, ctx, SkillLevel.intermediate)
    print(f"{time.perf_counter() - t:.1f}s", [(o['target'], o['pocket'], round(o['p_make'], 2)) for o in out])
