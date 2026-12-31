"""Last-resort shot search: sweep the cue ball all the way around with the real simulator.

The geometric candidates (direct, banks, kicks, combos, kisses) cover what a player would
think of. When none of them works, or when a training call names a shot they didn't find,
this sweeps every direction at a few speeds and spins and keeps whatever actually pots a
legal ball: multi-rail kicks, accidental-looking combos, anything. So the planner can always
show *something*, honestly labelled with its odds, instead of "nothing found".
"""

from __future__ import annotations

import math
import time

import numpy as np

from accue.engine.safety import safety_mc_job, safety_score
from accue.engine.search import NOISE, RULES, _map, _run, layout_seed, position_value
from accue.physics.sim import SimResult, pocket_centers, simulate_shot
from accue.engine.rules import ShotContext
from accue.schemas import BALL_RADIUS, PlayerGroup, ShotType, SkillLevel

COARSE_STEP = 1.5  # degrees (refined to FINE_STEP around anything that works)
FINE_STEP = 0.1
# (v0, a, b). Stage 1 is cheap and finds most things; stage 2 (more speed and spin) runs only if needed.
STAGE1 = ((1.8, 0.0, 0.0), (3.2, 0.0, 0.0))
STAGE2 = ((4.6, 0.0, 0.0), (3.2, 0.0, 0.3), (3.2, 0.0, -0.3), (3.2, 0.3, 0.0), (3.2, -0.3, 0.0))
T_FINAL = 8.0  # s: pots and fouls are decided long before the balls stop
BUDGET = 10.0  # s: soft wall-clock budget for one search (dense clusters make every simulation slow)
MC_N = 24

Layout = dict[int, tuple[float, float]]


def _ctx(on_table: list[int], group: str) -> ShotContext:
    return ShotContext(on_table=frozenset(on_table), player_group=PlayerGroup(group))


def _pots(sim: SimResult, ctx: ShotContext) -> list[tuple[int, str]]:
    """(ball, pocket) pairs this stroke pots legally: legal first contact, no foul, no lost game."""
    out = []
    for ball, pocket in sim.potted.items():
        if ball == 0:
            continue
        o = RULES.judge(ctx, ball, pocket, sim)
        if o.target_potted and o.foul is None and o.game_result != "loss" and ball in RULES.legal_targets(ctx):
            out.append((ball, pocket))
    return out


def _miss(sim: SimResult, ball: int, pc: tuple[float, float]) -> float:
    """Closest the ball's path came to the pocket centre (m)."""
    best = math.inf
    for (_, x0, y0), (_, x1, y1) in zip(sim.paths.get(ball, []), sim.paths.get(ball, [])[1:]):
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((pc[0] - x0) * dx + (pc[1] - y0) * dy) / L2))
        best = min(best, math.hypot(x0 + t * dx - pc[0], y0 + t * dy - pc[1]))
    return best


def sweep_job(layout: Layout, size: str, on_table: list[int], group: str, phis: list[float],
              stroke: tuple[float, float, float], want: tuple[int, str] | None) -> dict:
    """Simulate one stroke over many directions. Returns legal pots found and, for a wanted
    (ball, pocket), the closest attempt even if it never drops."""
    ctx = _ctx(on_table, group)
    v0, a, b = stroke
    pots, hits, closest = [], [], None
    pcs = pocket_centers(size)
    legal = set(RULES.legal_targets(ctx))
    for phi in phis:
        sim = simulate_shot(layout, size, phi, v0, a, b, 0.0, want_paths=want is not None, t_final=T_FINAL)
        found = _pots(sim, ctx)
        for ball, pocket in found:
            pots.append({"phi": phi, "v0": v0, "a": a, "b": b, "target": ball, "pocket": pocket})
        if not found and sim.first_contact in legal and 0 not in sim.potted and sim.cushion_after_contact \
                and 8 not in sim.potted:
            hits.append({"phi": phi, "v0": v0, "a": a, "b": b, "target": sim.first_contact})
        if want is not None and sim.first_contact is not None and 0 not in sim.potted:
            m = _miss(sim, want[0], pcs[want[1]])
            if m < math.inf and (closest is None or m < closest["miss"]):
                closest = {"phi": phi, "v0": v0, "a": a, "b": b, "target": want[0], "pocket": want[1], "miss": m}
    return {"pots": pots, "hits": hits, "closest": closest}


def mc_job(layout: Layout, size: str, on_table: list[int], group: str, v: dict, skill: str, seed: int) -> dict:
    ctx = _ctx(on_table, group)
    s_phi, s_v, s_tip = NOISE[SkillLevel(skill)]
    rng = np.random.default_rng(seed)
    made = scratches = 0
    pos_sum = 0.0
    spread = []
    for _ in range(MC_N):
        phi = v["phi"] + rng.normal(0, s_phi)
        v0 = max(0.3, v["v0"] * (1 + rng.normal(0, s_v)))
        a, b = v["a"] + rng.normal(0, s_tip), v["b"] + rng.normal(0, s_tip)
        sim = _run(layout, size, phi, v0, a, b, 0.0)
        o = RULES.judge(ctx, v["target"], v["pocket"], sim)
        scratches += o.scratch
        if o.target_potted and o.foul is None and o.game_result != "loss":
            made += 1
            pos_sum += 1.0 if o.game_result == "win" else position_value(sim.final, ctx, v["target"], size)[0]
        if o.cue_final is not None:
            spread.append((round(o.cue_final[0], 4), round(o.cue_final[1], 4)))
    return {**v, "p_make": made / MC_N, "scratch_risk": scratches / MC_N,
            "position_value": pos_sum / made if made else 0.0, "spread": spread}


_LAST_HITS: list[dict] = []  # legal, foul-free strokes seen by the last sweep (for escape())


def escape(layout: Layout, size: str, ctx: ShotContext, skill: SkillLevel) -> dict | None:
    """When nothing pots: the best legal, foul-free hit the last sweep saw (often a multi-rail
    kick out of a trap), scored like a safety. Call after search()."""
    hits = _LAST_HITS
    if not hits:
        return None
    # spread the Monte Carlo budget over different balls and directions
    picks, seen = [], set()
    for h in sorted(hits, key=lambda h: (h["v0"], h["phi"])):
        k = (h["target"], round(h["phi"] / 15))
        if k not in seen:
            seen.add(k)
            picks.append(h)
    picks = picks[:10]
    on_table, group = sorted(ctx.on_table), ctx.player_group.value
    mc = _map(safety_mc_job, [(layout, size, {**h, "route": "sweep", "thick": 0.0}, on_table, group, skill.value,
                               layout_seed(layout, f"escape{i}")) for i, h in enumerate(picks)])
    best = max(mc, key=lambda m: safety_score(m["foul_rate"], m["mean_ease"]))
    best["score"] = safety_score(best["foul_rate"], best["mean_ease"])
    return best


def boxed_in(layout: Layout, legal: set[int]) -> bool:
    """True when every direction from the cue ball runs straight into a ball it may not hit,
    almost immediately (frozen cluster). No stroke escapes without a jump, so don't sweep."""
    cx, cy = layout[0]
    reach = 2 * BALL_RADIUS
    for deg in range(0, 360, 2):
        dx, dy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        first, first_id = math.inf, None
        for i, (x, y) in layout.items():
            if i == 0:
                continue
            rx, ry = x - cx, y - cy
            t = rx * dx + ry * dy
            perp = abs(rx * dy - ry * dx)
            if t > 0 and perp < reach:
                d = t - math.sqrt(reach * reach - perp * perp)
                if d < first:
                    first, first_id = d, i
        if first_id is None or first_id in legal or first > 0.5 * BALL_RADIUS:
            return False
    return True


def _chunks(xs: list[float], n: int) -> list[list[float]]:
    k = max(1, math.ceil(len(xs) / n))
    return [xs[i:i + k] for i in range(0, len(xs), k)]


def search(layout: Layout, size: str, ctx: ShotContext, skill: SkillLevel,
           want: tuple[int, str] | None = None, keep: int = 4) -> list[dict]:
    """Best strokes found by brute force, Monte Carlo scored (most likely first).
    With `want`, only that (ball, pocket); if it never drops, the closest attempt is returned."""
    on_table, group = sorted(ctx.on_table), ctx.player_group.value
    _LAST_HITS[:] = []
    if boxed_in(layout, set(RULES.legal_targets(ctx))):
        return []
    coarse = [i * COARSE_STEP for i in range(int(360 / COARSE_STEP))]

    def sweep(strokes):
        return _map(sweep_job, [(layout, size, on_table, group, ph, st, want) for st in strokes for ph in _chunks(coarse, 6)])

    def wanted(ps):
        return [p for p in ps if want is None or (p["target"], p["pocket"]) == want]

    t0 = time.perf_counter()
    outs = sweep(STAGE1)
    stage1 = time.perf_counter() - t0
    # stage 2 costs ~2.5x stage 1; only when it fits the budget
    if not wanted([p for o in outs for p in o["pots"]]) and stage1 * 3.5 < BUDGET:
        outs += sweep(STAGE2)
    pots = wanted([p for o in outs for p in o["pots"]])
    _LAST_HITS[:] = [h for o in outs for h in o["hits"]]

    # refine: a fine sweep around each distinct hit (and around the closest miss for a wanted shot)
    seeds: dict[tuple, dict] = {}
    for p in pots:
        key = (p["target"], p["pocket"], p["v0"], p["a"], p["b"], round(p["phi"] / 3))
        seeds.setdefault(key, p)
    closest = min((o["closest"] for o in outs if o["closest"]), key=lambda c: c["miss"], default=None)
    left = BUDGET - (time.perf_counter() - t0)
    centres = list(seeds.values())[: (24 if left > BUDGET * 0.5 else 8 if left > 0 else 0)] or ([closest] if closest else [])
    fine_jobs = []
    for c in centres:
        phis = [c["phi"] + k * FINE_STEP for k in range(-8, 9)]
        fine_jobs.append((layout, size, on_table, group, phis, (c["v0"], c["a"], c["b"]), want))
    fine = _map(sweep_job, fine_jobs) if fine_jobs else []
    found = pots + [p for o in fine for p in o["pots"] if want is None or (p["target"], p["pocket"]) == want]
    if want is not None and not found:
        best = min([c for c in [closest, *(o["closest"] for o in fine)] if c], key=lambda c: c["miss"], default=None)
        if best is None:
            return []
        scored = _map(mc_job, [(layout, size, on_table, group, best, skill.value, layout_seed(layout, "brute-closest"))])
        return [{**scored[0], "near_miss": round(best["miss"], 3)}]
    if not found:
        return []

    # centre of each run of consecutive potting angles is the most forgiving aim
    groups: dict[tuple, list[dict]] = {}
    for p in found:
        groups.setdefault((p["target"], p["pocket"], p["v0"], p["a"], p["b"]), []).append(p)
    picks = []
    for g_ in groups.values():
        g_.sort(key=lambda p: p["phi"])
        runs, cur = [], [g_[0]]
        for p in g_[1:]:
            if p["phi"] - cur[-1]["phi"] <= COARSE_STEP + 1e-6:
                cur.append(p)
            else:
                runs.append(cur)
                cur = [p]
        runs.append(cur)
        for r in runs:
            picks.append((r[len(r) // 2], r[-1]["phi"] - r[0]["phi"]))
    picks.sort(key=lambda pw: -pw[1])  # widest window of success first
    picks = [p for p, _ in picks[: (12 if time.perf_counter() - t0 < BUDGET else 4)]]
    scored = _map(mc_job, [(layout, size, on_table, group, p, skill.value, layout_seed(layout, f"brute{i}"))
                           for i, p in enumerate(picks)])
    scored.sort(key=lambda s: s["p_make"] * (0.55 + 0.45 * s["position_value"]) - 0.5 * s["scratch_risk"], reverse=True)
    best_per: dict[tuple[int, str], dict] = {}
    for s in scored:
        best_per.setdefault((s["target"], s["pocket"]), s)
    return list(best_per.values())[:keep]


def classify(sim: SimResult, target: int, w: float, l: float, size: str) -> tuple[ShotType, int | None]:
    """What kind of shot a simulated stroke is: combo (another ball first), kick (cue ball hits
    a rail first), bank (object ball hits a rail on its way), else direct."""
    if sim.first_contact is not None and sim.first_contact != target:
        return ShotType.combo, sim.first_contact
    near = BALL_RADIUS + 0.004
    pcs = list(pocket_centers(size).values())

    def railed(ball: int, until: float | None) -> bool:
        for t, x, y in sim.paths.get(ball, [])[1:]:  # skip the resting start (a ball frozen to a rail)
            if until is not None and t > until:
                break
            if min(math.hypot(x - px, y - py) for px, py in pcs) < 0.13:
                continue  # dropping into a pocket brushes the jaws: not a bank
            if min(x, w - x, y, l - y) < near:
                return True
        return False

    obj = sim.paths.get(target, [])
    t_hit = next((obj[k][0] for k in range(len(obj) - 1)
                  if abs(obj[k + 1][1] - obj[k][1]) + abs(obj[k + 1][2] - obj[k][2]) > 1e-5), None)
    if railed(0, t_hit):
        return ShotType.kick, None
    if railed(target, sim.potted_time.get(target)):
        return ShotType.bank, None
    return ShotType.direct, None


__all__ = ["search", "classify"]
