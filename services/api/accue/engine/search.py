"""Physics-backed shot search.

For each geometric candidate (run in a worker process):
  1. sweep a coarse grid of stick speed x tip offset,
  2. for each grid point, refine the aim angle with a secant solve on the object ball's
     signed miss distance at the pocket (this absorbs throw, squirt and cushion effects),
  3. score each working variant by where the cue ball comes to rest,
  4. Monte-Carlo the best variants with skill-dependent execution noise to get p(make),
     scratch risk and the cue-ball landing spread.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field

import numpy as np

from accue.engine import geometry as g
from accue.engine.candidates import Candidate
from accue.engine.rules import EightBall, ShotContext
from accue.physics.sim import Layout, SimResult, pocket_centers, simulate_shot, warmup
from accue.schemas import PlayerGroup, ShotType, SkillLevel

SPEEDS = (1.4, 2.4, 3.6, 5.0)  # stick speed, m/s
TIPS = (  # (a = side, b = vertical), ball radii
    (0.0, 0.0),
    (0.0, 0.3),
    (0.0, 0.5),
    (0.0, -0.3),
    (0.0, -0.5),
    (-0.3, 0.0),
    (0.3, 0.0),
)
MC_SAMPLES = 32
MC_VARIANTS_PER_CANDIDATE = 2

NOISE = {  # 1-sigma execution error: aim (deg), speed (fraction), tip (ball radii)
    SkillLevel.beginner: (0.50, 0.10, 0.07),
    SkillLevel.intermediate: (0.22, 0.06, 0.045),
    SkillLevel.advanced: (0.14, 0.035, 0.025),
}

RULES = EightBall()


@dataclass(slots=True)
class Variant:
    phi: float
    v0: float
    a: float
    b: float
    theta: float
    nominal_pos: float
    cue_final: tuple[float, float] | None


@dataclass(slots=True)
class CandidateResult:
    candidate: dict
    variant: dict | None = None
    p_make: float = 0.0
    scratch_risk: float = 0.0
    loss_risk: float = 0.0
    position_value: float = 0.0
    cb_spread: list[tuple[float, float]] = field(default_factory=list)
    next_shot: str | None = None
    tried: int = 0


# ------------------------------------------------------------------ helpers


def _signed_miss(sim: SimResult, target: int, pocket: tuple[float, float]) -> float | None:
    """Signed perpendicular distance (m) from the pocket center to the target ball's
    approach line. Uses the segment heading toward the pocket whose line passes closest,
    extended a little past its end so it stays meaningful after the ball has dropped."""
    path = sim.paths.get(target)
    if not path or len(path) < 2:
        return None
    best = None
    for (_, x0, y0), (_, x1, y1) in zip(path, path[1:]):
        a, b = (x0, y0), (x1, y1)
        seg = g.sub(b, a)
        L = g.norm(seg)
        if L < 1e-4:
            continue
        u = g.scale(seg, 1 / L)
        to_p = g.sub(pocket, a)
        along = g.dot(to_p, u)
        if along < 0 or along > L + 0.15:
            continue
        perp = g.cross(u, to_p)  # signed: + means the pocket is to the left of travel
        if best is None or abs(perp) < abs(best):
            best = perp
    return best


def position_value(
    final: Layout, ctx: ShotContext, potted_target: int, size: str
) -> tuple[float, str | None]:
    """How good is the leave? Best next-shot ease (+ a little for having a second option)."""
    cue = final.get(0)
    if cue is None:
        return 0.0, None
    next_ctx = ShotContext(
        on_table=frozenset(final.keys()), player_group=RULES.group_after(ctx, potted_target)
    )
    targets = RULES.legal_targets(next_ctx)
    if not targets:
        return 1.0, None
    pockets = pocket_centers(size)
    eases: list[tuple[float, int, str]] = []
    for t in targets:
        obj = final[t]
        others = [p for i, p in final.items() if i not in (0, t)]
        best = max(((g.shot_ease(cue, obj, pc, others), pid) for pid, pc in pockets.items()), default=(0, ""))
        eases.append((best[0], t, best[1]))
    eases.sort(reverse=True)
    value = eases[0][0] + (0.15 * eases[1][0] if len(eases) > 1 else 0.0)
    nxt = f"{eases[0][1]}|{eases[0][2]}" if eases[0][0] > 0.05 else None
    return min(1.0, value), nxt


def _run(layout, size, phi, v0, a, b, theta, want_paths=False) -> SimResult:
    return simulate_shot(layout, size, phi, v0, a, b, theta, want_paths=want_paths)


AIM_TOL = 0.006  # m: accept once the approach line is within 6 mm of pocket center


def _solve_aim(
    layout: Layout, size: str, cand: Candidate, v0: float, a: float, b: float,
    phi_start: float, slope: float | None,
) -> tuple[float, SimResult, float | None] | None:
    """Secant/Newton iteration on the aim angle so the target heads for the center of the
    called pocket. `slope` (d miss / d phi, m per degree) from a previous solve skips the
    probe simulation. Returns (phi, sim, slope) or None if the pot can't be made."""
    pocket = pocket_centers(size)[cand.pocket]
    theta = cand.elevation_deg
    phi = phi_start
    prev: tuple[float, float] | None = None
    best_potted: tuple[float, SimResult] | None = None
    for _ in range(5):
        sim = _run(layout, size, phi, v0, a, b, theta, want_paths=True)
        if sim.first_contact != cand.first_contact:
            return None
        miss = _signed_miss(sim, cand.target, pocket)
        potted = sim.potted.get(cand.target) == cand.pocket
        if potted and (miss is None or abs(miss) < AIM_TOL):
            return phi, sim, slope
        if potted:
            best_potted = (phi, sim)
        if miss is None:
            break
        if prev is not None and abs(phi - prev[0]) > 1e-9:
            dm = miss - prev[1]
            if abs(dm) > 1e-9:
                slope = dm / (phi - prev[0])
        prev = (phi, miss)
        if slope is None or abs(slope) < 1e-6:
            phi += 0.15  # probe step to estimate the slope
        else:
            phi -= max(-2.0, min(2.0, miss / slope))
    return (*best_potted, slope) if best_potted else None


# ------------------------------------------------------------------ worker jobs
# Work is split into small jobs so the process pool stays load-balanced:
#   phase 1: one job per (candidate, speed)  -> aim-solved variants with nominal leave
#   phase 2: Monte-Carlo chunks per (candidate, chosen variant)


def _cand(cand_dict: dict) -> Candidate:
    return Candidate(**{**cand_dict, "type": ShotType(cand_dict["type"])})


def sweep_job(layout: Layout, size: str, cand_dict: dict, on_table: list[int], group: str) -> list[dict]:
    """Adaptive sweep: centre-ball at every speed first, then spin variants only at the two
    most promising speeds (spin rarely rescues a speed that doesn't pot)."""
    cand = _cand(cand_dict)
    ctx = ShotContext(on_table=frozenset(on_table), player_group=PlayerGroup(group))
    out: list[dict] = []
    seeds: dict[float, tuple[float, float | None]] = {}
    slope = None

    def try_stroke(v0: float, a: float, b: float, phi_seed: float, slope_in):
        solved = _solve_aim(layout, size, cand, v0, a, b, phi_seed, slope_in)
        if solved is None:
            return None, slope_in
        phi, sim, slope_out = solved
        outcome = RULES.judge(ctx, cand.target, cand.pocket, sim)
        if not outcome.target_potted:
            return phi, slope_out
        pos = 1.0 if outcome.game_result == "win" else position_value(sim.final, ctx, cand.target, size)[0]
        out.append(asdict(Variant(phi, v0, a, b, cand.elevation_deg, pos, sim.final.get(0))))
        return phi, slope_out

    phi_seed = cand.phi0
    for v0 in SPEEDS:
        phi, slope = try_stroke(v0, 0.0, 0.0, phi_seed, slope)
        if phi is not None:
            seeds[v0] = (phi, slope)
            phi_seed = phi
    potting = sorted({v["v0"]: v["nominal_pos"] for v in out}.items(), key=lambda kv: -kv[1])
    # nothing pots centre-ball (typical for kicks/banks): spin may be the key, so try it everywhere
    best_speeds = [v0 for v0, _ in potting[:2]] or list(SPEEDS)
    for v0 in best_speeds:
        ph, sl = seeds.get(v0, (cand.phi0, None))
        for a, b in TIPS[1:]:
            try_stroke(v0, a, b, ph, sl)
    return out


def mc_job(
    layout: Layout, size: str, cand_dict: dict, on_table: list[int], group: str,
    variant: dict, skill: str, seed: int, n: int,
) -> dict:
    cand = _cand(cand_dict)
    ctx = ShotContext(on_table=frozenset(on_table), player_group=PlayerGroup(group))
    s_phi, s_v, s_tip = NOISE[SkillLevel(skill)]
    rng = np.random.default_rng(seed)
    made = scratches = losses = 0
    pos_sum = 0.0
    spread: list[tuple[float, float]] = []
    next_counts: dict[str, int] = {}
    for _ in range(n):
        phi = variant["phi"] + rng.normal(0, s_phi)
        v0 = max(0.3, variant["v0"] * (1 + rng.normal(0, s_v)))
        a = variant["a"] + rng.normal(0, s_tip)
        b = variant["b"] + rng.normal(0, s_tip)
        r = math.hypot(a, b)
        if r > 0.6:  # beyond the miscue limit; clamp rather than simulate a miscue
            a, b = a * 0.6 / r, b * 0.6 / r
        sim = _run(layout, size, phi, v0, a, b, variant["theta"])
        out = RULES.judge(ctx, cand.target, cand.pocket, sim)
        scratches += out.scratch
        losses += out.game_result == "loss"
        if out.target_potted:
            made += 1
            if out.game_result == "win":
                pos_sum += 1.0
            else:
                pv, nxt = position_value(sim.final, ctx, cand.target, size)
                pos_sum += pv
                if nxt:
                    next_counts[nxt] = next_counts.get(nxt, 0) + 1
        if out.cue_final is not None:
            spread.append((round(out.cue_final[0], 4), round(out.cue_final[1], 4)))
    return {"n": n, "made": made, "scratches": scratches, "losses": losses, "pos_sum": pos_sum,
            "spread": spread, "next_counts": next_counts}


POLISH_HALF = 0.6  # degrees either side of the solved aim
POLISH_STEP = 0.03
POLISH_MC = 64


def polish_job(layout: Layout, size: str, cand_dict: dict, on_table: list[int], group: str, variant: dict) -> dict:
    """Find the full window of aim angles that pot this stroke and move the aim to its middle:
    the most forgiving line (the secant solve stops at the first aim within tolerance, which can
    sit near the edge of the window)."""
    cand = _cand(cand_dict)
    ctx = ShotContext(on_table=frozenset(on_table), player_group=PlayerGroup(group))
    n = int(round(POLISH_HALF / POLISH_STEP))
    ok = []
    for k in range(-n, n + 1):
        phi = variant["phi"] + k * POLISH_STEP
        sim = _run(layout, size, phi, variant["v0"], variant["a"], variant["b"], variant["theta"])
        o = RULES.judge(ctx, cand.target, cand.pocket, sim)
        ok.append(o.target_potted and o.foul is None and o.game_result != "loss")
    # the run of potting aims that contains (or is nearest to) the solved aim
    runs, start = [], None
    for i, good in enumerate(ok + [False]):
        if good and start is None:
            start = i
        elif not good and start is not None:
            runs.append((start, i - 1))
            start = None
    if not runs:
        return {**variant, "window_deg": 0.0}
    centre = n
    lo, hi = min(runs, key=lambda r: 0 if r[0] <= centre <= r[1] else min(abs(r[0] - centre), abs(r[1] - centre)))
    mid = (lo + hi) / 2 - n
    return {**variant, "phi": variant["phi"] + mid * POLISH_STEP, "window_deg": round((hi - lo + 1) * POLISH_STEP, 3)}


def polish(layout: Layout, size: str, results: list[dict], ctx: ShotContext, skill: SkillLevel) -> None:
    """Centre each chosen stroke in its potting window, then re-estimate its odds with more samples.
    Updates the result dicts in place."""
    todo = [r for r in results if r.get("variant")]
    if not todo:
        return
    on_table, group = sorted(ctx.on_table), ctx.player_group.value
    polished = _map(polish_job, [(layout, size, r["candidate"], on_table, group, r["variant"]) for r in todo])
    mc = _map(mc_job, [(layout, size, r["candidate"], on_table, group, v, skill.value,
                        layout_seed(layout, f"polish{i}{skill.value}"), POLISH_MC) for i, (r, v) in enumerate(zip(todo, polished))])
    for r, v, m in zip(todo, polished, mc):
        r["variant"] = v
        p = m["made"] / m["n"]
        r["p_make"] = p
        r["position_value"] = m["pos_sum"] / m["made"] if m["made"] else 0.0
        r["scratch_risk"] = m["scratches"] / m["n"]
        r["loss_risk"] = m["losses"] / m["n"]
        r["cb_spread"] = m["spread"]
        if m["next_counts"]:
            r["next_shot"] = max(m["next_counts"], key=m["next_counts"].get)


def _score(p_make: float, pos: float, scratch: float, loss: float) -> float:
    return p_make * (0.55 + 0.45 * pos) - 0.5 * scratch - 1.0 * loss


def _nominal_score(v: dict) -> float:
    # prefer simple strokes when leaves are similar: small penalty for spin and power
    return v["nominal_pos"] - 0.05 * math.hypot(v["a"], v["b"]) - 0.01 * v["v0"]


# ------------------------------------------------------------------ orchestration

_POOL: ProcessPoolExecutor | None = None


def _watch_parent(parent_pid: int) -> None:
    """Exit this worker as soon as the server process is gone. Hard-killing the server on
    Windows (TerminateProcess) otherwise leaves pool workers alive forever, each holding a
    few hundred MB."""
    import threading

    def watch():
        if sys.platform == "win32":
            import ctypes

            SYNCHRONIZE = 0x00100000
            handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, parent_pid)
            if handle:
                ctypes.windll.kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)  # INFINITE
            os._exit(0)
        else:
            import time

            while os.getppid() == parent_pid:
                time.sleep(2)
            os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def _worker_init(parent_pid: int) -> None:
    _watch_parent(parent_pid)
    warmup()


def get_pool() -> ProcessPoolExecutor | None:
    global _POOL
    if os.environ.get("ACCUE_WORKERS") == "0":
        return None
    if _POOL is None:
        n = int(os.environ.get("ACCUE_WORKERS", max(1, min(12, (os.cpu_count() or 2) - 1))))
        _POOL = ProcessPoolExecutor(max_workers=n, initializer=_worker_init, initargs=(os.getpid(),))
    return _POOL


def warm_pool() -> None:
    for attempt in range(2):
        pool = get_pool()
        if pool is None:
            warmup()
            return
        try:
            futures = [pool.submit(warmup) for _ in range(pool._max_workers)]  # noqa: SLF001
            for f in futures:
                f.result()
            return
        except BrokenProcessPool:
            # e.g. another process was JIT-compiling at the same moment: rebuild and retry
            shutdown_pool()
    warmup()  # still broken: at least warm this process; _map falls back to in-process work


def shutdown_pool() -> None:
    global _POOL
    if _POOL is not None:
        try:
            _POOL.shutdown(cancel_futures=True)
        except Exception:  # a broken pool may fail to shut down cleanly; drop it anyway
            pass
        _POOL = None


def layout_seed(layout: Layout, extra: str) -> int:
    key = repr(sorted((k, round(v[0], 4), round(v[1], 4)) for k, v in layout.items())) + extra
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def _map(fn, arg_lists: list[tuple]) -> list:
    """Run jobs on the worker pool; a broken pool is rebuilt once, then work runs in-process
    (slower, but a request never fails because a worker died)."""
    if not arg_lists:
        return []
    for attempt in range(2):
        pool = get_pool()
        if pool is None:
            break
        try:
            return list(pool.map(fn, *zip(*arg_lists)))
        except BrokenProcessPool:
            shutdown_pool()
    return [fn(*a) for a in arg_lists]


def explore_all(
    layout: Layout, size: str, candidates: list[Candidate], ctx: ShotContext, skill: SkillLevel
) -> list[dict]:
    on_table = sorted(ctx.on_table)
    group = ctx.player_group.value
    cds = []
    for c in candidates:
        cd = asdict(c)
        cd["type"] = c.type.value
        cds.append(cd)

    # phase 1: adaptive sweep, one job per candidate
    sweep_out = _map(sweep_job, [(layout, size, cd, on_table, group) for cd in cds])
    per_cand: list[list[dict]] = [list(v) for v in sweep_out]

    # phase 2: quick Monte Carlo for every candidate's best variants...
    quick = MC_SAMPLES // 3
    mc_args, mc_keys = [], []
    for ci, (cd, variants) in enumerate(zip(cds, per_cand)):
        variants.sort(key=_nominal_score, reverse=True)
        for vi, v in enumerate(variants[:MC_VARIANTS_PER_CANDIDATE]):
            seed = layout_seed(layout, f"{cd['type']}{cd['target']}{cd['pocket']}{cd.get('via')}{skill.value}{vi}q")
            mc_args.append((layout, size, cd, on_table, group, v, skill.value, seed, quick))
            mc_keys.append((ci, vi))
    agg: dict[tuple[int, int], dict] = {}

    def fold(keys, outs):
        for key, m in zip(keys, outs):
            a = agg.setdefault(key, {"n": 0, "made": 0, "scratches": 0, "losses": 0, "pos_sum": 0.0, "spread": [], "next_counts": {}})
            for k in ("n", "made", "scratches", "losses", "pos_sum"):
                a[k] += m[k]
            a["spread"].extend(m["spread"])
            for k, cnt in m["next_counts"].items():
                a["next_counts"][k] = a["next_counts"].get(k, 0) + cnt

    fold(mc_keys, _map(mc_job, mc_args))

    # ...then the full sample count only for the leaders (where ranking precision matters)
    def quick_score(key):
        a = agg[key]
        p = a["made"] / a["n"]
        pos = a["pos_sum"] / a["made"] if a["made"] else 0.0
        return _score(p, pos, a["scratches"] / a["n"], a["losses"] / a["n"])

    leaders = sorted(agg, key=quick_score, reverse=True)[:6]
    more = MC_SAMPLES - quick
    extra_args = []
    for key in leaders:
        ci, vi = key
        cd, v = cds[ci], per_cand[ci][vi]
        seed = layout_seed(layout, f"{cd['type']}{cd['target']}{cd['pocket']}{cd.get('via')}{skill.value}{vi}f")
        extra_args.append((layout, size, cd, on_table, group, v, skill.value, seed, more))
    fold(leaders, _map(mc_job, extra_args))

    results: list[dict] = []
    for ci, (cd, variants) in enumerate(zip(cds, per_cand)):
        res = CandidateResult(candidate=cd, tried=len(TIPS) * len(SPEEDS))
        best = None
        for vi, v in enumerate(variants[:MC_VARIANTS_PER_CANDIDATE]):
            a = agg[(ci, vi)]
            p = a["made"] / a["n"]
            pos = a["pos_sum"] / a["made"] if a["made"] else 0.0
            scr, loss = a["scratches"] / a["n"], a["losses"] / a["n"]
            sc = _score(p, pos, scr, loss)
            if best is None or sc > best[0]:
                best = (sc, v, p, pos, scr, loss, a)
        if best is not None:
            _, v, p, pos, scr, loss, a = best
            res.variant = v
            res.p_make, res.position_value, res.scratch_risk, res.loss_risk = p, pos, scr, loss
            res.cb_spread = a["spread"]
            nc = a["next_counts"]
            res.next_shot = max(nc, key=nc.get) if nc else None
        results.append(asdict(res))
    return results
