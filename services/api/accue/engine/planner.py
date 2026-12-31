"""Top-level shot planning: TableState -> ranked, explained, replayable shots."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict

from accue.engine import brute
from accue.engine import candidates as cand_mod
from accue.engine.cues import build_cues
from accue.engine.rules import EightBall, ShotContext
from accue.engine.safety import SAFETY_SPEEDS, safety_job, safety_mc_job, safety_score
from accue.engine.search import _map, explore_all, layout_seed, polish
from accue.physics.sim import simulate_shot
from accue.explain import claude, templates
from accue.explain.facts import fact_sheet, next_shot_text
from accue.physics.sim import sample_trajectory
from accue.schemas import (
    POCKET_NAMES,
    CallVerdict,
    Outcome,
    Shot,
    ShotParams,
    ShotRequest,
    ShotResponse,
    ShotType,
    Trajectory,
)

RULES = EightBall()
MAX_CANDIDATES = 12
_CACHE: OrderedDict[str, ShotResponse] = OrderedDict()
_CACHE_SIZE = 64


def _u(x: float) -> float:
    """A probability/quality for the API: rounded and clamped to [0, 1] (noise can overshoot)."""
    return round(min(1.0, max(0.0, float(x))), 3)


def _difficulty(p: float) -> str:
    if p >= 0.85:
        return "easy"
    if p >= 0.6:
        return "medium"
    if p >= 0.35:
        return "hard"
    return "very hard"


def _dedupe(cands: list[cand_mod.Candidate], limit: int) -> list[cand_mod.Candidate]:
    out, seen = [], set()
    for c in cands:
        k = (c.type, c.target, c.pocket, c.via)
        if k not in seen:
            seen.add(k)
            out.append(c)
        if len(out) >= limit:
            break
    return out


def _select_candidates(
    cands: list[cand_mod.Candidate], kicks: list[cand_mod.Candidate], combos: list[cand_mod.Candidate], hard: bool
) -> list[cand_mod.Candidate]:
    """Best-first per shot type. In hard positions (nothing easy) the search widens to more
    banks, kicks and combinations: that's where the shots nobody sees live."""
    direct = [c for c in cands if c.type == ShotType.direct][:MAX_CANDIDATES]
    if direct and not hard:
        best = max(c.prior for c in direct)
        strong = [c for c in direct if c.prior >= 0.2 * best]
        direct = strong if len(strong) >= 4 else direct[: max(4, len(strong))]
    banks = _dedupe([c for c in cands if c.type == ShotType.bank], 5 if hard else 2)
    return direct + banks + _dedupe(kicks, 6 if hard else 1) + _dedupe(combos, 4 if hard else 1)


def _cache_key(req: ShotRequest) -> str:
    payload = req.model_dump_json(include={"table": {"spec", "balls", "player_group"}, "skill": True, "max_shots": True, "explain": True, "call": True})
    return hashlib.sha256(payload.encode()).hexdigest()


def plan(req: ShotRequest) -> ShotResponse:
    key = _cache_key(req)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]

    t0 = time.perf_counter()
    state = req.table
    size = state.spec.size.value
    layout = {b.id: (b.x, b.y) for b in state.balls}
    ctx = ShotContext(on_table=frozenset(layout), player_group=state.player_group)
    targets = RULES.legal_targets(ctx)

    def done(shots: list[Shot], message: str | None) -> ShotResponse:
        resp = ShotResponse(
            shots=shots,
            legal_targets=targets,
            message=message,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )
        _CACHE[key] = resp
        if len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
        return resp

    if not targets:
        return done([], "There are no legal balls left to shoot at.")

    w_, l_ = state.spec.width, state.spec.length
    cands = cand_mod.generate(layout, targets, w_, l_, size)
    kicks = cand_mod.generate_kicks(layout, targets, w_, l_, size)
    combos = cand_mod.generate_combos(layout, targets, targets, w_, l_, size)
    best_direct = max((c.prior for c in cands if c.type == ShotType.direct), default=0.0)
    hard = best_direct < 0.3
    selected = _select_candidates(cands, kicks, combos, hard)
    if hard:  # the shots nobody sees: two-rail banks and kiss shots join when nothing is easy
        selected += _dedupe(cand_mod.generate_two_rail_banks(layout, targets, w_, l_, size), 3)
        selected += _dedupe(cand_mod.generate_kisses(layout, targets, w_, l_, size), 3)
    call = req.call
    if call is not None and call.pocket:
        # training: make sure every way of playing the player's call gets searched
        mine = [c for c in cands + kicks + combos if c.target == call.target and c.pocket == call.pocket]
        have = {(c.type, c.target, c.pocket, c.via) for c in selected}
        selected += [c for c in _dedupe(mine, 6) if (c.type, c.target, c.pocket, c.via) not in have]
    results = explore_all(layout, size, selected, ctx, req.skill) if selected else []
    working = [r for r in results if r["variant"]]

    def score(r: dict) -> float:
        return r["p_make"] * (0.55 + 0.45 * r["position_value"]) - 0.5 * r["scratch_risk"] - 1.0 * r["loss_risk"]

    working.sort(key=score, reverse=True)
    top = score(working[0]) if working else 0.0
    picked: list[dict] = []
    seen: set[tuple[int, str]] = set()
    for r in working:
        k = (r["candidate"]["target"], r["candidate"]["pocket"])
        if k in seen:
            continue
        # don't pad the list with long shots once a real option exists
        if picked and (r["p_make"] < 0.1 or score(r) < 0.25 * top):
            continue
        seen.add(k)
        picked.append(r)
        if len(picked) == req.max_shots:
            break

    if call is not None and call.pocket:
        call_results = [r for r in working if r["candidate"]["target"] == call.target and r["candidate"]["pocket"] == call.pocket]
        call_best = max(call_results, key=score) if call_results else None
        if call_best is not None and call_best not in picked:
            picked.append(call_best)
    else:
        call_best = None

    # precision: centre each chosen stroke in its potting window and firm up its odds
    polish(layout, size, picked, ctx, req.skill)
    picked.sort(key=score, reverse=True)

    shots: list[Shot] = []
    for r in picked:
        c, v = r["candidate"], r["variant"]
        traj = sample_trajectory(layout, size, v["phi"], v["v0"], v["a"], v["b"], v["theta"])
        outcome: Outcome = RULES.judge(ctx, c["target"], c["pocket"], traj.pop("summary"))
        first = c["via"] if c.get("via") is not None else c["target"]
        kick_pts = [tuple(p) for p in c.get("kick_points") or ()]
        cues = build_cues(
            c["target"], c["pocket"], kick_pts[-1] if kick_pts else layout[0], layout[first], tuple(c["ghost"]),
            v["a"], v["b"], v["v0"], v["theta"],
        )
        notes = list(c["notes"])
        if r["scratch_risk"] >= 0.1:
            notes.append(f"scratch risk about {round(r['scratch_risk'] * 100)}%")
        if not outcome.target_potted:
            notes.append("the exact nominal stroke is borderline; small errors decide this one")
        shots.append(
            Shot(
                rank=0, type=ShotType(c["type"]), target_ball=c["target"], pocket=c["pocket"],
                via_ball=c.get("via"), aim_path=[tuple(layout[0]), *kick_pts, tuple(c["ghost"])],
                params=ShotParams(
                    phi_deg=round(v["phi"] % 360, 3), speed_mps=round(v["v0"], 3),
                    tip_a=v["a"], tip_b=v["b"], elevation_deg=v["theta"],
                ),
                cues=cues, p_make=_u(r["p_make"]), scratch_risk=_u(r["scratch_risk"]),
                position_value=_u(r["position_value"]), difficulty=_difficulty(r["p_make"]),
                score=round(score(r), 4), cb_spread=[tuple(p) for p in r["cb_spread"]],
                next_shot=r["next_shot"], outcome=outcome, trajectory=Trajectory(**traj), notes=notes,
            )
        )

    # Never come back empty-handed: if the geometric candidates found no pot, sweep every stroke.
    if not shots:
        for v in brute.search(layout, size, ctx, req.skill, keep=req.max_shots):
            shots.append(_brute_shot(v, layout, size, ctx, w_, l_))
    # A training call always gets an answer: the best way to play it, however unlikely.
    if call is not None and call.pocket and call.target in targets and call_best is None             and not any(x.target_ball == call.target and x.pocket == call.pocket for x in shots):
        for v in brute.search(layout, size, ctx, req.skill, want=(call.target, call.pocket), keep=1):
            shots.append(_brute_shot(v, layout, size, ctx, w_, l_))

    # A safety is always on the table when the pots aren't convincing (or the player called one).
    if top < 0.7 or (call is not None and not call.pocket):
        safe = find_safety(layout, size, ctx, req.skill, w_, l_)
        if safe is not None:
            shots.append(_safety_shot(safe, layout, size, ctx))
    if not shots:  # trapped: the best legal escape the sweep found, else the least-bad stroke
        esc = brute.escape(layout, size, ctx, req.skill)
        if esc is not None:
            shot = _safety_shot(esc, layout, size, ctx)
            shot.notes = ["escape: the only legal hits from here go off the rails", *shot.notes[1:]]
            shots.append(shot)
        else:
            shots.append(_last_resort(layout, size, ctx, targets))
    shots.sort(key=lambda s_: s_.score, reverse=True)
    for i, s_ in enumerate(shots, start=1):
        s_.rank = i
    verdict = _verdict(call, shots, call_best, targets) if call is not None else None
    shots = shots[: req.max_shots + 1]

    # explanations
    colours = {b.id: b.colour for b in state.balls}
    sheets = [fact_sheet(s, shots[i + 1] if i == 0 and len(shots) > 1 else None, req.skill.value, colours) for i, s in enumerate(shots)]
    for s, f in zip(shots, sheets):
        s.explanation = templates.render(f)
        s.next_shot = next_shot_text(s.next_shot, colours)
    if req.explain:
        texts = claude.explain(sheets)
        if texts:
            for s in shots:
                if s.rank in texts:
                    s.explanation, s.explanation_source = texts[s.rank], "claude"

    message = None
    best_pot = max((x.p_make for x in shots if x.type != ShotType.safety), default=0.0)
    if shots[0].scratch_risk >= 0.99 and shots[0].type == ShotType.safety:
        message = "The cue ball is boxed in: nothing legal is possible without a jump shot. This is the least-bad stroke."
    elif shots[0].type == ShotType.safety:
        message = "No pot here is worth the risk. The smartest play is a safety."
    elif best_pot < 0.35:
        message = "Nothing here is a high-percentage pot. The best option is shown; compare it with the safety."
    resp = done(shots, message)
    resp.verdict = verdict
    return resp


def _verdict(call, shots: list[Shot], call_best: dict | None, targets: list[int]) -> CallVerdict:
    legal = call.target in targets
    best = shots[0] if shots else None
    if not call.pocket:
        mine = next((s for s in shots if s.type == ShotType.safety and s.target_ball == call.target), None) or next(
            (s for s in shots if s.type == ShotType.safety), None)
        if mine is None:
            return CallVerdict(shot=None, rank=None, legal=legal, message="No clean safety was found from here.")
        msg = "Spot on: the safety is the best play." if mine.rank == 1 else (
            f"A safety ranks #{mine.rank} here; the best play is the {_kind(best)}.")
        return CallVerdict(shot=mine, rank=mine.rank, legal=legal, message=msg)
    if not legal:
        return CallVerdict(shot=None, rank=None, legal=False, message="That ball isn't legal for you right now, so that call is a foul.")
    mine = next((s for s in shots if s.target_ball == call.target and s.pocket == call.pocket), None)
    if mine is None:
        return CallVerdict(shot=None, rank=None, legal=True,
                           message="No stroke makes that pot reliably: blocked, too thin, or the cue ball can't get there.")
    if mine.rank == 1:
        return CallVerdict(shot=mine, rank=1, legal=True, message="Spot on: that's the engine's best shot too.")
    if mine.p_make < 0.05:
        odds = "under 1%" if mine.p_make < 0.01 else f"about {round(mine.p_make * 100)}%"
        return CallVerdict(shot=mine, rank=mine.rank, legal=True,
                           message=f"It can be done, but it's a long shot ({odds} as a {_kind(mine)}). "
                           f"The best is the {_kind(best)} at {round(best.p_make * 100)}%.")
    return CallVerdict(shot=mine, rank=mine.rank, legal=True,
                       message=f"Playable ({round(mine.p_make * 100)}% as a {mine.type.value}), but #{mine.rank}. "
                       f"The best is the {_kind(best)} at {round(best.p_make * 100)}%.")


def _brute_shot(v: dict, layout, size: str, ctx: ShotContext, w: float, l: float) -> Shot:
    """A stroke found by the full sweep, presented like any other shot."""
    sim = simulate_shot(layout, size, v["phi"], v["v0"], v["a"], v["b"], want_paths=True)
    kind, via = brute.classify(sim, v["target"], w, l, size)
    first = via if via is not None else v["target"]
    ghost, route = _first_contact_ghost(layout, size, {**v, "target": first})
    traj = sample_trajectory(layout, size, v["phi"], v["v0"], v["a"], v["b"], 0.0)
    outcome = RULES.judge(ctx, v["target"], v["pocket"], traj.pop("summary"))
    from_pt = route[-2] if len(route) > 2 else layout[0]
    cues = build_cues(v["target"], v["pocket"], from_pt, layout[first], ghost, v["a"], v["b"], v["v0"], 0.0)
    p, pos, scr = v["p_make"], v["position_value"], v["scratch_risk"]
    notes = ["found by sweeping every stroke direction: the kind of shot few would see"]
    if "near_miss" in v:
        notes.append(f"even the best stroke only gets it within {max(1, round(v['near_miss'] * 100))} cm of the pocket")
    elif not outcome.target_potted:
        notes.append("the exact nominal stroke is borderline; small errors decide this one")
    return Shot(
        rank=0, type=kind, target_ball=v["target"], pocket=v["pocket"], via_ball=via,
        aim_path=[tuple(q) for q in route],
        params=ShotParams(phi_deg=round(v["phi"] % 360, 3), speed_mps=round(v["v0"], 3), tip_a=v["a"], tip_b=v["b"], elevation_deg=0.0),
        cues=cues, p_make=_u(p), scratch_risk=_u(scr), position_value=_u(pos),
        difficulty=_difficulty(p), score=round(p * (0.55 + 0.45 * pos) - 0.5 * scr, 4),
        cb_spread=[tuple(q) for q in v["spread"]], next_shot=None, outcome=outcome,
        trajectory=Trajectory(**traj), notes=notes,
    )


def _last_resort(layout, size: str, ctx: ShotContext, targets: list[int]) -> Shot:
    """Nothing pots and no safety makes a legal hit (the cue ball is completely trapped):
    still show the least-bad stroke, a firm hit at the nearest legal ball, clearly labelled."""
    import math as _m

    cue = layout[0]
    t = min(targets, key=lambda i: (layout[i][0] - cue[0]) ** 2 + (layout[i][1] - cue[1]) ** 2)
    # pooltool's phi: 0 deg along +x, counter-clockwise
    phi = _m.degrees(_m.atan2(layout[t][1] - cue[1], layout[t][0] - cue[0])) % 360
    v = {"phi": phi, "v0": 2.0, "a": 0.0, "b": 0.0, "target": t, "route": "direct",
         "foul_rate": 1.0, "mean_ease": 0.5, "spread": [], "score": -1.0}
    shot = _safety_shot(v, layout, size, ctx)
    shot.notes = ["the cue ball is boxed in: no legal hit exists without a jump shot, so this is the least-bad stroke",
                  *shot.notes[1:]]
    return shot


def _kind(s: Shot | None) -> str:
    if s is None:
        return "other option"
    return {"direct": "pot", "bank": "bank", "kick": "kick shot", "combo": "combination", "kiss": "kiss shot", "safety": "safety"}[s.type.value]


def find_safety(layout, size: str, ctx: ShotContext, skill, w: float, l: float) -> dict | None:
    targets = RULES.legal_targets(ctx)
    cue = layout[0]
    targets = sorted(targets, key=lambda t: (layout[t][0] - cue[0]) ** 2 + (layout[t][1] - cue[1]) ** 2)[:5]
    on_table = sorted(ctx.on_table)
    jobs = [(layout, size, t, on_table, ctx.player_group.value, v0, w, l) for t in targets for v0 in SAFETY_SPEEDS]
    variants = [v for out in _map(safety_job, jobs) for v in out]
    if not variants:
        return None
    variants.sort(key=lambda v: v["ease"] + 0.2 * abs(v["thick"]))  # thin hits foul more under noise
    picks, seen = [], set()
    for v in variants:  # variety: different balls / routes get a Monte Carlo look
        k = (v["target"], v["route"], round(v["thick"], 1))
        if k in seen:
            continue
        seen.add(k)
        picks.append(v)
        if len(picks) == 8:
            break
    mc = _map(safety_mc_job, [(layout, size, v, on_table, ctx.player_group.value, skill.value,
                                layout_seed(layout, f"safe{i}")) for i, v in enumerate(picks)])
    best = max(mc, key=lambda m: safety_score(m["foul_rate"], m["mean_ease"]))
    best["score"] = safety_score(best["foul_rate"], best["mean_ease"])
    return best


def _first_contact_ghost(layout, size: str, v: dict) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """Where the cue ball is when it meets the object ball, and the route it took to get
    there (rail contacts included), from the simulation itself."""
    sim = simulate_shot(layout, size, v["phi"], v["v0"], v["a"], v["b"], want_paths=True)
    obj = sim.paths.get(v["target"], [])
    t_c = next((obj[k][0] for k in range(len(obj) - 1)
                if abs(obj[k + 1][1] - obj[k][1]) + abs(obj[k + 1][2] - obj[k][2]) > 1e-5), None)
    cue = sim.paths.get(0, [])
    if t_c is None or not cue:
        return layout[v["target"]], [tuple(layout[0]), tuple(layout[v["target"]])]
    route = [(p[1], p[2]) for p in cue if p[0] <= t_c + 1e-9]
    best = min(cue, key=lambda p: abs(p[0] - t_c))
    ghost = (best[1], best[2])
    # keep only the corners of the route (cushion contacts), not every sliding/rolling event
    pts = [route[0]]
    for q in route[1:]:
        if len(pts) >= 2:
            a, b = pts[-2], pts[-1]
            cross = (b[0] - a[0]) * (q[1] - b[1]) - (b[1] - a[1]) * (q[0] - b[0])
            if abs(cross) < 1e-5:
                pts[-1] = q
                continue
        pts.append(q)
    if pts[-1] != ghost:
        pts.append(ghost)
    return ghost, pts


def _safety_shot(v: dict, layout, size: str, ctx: ShotContext) -> Shot:
    traj = sample_trajectory(layout, size, v["phi"], v["v0"], v["a"], v["b"], 0.0)
    summary = traj.pop("summary")
    outcome = RULES.judge(ctx, v["target"], "", summary)
    ghost, route_pts = _first_contact_ghost(layout, size, v)
    cues = build_cues(v["target"], "", layout[0], layout[v["target"]], ghost, v["a"], v["b"], v["v0"], 0.0)
    route = v["route"]
    notes = ["safety: no pot, leave your opponent nothing"]
    if route.startswith("kick:"):
        notes.append(f"kick off the {route.split(':')[1]} cushion to reach it")
    return Shot(
        rank=0, type=ShotType.safety, target_ball=v["target"], pocket="",
        aim_path=[tuple(p) for p in route_pts],
        params=ShotParams(phi_deg=round(v["phi"] % 360, 3), speed_mps=round(v["v0"], 3), tip_a=v["a"], tip_b=v["b"], elevation_deg=0.0),
        cues=cues, p_make=_u(1 - v["foul_rate"]), scratch_risk=_u(v["foul_rate"]),
        position_value=_u(1 - v["mean_ease"]), difficulty=_difficulty(1 - v["foul_rate"]),
        score=round(v["score"], 4), cb_spread=[tuple(p) for p in v["spread"]], next_shot=None,
        outcome=outcome, trajectory=Trajectory(**traj), notes=notes,
    )


__all__ = ["plan", "POCKET_NAMES"]
