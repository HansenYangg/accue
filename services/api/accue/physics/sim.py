"""Thin adapter over pooltool. Everything else in accue speaks plain tuples/dataclasses,
so this module is the only place that knows pooltool's API (and it is picklable-friendly:
worker processes call `simulate_shot` with plain data)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pooltool as pt
from pooltool.objects.table.specs import PocketTableSpecs

from accue.schemas import TABLE_DIMENSIONS, TableSize

_CUSHION_EVENTS = {pt.EventType.BALL_LINEAR_CUSHION, pt.EventType.BALL_CIRCULAR_CUSHION}

# A layout is a mapping of ball id -> (x, y). Ball id 0 = cue ball.
Layout = dict[int, tuple[float, float]]


def _pt_id(ball_id: int) -> str:
    return "cue" if ball_id == 0 else str(ball_id)


def _our_id(pt_id: str) -> int:
    return 0 if pt_id == "cue" else int(pt_id)


@lru_cache(maxsize=8)
def get_table(size: str) -> pt.Table:
    w, l = TABLE_DIMENSIONS[TableSize(size)]
    return pt.Table.from_table_specs(PocketTableSpecs(l=l, w=w))


@lru_cache(maxsize=8)
def pocket_centers(size: str) -> dict[str, tuple[float, float]]:
    table = get_table(size)
    return {pid: (float(p.center[0]), float(p.center[1])) for pid, p in table.pockets.items()}


@lru_cache(maxsize=8)
def pocket_radii(size: str) -> dict[str, float]:
    return {pid: float(p.radius) for pid, p in get_table(size).pockets.items()}


@dataclass(slots=True)
class SimResult:
    potted: dict[int, str]  # ball id -> pocket id
    potted_time: dict[int, float]
    first_contact: int | None
    cushion_after_contact: bool
    final: Layout  # resting positions of balls still on the table
    duration: float
    # event-level path of every ball: list of (t, x, y), used for aim refinement
    paths: dict[int, list[tuple[float, float, float]]] = field(default_factory=dict)


MAX_EVENTS = 400


def _build_system(layout: Layout, size: str) -> pt.System:
    balls = {_pt_id(i): pt.Ball.create(_pt_id(i), xy=xy) for i, xy in layout.items()}
    return pt.System(cue=pt.Cue(cue_ball_id="cue"), table=get_table(size), balls=balls)


def _run(layout: Layout, size: str, phi: float, v0: float, a: float, b: float, theta: float,
         t_final: float | None = None) -> pt.System:
    system = _build_system(layout, size)
    system.cue.set_state(V0=v0, phi=phi % 360.0, theta=theta, a=a, b=b)
    # a real shot is 20-60 events; a few noisy strokes (a ball frozen to a rail) make pooltool grind through
    # thousands of micro-collisions for seconds. Cap it: the outcome is long decided by then.
    pt.simulate(system, inplace=True, t_final=t_final, max_events=MAX_EVENTS)
    return system


def _summarize(system: pt.System, want_paths: bool) -> SimResult:
    potted: dict[int, str] = {}
    potted_time: dict[int, float] = {}
    first_contact: int | None = None
    first_contact_t = math.inf
    cushion_after = False
    for ev in system.events:
        et = ev.event_type
        if et == pt.EventType.BALL_BALL and first_contact is None and "cue" in ev.ids:
            other = ev.ids[0] if ev.ids[1] == "cue" else ev.ids[1]
            first_contact = _our_id(other)
            first_contact_t = ev.time
        elif et == pt.EventType.BALL_POCKET:
            bid = _our_id(ev.ids[0])
            potted[bid] = ev.ids[1]
            potted_time[bid] = float(ev.time)
        elif et in _CUSHION_EVENTS and ev.time >= first_contact_t:
            cushion_after = True

    final: Layout = {}
    paths: dict[int, list[tuple[float, float, float]]] = {}
    for pid, ball in system.balls.items():
        bid = _our_id(pid)
        if bid not in potted:
            final[bid] = (float(ball.state.rvw[0][0]), float(ball.state.rvw[0][1]))
        if want_paths:
            h = ball.history
            paths[bid] = [(float(t), float(r[0][0]), float(r[0][1])) for t, r in zip(h.ts, h.rvws)]
    return SimResult(
        potted=potted,
        potted_time=potted_time,
        first_contact=first_contact,
        cushion_after_contact=cushion_after,
        final=final,
        duration=float(system.t),
        paths=paths,
    )


def simulate_shot(
    layout: Layout,
    size: str,
    phi: float,
    v0: float,
    a: float = 0.0,
    b: float = 0.0,
    theta: float = 0.0,
    want_paths: bool = False,
    t_final: float | None = None,
) -> SimResult:
    """t_final cuts the simulation short (fast sweeps); `final` positions are then not at rest."""
    return _summarize(_run(layout, size, phi, v0, a, b, theta, t_final), want_paths)


# ------------------------------------------------------------------ replay sampling


def _quat_mul(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q
    x2, y2, z2, w2 = r
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


def sample_trajectory(
    layout: Layout, size: str, phi: float, v0: float, a: float, b: float, theta: float, fps: int = 60
) -> dict:
    """Re-run a shot and sample every ball at `fps`, integrating angular velocity into
    an orientation quaternion so the frontend can render realistic rolling."""
    system = _run(layout, size, phi, v0, a, b, theta)
    summary = _summarize(system, want_paths=False)
    dt = 1.0 / fps
    pt.continuize(system, dt=dt, inplace=True)

    n_frames = 0
    tracks = []
    for pid, ball in system.balls.items():
        bid = _our_id(pid)
        rvw, states, ts = ball.history_cts.vectorize()
        n_frames = max(n_frames, len(ts))
        q = np.array([0.0, 0.0, 0.0, 1.0])
        rows: list[list[float]] = []
        moved = False
        x0, y0 = rvw[0][0][0], rvw[0][0][1]
        for k in range(len(ts)):
            pos, w = rvw[k][0], rvw[k][2]
            if k > 0:
                omega = rvw[k - 1][2]
                ang = float(np.linalg.norm(omega)) * dt
                if ang > 1e-9:
                    axis = omega / np.linalg.norm(omega)
                    s = math.sin(ang / 2)
                    q = _quat_mul(np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(ang / 2)]), q)
                    q /= np.linalg.norm(q)
            if abs(pos[0] - x0) > 1e-6 or abs(pos[1] - y0) > 1e-6 or np.linalg.norm(w) > 1e-6:
                moved = True
            if states[k] == pt.constants.pocketed:
                break  # pooltool teleports a potted ball into the pocket; the replay animates the drop itself
            rows.append([round(float(pos[0]), 4), round(float(pos[1]), 4), *[round(float(c), 4) for c in q]])
        if not moved:
            rows = rows[:1]
        tracks.append(
            {
                "id": bid,
                "frames": rows,
                "pocketed_at": summary.potted_time.get(bid),
                "pocket": summary.potted.get(bid),
            }
        )

    events = []
    for ev in system.events:
        et = ev.event_type
        kind = None
        if et == pt.EventType.STICK_BALL:
            kind = "cue"
        elif et == pt.EventType.BALL_BALL:
            kind = "ball_ball"
        elif et in _CUSHION_EVENTS:
            kind = "cushion"
        elif et == pt.EventType.BALL_POCKET:
            kind = "pocket"
        if kind is None:
            continue
        ball_ids = [_our_id(i) for i in ev.ids if i in system.balls]
        if not ball_ids:
            continue
        agent = next((ag for ag in ev.agents if ag.id in system.balls and ag.final is not None), None)
        if agent is None:
            continue
        x, y = float(agent.final.state.rvw[0][0]), float(agent.final.state.rvw[0][1])
        pos = [[_our_id(ag.id), round(float(ag.final.state.rvw[0][0]), 4), round(float(ag.final.state.rvw[0][1]), 4)]
               for ag in ev.agents if ag.id in system.balls and ag.final is not None]
        events.append(
            {
                "t": round(float(ev.time), 4),
                "kind": kind,
                "balls": ball_ids,
                "x": round(x, 4),
                "y": round(y, 4),
                "pocket": ev.ids[1] if kind == "pocket" else None,
                "pos": pos,
            }
        )

    return {
        "fps": fps,
        "duration": round(float(system.t), 3),
        "tracks": tracks,
        "events": events,
        "summary": summary,
    }


def warmup() -> None:
    """Trigger numba JIT (cached on disk after the first ever run)."""
    simulate_shot({0: (0.5, 0.5), 1: (0.5, 1.5)}, TableSize.nine.value, 90.0, 2.0)
