"""Sanity checks that our adapter + sign conventions match real pool behaviour."""

import math

import pytest

from accue.engine import geometry as g
from accue.physics.sim import simulate_shot, sample_trajectory
from accue.schemas import TABLE_DIMENSIONS, TableSize

W, L = TABLE_DIMENSIONS[TableSize.nine]
# straight-in to the top-right corner along the 45 degree line
OB = (W - 0.40, L - 0.40)
CB = (W - 0.80, L - 0.80)
GHOST = (OB[0] - 2 * g.R / math.sqrt(2), OB[1] - 2 * g.R / math.sqrt(2))


def _straight(b: float, v0: float = 2.5):
    return simulate_shot({0: CB, 1: OB}, "9ft", 45.0, v0, 0.0, b, want_paths=True)


def test_straight_in_pots():
    sim = _straight(0.0)
    assert sim.first_contact == 1
    assert sim.potted.get(1) == "rt"


def test_stun_stops_near_contact():
    sim = _straight(-0.15, v0=3.0)  # slight below center = stun at this distance
    assert 0 in sim.final
    assert g.norm(g.sub(sim.final[0], GHOST)) < 0.12


def test_follow_goes_forward_and_draw_comes_back():
    fwd = (math.cos(math.radians(45)), math.sin(math.radians(45)))
    follow = _straight(0.5)
    draw = _straight(-0.5)
    # follow may scratch in the same pocket; if it stayed up it must be past the ghost ball
    if 0 in follow.final:
        assert g.dot(g.sub(follow.final[0], GHOST), fwd) > 0.05
    else:
        assert follow.potted.get(0) == "rt"
    # draw must bring the cue ball back past where it started relative to the ghost ball
    # (it may even scratch in the side pocket on this 45 degree line, which is correct)
    along = [g.dot(g.sub((x, y), GHOST), fwd) for _, x, y in draw.paths[0]]
    contact = along.index(max(along))
    assert max(along) == pytest.approx(0.0, abs=0.01)  # it reached the ghost ball
    assert min(along[contact:]) < -0.3  # ...then came back at least 30 cm


def test_tangent_line_on_stun_cut():
    # 30 degree cut, cue ball arrives sliding (hit firmly, slightly below center)
    obj = (0.6, 1.6)
    target_dir = (0.0, 1.0)
    ghost = g.sub(obj, g.scale(target_dir, 2 * g.R))
    cut = math.radians(30)
    cue = g.sub(ghost, g.scale((math.sin(cut), math.cos(cut)), 0.35))
    phi = g.heading_deg(g.sub(ghost, cue))
    sim = simulate_shot({0: cue, 1: obj}, "9ft", phi, 3.0, 0.0, -0.2, want_paths=True)
    assert sim.first_contact == 1
    ob_path = sim.paths[1]
    i = next(k for k in range(len(ob_path) - 1) if g.norm(g.sub(ob_path[k + 1][1:], ob_path[k][1:])) > 1e-4)
    t_c = ob_path[i][0]
    ob_dir = g.sub(ob_path[i + 1][1:], ob_path[i][1:])
    cb_path = sim.paths[0]
    j = max(k for k, p in enumerate(cb_path) if p[0] <= t_c + 1e-9)
    cb_dir = g.sub(cb_path[j + 1][1:], cb_path[j][1:])
    assert g.angle_between_deg(ob_dir, target_dir) < 33  # throw shifts it a little
    assert 80 <= g.angle_between_deg(cb_dir, ob_dir) <= 100


def test_trajectory_sampling_shapes():
    traj = sample_trajectory({0: CB, 1: OB, 5: (0.3, 0.3)}, "9ft", 45.0, 2.5, 0.0, 0.0, 0.0, fps=60)
    tracks = {t["id"]: t for t in traj["tracks"]}
    assert len(tracks[5]["frames"]) == 1  # static ball sends one frame
    assert tracks[1]["pocket"] == "rt" and tracks[1]["pocketed_at"] > 0
    assert len(tracks[0]["frames"]) > 30
    for row in tracks[0]["frames"]:
        assert len(row) == 6
        assert math.isclose(sum(c * c for c in row[2:]), 1.0, abs_tol=1e-3)
    kinds = {e["kind"] for e in traj["events"]}
    assert {"cue", "ball_ball", "pocket"} <= kinds


@pytest.mark.parametrize("size", ["7ft", "8ft", "9ft"])
def test_table_sizes(size):
    w, l = TABLE_DIMENSIONS[TableSize(size)]
    sim = simulate_shot({0: (w / 2, l / 4), 1: (w / 2, l / 2)}, size, 90.0, 2.0)
    assert sim.first_contact == 1
