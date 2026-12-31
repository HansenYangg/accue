"""HTTP-level checks: error shapes the frontend relies on."""

import sys
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "eval"))
from synth import render  # noqa: E402

from accue.api.main import app  # noqa: E402

client = TestClient(app)


def _png(img) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


def test_health():
    assert client.get("/api/health").json() == {"ok": True}


def test_overlapping_layout_is_a_readable_422():
    body = {"table": {"spec": {"size": "9ft"}, "balls": [{"id": 0, "x": 0.5, "y": 0.5}, {"id": 1, "x": 0.51, "y": 0.5}]}}
    r = client.post("/api/shots", json=body)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_layout"
    assert "overlap" in r.json()["error"]["message"]


def test_bad_corner_json():
    img = _png(render(3001, view="game").image)
    r = client.post("/api/reconstruct", files={"files": ("a.png", img, "image/png")}, data={"corners": "{not json"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "bad_corners"


def test_corners_round_trip():
    scene = render(3001, view="game")
    img = _png(scene.image)
    auto = client.post("/api/reconstruct", files={"files": ("a.png", img, "image/png")}).json()
    corners = auto["images"][0]["play_corners"]
    again = client.post("/api/reconstruct", files={"files": ("a.png", img, "image/png")}, data={"corners": __import__("json").dumps([corners])}).json()
    assert len(again["table"]["balls"]) >= len(auto["table"]["balls"]) - 1


def test_not_an_image_error_shape():
    r = client.post("/api/reconstruct", files={"files": ("a.png", b"nope", "image/png")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unreadable_image"


def test_unexpected_error_is_a_clear_json_message(monkeypatch):
    import accue.api.main as main

    def boom(_req):
        raise RuntimeError("simulated bug")

    monkeypatch.setattr(main, "plan", boom)
    c = TestClient(app, raise_server_exceptions=False)
    body = {"table": {"spec": {"size": "9ft"}, "player_group": "open",
                      "balls": [{"id": 0, "x": 0.5, "y": 0.5}, {"id": 1, "x": 0.6, "y": 1.5}]}}
    r = c.post("/api/shots", json=body)
    assert r.status_code == 500
    err = r.json()["error"]
    assert err["code"] == "internal" and "try again" in err["message"].lower()
