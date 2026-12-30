"""Claude vision for *semantic* questions only: "is this a pool game?" and "which ball is
in this crop?". Geometry always comes from OpenCV. Every call degrades gracefully."""

from __future__ import annotations

import base64
import json
import logging

import anthropic
import cv2
import numpy as np

from accue.explain.claude import MODEL, _get_client, available, mark_missing_credentials

log = logging.getLogger("accue.vision.claude")


def _jpeg_b64(bgr: np.ndarray, long_edge: int = 1280) -> str:
    h, w = bgr.shape[:2]
    s = min(1.0, long_edge / max(h, w))
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.standard_b64encode(buf.tobytes()).decode()


def _ask(image_b64: str, prompt: str, schema: dict, max_tokens: int = 2000) -> dict | None:
    if not available():
        return None
    try:
        resp = _get_client().beta.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
    except anthropic.APIError as e:
        log.warning("Claude vision unavailable (%s); continuing with CV only", type(e).__name__)
        return None
    except Exception as e:
        if not mark_missing_credentials(e):
            log.exception("Claude vision call failed")
        return None
    if resp.stop_reason != "end_turn":
        return None
    text = next((b.text for b in resp.content if b.type == "text"), None)
    try:
        return json.loads(text) if text else None
    except ValueError:
        return None


CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "is_pool_table": {"type": "boolean"},
        "is_game_in_progress": {"type": "boolean"},
        "whole_table_visible": {"type": "boolean"},
        "source": {"type": "string", "enum": ["photo", "screenshot", "other"]},
        "reason": {"type": "string"},
    },
    "required": ["is_pool_table", "is_game_in_progress", "whole_table_visible", "source", "reason"],
    "additionalProperties": False,
}


def classify(bgr: np.ndarray) -> dict | None:
    return _ask(
        _jpeg_b64(bgr),
        "Is this an image of a pool/billiards table (real photo or video-game screenshot)? "
        "Is a game in progress (balls on the table)? Is the whole playing surface with all six "
        "pockets visible? Give a one-sentence reason a user would understand.",
        CLASSIFY_SCHEMA,
        600,
    )


LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "crops": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "ball": {"type": "integer", "description": "0 = cue ball, 1-15 = numbered ball, -1 = not a ball"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["index", "ball", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["crops"],
    "additionalProperties": False,
}


def label_crops(sheet: np.ndarray, n: int) -> dict[int, tuple[int, str]] | None:
    out = _ask(
        _jpeg_b64(sheet, 1600),
        f"This sheet shows {n} numbered crops (#0 to #{n - 1}) of balls on a pool table, from an "
        "8-ball game with a standard set: 1 yellow, 2 blue, 3 red, 4 purple, 5 orange, 6 green, "
        "7 maroon, 8 black, 9-15 the same colours as 1-7 but striped (white with a coloured band), "
        "0 = the plain white cue ball. For each crop give the ball number, or -1 if it is not a "
        "ball (shadow, hand, chalk, pocket). Use the colour and solid/stripe pattern; the printed "
        "number may not be visible.",
        LABEL_SCHEMA,
    )
    if not out:
        return None
    return {int(c["index"]): (int(c["ball"]), c["confidence"]) for c in out.get("crops", [])}
