"""End-to-end UI smoke test: upload a synthetic photo, verify, find shots, screenshot each step.

Needs the API on :8000 and the web app on :5173.
    python eval/ui_smoke.py --out shots_dir [--seed 1005] [--view top] [--width 1440 --height 900]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth import render  # noqa: E402

from playwright.sync_api import sync_playwright  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1005)
    ap.add_argument("--view", default="game")
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--url", default="http://localhost:5173")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img_path = out / f"input_{args.seed}.png"
    cv2.imwrite(str(img_path), render(args.seed, view=args.view).image)

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": args.width, "height": args.height}, device_scale_factor=1)
        errors: list[str] = []
        page.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))

        page.goto(args.url + "/?hq")
        page.wait_for_selector("text=Choose an image")
        time.sleep(4)
        page.screenshot(path=str(out / "1_hero.png"), timeout=150000)

        page.set_input_files("input[type=file]", str(img_path))  # analyses automatically
        page.wait_for_selector("text=Find the shot", timeout=60000)
        time.sleep(3.5)
        page.screenshot(path=str(out / "2_edit.png"), timeout=150000)

        page.click("text=Find the shot")
        page.wait_for_selector(".card", timeout=240000)
        time.sleep(2.5)
        page.screenshot(path=str(out / "3_shot.png"), timeout=150000)
        time.sleep(2.5)
        page.screenshot(path=str(out / "4_replay.png"), timeout=150000)

        # back to the editor and forward again (the "guess first" training mode is hidden in the UI)
        page.click("text=Edit layout")
        page.wait_for_selector("text=Find the shot", timeout=20000)
        browser.close()

    print("console problems:" if errors else "no console errors")
    for e in errors[:20]:
        print("  ", e[:300])


if __name__ == "__main__":
    main()
