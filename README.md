# accue

**accurate + cue.** Upload a photo or screenshot of an 8-ball game in progress. accue rebuilds the table,
simulates thousands of strokes with real ball physics, and shows the best shots: where to aim, where to
strike the cue ball, how hard, an animated replay, and why it's the right choice.

```
apps/web/        React + three.js frontend (Vite, TypeScript)
services/api/    FastAPI backend: vision, physics, shot search, explanations
eval/            synthetic scene generator, accuracy evaluation, UI smoke test
```

## How it works

| Stage | Technique | Notes |
|---|---|---|
| Table geometry | OpenCV | The cloth outline is fitted from its 4 longest hull edges, because corner pockets chamfer the corners. Side pockets tell long rails from short ones. The cushion nose is refined inside the rail. |
| Ball positions | OpenCV | Distance-transform peaks split touching balls, and Hough circles catch cloth-coloured balls. Centres get sub-pixel edge fitting in the original image, then a **sphere-height correction**: camera pose from the homography, then ray ∩ plane z = R. |
| Lighting | Local cloth model | When the felt's lighting is uneven (vignetting, a player's shadow), balls are compared with the cloth right next to them. A ball-contrast check then rejects shaded-felt blobs. |
| Ball identity | CV + Claude vision | White share in the outer ring separates stripes from solids, and Lab colour gives the number. A Hungarian assignment keeps each ball unique. Low-confidence crops go to Claude on one contact sheet. Claude only ever supplies labels, never positions. |
| Multiple images | Fusion | Images are aligned allowing for the table's 180° symmetry. Matching balls are combined by inverse-variance weighting. If images show different positions, the response names the ball and image. |
| Physics | [`pooltool`](https://github.com/ekiefl/pooltool) | Event-based simulator with spin, throw, cushions and pockets. About 10 ms per shot. |
| Shot search | Grid + secant aim + Monte Carlo | Candidates are **direct pots, one- and two-rail banks, one- and two-rail kicks, combinations and kiss shots**. For each one, it sweeps speed (centre ball first, then spin at the most promising speeds) and solves the aim so the object ball heads for the pocket *centre*. A two-stage Monte Carlo with execution noise for the chosen skill level follows. Score = p(make) × leave quality − scratch and loss risk. The search widens automatically when nothing easy exists. |
| Safeties | Sampled strokes + opponent model | Strokes over thickness × speed × spin, plus one-rail kick safeties. Each is judged for fouls and scored by the opponent's best reply from where the balls stop, then checked with Monte Carlo. A safety is always offered when the pots aren't convincing. |
| Training | "Guess first" | You call a ball and pocket (or a safety). The engine finds the best way to play *your* call, by direct, bank, kick or combo, and ranks it against its own answer. |
| Explanation | Claude (`claude-opus-5-5`) | Given a fact sheet the engine computed, and told to cite only those facts. Falls back to a template when there are no credentials. |
| Safety net | Verify step | Missing balls wait in a tray beside the table: drag them on to add, drag balls off to remove, tap one to change its type or colour. If the table outline is wrong, **drag the four corners onto the cushion noses** in the photo view and re-read. |
| Display | Fixed premium table | The 3D table is always the same (walnut / ebony / oak, four cloths). Only the balls come from your image, in the colours they actually show (duplicate colours are fine; 8-ball only needs cue / 8 / solid / stripe). |

## The 3D experience

- **One screen:** the empty state is a slow orbit around a racked table under a lamp. Drop, paste or choose an image and it's read straight away.
- **Editing:** balls drop onto the table. Missing balls wait in a tray: drag them on to add, off to remove, and tap a ball to change it. A "check uncertain balls" shortcut and a corner editor (for a wrong table outline) cover detection mistakes.
- **Shots:** the camera glides behind the cue ball (or switches overhead). A 3D cue strokes in at the exact tip spot and elevation. Impacts play in slow motion with synthesized sound, and the guides glow.
- **Training ("Guess first"):** make your own call (ball and pocket, or a safety) and see how the engine rates it against its best.
- **Rendering:** procedural felt, wood, floor and ball textures. A lamp with emissive shades, volumetric light cones and dust, planar floor reflections, contact shadows, and bloom, depth of field, colour grading, chromatic aberration and grain. Quality adapts to the device.

## Run it

**Backend** (Python 3.11–3.13. On Windows use 3.11 or 3.12: pooltool pins a panda3d dev build.)

```bash
cd services/api
python -m venv .venv && source .venv/Scripts/activate      # or .venv/bin/activate
pip install -e ".[dev]" --extra-index-url https://archive.panda3d.org/
# optional, costs money per analysis: ACCUE_ENABLE_CLAUDE=1 ANTHROPIC_API_KEY=...
# (off by default: CV-only ball labels + template explanations, zero running cost)
uvicorn accue.api.main:app --port 8000
```

Startup takes about 5 s while the simulation workers warm up. The first ever run also compiles
pooltool's numba kernels, which takes about a minute; they are cached after that.

**Frontend**

```bash
cd apps/web
npm install
npm run dev            # http://localhost:5173 (proxies /api to :8000)
npm run gen:api        # regenerate src/api/schema.d.ts from the running API
```

Environment knobs: `ACCUE_WORKERS` (process pool size; `0` = in-process), `ACCUE_ENABLE_CLAUDE=1` (opt-in, paid),
`ACCUE_CLAUDE_MODEL`, `ACCUE_CORS`.

## Test and measure

```bash
cd services/api
pytest -q                                              # 51 tests: physics, rules, engine (kicks, safeties, training), vision, real images, HTTP errors
python ../../eval/eval_vision.py --n 30 --view top     # accuracy on synthetic top-down scenes
python ../../eval/eval_vision.py --n 30 --view oblique --seed 2000
python ../../eval/eval_vision.py --n 30 --view game --seed 3000    # mobile-game screenshots
python ../../eval/eval_vision.py --n 30 --view photo --seed 4000   # degraded "phone photo" style
python ../../eval/real_check.py                        # hand-labelled real images in eval/real/
python ../../eval/engine_scenarios.py                  # hard positions: kicks, combos, safeties
python ../../eval/ui_smoke.py --out /tmp/accue-ui      # end-to-end in headless Chromium, incl. training mode
```

Current results (CV only, Claude disabled):

| Set | Ball recall | False positives / image | Position error (median) | cue/8/solid/stripe right |
|---|---|---|---|---|
| Synthetic top-down (0–12°) | 100% | 0.0 | ~4.5 mm | 95–96% |
| Synthetic oblique (25–55°) | 95% | 0.9 | ~6 mm | 87% |
| Synthetic mobile-game screenshots | 97% | 0.4 | ~6.5 mm | 95% |
| Synthetic degraded photos (lamp pools, arms, blur) | ~78% | 2.2 | ~7 mm | 86% |
| Real images (3, hand-labelled) | 29 / 29 balls | 2 (a player's forearm) | 0.02–0.08 ball radii | — |

For scale, a ball is 57 mm across. Shot planning takes about 2–6 s per layout on a 6-core machine.

## Known limitations / next steps

- The synthetic renderer is geometrically honest but not photoreal. The next accuracy work is a labelled set of
  about 30 real photos and screenshots. `EDGE_RADIUS_BIAS` (used to infer table size) in particular needs
  calibrating on real data.
- Table size inferred from ball size is weak on oblique photos, so the Verify step asks the user to confirm it.
- Not implemented yet: jump/massé, ball-in-hand placement, kiss/carom shots, 9-ball rules (ids 0–15 are kept so
  9-ball's lowest-number-first rule can be added). The `RuleSet` interface and shot types leave room for them.
- Grey cloth on a similar grey floor can fool the automatic outline; the corner editor fixes it.
- Lens distortion isn't modelled. Phone cameras correct most of it.
