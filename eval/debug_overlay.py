"""Draw what the vision pipeline sees on an image: outline, detections, ids. usage: debug_overlay.py img out.png"""
import sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))
from accue.vision.pipeline import reconstruct  # noqa: E402

r = reconstruct([open(sys.argv[1], "rb").read()])
im = r.images[0]
print("mode", im.mode, "tilt", im.tilt_deg, "size", r.table.spec.size.value)
img = cv2.imread(sys.argv[1])
pc = [(int(c[0]), int(c[1])) for c in im.play_corners]
for i in range(4):
    cv2.line(img, pc[i], pc[(i + 1) % 4], (0, 255, 0), 2)
for b in im.balls:
    cv2.circle(img, (int(b.u), int(b.v)), int(b.r) + 3, (255, 255, 0), 2)
    cv2.putText(img, f"{b.id}:{b.confidence:.2f}", (int(b.u) + 12, int(b.v)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    print(b.id, round(b.u), round(b.v), round(b.r, 1), round(b.confidence, 2))
cv2.imwrite(sys.argv[2], img)
