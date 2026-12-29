#!/usr/bin/env python3
"""诊断线条提取各中间阶段掩膜与骨架在局部区域的表现。"""
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vectorizer"))
import lines as L
import core
import graticule
import frame_grid as fg

bgr = cv2.imread(str(ROOT / "original/西汉/荆州刺史部.jpg"))
h, w = bgr.shape[:2]
inner = tuple(fg.detect_outer_frame(bgr))
boxes = fg.detect_inner_boxes(bgr, inner)
tmask = cv2.imread(str(ROOT / "vectorizer/out/jz_xihan/text_mask.png"), cv2.IMREAD_GRAYSCALE)
text_dil = cv2.dilate(tmask, core.disk_kernel(2))
scale = max(0.65, min(2.2, max(h, w) / 2600.0))
print("scale=", scale)

box_mask = fg.boxes_to_mask(boxes, (h, w), pad=4)
exclude = box_mask.copy()
exclude[: inner[1] + 2, :] = 1
exclude[inner[3] - 2:, :] = 1
exclude[:, : inner[0] + 2] = 1
exclude[:, inner[2] - 2:] = 1

pc = L.purple_core_mask(bgr, exclude)
pb = L.purple_band_mask(pc, scale)
pb_sk = core.thin_mask(pb)
cyan_all = (graticule.cyan_teal_mask(bgr) & (exclude == 0)).astype(np.uint8)
grid_removal = graticule.build_grid_removal_mask(bgr, inner, exclude)
river_mask = (cyan_all & (grid_removal == 0) & (pb == 0)).astype(np.uint8)
dist_r = cv2.distanceTransform(river_mask, cv2.DIST_L2, 5)
river_mask[(text_dil > 0) & (dist_r <= 1.6)] = 0
river_clean = L.remove_small_components(river_mask, int(12 * scale))
brown = L.brown_candidate_mask(bgr, exclude)
brown[(text_dil > 0)] = 0
brown_raw_nofilter = L.brown_candidate_mask(bgr, exclude)

x0, y0, x1, y1 = 400, 300, 1400, 1300
def vis(m, color=(0, 0, 0)):
    c = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
    mm = m[y0:y1, x0:x1] > 0
    c[mm] = color
    return c

panels = [
    bgr[y0:y1, x0:x1],
    vis(pc, (160, 40, 160)),
    vis(pb, (160, 40, 160)),
    vis(pb_sk, (0, 0, 0)),
    vis(cyan_all, (180, 140, 20)),
    vis(grid_removal, (180, 140, 20)),
    vis(river_clean, (180, 140, 20)),
    vis(brown_raw_nofilter, (40, 100, 160)),
    vis(brown, (40, 100, 160)),
]
for i in range(len(panels)):
    cv2.putText(panels[i], f"P{i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
rows = [np.hstack(panels[i:i + 3]) for i in range(0, 9, 3)]
grid = np.vstack(rows)
out = ROOT / "vectorizer/out/diag/lines_diag2.jpg"
cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("saved", out)
print("pixels in crop: pc=", int(pc[y0:y1, x0:x1].sum()), "pb=", int(pb[y0:y1, x0:x1].sum()),
      "cyan_all=", int(cyan_all[y0:y1, x0:x1].sum()), "grid_rem=", int(grid_removal[y0:y1, x0:x1].sum()),
      "river_clean=", int(river_clean[y0:y1, x0:x1].sum()), "brown_raw=", int(brown_raw_nofilter[y0:y1, x0:x1].sum()),
      "brown_notext=", int(brown[y0:y1, x0:x1].sum()))
