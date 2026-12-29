#!/usr/bin/env python3
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lines as vl
import graticule
import core

ROOT = HERE.parent
bgr = cv2.imread(str(ROOT / "original/西汉/荆州刺史部.jpg"))
h, w = bgr.shape[:2]
inner = (8, 12, 2014, 2884)
boxes = [{"bboxPx": [0, 1, 511, 511]}]
excl = np.zeros((h, w), np.uint8)
excl[:14, :] = 1; excl[-14:, :] = 1; excl[:, :8] = 1; excl[:, -8:] = 1
excl[:516, :516] = 1

tmask = cv2.imread(str(HERE / "out/jz_xihan/text_mask.png"), cv2.IMREAD_GRAYSCALE) // 255
text_dil = cv2.dilate(tmask, core.disk_kernel(2))

pc = vl.purple_core_mask(bgr, excl)
pb_c = cv2.morphologyEx(pc * 255, cv2.MORPH_CLOSE, core.disk_kernel(5)) // 255
pb = (pb_c & cv2.dilate(pc, core.disk_kernel(8))).astype(np.uint8)
pb = vl.remove_small_components(pb, 40)

grid_rem = graticule.build_grid_removal_mask(bgr, inner)
cyan = (graticule.cyan_teal_mask(bgr) & (excl == 0)).astype(np.uint8)
riv0 = (cyan & (grid_rem == 0) & (pb == 0)).astype(np.uint8)
riv1 = riv0.copy()
riv1[text_dil > 0] = 0

x0, y0, x1, y1 = 400, 250, 1400, 1250
tiles = []
names = ["原图", "purple_core", "purple_band", "grid_removal", "riv0(去网格后)", "riv1(再去文字后)"]
for arr in [bgr, pc, pb, grid_rem, riv0, riv1]:
    sub = arr[y0:y1, x0:x1]
    if sub.ndim == 2:
        sub = np.stack([sub * 255] * 3, axis=-1)
    tiles.append(Image.fromarray(cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)).resize((500, 500)))

comb = Image.new("RGB", (500 * 3 + 20, 500 * 2 + 10), (255, 255, 255))
for i, t in enumerate(tiles):
    comb.paste(t, ((i % 3) * 510, (i // 3) * 510))
out_p = HERE / "out/jz_xihan/mask_diag.png"
comb.save(out_p)
print("saved", out_p)

# 也单独输出骨架图
skel_p = core.thin_mask(pb)
sl_r = core.thin_mask(riv1)
sk_vis = np.full((y1 - y0, x1 - x0, 3), 245, np.uint8)
sk_vis[sl_r[y0:y1, x0:x1] > 0] = (255, 140, 0)
sk_vis[skel_p[y0:y1, x0:x1] > 0] = (180, 0, 180)
Image.fromarray(cv2.cvtColor(sk_vis, cv2.COLOR_BGR2RGB)).save(HERE / "out/jz_xihan/skel_diag.png")
print("skel purple px:", int(skel_p.sum()), "river skel px:", int(sl_r.sum()))
