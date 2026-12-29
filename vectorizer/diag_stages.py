#!/usr/bin/env python3
"""分阶段定位紫界与长江主干在提取流程中的丢失点。"""
from pathlib import Path
import sys
import cv2
import numpy as np
from shapely.geometry import LineString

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
import json
ocr_items = json.loads((ROOT / "vectorizer/out/jz_xihan/ocr_items.json").read_text())
scale = max(0.65, min(2.2, max(h, w) / 2600.0))
box_mask = fg.boxes_to_mask(boxes, (h, w), pad=5)
exclude = box_mask.copy()
exclude[: inner[1] + 2, :] = 1; exclude[inner[3] - 2:, :] = 1
exclude[:, : inner[0] + 2] = 1; exclude[:, inner[2] - 2:] = 1
paper_mask = (cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0] > 185).astype(np.uint8)

# 紫色
pc = L.purple_core_mask(bgr, exclude)
pb = L.purple_band_mask(pc, scale)
cyan_all = (graticule.cyan_teal_mask(bgr) & (exclude == 0)).astype(np.uint8)
grid_removal, grid_lines = graticule.build_grid_removal_mask(bgr, inner, exclude, return_lines=True)
print("grid lines detected:", len(grid_lines))
for g in grid_lines:
    ang = np.degrees(np.arctan2(g[3]-g[1], g[2]-g[0]))
    print("  grid line:", tuple(round(v, 1) for v in g), "angle=", round(ang, 2))

pb_bridged, n_pb = core.raster_bridge(pb, None, np.clip(paper_mask | grid_removal | cyan_all, 0, 1),
                                      max_bridge_px=38*scale, max_angle_deg=42, width_px=5, text_weight_min=0.0)
p_raw = core.skeleton_graph_lines(pb_bridged, spur_len=10*scale, min_len=20*scale, simplify_tol=1.0)
p_stitch = core.stitch_polylines(p_raw, max_gap_px=40*scale, max_turn_deg=38)

# 检查左下紫圈区域 (x: 0~500, y: 1350~1850) 各阶段长度
rx0, ry0, rx1, ry1 = 0, 1350, 500, 1850
def len_in(lines, x0, y0, x1, y1):
    tot = 0.0
    cnt = 0
    for ls in lines:
        inter = ls.intersection(__import__('shapely').geometry.box(x0, y0, x1, y1))
        if not inter.is_empty:
            tot += inter.length
            cnt += 1
    return cnt, round(tot, 1)
print("purple region check:")
print("  pb pixels:", int(pb[ry0:ry1, rx0:rx1].sum()), "pb_bridged pixels:", int(pb_bridged[ry0:ry1, rx0:rx1].sum()))
print("  p_raw (>=20px):", len_in(p_raw, rx0, ry0, rx1, ry1))
print("  p_stitch:", len_in(p_stitch, rx0, ry0, rx1, ry1))
p_10 = core.skeleton_graph_lines(pb_bridged, spur_len=10*scale, min_len=8, simplify_tol=1.0)
print("  p min_len=8:", len_in(p_10, rx0, ry0, rx1, ry1))

# 河流：长江主干局部 (x: 600~1150, y: 1180~1380)
glyph_cyan = core.glyph_ink_mask(bgr, ocr_items, kind="cyan", dilate_px=1)
rv0 = (cyan_all & (grid_removal == 0) & (pb_bridged == 0)).astype(np.uint8)
rv1 = rv0.copy()
rv1[glyph_cyan > 0] = 0
rv1 = L.remove_small_components(rv1, int(10 * scale))
rv_friendly = np.clip(paper_mask | grid_removal | (pb_bridged > 0).astype(np.uint8), 0, 1).astype(np.uint8)
text_mask = cv2.imread(str(ROOT / "vectorizer/out/jz_xihan/text_mask.png"), 0)
text_friendly = cv2.dilate(text_mask, core.disk_kernel(3))
rv_friendly[text_friendly > 0] = 1
rv_bridged, n_rv = core.raster_bridge(rv1, text_mask, rv_friendly, max_bridge_px=28*scale, max_angle_deg=42, width_px=2, text_weight_min=0.0)

def yx_len(m, x0, y0, x1, y1):
    return int((m[y0:y1, x0:x1] > 0).sum())
print("river stats full & Yangtze region (600,1180,1150,1380):")
print("  cyan_all:", cyan_all.sum(), yx_len(cyan_all, 600, 1180, 1150, 1380))
print("  grid_removal:", grid_removal.sum(), yx_len(grid_removal, 600, 1180, 1150, 1380))
print("  rv0 (after grid & pb):", rv0.sum(), yx_len(rv0, 600, 1180, 1150, 1380))
print("  rv1 (after glyph cyan):", rv1.sum(), yx_len(rv1, 600, 1180, 1150, 1380), "glyph_cyan px in region:", yx_len(glyph_cyan, 600, 1180, 1150, 1380))
print("  rv_bridged:", yx_len(rv_bridged, 600, 1180, 1150, 1380))

# 可视化 2x4 面板：上排紫，下排河（全图缩略 + 局部）
def crop_show(mask, x0, y0, x1, y1, col=(0, 0, 0)):
    out = np.full((y1-y0, x1-x0, 3), 255, np.uint8)
    out[mask[y0:y1, x0:x1] > 0] = col
    return out

panels = [
    bgr[ry0:ry1, rx0:rx1],
    crop_show(pb, rx0, ry0, rx1, ry1, (160, 30, 160)),
    crop_show(pb_bridged, rx0, ry0, rx1, ry1, (160, 30, 160)),
    bgr[1180:1680, 600:1100],
    crop_show(cyan_all, 600, 1180, 1100, 1680, (190, 150, 0)),
    crop_show(grid_removal, 600, 1180, 1100, 1680, (0, 0, 220)),
    crop_show(rv1, 600, 1180, 1100, 1680, (190, 150, 0)),
    crop_show(rv_bridged, 600, 1180, 1100, 1680, (190, 150, 0)),
]
grid_img = np.vstack([np.hstack(panels[:4]), np.hstack(panels[4:])])
cv2.imwrite(str(ROOT / "vectorizer/out/diag/stages2.jpg"), grid_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("saved stages2.jpg")
