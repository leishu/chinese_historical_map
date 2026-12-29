#!/usr/bin/env python3
"""线条与色块矢量化的离线预览测试（在接入 OCR 前用于验证线条质量）。"""
import sys
import time
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import frame_grid as fg
import lines as vl


def main() -> None:
    root = ROOT / "original"
    out_dir = ROOT / "vectorizer" / "out" / "diag"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        ("jz", "西汉/荆州刺史部.jpg"),
        ("cq", "春秋/春秋时期全图.jpg"),
        ("hb", "清/湖北.jpg"),
    ]
    for name, rel in targets:
        t0 = time.time()
        bgr = cv2.imread(str(root / rel))
        h, w = bgr.shape[:2]
        outer = fg.detect_outer_frame(bgr)
        boxes = fg.detect_inner_boxes(bgr, outer)
        inner = (outer[0] + 4, outer[1] + 4, outer[2] - 4, outer[3] - 4)
        tlines, stats = vl.extract_lines(bgr, inner, boxes, text_mask=None)
        t1 = time.time()
        polys = vl.extract_polygons(bgr, inner, boxes)
        t2 = time.time()
        print(name, "lines time", round(t1 - t0, 1), "s, polys time", round(t2 - t1, 1), "s")
        print("  stats:", stats["lineCounts"], stats["pixelLengthSum"])

        sc = 0.5
        canvas = Image.new("RGB", (int(w * sc), int(h * sc)), (240, 243, 232))
        draw = ImageDraw.Draw(canvas)
        order = {"land-secondary": 0, "land-primary": 1, "water": 2}
        for item in sorted(polys, key=lambda p: order.get(p["kind"], 3)):
            pts = [(x * sc, y * sc) for x, y in item["poly"].exterior.coords]
            draw.polygon(pts, fill=item["color"])

        colors = {"brown-line": (168, 138, 78), "river": (26, 158, 196), "boundary-major": (138, 62, 142)}
        widths = {"brown-line": 1, "river": 1, "boundary-major": 3}
        prio = {"brown-line": 0, "river": 1, "boundary-major": 2}
        for kind, ls, _lw in sorted(tlines, key=lambda t: prio[t[0]]):
            pts = [(x * sc, y * sc) for x, y in ls.coords]
            draw.line(pts, fill=colors[kind], width=widths[kind])

        canvas.save(str(out_dir / f"{name}_vector_lines_test.png"))
        orig = Image.open(root / rel).resize((int(w * 0.4), int(h * 0.4)))
        vec = canvas.resize(orig.size)
        comb = Image.new("RGB", (orig.width * 2 + 20, orig.height), (255, 255, 255))
        comb.paste(orig, (0, 0))
        comb.paste(vec, (orig.width + 20, 0))
        comb.save(str(out_dir / f"{name}_compare_lines.jpg"), quality=88)


if __name__ == "__main__":
    main()
