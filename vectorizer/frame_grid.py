#!/usr/bin/env python3
"""外图框检测与内部附图(inset)/图例(legend)矩形框检测。"""
from __future__ import annotations

import numpy as np
import cv2


def detect_outer_frame(bgr: np.ndarray) -> tuple[int, int, int, int]:
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    dark = (lab < 105).astype(np.uint8)
    bh, bw = max(15, int(h * 0.06)), max(15, int(w * 0.06))
    ys_top = np.where(dark[:bh].mean(axis=1) > 0.5)[0]
    y0 = int(ys_top[-1]) if len(ys_top) else int(h * 0.008)
    ys_bot = np.where(dark[h - bh :].mean(axis=1) > 0.5)[0]
    y1 = int(h - bh + ys_bot[0]) if len(ys_bot) else int(h * 0.992)
    xs_l = np.where(dark[y0:y1, :bw].mean(axis=0) > 0.5)[0]
    x0 = int(xs_l[-1]) if len(xs_l) else int(w * 0.008)
    xs_r = np.where(dark[y0:y1, w - bw :].mean(axis=0) > 0.5)[0]
    x1 = int(w - bw + xs_r[0]) if len(xs_r) else int(w * 0.992)
    return x0, y0, x1, y1


def _merge_intervals(ivs: list[tuple[int, int]], gap_tol: int = 30) -> list[list[int]]:
    out: list[list[int]] = []
    for a, b in sorted(ivs):
        if not out or a - out[-1][1] > gap_tol:
            out.append([a, b])
        else:
            out[-1][1] = max(out[-1][1], b)
    return out


def detect_inner_boxes(bgr: np.ndarray, outer: tuple[int, int, int, int]) -> list[dict]:
    h, w = bgr.shape[:2]
    ox0, oy0, ox1, oy1 = outer
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    dark = (lab < 105).astype(np.uint8) * 255
    min_seg = int(min(w, h) * 0.085)
    lines = cv2.HoughLinesP(dark, 1, np.pi / 1800, threshold=75, minLineLength=min_seg, maxLineGap=32)
    hs: dict[int, list[tuple[int, int]]] = {}
    vs: dict[int, list[tuple[int, int]]] = {}
    if lines is not None:
        for l in np.asarray(lines).reshape(-1, 4):
            xa, ya, xb, yb = [int(v) for v in l]
            if float(np.hypot(xb - xa, yb - ya)) < min_seg:
                continue
            if abs(yb - ya) <= 3:
                y = (ya + yb) // 2
                key = next((k for k in list(hs.keys()) if abs(k - y) <= 4), y)
                hs.setdefault(key, []).append((min(xa, xb), max(xa, xb)))
            elif abs(xb - xa) <= 3:
                x = (xa + xb) // 2
                key = next((k for k in list(vs.keys()) if abs(k - x) <= 4), x)
                vs.setdefault(key, []).append((min(ya, yb), max(ya, yb)))

    hsegs = [(a, b, y) for y, ivs in hs.items() for a, b in _merge_intervals(ivs) if b - a >= min_seg]
    vsegs = [(a, b, x) for x, ivs in vs.items() for a, b in _merge_intervals(ivs) if b - a >= min_seg]
    xs_cand = sorted(set([ox0, ox1] + [x for _, _, x in vsegs]))
    ys_cand = sorted(set([oy0, oy1] + [y for _, _, y in hsegs]))

    boxes: list[dict] = []
    area_img = float(w * h)
    for i, xl in enumerate(xs_cand):
        for xr in xs_cand[i + 1 :]:
            if xr - xl < 90 or xr - xl > w * 0.62:
                continue
            for ya in ys_cand:
                for yb in ys_cand:
                    if yb - ya < 90 or yb - ya > h * 0.62:
                        continue
                    # 四条边原图墨迹像素覆盖率验证（允许单条 Hough 线段有断口）
                    d_top = float((dark[max(0, ya - 3) : min(h, ya + 4), max(0, xl) : min(w, xr)].max(axis=0) > 0).mean())
                    if d_top < 0.78:
                        continue
                    d_bot = float((dark[max(0, yb - 3) : min(h, yb + 4), max(0, xl) : min(w, xr)].max(axis=0) > 0).mean())
                    if d_bot < 0.78:
                        continue
                    d_l = float((dark[max(0, ya) : min(h, yb), max(0, xl - 3) : min(w, xl + 4)].max(axis=1) > 0).mean())
                    if d_l < 0.78:
                        continue
                    d_r = float((dark[max(0, ya) : min(h, yb), max(0, xr - 3) : min(w, xr + 4)].max(axis=1) > 0).mean())
                    if d_r < 0.78:
                        continue
                    frac = ((xr - xl) * (yb - ya)) / area_img
                    if frac < 0.012 or frac > 0.40:
                        continue
                    if abs(xl - ox0) < 12 and abs(xr - ox1) < 12 and abs(ya - oy0) < 12 and abs(yb - oy1) < 12:
                        continue

                    def patch_mean(px: int, py: int) -> float:
                        x_lo, x_hi = max(0, px - 4), min(w, px + 5)
                        y_lo, y_hi = max(0, py - 4), min(h, py + 5)
                        if x_hi <= x_lo or y_hi <= y_lo:
                            return 0.0
                        return float((lab[y_lo:y_hi, x_lo:x_hi] < 120).mean())

                    corners = [patch_mean(xl, ya), patch_mean(xr, ya), patch_mean(xl, yb), patch_mean(xr, yb)]
                    if min(corners) < 0.12:
                        continue
                    poly = [[xl, ya], [xr, ya], [xr, yb], [xl, yb]]
                    cx, cy = (xl + xr) / 2 / w, (ya + yb) / 2 / h
                    hpos = "left" if cx < 0.35 else ("right" if cx > 0.65 else "mid")
                    vpos = "top" if cy < 0.35 else ("bottom" if cy > 0.65 else "mid")
                    boxes.append({
                        "bboxPx": [int(xl), int(ya), int(xr), int(yb)],
                        "pixelPolygon": poly,
                        "positionHint": f"{vpos}-{hpos}",
                        "areaFraction": round(frac, 4),
                    })

    boxes.sort(key=lambda b: -b["areaFraction"])
    kept: list[dict] = []
    for b in boxes:
        bx0, by0, bx1, by1 = b["bboxPx"]
        dup = False
        for k in kept:
            kx0, ky0, kx1, ky1 = k["bboxPx"]
            inter = max(0, min(bx1, kx1) - max(bx0, kx0)) * max(0, min(by1, ky1) - max(by0, ky0))
            if inter > 0.6 * (bx1 - bx0) * (by1 - by0):
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept


def boxes_to_mask(boxes: list[dict], shape: tuple[int, int], pad: int = 4) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for b in boxes:
        x0, y0, x1, y1 = b["bboxPx"]
        cv2.rectangle(
            m,
            (max(0, x0 - pad), max(0, y0 - pad)),
            (min(shape[1] - 1, x1 + pad), min(shape[0] - 1, y1 + pad)),
            1,
            -1,
        )
    return m
