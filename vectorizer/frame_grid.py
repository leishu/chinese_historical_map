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


def detect_cyan_neatline_offsets(
    bgr: np.ndarray,
    inner: tuple[int, int, int, int],
    cyan_cfg: dict | None = None,
    cfg: dict | None = None,
    scale: float | None = None,
) -> dict[str, tuple[int, int] | None]:
    """只用青色高阈值掩膜扫描 inner 四边内侧首条平行线，返回各边 (起始偏移, 结束偏移)。

    内图框（neatline）通常是细青色边框；从 inner 向图内扫描 `scan_scale*scale` 像素，
    按行/列统计青色覆盖率，连续覆盖率 >= coverage_min 的偏移合并为一条候选带，
    每边取最靠近 inner 且宽度 >= min_band_px 的第一条，避免把内部经纬网竖线误当边框。
    """
    from graticule import cyan_teal_mask

    c = cfg or {}
    h, w = bgr.shape[:2]
    if scale is None:
        scale = max(0.65, min(2.2, max(h, w) / 2600.0))
    x0, y0, x1, y1 = [int(v) for v in inner]
    x0, x1 = max(0, min(w - 1, x0)), max(0, min(w - 1, x1))
    y0, y1 = max(0, min(h - 1, y0)), max(0, min(h - 1, y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return {"top": None, "bottom": None, "left": None, "right": None}
    cyan = cyan_teal_mask(bgr, cyan_cfg)
    scan_px = max(1, int(round(float(c.get("scan_scale", 90.0)) * scale)))
    cov_min = float(c.get("coverage_min", 0.35))
    gap_tol = max(0, int(round(float(c.get("gap_tol_px", 3)))))
    min_band = max(1, int(round(float(c.get("min_band_px", 2)))))
    tx = max(1, int(round((x1 - x0) * 0.04)))
    ty = max(1, int(round((y1 - y0) * 0.04)))
    xs0, xs1 = x0 + tx, max(x0 + tx + 1, x1 - tx)
    ys0, ys1 = y0 + ty, max(y0 + ty + 1, y1 - ty)

    out: dict[str, tuple[int, int] | None] = {}
    for side in ("top", "bottom", "left", "right"):
        offs: list[int] = []
        for off in range(1, scan_px + 1):
            if side == "top":
                yy = y0 + off
                cov = float(cyan[yy, xs0:xs1].mean()) if yy < h else 0.0
            elif side == "bottom":
                yy = y1 - off
                cov = float(cyan[yy, xs0:xs1].mean()) if yy >= 0 else 0.0
            elif side == "left":
                xx = x0 + off
                cov = float(cyan[ys0:ys1, xx].mean()) if xx < w else 0.0
            else:
                xx = x1 - off
                cov = float(cyan[ys0:ys1, xx].mean()) if xx >= 0 else 0.0
            if cov >= cov_min:
                offs.append(off)
        groups: list[list[int]] = []
        for o in offs:
            if groups and o - groups[-1][-1] <= gap_tol:
                groups[-1].append(o)
            else:
                groups.append([o])
        picked = next((g for g in groups if len(g) >= min_band), None)
        out[side] = (picked[0], picked[-1]) if picked else None
    return out


def neatline_exclusion_mask(
    bgr: np.ndarray,
    inner: tuple[int, int, int, int],
    cyan_cfg: dict | None = None,
    cfg: dict | None = None,
    scale: float | None = None,
) -> np.ndarray:
    """生成内图框（含邻域 padding）排除掩膜：只遮住从 inner 到 neatline 内侧的窄带。"""
    c = cfg or {}
    h, w = bgr.shape[:2]
    bands = detect_cyan_neatline_offsets(bgr, inner, cyan_cfg, c, scale)
    pad = max(0, int(round(float(c.get("pad_px", 4)))))
    x0, y0, x1, y1 = [int(v) for v in inner]
    m = np.zeros((h, w), np.uint8)
    if bands.get("top"):
        m[: min(h, max(0, y0 + bands["top"][1] + pad + 1)), :] = 1
    if bands.get("bottom"):
        m[max(0, y1 - bands["bottom"][1] - pad) :, :] = 1
    if bands.get("left"):
        m[:, : min(w, max(0, x0 + bands["left"][1] + pad + 1))] = 1
    if bands.get("right"):
        m[:, max(0, x1 - bands["right"][1] - pad) :] = 1
    return m


def inset_content_bbox(
    bgr: np.ndarray,
    box: tuple[int, int, int, int],
    cyan_cfg: dict | None = None,
    cfg: dict | None = None,
    fallback_pad: int = 12,
) -> tuple[int, int, int, int]:
    """返回附注框内图框（青色 neatline）以内的内容区；未检出某边则回退 fallback_pad。"""
    c = cfg or {}
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, min(w, x0)), max(0, min(h, y0))
    x1, y1 = max(0, min(w, x1)), max(0, min(h, y1))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return x0, y0, x1, y1
    pad = max(0, int(round(float(c.get("pad_px", 4)))))
    crop = bgr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    scale = max(0.65, min(2.2, max(ch, cw) / 2600.0))
    bands = detect_cyan_neatline_offsets(crop, (0, 0, cw - 1, ch - 1), cyan_cfg, c, scale)
    left = (bands["left"][1] + pad + 1) if bands.get("left") else fallback_pad
    right = (bands["right"][1] + pad + 1) if bands.get("right") else fallback_pad
    top = (bands["top"][1] + pad + 1) if bands.get("top") else fallback_pad
    bottom = (bands["bottom"][1] + pad + 1) if bands.get("bottom") else fallback_pad
    bx0, by0, bx1, by1 = x0 + left, y0 + top, x1 - right, y1 - bottom
    if bx1 - bx0 < 40 or by1 - by0 < 40:
        return x0 + fallback_pad, y0 + fallback_pad, x1 - fallback_pad, y1 - fallback_pad
    return bx0, by0, bx1, by1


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


def boxes_from_known(known: list[list[int]], w: int, h: int) -> list[dict]:
    """将 profiles.yaml 的 knownBoxes（人工确认的附注框坐标）转成与 detect_inner_boxes 同构的框描述。"""
    out: list[dict] = []
    area_img = float(w * h)
    for kb in known:
        xl, ya, xr, yb = [int(v) for v in kb]
        if not (0 <= xl < xr <= w and 0 <= ya < yb <= h):
            raise ValueError(f"profiles.yaml: knownBoxes 坐标越界或非法 {kb!r}，原图尺寸 {w}x{h}")
        cx, cy = (xl + xr) / 2 / w, (ya + yb) / 2 / h
        hpos = "left" if cx < 0.35 else ("right" if cx > 0.65 else "mid")
        vpos = "top" if cy < 0.35 else ("bottom" if cy > 0.65 else "mid")
        out.append({
            "bboxPx": [xl, ya, xr, yb],
            "pixelPolygon": [[xl, ya], [xr, ya], [xr, yb], [xl, yb]],
            "positionHint": f"{vpos}-{hpos}",
            "areaFraction": round(((xr - xl) * (yb - ya)) / area_img, 4),
            "boxType": None,
        })
    out.sort(key=lambda b: -b["areaFraction"])
    return out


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
