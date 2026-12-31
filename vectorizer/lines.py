"""非 OCR 线条与色块提取（v6）：
- 水体分层：海水(water) 与 蓝色湖泊(lake) 分开提取（解决中小湖被大核中值滤波抹掉的问题）
- 线型语义：紫主政区界(boundary-major)、青古河道(river)、蓝短横虚线沼泽(swamp)、
  棕实线今河流(river-brown)、棕点横线行政界(boundary-admin)、今海岸线(coastline-modern)、
  古海岸线高置信弧段(coastline-ancient)
- 支持区域掩膜（附图内部单独矢量化）与配准验证网格折线精擦除。
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from shapely import make_valid

import core
import frame_grid as fg
import graticule
import profiles


def unpack_tline(t):
    """兼容三元组 (kind, ls, width) 与四元组 (kind, ls, width, region)。返回 (kind, ls, w, region)。"""
    if len(t) >= 4:
        return t[0], t[1], t[2], t[3]
    return t[0], t[1], t[2], "main"


def _sample_line_points(ls, step: float = 2.0) -> np.ndarray:
    """沿折线按固定步长采样，返回 (N, 2) 的整数像素坐标。"""
    ds = np.arange(0, max(ls.length, 0.0), step)
    pts = np.array([ls.interpolate(float(d)).coords[0] for d in ds], dtype=np.float64)
    return np.round(pts).astype(int)


def _mask_coverage(ls, mask: np.ndarray, h: int, w: int, step: float = 2.0) -> float | None:
    if mask is None or not mask.any():
        return None
    pts = _sample_line_points(ls, step)
    if len(pts) == 0:
        return None
    xi = np.clip(pts[:, 0], 0, w - 1)
    yi = np.clip(pts[:, 1], 0, h - 1)
    return float((mask[yi, xi] > 0).mean())


def _dist_median(ls, dist: np.ndarray | None, h: int, w: int, step: float = 2.0) -> float | None:
    if dist is None:
        return None
    pts = _sample_line_points(ls, step)
    if len(pts) == 0:
        return None
    xi = np.clip(pts[:, 0], 0, w - 1)
    yi = np.clip(pts[:, 1], 0, h - 1)
    return float(np.median(dist[yi, xi]))


def _brown_signals(ls, dist, dist_core, span_of, near_lab, span_thresh: float, h: int, w: int) -> dict:
    """在最终导出折线上重算棕线判别信号，保证与导出几何一一对应。"""
    pt = _sample_line_points(ls, 2.0)
    if len(pt) == 0:
        return {"small_frac": None, "far_frac": None, "n_runs": None}
    xi = np.clip(pt[:, 0], 0, w - 1)
    yi = np.clip(pt[:, 1], 0, h - 1)
    near_ok = dist[yi, xi] <= 3.5
    spans = span_of[near_lab[yi, xi]]
    small_frac = float(((spans <= span_thresh) & near_ok).sum() / max(1, near_ok.sum()))
    far_frac = float((~near_ok).mean())
    on_strict = dist_core[yi, xi] <= 1.2
    n_runs = int(np.sum((~on_strict[:-1]) & on_strict[1:])) + int(on_strict[0]) if len(on_strict) > 1 else int(on_strict.sum())
    return {
        "small_frac": round(small_frac, 3),
        "far_frac": round(far_frac, 3),
        "n_runs": n_runs,
    }


def _bgr_hex(bgr: np.ndarray) -> str:
    b, g, r = [int(round(float(v))) for v in bgr]
    return f"#{r:02x}{g:02x}{b:02x}"


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(1, int(min_area))
    return keep[labels].astype(np.uint8)


def purple_core_mask(bgr: np.ndarray, exclude_mask: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    c = cfg or {}
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, b_lab = lab[:, :, 0], lab[:, :, 2]
    r, g, bl = [bgr[:, :, i].astype(np.float32) for i in (2, 1, 0)]
    m = (
        (bl - g > c.get("bl_minus_g_gt", 8.0))
        & (r - g > c.get("r_minus_g_gt", 5.0))
        & (b_lab < c.get("b_lab_lt", 125.0))
        & (L < c.get("L_lt", 247.0))
    )
    m &= exclude_mask <= 0
    return remove_small_components(m.astype(np.uint8), 6)


def purple_band_mask(purple_core: np.ndarray, scale: float) -> np.ndarray:
    r_close = max(5, int(round(10 * scale)))
    closed = cv2.morphologyEx(purple_core * 255, cv2.MORPH_CLOSE, core.disk_kernel(r_close)) // 255
    support = cv2.dilate(purple_core, core.disk_kernel(max(8, int(round(12 * scale)))))
    band = (closed & support).astype(np.uint8)
    band = cv2.morphologyEx(band * 255, cv2.MORPH_CLOSE, core.disk_kernel(max(3, int(round(4 * scale))))) // 255
    return remove_small_components(band, int(60 * scale))


def brown_candidate_mask(bgr: np.ndarray, exclude_mask: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """棕色线高置信核心掩膜；阈值由 profiles.yaml 的 river_brown 分支提供（c.get 数值仅为未传 cfg 时的兜底默认值）。"""
    c = cfg or {}
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[:, :, 1]
    m = (
        (b - a > c.get("b_minus_a_gt", 14))
        & (L < c.get("L_lt", 202))
        & (s > c.get("s_gt", 48))
        & (L > c.get("L_gt", 48))
    )
    m &= exclude_mask <= 0
    return m.astype(np.uint8)


def brown_low_mask(bgr: np.ndarray, exclude_mask: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """棕色线低阈值掩膜（hysteresis 扩展用）：只在与高置信核心连通处生长。"""
    c = cfg or {}
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[:, :, 1]
    m = (
        (b - a > c.get("low_b_minus_a_gt", 8))
        & (L < c.get("low_L_lt", 226))
        & (s > c.get("low_s_gt", 30))
        & (L > c.get("low_L_gt", 38))
    )
    m &= exclude_mask <= 0
    return m.astype(np.uint8)


def _drop_grid_parallel_lines(
    lines: list[LineString],
    grid_polys: list,
    min_frac: float = 0.72,
    tol_px: float = 6.5,
    keep_curved_px: float = 9.0,
) -> list[LineString]:
    """剔除大部分长度贴合经纬网折线的伪线。

    keep_curved_px>0 时，弯曲（弦偏差大于该值）的线即使贴着网格也不剔除，
    避免与经纬网平行的弯曲古河道被整段删掉。
    """
    grid_geoms = []
    for g in grid_polys:
        coords = g.coords if hasattr(g, "coords") else g
        if len(coords) >= 2:
            grid_geoms.append(LineString(list(coords)).buffer(tol_px))
    grid_u = unary_union(grid_geoms) if grid_geoms else None
    out = []
    for ls in lines:
        if ls.length < 150 or grid_u is None:
            out.append(ls)
            continue
        if keep_curved_px > 0:
            coords = np.array(ls.coords)
            chord_v = coords[-1] - coords[0]
            clen = float(np.hypot(chord_v[0], chord_v[1]))
            if clen > 1:
                dev = np.abs(
                    chord_v[0] * (coords[:, 1] - coords[0][1]) - chord_v[1] * (coords[:, 0] - coords[0][0])
                ) / clen
                if float(np.max(dev)) > keep_curved_px:
                    out.append(ls)
                    continue
        minx, miny, maxx, maxy = ls.bounds
        drop_len = 0.0
        for bg in grid_geoms:
            bx0, by0, bx1, by1 = bg.bounds
            if bx1 < minx or bx0 > maxx or by1 < miny or by0 > maxy:
                continue
            inter = ls.intersection(bg)
            if not inter.is_empty:
                drop_len += inter.length
        if ls.length > 0 and drop_len / ls.length < min_frac:
            out.append(ls)
    return out


def _draw_lines_mask(lines: list, shape: tuple[int, int], thickness: int) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for item in lines:
        ls = item[1] if isinstance(item, tuple) else item
        cv2.polylines(m, [np.array(ls.coords, np.int32).reshape(-1, 1, 2)], False, 1, thickness=thickness)
    return m


def _sea_polygons(bgr: np.ndarray, inner: tuple[int, int, int, int], valid_half: np.ndarray, cfg: dict | None = None) -> list[Polygon]:
    """半分辨率温和形态学提取大海水多边形，供海水色块与今海岸线共用。"""
    c = cfg or {}
    h, w = bgr.shape[:2]
    s = cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    sm = cv2.medianBlur(s, 3)
    b, g, r = [sm[:, :, i].astype(np.float32) for i in range(3)]
    sea_half = (
        (b - r > c.get("b_minus_r_gt", 26.0))
        & (b >= g + c.get("b_ge_g_plus", 2.0))
        & (g > r + c.get("g_minus_r_gt", 10.0))
        & (valid_half > 0)
    ).astype(np.float32)
    sea_half = cv2.morphologyEx((sea_half * 255).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) / 255.0
    sea_half = cv2.morphologyEx((sea_half * 255).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) / 255.0
    sea_soft = cv2.resize(sea_half, (w, h), interpolation=cv2.INTER_LINEAR)
    sea_u8 = (sea_soft > 0.5).astype(np.uint8) * 255
    sea_u8[: inner[1], :] = 0
    sea_u8[inner[3] :, :] = 0
    sea_u8[:, : inner[0]] = 0
    sea_u8[:, inner[2] :] = 0
    inner_area = max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    if inner_area > 1_000_000:
        min_a = max(c.get("min_area_large", 130000.0), c.get("min_area_frac_large", 0.03) * inner_area)
    else:
        min_a = max(c.get("min_area_small", 2500.0), c.get("min_area_frac_small", 0.04) * inner_area)
    # 只有贴外图框边界的大水体才是海（黄海/东海/南海/渤海），内陆洞庭湖等大湖不贴外框故不判为海
    from shapely.geometry import box as _box
    frame_ring = _box(inner[0], inner[1], inner[2], inner[3]).exterior
    polys = [
        p for p in connected_polygons_scaled(sea_u8, tol=2.0, min_area=min_a)
        if p.area >= min_a and p.distance(frame_ring) <= c.get("frame_dist_px", 20.0)
    ]
    return polys


def _fill_small_holes(m: np.ndarray, max_hole: int) -> np.ndarray:
    """只填面积小于阈值的小内孔（如湖名黑字留下的洞），避免把河网围成的盆地整片填死。"""
    p = np.pad(m, 1, constant_values=0)
    cv2.floodFill(p, None, (0, 0), 128)
    holes = (p[1:-1, 1:-1] == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes, 8)
    out = m.copy()
    for i in range(1, n):
        if st[i, 4] <= max_hole:
            out[lab == i] = 255
    return out


def _lake_mask(
    bgr: np.ndarray,
    inner: tuple[int, int, int, int],
    valid_full: np.ndarray,
    water_full_m: np.ndarray,
    sea_polys: list | None = None,
    cfg: dict | None = None,
) -> np.ndarray:
    """蓝色湖泊水面提取。

    体例核实后的颜色规律：
    - 湖水（含点彩晕线区）`b-r > 10`、`g-r > 24`、`b-g > -35`；
    - 绿陆地 `b-r≈-48`、黄褐滩地 `b-r≈-25`、青河道 `b-r≈-30~-79`、棕线抗锯齿边 `b-r<8` 均被排除；
    - 省外浅蓝纸背景 `g-r≈14<24` 被排除；外海通过 `sea_polys` 显式扣除。

    这里只做颜色/形态学门禁，**不做最小面积过滤**：最小面积由调用方在轮廓阶段按简化后
    多边形面积统一用 `lake.min_area`（主图）/`lake.min_area_inset`（附图）判定，
    像素连通域面积仅用于形态学形状过滤，不参与面积准入，避免两套口径或硬编码上限截断配置。
    """
    c = cfg or {}
    h, w = bgr.shape[:2]
    s = cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    sm = cv2.medianBlur(s, 3)
    b, g, r = [sm[:, :, i].astype(np.float32) for i in range(3)]
    m = (
        (b - r > c.get("b_minus_r_gt", 10.0))
        & (g - r > c.get("g_minus_r_gt", 24.0))
        & (b - g > c.get("b_minus_g_gt", -35.0))
        & (b > c.get("b_gt", 185.0))
    ).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = _fill_small_holes(m, max_hole=220)
    # 扣除外海（半分辨率栅格化）
    if sea_polys:
        sea_u8 = np.zeros((h // 2, w // 2), np.uint8)
        for sp in sea_polys:
            geoms = [sp] if sp.geom_type == "Polygon" else list(sp.geoms)
            for g0 in geoms:
                if g0.geom_type == "Polygon":
                    cv2.fillPoly(sea_u8, [np.round(np.array(g0.exterior.coords) * 0.5).astype(np.int32)], 1)
        sea_u8 = cv2.dilate(sea_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        m[sea_u8 > 0] = 0
    mf_full = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    mf_full = cv2.morphologyEx(mf_full.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    mf_full &= (valid_full > 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mf_full.astype(np.uint8), 8)
    out = np.zeros((h, w), np.uint8)
    max_lake_area = c.get("max_area_frac", 0.05) * w * h  # 单块超过图幅 5% 的通常是海域残余，不记为湖
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area > max_lake_area:
            continue
        if max(ww, hh) / max(1, min(ww, hh)) > 14.0 and area < 9000:
            continue
        comp_u = (lab[y : y + hh, x : x + ww] == i).astype(np.uint8)
        er = cv2.erode(comp_u * 255, k_ero)
        if (er > 0).sum() < 8:
            continue
        cnts, _ = cv2.findContours(comp_u * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_a = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea))) if cnts else 1.0
        sol = area / max(1.0, hull_a)
        ext = area / max(1.0, ww * hh)
        if sol < 0.45 and ext < 0.30:
            continue
        out[y : y + hh, x : x + ww][comp_u > 0] = 1
    return out


def _tan_lake_mask(
    bgr: np.ndarray,
    valid_full: np.ndarray,
    text_mask: np.ndarray | None = None,
    cfg: dict | None = None,
) -> np.ndarray:
    """浅棕/棕色水体（云梦泽褐色水面、咸海等暖色湖面）候选掩膜。

    颜色阈值只负责召回候选，必须再经内部孔洞回填、腐蚀厚度、长宽比、
    凸包实心度/外接框填充度与文字掩膜重叠率过滤，避免把棕字/纸边当湖泊。
    """
    c = cfg or {}
    h, w = bgr.shape[:2]
    sm = cv2.medianBlur(bgr, 3)
    b, g, r = [sm[:, :, i].astype(np.float32) for i in range(3)]
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV).astype(np.float32)
    H, S = hsv[:, :, 0], hsv[:, :, 1]
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    a = lab[:, :, 1] - 128.0
    bb = lab[:, :, 2] - 128.0
    m = (
        (H > c.get("tan_h_lo", 14.0))
        & (H < c.get("tan_h_hi", 45.0))
        & (S < c.get("tan_s_lt", 118.0))
        & (L > c.get("tan_L_gt", 152.0))
        & (L < c.get("tan_L_lt", 224.0))
        & (a > c.get("tan_a_gt", -8.5))
        & (a < c.get("tan_a_lt", 12.0))
        & (bb > c.get("tan_b_lab_gt", 5.0))
        & (bb < c.get("tan_b_lab_lt", 36.0))
        & (r - b > c.get("tan_r_minus_b_gt", 12.0))
        & (g - b > c.get("tan_g_minus_b_gt", 8.0))
        & (r - g > c.get("tan_r_minus_g_gt", -10.0))
        & (r - g < c.get("tan_r_minus_g_lt", 28.0))
        & (valid_full > 0)
    ).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    p = np.pad(m, 1, constant_values=0)
    cv2.floodFill(p, None, (0, 0), 128)
    holes = (p[1:-1, 1:-1] == 0).astype(np.uint8)
    nn, ll, ss, _ = cv2.connectedComponentsWithStats(holes, 8)
    fill_hole = float(c.get("tan_fill_hole", 180.0))
    for i in range(1, nn):
        if ss[i, 4] <= fill_hole:
            m[ll == i] = 255
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros((h, w), np.uint8)
    min_area = float(c.get("tan_pixel_min_area", 80.0))
    max_area = float(c.get("max_area_frac", 0.05)) * w * h
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for i in range(1, n):
        x, y, ww, hh, area = [int(v) for v in st[i]]
        if area < min_area or area > max_area:
            continue
        if max(ww, hh) / max(1, min(ww, hh)) > 14.0 and area < 4000:
            continue
        comp = lab_cc[y : y + hh, x : x + ww] == i
        if text_mask is not None:
            tm = text_mask[y : y + hh, x : x + ww] > 0
            ov = float((comp & tm).sum()) / max(1, area)
            if ov > float(c.get("tan_text_overlap_max", 0.55)):
                continue
        er = cv2.erode(comp.astype(np.uint8) * 255, k_ero)
        if int((er > 0).sum()) < float(c.get("tan_erode_min_px", 6.0)):
            continue
        cnts, _ = cv2.findContours(comp.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_a = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea))) if cnts else 1.0
        sol = area / max(1.0, hull_a)
        ext = area / max(1.0, ww * hh)
        if sol < float(c.get("tan_min_solidity", 0.35)) and ext < float(c.get("tan_min_extent", 0.22)):
            continue
        out[y : y + hh, x : x + ww][comp] = 1
    return out


def _detect_swamp_dashes(
    bgr: np.ndarray,
    cyan_mask: np.ndarray,
    cfg: dict | None = None,
    scale: float = 1.0,
) -> tuple[np.ndarray, list[LineString]]:
    """从高置信青色掩膜中找短横虚线簇（沼泽），返回 (沼泽像素掩膜, 短横线列表)。"""
    c = cfg or {}
    h, w = bgr.shape[:2]
    m = (cyan_mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    min_w = int(c.get("min_dash_w", 3))
    max_w = max(min_w, int(round(float(c.get("max_dash_w_scale", 18.0)) * scale)))
    max_h = max(2, int(round(float(c.get("max_dash_h_scale", 4.0)) * scale)))
    min_area = int(c.get("min_dash_area", 3))
    min_fill = float(c.get("min_fill", 0.32))
    h_lo, h_hi = float(c.get("h_lo", 50.0)), float(c.get("h_hi", 100.0))
    s_gt = float(c.get("s_gt", 30.0))
    gb_gt = float(c.get("g_minus_b_gt", 3.0))
    gr_gt = float(c.get("g_minus_r_gt", 35.0))
    br_gt = float(c.get("b_minus_r_gt", 12.0))
    g_gt, g_lt = float(c.get("g_gt", 110.0)), float(c.get("g_lt", 240.0))
    cands: list[tuple[int, int, int, int, int]] = []
    for i in range(1, n):
        x, y, ww, hh, area = [int(v) for v in st[i]]
        if ww < min_w or ww > max_w or hh > max_h or area < min_area:
            continue
        if area / max(1, ww * hh) < min_fill:
            continue
        comp = lab[y : y + hh, x : x + ww] == i
        sub = bgr[y : y + hh, x : x + ww][comp]
        if sub.size == 0:
            continue
        b, g, r = sub.mean(0)
        hsv = cv2.cvtColor(sub.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        hmean, smean = float(hsv[:, 0].mean()), float(hsv[:, 1].mean())
        if not (
            g - b >= gb_gt
            and g - r >= gr_gt
            and b - r >= br_gt
            and h_lo <= hmean <= h_hi
            and smean >= s_gt
            and g_gt <= g <= g_lt
        ):
            continue
        cands.append((i, x, y, ww, hh))
    swamp_mask = np.zeros((h, w), np.uint8)
    swamp_lines: list[LineString] = []
    if not cands:
        return swamp_mask, swamp_lines
    cand_mask = np.zeros((h, w), np.uint8)
    for i, x, y, ww, hh in cands:
        cand_mask[y : y + hh, x : x + ww][lab[y : y + hh, x : x + ww] == i] = 1
    r_px = max(1, int(round(float(c.get("cluster_radius_scale", 12.0)) * scale)))
    dil = cv2.dilate(cand_mask, core.disk_kernel(r_px))
    nn, ll, _, _ = cv2.connectedComponentsWithStats(dil, 8)
    clusters: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for cand in cands:
        _, x, y, ww, hh = cand
        cx, cy = min(w - 1, x + ww // 2), min(h - 1, y + hh // 2)
        k = int(ll[cy, cx])
        if k > 0:
            clusters.setdefault(k, []).append(cand)
    min_dashes = int(c.get("cluster_min_dashes", 40))
    for arr in clusters.values():
        if len(arr) < min_dashes:
            continue
        for i, x, y, ww, hh in arr:
            comp = lab[y : y + hh, x : x + ww] == i
            swamp_mask[y : y + hh, x : x + ww][comp] = 1
            pts = np.column_stack(np.where(comp))[:, ::-1].astype(np.float32)
            p1 = p2 = None
            if len(pts) >= 2:
                vx, vy, x0, y0 = [float(v) for v in cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()]
                nv = math.hypot(vx, vy)
                if nv > 1e-6:
                    vx, vy = vx / nv, vy / nv
                    proj = (pts[:, 0] - x0) * vx + (pts[:, 1] - y0) * vy
                    xa, ya = x0 + vx * float(proj.min()), y0 + vy * float(proj.min())
                    xb, yb = x0 + vx * float(proj.max()), y0 + vy * float(proj.max())
                    if math.hypot(xb - xa, yb - ya) >= 1.0:
                        p1 = (x + xa, y + ya)
                        p2 = (x + xb, y + yb)
            if p1 is None:
                cy_local = float(pts[:, 1].mean()) if len(pts) else hh / 2.0
                p1 = (float(x), y + cy_local)
                p2 = (float(x + ww - 1), y + cy_local)
            swamp_lines.append(LineString([p1, p2]))
    return swamp_mask, swamp_lines


def extract_lines(
    bgr: np.ndarray,
    inner: tuple[int, int, int, int],
    boxes: list[dict],
    text_mask: np.ndarray | None = None,
    ocr_items: list[dict] | None = None,
    region_mask: np.ndarray | None = None,
    region_tag: str = "main",
    verified_grid: list | None = None,
    cfg: dict | None = None,
    meta_out: list[dict] | None = None,
) -> tuple[list[tuple], dict]:
    h, w = bgr.shape[:2]
    scale = max(0.65, min(2.2, max(h, w) / 2600.0))
    rtag = region_tag
    c = cfg or {}
    purple_cfg = c.get("purple_core")
    sea_cfg = c.get("sea")
    lake_cfg = c.get("lake")
    bs_cfg = c.get("brown_split") or {}
    rv_cfg = c.get("river_cyan") or {}
    br_cfg = c.get("river_brown") or {}
    swamp_cfg = c.get("swamp") or {}
    neat_cfg = c.get("neatline_erase") or {}
    grat_cfg = c.get("graticule_erase") or {}
    grid_band_px = int(grat_cfg.get("band_px", 7))
    grid_guard_span = int(grat_cfg.get("guard_span_px", 3))
    ver_band_px = max(7, int(round(float(grat_cfg.get("verified_band_scale", 9.0)) * scale)))
    # 体例开关（profiles.yaml features）：关闭则跳过整条提取分支，图层直接为空
    do_purple = profiles.feature_enabled(c, "purple_boundary")
    do_coast = profiles.feature_enabled(c, "coastline")
    do_ancient_coast = profiles.feature_enabled(c, "ancient_coastline")
    do_grat = profiles.feature_enabled(c, "graticule")
    do_swamp = profiles.feature_enabled(c, "swamp")

    box_mask = fg.boxes_to_mask(boxes, (h, w), pad=int(round(4 * scale))) if region_mask is None else np.zeros((h, w), np.uint8)
    margin_in = int(round(10 * scale))
    exclude = box_mask.copy()
    exclude[: inner[1] + margin_in, :] = 1
    exclude[inner[3] - margin_in :, :] = 1
    exclude[:, : inner[0] + margin_in] = 1
    exclude[:, inner[2] - margin_in :] = 1
    if region_tag == "main":
        # 青色内图框（neatline）在 margin_in 之外，按覆盖率扫描检出后连同邻域排除，避免被当河道
        neat_mask = fg.neatline_exclusion_mask(bgr, inner, rv_cfg, neat_cfg, scale=scale)
        exclude = np.clip(exclude | neat_mask, 0, 1).astype(np.uint8)
    if region_mask is not None:
        exclude[region_mask == 0] = 1

    paper_mask = (cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0] > 185).astype(np.uint8)
    items_for_glyph = ocr_items if ocr_items is not None else []
    glyph_cyan = core.glyph_ink_mask(bgr, items_for_glyph, kind="cyan", dilate_px=1) if items_for_glyph else np.zeros((h, w), np.uint8)
    glyph_brown = core.glyph_ink_mask(bgr, items_for_glyph, kind="brown", dilate_px=1) if items_for_glyph else np.zeros((h, w), np.uint8)
    glyph_purple = core.glyph_ink_mask(bgr, items_for_glyph, kind="purple", dilate_px=1) if items_for_glyph else np.zeros((h, w), np.uint8)
    # 三色字墨迹并集：供紫界桥下走廊与棕河黑字去字按「笔画级」而非「整框级」处理
    glyph_text_all = np.clip(glyph_cyan | glyph_brown | glyph_purple, 0, 1).astype(np.uint8)
    text_friendly = cv2.dilate(text_mask.astype(np.uint8), core.disk_kernel(3)) if text_mask is not None else np.zeros((h, w), np.uint8)
    tm_u = (text_mask > 0).astype(np.uint8) if text_mask is not None else np.zeros((h, w), np.uint8)

    # 精验网格线（来自配准阶段已验证经纬网）+ 常规追踪网格线
    # features.graticule=false 时完全不处理经纬网（含回流精验网格擦除）
    ver_grid_u = None
    ver_grid_lines = (verified_grid or []) if do_grat else []
    if ver_grid_lines:
        ver_grid_u = _draw_lines_mask(ver_grid_lines, (h, w), thickness=ver_band_px)

    # 1. 青色颜料掩膜与经纬网隔离
    # cyan_all / cyan_cover 属于青色河道提取口径，与 features.graticule 无关，始终按同一口径计算；
    # do_grat=false 时仅跳过经纬网检测、走廊擦除与精验网格回流（隔离范围严格限于经纬网）。
    cyan_all = (graticule.cyan_teal_mask(bgr, rv_cfg) & (exclude == 0)).astype(np.uint8)
    # 青古河道及其穿越处压在棕线上时，棕线像素判为被遮盖
    cyan_cover = cv2.dilate(cyan_all, core.disk_kernel(2))
    if do_grat:
        grid_removal, grid_lines = graticule.build_grid_removal_mask(
            bgr, inner, exclude, return_lines=True, cyan_cfg=rv_cfg,
            band_px=grid_band_px, guard_span=grid_guard_span,
        )
        grid_rem_all = grid_removal.copy()
    else:
        grid_lines = []
        grid_rem_all = np.zeros((h, w), np.uint8)
    ver_rem_cyan = np.zeros((h, w), np.uint8)
    if ver_grid_lines:
        # 精验网格走廊同样只擦“非交叉点”像素，保留河道穿过经纬网处的笔画
        ver_rem_cyan = graticule.grid_pixel_removal(
            cyan_all, ver_grid_lines, thickness=ver_band_px, guard_span=grid_guard_span
        )
        grid_rem_all = np.clip(grid_rem_all | ver_rem_cyan, 0, 1).astype(np.uint8)
    grid_lines_all = list(grid_lines) + list(ver_grid_lines)
    pb_friendly = np.clip(paper_mask | grid_rem_all | cyan_all | text_friendly, 0, 1).astype(np.uint8)

    pb_bridged = np.zeros((h, w), np.uint8)
    if do_purple:
        pc = purple_core_mask(bgr, exclude, purple_cfg)
        pb = purple_band_mask(pc, scale)
        # 紫界桥下底图放行：默认只允许纸面/网格/青色/文字；放行后允许跨陆地色块/水面，
        # 但仍受 exclude 约束（不跨内框/附注框），并用交叉检测防错连。
        pb_support = (exclude == 0).astype(np.uint8) if (purple_cfg or {}).get("pb_bridge_allow_color") else pb_friendly
        pb_text = glyph_text_all if (purple_cfg or {}).get("pb_bridge_glyph_text") else text_mask
        pb_bridged, n_pb_br, pb_skel = core.raster_bridge(
            pb, pb_text, pb_support,
            max_bridge_px=38 * scale, max_angle_deg=42, width_px=max(3, int(round(5 * scale))), text_weight_min=0.0,
            forbid_crossing=bool((purple_cfg or {}).get("pb_bridge_forbid_crossing", False)),
        )
        p_lines = core.skeleton_graph_lines(pb_bridged, spur_len=9 * scale, min_len=20 * scale, simplify_tol=1.0, skel=pb_skel)
        p_lines = core.stitch_polylines(p_lines, max_gap_px=40 * scale, max_turn_deg=38)
        p_lines = [ls for ls in p_lines if ls.length >= 32 * scale]
    else:
        pb_bridged = np.zeros((h, w), np.uint8)
        n_pb_br = 0
        p_lines = []
    # 紫界色带邻域抑制：紧贴紫界的青/蓝色描边不应当成古河道；真正穿越紫界的河流仍由下方 raster_bridge 重连
    purple_supp = np.zeros((h, w), np.uint8)
    if do_purple:
        sup_r = int(round(float((purple_cfg or {}).get("cyan_suppress_px_scale", 10.0)) * scale))
        if sup_r > 0:
            purple_supp = cv2.dilate(pb_bridged, core.disk_kernel(sup_r))

    # 2. 青色历史河道：双阈值（hysteresis）补回淡墨边缘 + 窄走廊网格擦除 + 精验网格走廊擦除
    # 低阈值扩展被禁止渗回经纬网走廊，否则会把刚擦掉的网格线重新长回来
    grid_corridor_u = graticule.grid_corridor(grid_lines_all, (h, w), thickness=max(grid_band_px, ver_band_px))
    cyan_low = (graticule.cyan_teal_low_mask(bgr, rv_cfg) & (grid_corridor_u == 0)).astype(np.uint8)
    cyan_hyst = core.hysteresis_grow(
        cyan_all, cyan_low, int(round(rv_cfg.get("hyst_grow_px", 2) * scale)),
        max_thin_px=float(rv_cfg.get("hyst_max_thin_px", 6.0)) * scale,
    )
    # 蓝色短横虚线沼泽：从高置信青色掩膜按短横颜色/形状 + 局部密度聚类识别，并从河道剥离
    swamp_mask = np.zeros((h, w), np.uint8)
    swamp_lines: list[LineString] = []
    if do_swamp:
        swamp_base = (cyan_all & (grid_rem_all == 0) & (pb_bridged == 0) & (purple_supp == 0) & (glyph_cyan == 0)).astype(np.uint8)
        swamp_mask, swamp_lines = _detect_swamp_dashes(bgr, swamp_base, swamp_cfg, scale=scale)
    river_mask = (cyan_hyst & (exclude == 0) & (grid_rem_all == 0) & (pb_bridged == 0) & (purple_supp == 0)).astype(np.uint8)
    river_mask[(glyph_cyan > 0)] = 0
    if swamp_mask.any():
        sw_dil = int(round(float(swamp_cfg.get("remove_dilate_px", 1))))
        sw_excl = cv2.dilate(swamp_mask, core.disk_kernel(max(0, sw_dil))) if sw_dil > 0 else swamp_mask
        river_mask[sw_excl > 0] = 0
    river_mask = remove_small_components(river_mask, int(10 * scale))
    # 断线治理：在骨架化之前先按方向核补沿线小断口，避免「1-2px 细线先二值化切碎、再靠桥接补残渣」
    dclose_rolled_back = 0
    if rv_cfg.get("dclose_enabled"):
        river_mask, dclose_rolled_back = core.directional_close(
            river_mask,
            length_px=float(rv_cfg.get("dclose_length_px_scale", 9.0)) * scale,
            n_dirs=int(rv_cfg.get("dclose_n_dirs", 12)),
            max_halfwidth=float(rv_cfg.get("dclose_max_halfwidth", 3.0)),
        )
    rv_friendly = np.clip(paper_mask | grid_rem_all | (pb_bridged > 0).astype(np.uint8) | text_friendly, 0, 1).astype(np.uint8)
    if rv_cfg.get("bridge_over_any", False):
        # 河道断口允许跨过文字/经纬网/其他图层：桥下不再要求为纸面（profiles.yaml 默认 true）
        rv_bridge_support = np.ones((h, w), np.uint8)
    else:
        # 历史行为：桥下必须是纸面/网格擦除区/紫带/文字
        rv_bridge_support = rv_friendly
    # 文字走廊桥：沿河青字把河道切出 40~100px 长缺口时，常规 bridge_px_scale 够不到；
    # 仅对桥下大部分落在文字走廊内的端点对放宽距离/角度，仍受 forbid_crossing 防跨河错连。
    corridor_on = bool(rv_cfg.get("text_corridor_enabled", False)) and text_mask is not None
    corr_mask = cv2.dilate((text_mask > 0).astype(np.uint8), core.disk_kernel(4)) if corridor_on else None
    rv_bridged, n_rv_br, rv_skel = core.raster_bridge(
        river_mask, text_mask, rv_bridge_support,
        max_bridge_px=float(rv_cfg.get("bridge_px_scale", 28.0)) * scale,
        max_angle_deg=float(rv_cfg.get("bridge_angle_deg", 42.0)),
        width_px=2, text_weight_min=0.0,
        forbid_crossing=bool(rv_cfg.get("bridge_forbid_crossing", False)),
        text_corridor_mask=corr_mask,
        text_corridor_max_px=float(rv_cfg.get("text_corridor_max_px_scale", 90.0)) * scale if corridor_on else 0.0,
        text_corridor_angle_deg=float(rv_cfg.get("text_corridor_angle_deg", 55.0)),
        text_corridor_min_ratio=float(rv_cfg.get("text_corridor_min_ratio", 0.45)),
    )
    r_lines = core.skeleton_graph_lines(rv_bridged, spur_len=6 * scale, min_len=16 * scale, simplify_tol=0.85, skel=rv_skel)
    r_lines = core.stitch_polylines(
        r_lines,
        max_gap_px=float(rv_cfg.get("stitch_px_scale", 28.0)) * scale,
        max_turn_deg=float(rv_cfg.get("stitch_angle_deg", 40.0)),
    )
    r_lines = [ls for ls in r_lines if ls.length >= float(rv_cfg.get("min_len_scale", 24.0)) * scale]
    # 剔除超直长经线/纬线残留（真实古河道 >350px 必蜿蜒，弦偏差 >9px；未验证经纬线常呈笔直长线）
    non_straight_r = []
    for ls in r_lines:
        if ls.length >= 350:
            coords = np.array(ls.coords)
            chord_v = coords[-1] - coords[0]
            clen = float(np.hypot(chord_v[0], chord_v[1]))
            if clen > 1:
                dev = np.abs(chord_v[0] * (coords[:, 1] - coords[0][1]) - chord_v[1] * (coords[:, 0] - coords[0][0])) / clen
                if float(np.max(dev)) <= 9.0:
                    continue
        non_straight_r.append(ls)
    # graticule=false 时没有网格线可供平行剔除
    if do_grat:
        r_lines = _drop_grid_parallel_lines(non_straight_r, grid_lines_all, min_frac=0.60, tol_px=6.5)
    else:
        r_lines = non_straight_r

    # 3. 棕色线：按原始连通域跨度占比（small_frac）区分「棕色细实线今河流」与「棕色点横线行政界线」
    brown_core = brown_candidate_mask(bgr, exclude, br_cfg)
    brown_grow = brown_low_mask(bgr, exclude, br_cfg)
    # 浅棕/棕色湖体及其棕色轮廓不应当成今河流：从棕色候选与低阈值掩膜中排除湖体膨胀邻域
    tan_lake = _tan_lake_mask(bgr, (exclude == 0).astype(np.uint8), text_mask=text_mask, cfg=lake_cfg)
    if tan_lake.any():
        tan_r = max(1, int(round(float((lake_cfg or {}).get("tan_brown_exclude_scale", 8.0)) * scale)))
        tan_excl = cv2.dilate(tan_lake, core.disk_kernel(tan_r))
        brown_core[tan_excl > 0] = 0
        brown_grow[tan_excl > 0] = 0
    brown = core.hysteresis_grow(
        brown_core, brown_grow, int(round(br_cfg.get("hyst_grow_px", 2) * scale)),
        max_thin_px=float(br_cfg.get("hyst_max_thin_px", 6.0)) * scale,
    )
    brown[(glyph_brown > 0)] = 0
    brown[(cyan_cover > 0)] = 0
    brown[(cv2.dilate(pb_bridged, core.disk_kernel(2)) > 0)] = 0
    lab_b = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # 中性/黑字去字：默认用粗 text_mask 整框，开启 brown_glyph_dark_text 后改用字墨迹掩膜，避免字框内把棕线整块挖断
    brown_dark_text = glyph_text_all if (br_cfg or {}).get("brown_glyph_dark_text") else tm_u
    brown[(brown_dark_text > 0) & ((lab_b[:, :, 2] - lab_b[:, :, 1]) < 20)] = 0
    if ver_grid_lines:
        # 精验网格走廊：只擦非交叉点的棕线像素，保留河流/界线穿过经纬网处
        ver_rem_brown = graticule.grid_pixel_removal(
            (brown > 0).astype(np.uint8), ver_grid_lines, thickness=ver_band_px, guard_span=grid_guard_span
        )
        brown[ver_rem_brown > 0] = 0
    brown_raw = remove_small_components(brown.astype(np.uint8), 4)
    # 实/点判定特征一律在高置信核心（未受双阈值扩边影响）上计算：
    # 扩边会把点划间隙填平、把短划连成大连通域，从而把点横线误判成实线
    brown_core_only = remove_small_components(((brown_core > 0) & (brown_raw > 0)).astype(np.uint8), 4)

    cc_n, cc_lab, cc_st, _ = cv2.connectedComponentsWithStats(brown_core_only, 8)
    span_of = np.zeros(cc_n, np.float32)
    for i in range(1, cc_n):
        span_of[i] = max(cc_st[i, 2], cc_st[i, 3])
    dist, inds = ndimage.distance_transform_edt(brown_core_only == 0, return_indices=True)
    near_lab = cc_lab[inds[0], inds[1]]
    dist_core = dist

    r_close = max(4, int(round(5 * scale)))
    bc = cv2.morphologyEx(brown_raw * 255, cv2.MORPH_CLOSE, core.disk_kernel(r_close)) // 255
    b_traces = core.skeleton_graph_lines(bc.astype(np.uint8), spur_len=8 * scale, min_len=35, simplify_tol=1.2)
    # 先跨断口拼接（不急着分类）：被截断的河流残段先接回长线，再判实线/点横线
    b_traces = core.stitch_polylines(
        b_traces,
        max_gap_px=float(br_cfg.get("prestitch_px_scale", 24.0)) * scale,
        max_turn_deg=float(br_cfg.get("prestitch_turn_deg", 36.0)),
    )
    b_traces = [ls for ls in b_traces if ls.length >= 45 * scale]

    sol_raw, das_raw = [], []
    span_thresh = bs_cfg.get("span_thresh_scale", 24.0) * scale
    dash_min_runs = int(br_cfg.get("dash_min_runs", 5))
    for ls in b_traces:
        ds = np.arange(0, ls.length, 2.0)
        pts = np.array([ls.interpolate(d).coords[0] for d in ds])
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        near_ok = dist[yi, xi] <= 3.5
        spans = span_of[near_lab[yi, xi]]
        small_frac = float(((spans <= span_thresh) & near_ok).sum() / max(1, near_ok.sum()))
        far_frac = float((~near_ok).mean())
        # 点横线节律：严格贴着墨迹采样（tol≈1px）统计“短划”段数；
        # 被颜色阈值切碎但断口很少（只剩几段）的实线河道不算点横线
        on_strict = dist_core[yi, xi] <= 1.2
        n_runs = int(np.sum((~on_strict[:-1]) & on_strict[1:])) + int(on_strict[0]) if len(on_strict) > 1 else int(on_strict.sum())
        is_dash = (
            small_frac >= bs_cfg.get("small_frac_min", 0.58)
            and far_frac <= bs_cfg.get("far_frac_max", 0.36)
            and n_runs >= dash_min_runs
        )
        if is_dash:
            das_raw.append(ls)
        else:
            sol_raw.append(ls)

    das = core.stitch_polylines(das_raw, max_gap_px=24 * scale, max_turn_deg=36)
    das = [ls for ls in das if ls.length >= 65 * scale]
    if do_grat:
        das = _drop_grid_parallel_lines(das, grid_lines_all, min_frac=0.6, tol_px=6.0)

    sol = core.stitch_polylines(
        sol_raw,
        max_gap_px=float(br_cfg.get("stitch_px_scale", 16.0)) * scale,
        max_turn_deg=float(br_cfg.get("stitch_turn_deg", 38.0)),
    )
    sol = [ls for ls in sol if ls.length >= float(br_cfg.get("min_len_scale", 38.0)) * scale]

    # 海水多边形与今海岸线只在需要海岸线图层时计算；features.coastline=false（及古海岸线图层）时
    # 完全跳过海水判定，也不让这一误检波及 river-brown 过滤（DESIGN.md §8.2）
    sea_list: list[Polygon] = []
    sea_u = Polygon()
    coast_tuple = None
    coast_buf = None
    do_coast_calc = do_coast or do_ancient_coast
    if do_coast_calc:
        # 海水多边形与今海岸线（主图计算一次；附图内海岸线由局部水陆边界提供）
        ix0, iy0, ix1, iy1 = [int(v // 2) for v in inner]
        vm = np.zeros((h // 2, w // 2), np.uint8)
        vm[iy0 + 1 : iy1 - 1, ix0 + 1 : ix1 - 1] = 1
        if region_mask is None:
            vm[box_mask[::2, ::2][: vm.shape[0], : vm.shape[1]] > 0] = 0
        else:
            vm[region_mask[::2, ::2][: vm.shape[0], : vm.shape[1]] == 0] = 0
        sea_list = _sea_polygons(bgr, inner, vm, sea_cfg)
        sea_u = unary_union(sea_list) if sea_list else Polygon()
        if sea_list:
            coast_tuple = shapely.MultiLineString([p.exterior for p in sea_list])
        if do_coast and coast_tuple is not None:
            # 今海岸线来自海水多边形外轮廓：关闭 coastline 时不再用海面误检过滤棕线
            coast_buf = coast_tuple.buffer(4.0)

    # 棕实线中剔除与今海水边缘海岸线或青古河重叠的部分（coastline=false 时不做海岸线过滤）
    sol_filtered = []
    for ls in sol:
        # 与青古河道重叠比例高的去掉
        minx, miny, maxx, maxy = ls.bounds
        near_rv = False
        for rls in r_lines:
            bx = rls.bounds
            if bx[2] < minx - 8 or bx[0] > maxx + 8 or bx[3] < miny - 8 or bx[1] > maxy + 8:
                continue
            if ls.intersection(rls.buffer(4.5)).length / max(1, ls.length) > 0.45:
                near_rv = True
                break
        if near_rv:
            continue
        if do_coast and coast_buf is not None and ls.intersection(coast_buf).length / max(1, ls.length) > 0.55:
            continue
        sol_filtered.append(ls)
    if do_grat:
        sol_filtered = _drop_grid_parallel_lines(sol_filtered, grid_lines_all, min_frac=0.62, tol_px=6.0)

    # 海岸线：今海岸线=海水多边形外轮廓；古海岸线=环带内与今海岸平行、离海稳定的高置信弧段（保守提取）
    cm_lines: list[LineString] = []
    ca_lines: list[LineString] = []
    if sea_list:
        if do_coast:
            for p in sea_list:
                bnd = p.exterior.simplify(2.0, preserve_topology=True)
                cm_lines.append(LineString(bnd.coords))
        # 古海岸线仅主图提取（附图多为现代政区/南海附图，不硬套古海岸线规则）
        if region_tag == "main" and do_ancient_coast:
            # 古海岸线候选：青色骨架在未桥接前 + r_lines 在沿海环带内的片段中筛选高置信平行弧
            ring_im = np.zeros((h, w), np.uint8)
            for p in sea_list:
                rg = p.buffer(280).difference(p.buffer(4))
                geoms = list(rg.geoms) if rg.geom_type == "MultiPolygon" else [rg]
                for g in geoms:
                    if g.geom_type == "Polygon":
                        cv2.fillPoly(ring_im, [np.array(g.exterior.coords, np.int32)], 1)
            cand_src = lmod_candidates_from_lines(r_lines, ring_im, coast_tuple, grid_lines_all, bgr, scale)
            ca_lines = core.stitch_polylines(cand_src, max_gap_px=30 * scale, max_turn_deg=36)
            ca_lines = [ls for ls in ca_lines if ls.length >= 150 * scale]

    t_lines: list[tuple] = []
    for ls in p_lines:
        t_lines.append(("boundary-major", ls, 3.2, rtag))
    for ls in r_lines:
        t_lines.append(("river", ls, 1.8, rtag))
    for ls in swamp_lines:
        t_lines.append(("swamp", ls, 1.4, rtag))
    for ls in sol_filtered:
        t_lines.append(("river-brown", ls, 1.4, rtag))
    for ls in das:
        t_lines.append(("boundary-admin", ls, 1.7, rtag))
    for ls in cm_lines:
        t_lines.append(("coastline-modern", ls, 1.6, rtag))
    for ls in ca_lines:
        t_lines.append(("coastline-ancient", ls, 1.8, rtag))

    if meta_out is not None:
        # 逐要素采集来源与真实中间信号；与 t_lines 严格一一对应
        purple_dist = ndimage.distance_transform_edt(pb_bridged == 0) if pb_bridged.any() else None
        for kind, ls, _wd, _rg in t_lines:
            sig: dict = {"length_px": round(float(ls.length), 2)}
            rules: list[str] = []
            level = "medium"
            source = "unknown"
            if kind == "river":
                source = "cyan_hyst"
                core_ratio = _mask_coverage(ls, cyan_all, h, w)
                pmid = _dist_median(ls, purple_dist, h, w)
                sig["core_ratio"] = round(core_ratio, 3) if core_ratio is not None else None
                sig["purple_median_dist_px"] = round(pmid, 2) if pmid is not None else None
                if core_ratio is not None and core_ratio >= 0.6:
                    rules.append("cyan_core")
                if pmid is not None and pmid >= 12.0:
                    rules.append("away_from_purple")
                if ls.length >= 40.0:
                    rules.append("sufficient_length")
                elif ls.length < 20.0:
                    rules.append("short_segment")
                if (core_ratio is not None and core_ratio >= 0.6
                        and pmid is not None and pmid >= 12.0 and ls.length >= 40.0):
                    level = "high"
                elif (core_ratio is not None and core_ratio < 0.35) or ls.length < 20.0:
                    level = "low"
            elif kind in ("river-brown", "boundary-admin"):
                source = "brown_solid" if kind == "river-brown" else "brown_dash"
                bsig = _brown_signals(ls, dist, dist_core, span_of, near_lab, span_thresh, h, w)
                sig.update(bsig)
                sf, ff, nr = bsig["small_frac"], bsig["far_frac"], bsig["n_runs"]
                if kind == "river-brown":
                    if sf is not None and sf < 0.35:
                        rules.append("solid_core")
                    if ff is not None and ff <= 0.35:
                        rules.append("not_far_from_brown")
                    if (sf is not None and sf < 0.35 and ff is not None and ff <= 0.35 and ls.length >= 60.0):
                        level = "high"
                    elif ff is not None and ff > 0.5:
                        level = "low"
                        rules.append("high_far_frac")
                else:
                    if sf is not None and sf >= 0.58:
                        rules.append("dash_small_span")
                    if ff is not None and ff <= 0.36:
                        rules.append("dash_near_core")
                    if nr is not None and nr >= int(br_cfg.get("dash_min_runs", 5)):
                        rules.append("dash_runs")
                    if (sf is not None and sf >= 0.58 and ff is not None and ff <= 0.36
                            and nr is not None and nr >= int(br_cfg.get("dash_min_runs", 5))):
                        level = "high"
                    elif sf is not None and sf < 0.45:
                        level = "low"
                        rules.append("weak_dash_pattern")
            else:
                source = {
                    "boundary-major": "purple_core",
                    "swamp": "cyan_dash",
                    "coastline-modern": "sea_exterior",
                    "coastline-ancient": "coast_parallel",
                }.get(kind, "unknown")
                rules.append(source)
                level = "high" if kind in ("boundary-major", "coastline-modern") else "medium"
            meta_out.append({"source": source, "level": level, "rules": rules, "signals": sig})

    kinds_count = {}
    len_sum = {}
    for k, ls, _w, _r in t_lines:
        kinds_count[k] = kinds_count.get(k, 0) + 1
        len_sum[k] = round(len_sum.get(k, 0.0) + ls.length, 1)
    stats = {
        "region": rtag,
        "lineCounts": kinds_count,
        "pixelLengthSum": len_sum,
        "bridges": {"purple": n_pb_br, "river": n_rv_br, "dclose_rolled_back": dclose_rolled_back},
    }
    return t_lines, stats


def lmod_candidates_from_lines(r_lines, ring_im: np.ndarray, coast_modern_u, grid_lines_all, bgr, scale) -> list[LineString]:
    """在沿海环带内筛选与今海岸线平行、离海距离稳定且贴合真实青色笔画的弧线作为古海岸候选。"""
    out = []
    if coast_modern_u is None or coast_modern_u.is_empty:
        return out
    # 逐段均匀采样，要求落在沿海环带内且与今海岸线平行、离海距离稳定
    h, w = ring_im.shape
    for ls in r_lines:
        if ls.length < 70:
            continue
        if not _drop_grid_parallel_lines([ls], grid_lines_all, min_frac=0.5, tol_px=7.0):
            continue
        n_samp = max(15, int(ls.length / 6))
        ds = np.linspace(0, ls.length, n_samp)
        pts = [ls.interpolate(float(d)) for d in ds]
        in_ring = sum(1 for p in pts if 0 <= int(p.x) < w and 0 <= int(p.y) < h and ring_im[int(p.y), int(p.x)] > 0)
        if in_ring / len(pts) < 0.82:
            continue
        dists = np.array([p.distance(coast_modern_u) for p in pts])
        med_d = float(np.median(dists))
        if med_d < 10 or med_d > 225:
            continue
        d_spread = float(np.percentile(dists, 88) - np.percentile(dists, 12))
        corr = abs(float(np.corrcoef(np.arange(len(dists)), dists)[0, 1])) if np.std(dists) > 1e-3 else 0.0
        coast_pts = []
        for p in pts:
            c = coast_modern_u.interpolate(coast_modern_u.project(p))
            coast_pts.append((c.x, c.y))
        par_hits = tot = 0
        for i in range(2, len(pts) - 2):
            vx = pts[i + 1].x - pts[i - 1].x
            vy = pts[i + 1].y - pts[i - 1].y
            wx = coast_pts[i + 1][0] - coast_pts[i - 1][0]
            wy = coast_pts[i + 1][1] - coast_pts[i - 1][1]
            nv, nw = np.hypot(vx, vy), np.hypot(wx, wy)
            if nv < 2 or nw < 8:
                continue
            tot += 1
            if abs(vx * wx + vy * wy) / (nv * nw) > np.cos(np.deg2rad(34)):
                par_hits += 1
        par_frac = par_hits / max(1, tot)
        if par_frac >= 0.56 and d_spread < max(60.0, 0.75 * med_d + 25) and corr < 0.86:
            out.append(ls)
    return out


def extract_polygons(
    bgr: np.ndarray,
    inner: tuple[int, int, int, int],
    boxes: list[dict],
    region_mask: np.ndarray | None = None,
    region_tag: str = "main",
    cfg: dict | None = None,
    text_mask: np.ndarray | None = None,
    meta_out: list[dict] | None = None,
) -> list[dict]:
    c = cfg or {}
    sea_cfg = c.get("sea")
    lake_cfg = c.get("lake")
    h, w = bgr.shape[:2]
    scale = max(0.65, min(2.2, max(h, w) / 2600.0))
    ds = 4
    small = cv2.resize(bgr, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
    smooth = cv2.medianBlur(small, 15)
    smooth = cv2.GaussianBlur(smooth, (0, 0), 4)
    sb, sg, sr = [smooth[:, :, i].astype(np.float32) for i in range(3)]

    sh, sw = small.shape[:2]
    valid = np.zeros((sh, sw), np.uint8)
    valid[inner[1] // ds + 2 : max(inner[1] // ds + 2, inner[3] // ds - 2), inner[0] // ds + 2 : max(inner[0] // ds + 2, inner[2] // ds - 2)] = 1
    if region_mask is not None:
        reg_s = cv2.resize(region_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        valid &= reg_s
    bm = np.zeros((sh, sw), np.uint8)
    if region_mask is None:
        for bx in boxes:
            x0, y0, x1, y1 = [int(v) // ds for v in bx["bboxPx"]]
            bm[max(0, y0 - 3) : min(sh, y1 + 3), max(0, x0 - 3) : min(sw, x1 + 3)] = 1
        valid &= (1 - bm)

    # 海水/大水体（继承原先对大海面的良好覆盖，供底层水面）
    water_m = ((sb - sr > 13.0) & (sg - sb < 42.0) & (valid > 0)).astype(np.uint8) * 255
    water_m = cv2.morphologyEx(water_m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    water_m = cv2.morphologyEx(water_m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    water_m = cv2.resize(water_m, (w, h), interpolation=cv2.INTER_NEAREST)
    water_m[: inner[1], :] = 0
    water_m[inner[3] :, :] = 0
    water_m[:, : inner[0]] = 0
    water_m[:, inner[2] :] = 0
    if region_mask is not None:
        water_m[region_mask == 0] = 0

    # 蓝色湖泊水面：独立提取（不再被 water_m 吞掉），仅排除贴外框的海水多边形；主图排除附图/图例框
    if region_mask is not None:
        valid_full_lake = region_mask.copy()
    else:
        valid_full_lake = np.zeros((h, w), np.uint8)
        valid_full_lake[inner[1] + 16 : inner[3] - 16, inner[0] + 16 : inner[2] - 16] = 1
        bm_full = fg.boxes_to_mask(boxes, (h, w), pad=6) if boxes else np.zeros((h, w), np.uint8)
        valid_full_lake[bm_full > 0] = 0
    vm_lake = cv2.resize(valid_full_lake, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    sea_p_lake = _sea_polygons(bgr, inner, vm_lake, sea_cfg) if region_tag != "legend" else []
    # 湖泊最小面积：主图取 lake.min_area，附图取 lake.min_area_inset（分辨率低故更小）
    lake_min_area = (
        (lake_cfg or {}).get("min_area_inset", 120.0)
        if region_tag == "inset"
        else (lake_cfg or {}).get("min_area", 280.0)
    )
    blue_lake_m = _lake_mask(
        bgr, inner, valid_full_lake, water_m, sea_polys=sea_p_lake,
        cfg=lake_cfg,
    ) if region_tag != "legend" else np.zeros((h, w), np.uint8)
    # 浅棕/棕色湖面并入 lake（并据此从陆地扣除），并排除内图框带以免纸边暖色成伪湖
    tan_lake_m = np.zeros((h, w), np.uint8)
    if region_tag != "legend":
        tan_valid = valid_full_lake.copy()
        if region_tag == "main":
            neat_mask = fg.neatline_exclusion_mask(bgr, inner, c.get("river_cyan"), c.get("neatline_erase"), scale=scale)
            tan_valid[neat_mask > 0] = 0
        tan_lake_m = _tan_lake_mask(bgr, tan_valid, text_mask=text_mask, cfg=lake_cfg)
    lake_m = np.clip(blue_lake_m.astype(np.uint8) | tan_lake_m, 0, 1).astype(np.uint8)

    # 陆地：扣除海水与湖泊水面（让水体在陆地空洞中干净呈现）
    land_small = (valid > 0).astype(np.uint8) * 255
    land_small[water_m[::ds, ::ds][:sh, :sw] > 0] = 0
    if lake_m.any():
        lm_ds = cv2.resize(lake_m.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
        land_small[lm_ds > 0] = 0
    land_small = cv2.morphologyEx(land_small, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    land_m = cv2.resize(land_small, (w, h), interpolation=cv2.INTER_NEAREST)
    land_m[water_m > 0] = 0
    land_m[lake_m] = 0

    lab_full = cv2.cvtColor(cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    a_half = lab_full[:, :, 1]
    land_half = (cv2.resize(land_m, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST) > 0)
    vals_b = lab_full[:, :, 2][land_half]
    vals_a = a_half[land_half]
    land_kind_map = np.zeros((h, w), np.uint8)  # 1=land-primary, 2=land-secondary
    if len(vals_b) > 100 and region_tag != "legend":
        p25, p75 = float(np.percentile(vals_b - vals_a, 25)), float(np.percentile(vals_b - vals_a, 75))
        warm_mask_half = (lab_full[:, :, 2] - lab_full[:, :, 1]) > (p25 * 0.55 + p75 * 0.45)
        warm_land = warm_mask_half & land_half
        warm_frac = warm_land.sum() / max(1, land_half.sum())
        c_warm = (lab_full[:, :, 2] - lab_full[:, :, 1])[warm_land].mean() if warm_land.sum() > 0 else 0
        c_cool = (lab_full[:, :, 2] - lab_full[:, :, 1])[land_half & ~warm_mask_half].mean() if (land_half & ~warm_mask_half).sum() > 0 else 0
        if 0.08 < warm_frac < 0.80 and (c_warm - c_cool) > 8.0:
            wm_full = cv2.resize(warm_land.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
            wm_full = cv2.morphologyEx(wm_full, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) & land_m
            land_kind_map[wm_full > 0] = 1
            land_kind_map[(land_m > 0) & (land_kind_map == 0)] = 2
        else:
            land_kind_map[land_m > 0] = 1
    elif region_tag == "legend":
        land_kind_map[land_m > 0] = 2

    out: list[dict] = []
    out_sources: list[str] = []
    min_area = max(1800.0, 0.00025 * w * h) if region_tag == "main" else max(400.0, 0.0015 * (inner[2] - inner[0]) * (inner[3] - inner[1]))
    if region_tag == "legend":
        # 图例底纸色（不提取内部小符号为大地色块，仅铺干净纸底）
        return []
    water_only = (water_m > 0) & (~lake_m)
    for kind, m in (("land-secondary", land_kind_map == 2), ("land-primary", land_kind_map == 1), ("water", water_only)):
        m_u8 = m.astype(np.uint8) * 255
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        w_min_a = max(min_area, 3500.0) if kind == "water" else min_area
        polys = connected_polygons_scaled(m_u8, tol=2.8, min_area=w_min_a)
        for p in polys:
            if kind == "water":
                out.append({"kind": kind, "color": "#c9eef8", "poly": p, "region": region_tag})
                out_sources.append("water_mask")
            else:
                out.append({"kind": kind, "color": representative_color(bgr, p), "poly": p, "region": region_tag})
                out_sources.append("land_color")
    # 湖泊最小面积唯一口径：主图 lake.min_area / 附图 lake.min_area_inset，都按简化后多边形面积判定。
    # 不叠加任何硬编码上限，保证把阈值调大（如 500）或调小都真实生效。
    lake_poly_min = float(lake_min_area)
    lake_cands = [(p, "blue") for p in connected_polygons_scaled(blue_lake_m.astype(np.uint8) * 255, tol=1.4, min_area=lake_poly_min)]
    if tan_lake_m.any():
        lake_cands += [(p, "tan") for p in connected_polygons_scaled(
            tan_lake_m.astype(np.uint8) * 255, tol=1.4, min_area=lake_poly_min, flatten_collections=True,
        )]
    for p, lake_source in lake_cands:
        ps = p.buffer(2.2, join_style=1).buffer(-2.2, join_style=1).simplify(1.8, preserve_topology=True)
        if not ps.is_valid:
            ps = make_valid(ps)
        geoms: list = []
        stack = [ps]
        while stack:
            g0 = stack.pop()
            if g0.geom_type == "Polygon":
                geoms.append(g0)
            elif g0.geom_type in ("MultiPolygon", "GeometryCollection"):
                stack.extend(g0.geoms)
        for g0 in geoms:
            if g0.area >= lake_poly_min:
                out.append({"kind": "lake", "color": "#b5e3f5", "poly": g0, "region": region_tag})
                out_sources.append(f"lake_{lake_source}")
    if meta_out is not None:
        for it, src in zip(out, out_sources):
            area = round(float(it["poly"].area), 2)
            rules = [src]
            level = "medium"
            if src.startswith("lake_"):
                if area >= lake_poly_min * 2:
                    rules.append("area_above_min")
                    level = "high"
                elif area < lake_poly_min * 1.3:
                    rules.append("near_area_threshold")
                    level = "low"
            else:
                level = "high" if area >= min_area * 1.5 else "medium"
            meta_out.append({
                "source": src, "level": level, "rules": rules,
                "signals": {"area_px": area, "color": it["color"], "morph_filter": "connected_components"},
            })
    return out


def connected_polygons_scaled(mask: np.ndarray, tol: float, min_area: float, flatten_collections: bool = False) -> list[Polygon]:
    m = (mask > 0).astype(np.uint8)
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    if hier is None:
        return out
    h_list = hier[0]
    for i, cnt in enumerate(contours):
        if h_list[i][3] != -1:  # 只在外层轮廓处理，孔洞随父多边形带上
            continue
        if cv2.contourArea(cnt) < min_area:
            continue
        pts = cnt.reshape(-1, 2)
        if len(pts) < 3:
            continue
        holes = []
        j = h_list[i][2]
        while j != -1:
            hcnt = contours[j].reshape(-1, 2)
            if len(hcnt) >= 3 and cv2.contourArea(contours[j]) >= 40:
                holes.append(hcnt)
            j = h_list[j][0]
        p = Polygon(pts, holes).simplify(tol, preserve_topology=True)
        if not p.is_valid:
            p = make_valid(p)
        if p.geom_type == "Polygon" and p.area >= min_area:
            out.append(p)
        elif p.geom_type == "MultiPolygon":
            for g in p.geoms:
                if g.area >= min_area:
                    out.append(g)
        elif flatten_collections and p.geom_type == "GeometryCollection":
            # make_valid 对自相交轮廓可能返回 GeometryCollection，浅棕湖（如咸海）需递归取出多边形
            stack = list(p.geoms)
            while stack:
                g = stack.pop()
                if g.geom_type == "Polygon":
                    if g.area >= min_area:
                        out.append(g)
                elif g.geom_type in ("MultiPolygon", "GeometryCollection"):
                    stack.extend(g.geoms)
    return out


def representative_color(bgr: np.ndarray, poly: Polygon) -> str:
    minx, miny, maxx, maxy = [int(round(v)) for v in poly.bounds]
    minx, miny = max(0, minx), max(0, miny)
    maxx, maxy = min(bgr.shape[1], maxx), min(bgr.shape[0], maxy)
    if maxx - minx < 3 or maxy - miny < 3:
        return "#e8f2d8"
    step = max(1, int(max(maxx - minx, maxy - miny) // 80))
    sub = bgr[miny:maxy:step, minx:maxx:step]
    m = np.zeros(sub.shape[:2], np.uint8)
    coords = np.column_stack([
        (np.array(poly.exterior.coords)[:, 0] - minx) / step,
        (np.array(poly.exterior.coords)[:, 1] - miny) / step,
    ]).round().astype(np.int32)
    cv2.fillPoly(m, [coords], 1)
    vals = sub[m > 0]
    if len(vals) < 5:
        return "#e8f2d8"
    lum = vals.mean(axis=1)
    bright = vals[lum >= np.percentile(lum, 45)]
    return _bgr_hex(np.median(bright, axis=0))
