"""非 OCR 线条与色块提取（v6）：
- 水体分层：海水(water) 与 蓝色湖泊(lake) 分开提取（解决中小湖被大核中值滤波抹掉的问题）
- 线型语义：紫主政区界(boundary-major)、青古河道(river)、棕实线今河流(river-brown)、
  棕点横线行政界(boundary-admin)、今海岸线(coastline-modern)、古海岸线高置信弧段(coastline-ancient)
- 支持区域掩膜（附图内部单独矢量化）与配准验证网格折线精擦除。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from shapely import make_valid

import core
import frame_grid as fg
import graticule


def unpack_tline(t):
    """兼容三元组 (kind, ls, width) 与四元组 (kind, ls, width, region)。返回 (kind, ls, w, region)。"""
    if len(t) >= 4:
        return t[0], t[1], t[2], t[3]
    return t[0], t[1], t[2], "main"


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


def brown_candidate_mask(bgr: np.ndarray, exclude_mask: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[:, :, 1]
    m = (b - a > 14) & (L < 202) & (s > 48) & (L > 48)
    m &= exclude_mask <= 0
    return m.astype(np.uint8)


def _drop_grid_parallel_lines(lines: list[LineString], grid_polys: list, min_frac: float = 0.72, tol_px: float = 6.5) -> list[LineString]:
    """剔除大部分长度贴合经纬网折线的伪线。"""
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
    min_area: float = 280.0,
    cfg: dict | None = None,
) -> np.ndarray:
    """蓝色湖泊水面提取。

    体例核实后的颜色规律：
    - 湖水（含点彩晕线区）`b-r > 10`、`g-r > 24`、`b-g > -35`；
    - 绿陆地 `b-r≈-48`、黄褐滩地 `b-r≈-25`、青河道 `b-r≈-30~-79`、棕线抗锯齿边 `b-r<8` 均被排除；
    - 省外浅蓝纸背景 `g-r≈14<24` 被排除；外海通过 `sea_polys` 显式扣除。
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
        if area < min_area or area > max_lake_area:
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
) -> tuple[list[tuple], dict]:
    h, w = bgr.shape[:2]
    scale = max(0.65, min(2.2, max(h, w) / 2600.0))
    rtag = region_tag
    c = cfg or {}
    purple_cfg = c.get("purple_core")
    sea_cfg = c.get("sea")
    bs_cfg = c.get("brown_split")

    box_mask = fg.boxes_to_mask(boxes, (h, w), pad=int(round(4 * scale))) if region_mask is None else np.zeros((h, w), np.uint8)
    margin_in = int(round(10 * scale))
    exclude = box_mask.copy()
    exclude[: inner[1] + margin_in, :] = 1
    exclude[inner[3] - margin_in :, :] = 1
    exclude[:, : inner[0] + margin_in] = 1
    exclude[:, inner[2] - margin_in :] = 1
    if region_mask is not None:
        exclude[region_mask == 0] = 1

    paper_mask = (cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0] > 185).astype(np.uint8)
    items_for_glyph = ocr_items if ocr_items is not None else []
    glyph_cyan = core.glyph_ink_mask(bgr, items_for_glyph, kind="cyan", dilate_px=1) if items_for_glyph else np.zeros((h, w), np.uint8)
    glyph_brown = core.glyph_ink_mask(bgr, items_for_glyph, kind="brown", dilate_px=1) if items_for_glyph else np.zeros((h, w), np.uint8)
    text_friendly = cv2.dilate(text_mask.astype(np.uint8), core.disk_kernel(3)) if text_mask is not None else np.zeros((h, w), np.uint8)
    tm_u = (text_mask > 0).astype(np.uint8) if text_mask is not None else np.zeros((h, w), np.uint8)

    # 精验网格线（来自配准阶段已验证经纬网）+ 常规追踪网格线
    ver_grid_u = None
    ver_grid_lines = verified_grid or []
    if ver_grid_lines:
        ver_grid_u = _draw_lines_mask(ver_grid_lines, (h, w), thickness=max(7, int(round(9 * scale))))

    # 1. 紫色主政区界
    pc = purple_core_mask(bgr, exclude, purple_cfg)
    pb = purple_band_mask(pc, scale)
    cyan_all = (graticule.cyan_teal_mask(bgr) & (exclude == 0)).astype(np.uint8)
    grid_removal, grid_lines = graticule.build_grid_removal_mask(bgr, inner, exclude, return_lines=True)
    grid_rem_all = grid_removal.copy()
    if ver_grid_u is not None:
        grid_rem_all = np.clip(grid_rem_all | ((ver_grid_u > 0) & (cyan_all > 0)).astype(np.uint8), 0, 1).astype(np.uint8)
    grid_lines_all = list(grid_lines) + list(ver_grid_lines)
    pb_friendly = np.clip(paper_mask | grid_rem_all | (cyan_all > 0).astype(np.uint8) | text_friendly, 0, 1).astype(np.uint8)

    pb_bridged, n_pb_br, pb_skel = core.raster_bridge(
        pb, text_mask, pb_friendly,
        max_bridge_px=38 * scale, max_angle_deg=42, width_px=max(3, int(round(5 * scale))), text_weight_min=0.0,
    )
    p_lines = core.skeleton_graph_lines(pb_bridged, spur_len=9 * scale, min_len=20 * scale, simplify_tol=1.0, skel=pb_skel)
    p_lines = core.stitch_polylines(p_lines, max_gap_px=40 * scale, max_turn_deg=38)
    p_lines = [ls for ls in p_lines if ls.length >= 32 * scale]

    # 2. 青色历史河道：用窄走廊网格擦除 + 精验网格走廊擦除
    river_mask = (cyan_all & (grid_rem_all == 0) & (pb_bridged == 0)).astype(np.uint8)
    river_mask[(glyph_cyan > 0)] = 0
    river_mask = remove_small_components(river_mask, int(10 * scale))
    rv_friendly = np.clip(paper_mask | grid_rem_all | (pb_bridged > 0).astype(np.uint8) | text_friendly, 0, 1).astype(np.uint8)
    rv_bridged, n_rv_br, rv_skel = core.raster_bridge(
        river_mask, text_mask, rv_friendly,
        max_bridge_px=28 * scale, max_angle_deg=42, width_px=2, text_weight_min=0.0,
    )
    r_lines = core.skeleton_graph_lines(rv_bridged, spur_len=6 * scale, min_len=16 * scale, simplify_tol=0.85, skel=rv_skel)
    r_lines = core.stitch_polylines(r_lines, max_gap_px=28 * scale, max_turn_deg=40)
    r_lines = [ls for ls in r_lines if ls.length >= 24 * scale]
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
    r_lines = _drop_grid_parallel_lines(non_straight_r, grid_lines_all, min_frac=0.60, tol_px=6.5)

    # 3. 棕色线：按原始连通域跨度占比（small_frac）区分「棕色细实线今河流」与「棕色点横线行政界线」
    brown = brown_candidate_mask(bgr, exclude)
    brown[(glyph_brown > 0)] = 0
    brown[(cv2.dilate(cyan_all, core.disk_kernel(2)) > 0)] = 0
    brown[(cv2.dilate(pb_bridged, core.disk_kernel(2)) > 0)] = 0
    lab_b = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    brown[(tm_u > 0) & ((lab_b[:, :, 2] - lab_b[:, :, 1]) < 20)] = 0
    if ver_grid_u is not None:
        brown[ver_grid_u > 0] = 0
    brown_raw = remove_small_components(brown.astype(np.uint8), 4)

    cc_n, cc_lab, cc_st, _ = cv2.connectedComponentsWithStats(brown_raw, 8)
    span_of = np.zeros(cc_n, np.float32)
    for i in range(1, cc_n):
        span_of[i] = max(cc_st[i, 2], cc_st[i, 3])
    dist, inds = ndimage.distance_transform_edt(brown_raw == 0, return_indices=True)
    near_lab = cc_lab[inds[0], inds[1]]

    r_close = max(4, int(round(5 * scale)))
    bc = cv2.morphologyEx(brown_raw * 255, cv2.MORPH_CLOSE, core.disk_kernel(r_close)) // 255
    b_traces = core.skeleton_graph_lines(bc.astype(np.uint8), spur_len=8 * scale, min_len=35, simplify_tol=1.2)
    b_traces = core.stitch_polylines(b_traces, max_gap_px=14 * scale, max_turn_deg=36)
    b_traces = [ls for ls in b_traces if ls.length >= 45 * scale]

    sol_raw, das_raw = [], []
    span_thresh = bs_cfg.get("span_thresh_scale", 24.0) * scale
    for ls in b_traces:
        ds = np.arange(0, ls.length, 2.0)
        pts = np.array([ls.interpolate(d).coords[0] for d in ds])
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        near_ok = dist[yi, xi] <= 3.5
        spans = span_of[near_lab[yi, xi]]
        small_frac = float(((spans <= span_thresh) & near_ok).sum() / max(1, near_ok.sum()))
        far_frac = float((~near_ok).mean())
        if small_frac >= bs_cfg.get("small_frac_min", 0.58) and far_frac <= bs_cfg.get("far_frac_max", 0.36):
            das_raw.append(ls)
        else:
            sol_raw.append(ls)

    das = core.stitch_polylines(das_raw, max_gap_px=24 * scale, max_turn_deg=36)
    das = [ls for ls in das if ls.length >= 65 * scale]
    das = _drop_grid_parallel_lines(das, grid_lines_all, min_frac=0.6, tol_px=6.0)

    sol = core.stitch_polylines(sol_raw, max_gap_px=16 * scale, max_turn_deg=38)
    sol = [ls for ls in sol if ls.length >= 38 * scale]

    # 海水多边形与今海岸线（主图计算一次；附图内海岸线由局部水陆边界提供）
    valid_for_sea = np.ones((h // 2, w // 2), np.uint8)
    ix0, iy0, ix1, iy1 = [int(v // 2) for v in inner]
    vm = np.zeros((h // 2, w // 2), np.uint8)
    vm[iy0 + 1 : iy1 - 1, ix0 + 1 : ix1 - 1] = 1
    if region_mask is None:
        vm[box_mask[::2, ::2][: vm.shape[0], : vm.shape[1]] > 0] = 0
    else:
        vm[region_mask[::2, ::2][: vm.shape[0], : vm.shape[1]] == 0] = 0
    sea_list = _sea_polygons(bgr, inner, vm, sea_cfg)
    sea_u = unary_union(sea_list) if sea_list else Polygon()

    # 棕实线中剔除与今海水边缘海岸线或青古河重叠的部分
    coast_modern_u = unary_union([p.exterior for p in sea_list]) if sea_list else None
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
        if coast_modern_u is not None and ls.intersection(coast_modern_u.buffer(4.0)).length / max(1, ls.length) > 0.55:
            continue
        sol_filtered.append(ls)
    sol_filtered = _drop_grid_parallel_lines(sol_filtered, grid_lines_all, min_frac=0.62, tol_px=6.0)

    # 海岸线：今海岸线=海水多边形外轮廓；古海岸线=环带内与今海岸平行、离海稳定的高置信弧段（保守提取）
    cm_lines: list[LineString] = []
    ca_lines: list[LineString] = []
    if sea_list:
        for p in sea_list:
            bnd = p.exterior.simplify(2.0, preserve_topology=True)
            cm_lines.append(LineString(bnd.coords))
        # 古海岸线候选：青色骨架在未桥接前 + r_lines 在沿海环带内的片段中筛选高置信平行弧
        ring_im = np.zeros((h, w), np.uint8)
        for p in sea_list:
            rg = p.buffer(280).difference(p.buffer(4))
            geoms = list(rg.geoms) if rg.geom_type == "MultiPolygon" else [rg]
            for g in geoms:
                if g.geom_type == "Polygon":
                    cv2.fillPoly(ring_im, [np.array(g.exterior.coords, np.int32)], 1)
        # 古海岸线仅主图提取（附图多为现代政区/南海附图，不硬套古海岸线规则）
        if region_tag == "main":
            cand_src = lmod_candidates_from_lines(r_lines, ring_im, coast_modern_u, grid_lines_all, bgr, scale)
            ca_lines = core.stitch_polylines(cand_src, max_gap_px=30 * scale, max_turn_deg=36)
            ca_lines = [ls for ls in ca_lines if ls.length >= 150 * scale]

    t_lines: list[tuple] = []
    for ls in p_lines:
        t_lines.append(("boundary-major", ls, 3.2, rtag))
    for ls in r_lines:
        t_lines.append(("river", ls, 1.8, rtag))
    for ls in sol_filtered:
        t_lines.append(("river-brown", ls, 1.4, rtag))
    for ls in das:
        t_lines.append(("boundary-admin", ls, 1.7, rtag))
    for ls in cm_lines:
        t_lines.append(("coastline-modern", ls, 1.6, rtag))
    for ls in ca_lines:
        t_lines.append(("coastline-ancient", ls, 1.8, rtag))

    kinds_count = {}
    len_sum = {}
    for k, ls, _w, _r in t_lines:
        kinds_count[k] = kinds_count.get(k, 0) + 1
        len_sum[k] = round(len_sum.get(k, 0.0) + ls.length, 1)
    stats = {
        "region": rtag,
        "lineCounts": kinds_count,
        "pixelLengthSum": len_sum,
        "bridges": {"purple": n_pb_br, "river": n_rv_br},
    }
    return t_lines, stats


def lmod_candidates_from_lines(r_lines, ring_im: np.ndarray, coast_modern_u, grid_lines_all, bgr, scale) -> list[LineString]:
    """在沿海环带内筛选与今海岸线平行、离海距离稳定且贴合真实青色笔画的弧线作为古海岸候选。"""
    out = []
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
) -> list[dict]:
    c = cfg or {}
    sea_cfg = c.get("sea")
    lake_cfg = c.get("lake")
    h, w = bgr.shape[:2]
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
    lake_m = _lake_mask(
        bgr, inner, valid_full_lake, water_m, sea_polys=sea_p_lake,
        min_area=(120.0 if region_tag == "inset" else (lake_cfg or {}).get("min_area", 280.0)),
        cfg=lake_cfg,
    ) if region_tag != "legend" else np.zeros((h, w), np.uint8)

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
            else:
                out.append({"kind": kind, "color": representative_color(bgr, p), "poly": p, "region": region_tag})
    for p in connected_polygons_scaled(lake_m.astype(np.uint8) * 255, tol=1.4, min_area=(100.0 if region_tag == "inset" else 250.0)):
        ps = p.buffer(2.2, join_style=1).buffer(-2.2, join_style=1).simplify(1.8, preserve_topology=True)
        if not ps.is_valid:
            ps = make_valid(ps)
        geoms = [ps] if ps.geom_type == "Polygon" else (list(ps.geoms) if ps.geom_type == "MultiPolygon" else [])
        for g0 in geoms:
            if g0.geom_type == "Polygon" and g0.area >= (100.0 if region_tag == "inset" else 250.0):
                out.append({"kind": "lake", "color": "#b5e3f5", "poly": g0, "region": region_tag})
    return out


def connected_polygons_scaled(mask: np.ndarray, tol: float, min_area: float) -> list[Polygon]:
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
