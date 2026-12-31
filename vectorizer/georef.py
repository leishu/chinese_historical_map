#!/usr/bin/env python3
"""经纬网配准（georef）：边框度数 OCR -> 网格曲线序号与经纬度匹配 -> 二次多项式非线性变换到经纬度。"""
from __future__ import annotations

import math
import re
from typing import Any

import cv2
import numpy as np
from shapely.geometry import LineString, Point, MultiPoint
from shapely.ops import transform as shp_transform

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocr_text as ot

# 配准质量门禁：先过硬性条件，再按边框位置残差（px）分档，供前端提示精度等级
GEOREF_GATE = {"medianAbsMax": 12.0, "maxAbsMax": 40.0}
GEOREF_QUALITY_LABELS = {
    "high": "高精度",
    "good": "良好",
    "fair": "勉强通过（需复核）",
    "fail": "未通过",
}
# 各档上限（残差中位数 / 残差最大值，严格小于）；high ⊂ good ⊂ 门禁通过集
GEOREF_QUALITY_TIERS = (
    ("high", 2.0, 6.0),
    ("good", 5.0, 12.0),
)


def _georef_quality(med_abs: float, max_abs: float, gate_ok: bool, tiers=None) -> str:
    """按边框位置残差给配准结果分档；gate_ok=False 时一律 fail。

    tiers 可由 profiles.yaml 的 georef_quality_tiers 覆盖（dict 或 (name, med, max) 序列），
    每次按中位残差上限升序比较，保证 high ⊂ good ⊂ 门禁通过集。
    """
    if not gate_ok:
        return "fail"
    if tiers is None:
        pairs = list(GEOREF_QUALITY_TIERS)
    elif isinstance(tiers, dict):
        pairs = [(k, float(v[0]), float(v[1])) for k, v in tiers.items()]
    else:
        pairs = [(t[0], float(t[1]), float(t[2])) for t in tiers]
    for tier, med_max, max_max in sorted(pairs, key=lambda t: t[1]):
        if med_abs < med_max and max_abs < max_max:
            return tier
    return "fair"


def _parse_degrees(text: str) -> float | None:
    """从 OCR 文本提取度数数值，容忍 °、。、o 后缀或前缀符号噪声。"""
    t = text.strip().replace(" ", "")
    t = t.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    # 处理 113°、110.5 等
    m = re.search(r"(\d{1,3}(?:\.\d{1,2})?)", t)
    if not m:
        return None
    val = float(m.group(1))
    if val <= 0 or val > 180:
        return None
    return val


def _group_digit_boxes(band_gray: np.ndarray, axis: str = "h") -> list[tuple[int, int, int, int]]:
    """在已展成横向的边框条灰度图中，去长横/竖框线后提取数字块并横向聚成数字串外框。"""
    dark = (band_gray < 165).astype(np.uint8) * 255
    # 去掉贯穿长横线与长竖线（框线、刻度长边）
    hline = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(35, band_gray.shape[1] // 12), 1)))
    vline = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, band_gray.shape[0] // 2))))
    ink = ((dark > 0) & (hline == 0) & (vline == 0)).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    h, w = band_gray.shape
    comps = []
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if bh < 5 or bh > h * 0.75 or bw < 2 or bw > h * 1.6:
            continue
        if area < 8:
            continue
        # 排除贴上下边的边框残留长条
        if bw > 40 and bh <= 4:
            continue
        comps.append((x, y, x + bw, y + bh))
    comps.sort(key=lambda b: b[0])

    # 横向贪心聚类成数字串（间距 < 0.9*字高 且 y 中心接近）
    groups: list[list[tuple[int, int, int, int]]] = []
    for b in comps:
        bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        placed = False
        for g in groups[-4:]:
            gx0 = min(bb[0] for bb in g)
            gx1 = max(bb[2] for bb in g)
            gy0 = min(bb[1] for bb in g)
            gy1 = max(bb[3] for bb in g)
            gcy = (gy0 + gy1) / 2
            gh = gy1 - gy0
            if b[0] - gx1 <= max(9, gh * 0.85) and abs(bcy - gcy) <= max(6, gh * 0.45):
                g.append(b)
                placed = True
                break
        if not placed:
            groups.append([b])

    out = []
    for g in groups:
        x0, y0 = min(bb[0] for bb in g) - 2, min(bb[1] for bb in g) - 3
        x1, y1 = max(bb[2] for bb in g) + 2, max(bb[3] for bb in g) + 3
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 - x0 >= 6 and y1 - y0 >= 7:
            out.append((x0, y0, x1, y1))
    return out


def read_border_numbers(bgr: np.ndarray, inner: tuple[int, int, int, int], engine) -> dict[str, list[tuple[float, float, float, str]]]:
    """读取四条边的度数注记：原方向 2 倍放大条带分块 det + rec，坐标映射回原图。

    返回 top/bottom/left/right 各自 [(pos_along_edge, cross_coord, score, raw_text)]，pos 为 x（上下边）或 y（左右边）。
    """
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = inner
    result: dict[str, list[tuple[float, float, float, str]]] = {"top": [], "bottom": [], "left": [], "right": []}

    # (crop x0, y0, x1, y1) 适度向图内延伸 40px 以覆盖内框附近的注记
    crops = {
        "top": (x0, max(0, y0 - 40), x1, min(h, y0 + 42)),
        "bottom": (x0, max(0, y1 - 42), x1, min(h, y1 + 40)),
        "left": (max(0, x0 - 40), y0, min(w, x0 + 75), y1),
        "right": (max(0, x1 - 75), y0, min(w, x1 + 40), y1),
    }

    for side, (sx0, sy0, sx1, sy1) in crops.items():
        strip = bgr[sy0:sy1, sx0:sx1]
        if strip.size == 0:
            continue
        up = cv2.resize(strip, (strip.shape[1] * 2, strip.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
        dets = engine.det_tiles(up, tile_size=900, overlap=120)
        items = [
            ot.BoxItem(
                poly=p.astype(np.float32), det_score=float(s), text="", rec_score=0.0,
                color="black", orient="h", width_px=float(np.ptp(p[:, 0])), height_px=float(np.ptp(p[:, 1])),
            )
            for p, s in dets
        ]
        engine.recognize_boxes(up, items)
        out = []
        for it in items:
            t = it.text.strip()
            if it.rec_score < 0.42 or len(t) > 6:
                continue
            cx = float(np.mean(it.poly[:, 0])) / 2.0 + sx0
            cy = float(np.mean(it.poly[:, 1])) / 2.0 + sy0
            # 剔除四角交叉串扰
            if side in ("top", "bottom") and not (x0 + 20 <= cx <= x1 - 20):
                continue
            if side in ("left", "right") and not (y0 + 20 <= cy <= y1 - 20):
                continue
            if side in ("top", "bottom"):
                out.append((cx, cy, float(it.rec_score), t))
            else:
                out.append((cy, cx, float(it.rec_score), t))
        result[side] = out
    return result


def _classify_graticule_curves(graticule_lines: list) -> tuple[list, list]:
    """把经纬网折线分为经线（竖向）与纬线（横向）两组。"""
    meridians, parallels = [], []
    for g in graticule_lines:
        arr = np.array(g)
        dx = arr[:, 0].max() - arr[:, 0].min()
        dy = arr[:, 1].max() - arr[:, 1].min()
        if dx == 0 and dy == 0:
            continue
        if dy > dx * 2.5:
            meridians.append(LineString(arr))
        elif dx > dy * 2.5:
            parallels.append(LineString(arr))
    return meridians, parallels


def _value_at_coord(line: LineString, fixed: float, axis: str) -> float | None:
    """求折线与水平/竖直参考线的交点坐标均值。axis='y' 表示给定 y 求 x；axis='x' 表示给定 x 求 y。"""
    ref = LineString([(fixed - 1e5, fixed), (fixed + 1e5, fixed)]) if axis == "y" else LineString([(fixed, fixed - 1e5), (fixed, fixed + 1e5)])
    inter = line.intersection(ref)
    if inter.is_empty:
        return None
    if inter.geom_type == "Point":
        return float(inter.x) if axis == "y" else float(inter.y)
    if inter.geom_type == "MultiPoint":
        vals = [p.x for p in inter.geoms] if axis == "y" else [p.y for p in inter.geoms]
        return float(np.median(vals))
    return None


def _assign_integer_indices(positions: list[float]) -> np.ndarray:
    """把有序的曲线位置映射为连续整数序号 k（容忍漏检曲线留下的空档）。"""
    n = len(positions)
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([0.0])
    diffs = np.diff(positions)
    diffs = diffs[diffs > 1]
    spacing = float(np.median(diffs)) if len(diffs) else 1.0
    k = np.round((np.array(positions) - positions[0]) / spacing)
    # 用线性回归修正斜率再取整，迭代 3 次
    for _ in range(3):
        a, b = np.polyfit(k, np.array(positions), 1)
        k = np.round((np.array(positions) - b) / (a if abs(a) > 1e-6 else spacing))
    return k


def _match_arithmetic_values(curves_sorted_pos: list[float], border_cands: list[tuple[float, float, float]], search_tol: float) -> dict[int, tuple[float, float]]:
    """给有序曲线位置列表匹配边框读数：返回 {curve_idx: (value, score)}（仅直接位置匹配候选，由序列投票统一仲裁）。"""
    matches: dict[int, list[tuple[float, float]]] = {i: [] for i in range(len(curves_sorted_pos))}
    for val, pos, sc in border_cands:
        if not curves_sorted_pos:
            continue
        dists = [abs(pos - cp) for cp in curves_sorted_pos]
        j = int(np.argmin(dists))
        if dists[j] <= search_tol:
            matches[j].append((val, sc))
    return {j: max(vs, key=lambda x: x[1]) for j, vs in matches.items() if vs}


def _vote_step_sequence(curve_k: np.ndarray, matched: dict[int, tuple[float, float]], tol_ratio: float = 0.12, expect_sign: int = 0) -> tuple[dict[int, float], float, float, list[int]]:
    """投票等差序列 val = step*k + inter（expect_sign: +1 要求步长为正，-1 要求步长为负）。

    优先级：内点数量最多 -> 内点覆盖的 k 跨度最大 -> 残差最小。仅返回内点曲线自身的验证值。
    """
    keys = sorted(matched.keys())
    if len(keys) < 3:
        return {}, 0.0, 0.0, []
    proposals = []
    for ii in range(len(keys)):
        i = keys[ii]
        vi, si = matched[i]
        for jj in range(ii + 1, len(keys)):
            j = keys[jj]
            vj, sj = matched[j]
            dk = curve_k[j] - curve_k[i]
            if abs(dk) < 0.5:
                continue
            step = (vj - vi) / dk
            if expect_sign > 0 and step <= 0.2:
                continue
            if expect_sign < 0 and step >= -0.2:
                continue
            if abs(step) > 45.0:
                continue
            proposals.append((step, vi - step * curve_k[i]))

    best = None
    for step, inter in proposals:
        tol = max(0.3, abs(step) * tol_ratio)
        inliers = []
        for k_idx in keys:
            val, _ = matched[k_idx]
            pred = step * curve_k[k_idx] + inter
            if abs(val - pred) <= tol:
                inliers.append(k_idx)
        if len(inliers) < 3:
            continue
        # 用内点最小二乘精修 step 与 inter
        kk = np.array([curve_k[k] for k in inliers])
        vv = np.array([matched[k][0] for k in inliers])
        s_ref, i_ref = np.polyfit(kk, vv, 1)
        inliers2 = [k for k in inliers if abs(matched[k][0] - (s_ref * curve_k[k] + i_ref)) <= tol]
        if len(inliers2) < 3:
            continue
        k_span = max(curve_k[k] for k in inliers2) - min(curve_k[k] for k in inliers2)
        score_sum = sum(min(matched[k][1], 0.98) for k in inliers2)
        key = (len(inliers2), round(k_span, 2), round(score_sum, 3))
        if best is None or key > best[0]:
            best = (key, s_ref, i_ref, inliers2)
    if best is None:
        return {}, 0.0, 0.0, []
    _, s_ref, i_ref, inliers = best
    # 只为验证通过的内点曲线给值（不外推未验证曲线）
    values = {k: float(s_ref * curve_k[k] + i_ref) for k in inliers}
    return values, float(s_ref), float(i_ref), sorted(inliers)


def _fit_border_linear(labels: list[tuple[float, float, float]], expect_sign: int) -> tuple[float, float, list[float]] | None:
    """从单边度数注记 [(pos_px, val_deg, score)] 投票拟合 val = a*pos + b。

    内点判据：由拟合直线反推该注记位置 pred_pos，与实测位置差 < 30px。返回 (a, b, inlier_pos_list)。
    """
    pts = [(p, v, sc) for (p, v, sc) in labels if np.isfinite(p) and np.isfinite(v)]
    if len(pts) < 3:
        return None
    props = []
    for i in range(len(pts)):
        p1, v1, _ = pts[i]
        for j in range(i + 1, len(pts)):
            p2, v2, _ = pts[j]
            dp = p2 - p1
            dv = v2 - v1
            if abs(dp) < 90 or abs(dv) < 0.9:
                continue
            a = dv / dp
            if expect_sign > 0 and a <= 0.0005:
                continue
            if expect_sign < 0 and a >= -0.0005:
                continue
            # 经度 1° 对应像素合理范围 60~900px；纬度 1° 对应 40~1200px
            px_per_deg = abs(1.0 / a)
            if px_per_deg < 35 or px_per_deg > 1600:
                continue
            b = v1 - a * p1
            props.append((a, b))
    best = None
    for a, b in props:
        inl = []
        for p, v, sc in pts:
            pred_p = (v - b) / a
            if abs(pred_p - p) <= 32.0:
                inl.append((p, v, sc))
        if len(inl) < 3:
            continue
        pa = np.array([q[0] for q in inl])
        va = np.array([q[1] for q in inl])
        a2, b2 = np.polyfit(pa, va, 1)
        inl2 = [q for q in inl if abs((q[1] - (a2 * q[0] + b2)) / a2) <= 30.0]
        if len(inl2) < 3:
            continue
        p_span = max(q[0] for q in inl2) - min(q[0] for q in inl2)
        sc_sum = sum(q[2] for q in inl2)
        key = (len(inl2), round(p_span, 1), round(sc_sum, 2))
        if best is None or key > best[0]:
            best = (key, float(a2), float(b2), [q[0] for q in inl2])
    if best is None:
        return None
    return best[1], best[2], best[3]


def _snap_step(deg_per_px: float, median_curve_spacing_px: float) -> float:
    raw = abs(deg_per_px) * median_curve_spacing_px
    # 吸附到常见的经纬网格间隔（0.5 的倍数，最小 0.5）
    if raw <= 0:
        return 1.0
    snapped = round(raw * 2.0) / 2.0
    return max(0.5, snapped)



def _grid_step_from_values(vals: list[float]) -> float:
    """由边框内点度数估计网格步长（各值两两差的近似最大公约数）。"""
    svals = sorted({round(float(v), 3) for v in vals})
    if len(svals) < 2:
        return 1.0
    diffs = sorted({round(svals[i + 1] - svals[i], 2) for i in range(len(svals) - 1) if svals[i + 1] - svals[i] >= 0.4})
    if not diffs:
        return 1.0
    g = int(round(diffs[0] * 100))
    for d in diffs[1:]:
        g = math.gcd(g, int(round(d * 100)))
    step = g / 100.0 if g >= 20 else min(diffs)
    return float(step if step >= 0.25 else 1.0)


def _fit_border_inliers(labels: list[tuple[float, float, float]], expect_sign: int, tol_px: float = 26.0) -> list[tuple[float, float, float]]:
    """在网格序号 k 域做 RANSAC 拟合 pos = poly(k)，筛出构成规则序列的边框读数 [(pos, val, sc)]。

    - 序号 k 允许整数跳跃（部分注记漏读不影响拟合）；
    - 支持线性初筛与二次精修（圆锥投影沿直边框的间距随纬度/经度缓变）；
    - 每个 k 只保留一个残差最小的位置候选，避免同值不同位置的噪声标签互相干扰。
    """
    pts = [(float(p), float(v), float(sc)) for p, v, sc in labels if np.isfinite(p) and np.isfinite(v)]
    if len(pts) < 3:
        return []
    step = _grid_step_from_values([v for _, v, _ in pts])
    kps = []
    for p, v, sc in pts:
        kk = v / step
        if abs(kk - round(kk)) <= 0.08:
            kps.append((int(round(kk)), p, v, sc))
    if len(kps) < 3:
        return []

    n = len(kps)
    props = []
    for i in range(n):
        for j in range(i + 1, n):
            k1, p1, _, _ = kps[i]
            k2, p2, _, _ = kps[j]
            if k1 == k2:
                continue
            dk, dp = k2 - k1, p2 - p1
            if abs(dp) < 40:
                continue
            slope = dp / dk
            if expect_sign > 0 and slope <= 0:
                continue
            if expect_sign < 0 and slope >= 0:
                continue
            if abs(slope) < 12 or abs(slope) > 2200:
                continue
            props.append((1, slope, p1 - slope * k1))
    for i in range(n):
        for j in range(i + 1, n):
            for m in range(j + 1, n):
                k1, p1, _, _ = kps[i]
                k2, p2, _, _ = kps[j]
                k3, p3, _, _ = kps[m]
                if len({k1, k2, k3}) < 3:
                    continue
                coef = np.polyfit([k1, k2, k3], [p1, p2, p3], 2)
                kk = np.linspace(min(k1, k2, k3), max(k1, k2, k3), 15)
                dk = np.diff(np.polyval(coef, kk))
                if expect_sign > 0 and np.min(dk) <= 0:
                    continue
                if expect_sign < 0 and np.max(dk) >= 0:
                    continue
                props.append((2, coef))

    best = None
    for pr in props:
        if pr[0] == 1:
            _, a, b = pr
            inl_idx = [i for i, (k, p, _, _) in enumerate(kps) if abs(p - (a * k + b)) <= max(tol_px, 42.0)]
        else:
            coef = pr[1]
            inl_idx = [i for i, (k, p, _, _) in enumerate(kps) if abs(np.polyval(coef, k) - p) <= tol_px * 1.5]
        if len(inl_idx) < 3:
            continue
        poly = None
        ok_iter = True
        for it in range(3):
            # 每个 k 先保留离当前预测最近的位置，保证 x 不重复
            by_k0: dict[int, tuple[float, int]] = {}
            for i in inl_idx:
                k, p, _, _ = kps[i]
                r = abs(p - (float(poly(k)) if poly is not None else p))
                if k not in by_k0 or r < by_k0[k][0]:
                    by_k0[k] = (r, i)
            inl_idx = [v[1] for v in by_k0.values()]
            if len(inl_idx) < 3:
                ok_iter = False
                break
            deg = 2 if (len(inl_idx) >= 4 and it >= 1) else 1
            poly = np.poly1d(np.polyfit([kps[i][0] for i in inl_idx], [kps[i][1] for i in inl_idx], deg))
            if it < 2:
                inl_idx = [i for i, (k, p, _, _) in enumerate(kps) if abs(float(poly(k)) - p) <= tol_px]
        if not ok_iter or poly is None:
            continue
        by_k: dict[int, tuple[float, float, float, float]] = {}
        for i in inl_idx:
            k, p, v, sc = kps[i]
            r = abs(float(poly(k)) - p)
            if k not in by_k or r < by_k[k][0]:
                by_k[k] = (r, p, v, sc)
        inl_items = sorted([(v[1], v[2], v[3]) for v in by_k.values()], key=lambda q: q[0])
        if len(inl_items) < 3:
            continue
        ks_i = sorted(by_k.keys())
        rms = float(np.sqrt(np.mean([by_k[k][0] ** 2 for k in ks_i])))
        span_k = max(ks_i) - min(ks_i)
        key = (len(inl_items), -round(rms, 2), round(span_k, 1))
        if best is None or key > best[0]:
            best = (key, inl_items)
    return best[1] if best else []


def _fit_meridian_candidate(line: LineString, inner: tuple[int, int, int, int]) -> dict | None:
    """经线在圆锥投影中为直线：对内框内观测点拟合 x = a*y + b 并延拓到全内框高度。"""
    x0, y0, x1, y1 = inner
    arr = np.array(line.coords, dtype=float)
    if len(arr) < 8:
        return None
    arr = arr[(arr[:, 1] >= y0 + 8) & (arr[:, 1] <= y1 - 8) & (arr[:, 0] >= x0 + 3) & (arr[:, 0] <= x1 - 3)]
    if len(arr) < 8:
        return None
    arr = arr[np.argsort(arr[:, 1])]
    span = float(arr[:, 1].max() - arr[:, 1].min())
    if span < (y1 - y0) * 0.22:
        return None
    coef = np.polyfit(arr[:, 1], arr[:, 0], 1)
    rms = float(np.sqrt(np.mean((arr[:, 0] - np.polyval(coef, arr[:, 1])) ** 2)))
    if rms > 9.0 or abs(coef[0]) > 0.35:
        return None
    ys = np.linspace(y0 + 8, y1 - 8, 60)
    xs = np.polyval(coef, ys)
    good = (xs >= x0 + 3) & (xs <= x1 - 3)
    if good.sum() < 40:
        return None
    return {
        "line": LineString(np.column_stack([xs[good], ys[good]])),
        "coef": coef, "span": span, "rms": rms,
        "obs_lo": float(arr[:, 1].min()), "obs_hi": float(arr[:, 1].max()),
        "top_x": float(np.polyval(coef, y0 + 6)), "bot_x": float(np.polyval(coef, y1 - 6)),
    }


def _match_meridians_neatline(mdata: list[dict], inner: tuple, lt_inl: list, lb_inl: list, max_gap_frac: float = 0.12) -> dict[float, dict]:
    """把延拓经线在顶/底内框基准线上的位置与边框内点标签一对一匹配。"""
    x0, y0, x1, y1 = inner
    span_lim = (y1 - y0) * max_gap_frac
    sp_t = float(np.median(np.diff([p for p, _, _ in sorted(lt_inl)]))) if len(lt_inl) > 1 else 250.0
    sp_b = float(np.median(np.diff([p for p, _, _ in sorted(lb_inl)]))) if len(lb_inl) > 1 else sp_t
    tol_t, tol_b = max(20.0, min(sp_t * 0.11, 34.0)), max(20.0, min(sp_b * 0.11, 34.0))
    out = {}
    for d in mdata:
        votes = []
        if lt_inl and (d["obs_lo"] - y0) <= span_lim:
            best = min(lt_inl, key=lambda q: abs(q[0] - d["top_x"]))
            if abs(best[0] - d["top_x"]) <= tol_t:
                votes.append((abs(best[0] - d["top_x"]), best[1]))
        if lb_inl and (y1 - d["obs_hi"]) <= span_lim:
            best = min(lb_inl, key=lambda q: abs(q[0] - d["bot_x"]))
            if abs(best[0] - d["bot_x"]) <= tol_b:
                votes.append((abs(best[0] - d["bot_x"]), best[1]))
        vals = {v[1] for v in votes}
        if len(vals) == 1 and votes:
            val = votes[0][1]
            dist = min(v[0] for v in votes)
            sc = (round(d["span"], 1) - dist * 5.0, -round(d["rms"], 2))
            if val not in out or sc > out[val][0]:
                out[val] = (sc, d)
    return {v: d for v, (_, d) in out.items()}


def _estimate_meridian_apex(lon_curves: dict, inner: tuple) -> tuple[float, float] | None:
    """由已验证经线 x = a*y + b 最小二乘求共同极点 (x_a, y_a)（投影子午线汇聚点）。"""
    if len(lon_curves) < 3:
        return None
    coefs = np.array([d["coef"] for d in lon_curves.values()])
    if np.ptp(coefs[:, 0]) < 0.015:
        return None
    A = np.column_stack([np.ones(len(coefs)), -coefs[:, 0]])
    sol, *_ = np.linalg.lstsq(A, coefs[:, 1], rcond=None)
    ax, ay = float(sol[0]), float(sol[1])
    x0, y0, x1, y1 = inner
    # 极点应位于图幅上方远处（北半球地图经线向北汇聚）
    if not (-60 * (y1 - y0) < ay < y0 - 0.4 * (y1 - y0)):
        return None
    if not (x0 - (x1 - x0) < ax < x1 + (x1 - x0)):
        return None
    return ax, ay


def _ray_coverage(a: float, b: float, inner: tuple, cyan: np.ndarray) -> float:
    """直线 x = a*y + b 在内框高度方向的 40 个分带内出现青色像素的比例。"""
    x0, y0, x1, y1 = inner
    bins = np.linspace(y0 + 30, y1 - 30, 41)
    hits, valid = 0, 0
    for ya, yb in zip(bins[:-1], bins[1:]):
        xmid = a * ((ya + yb) / 2) + b
        if xmid < x0 + 6 or xmid > x1 - 6:
            continue
        valid += 1
        lo, hi = max(0, int(xmid - 4)), min(cyan.shape[1], int(xmid) + 5)
        ya_i, yb_i = int(ya), max(int(ya) + 1, int(yb))
        if cyan[ya_i:yb_i, lo:hi].any():
            hits += 1
    return (hits / valid) if valid > 0 else 0.0


def _fit_ray_from_apex(apex: tuple[float, float], p_end: float, inner: tuple, cyan: np.ndarray, box_mask: np.ndarray | None, at_top: bool):
    """从极点过边框度数标签位置引射线，在 ±16px 走廊内吸附青色像素拟合真实经线并校验覆盖率。"""
    x0, y0, x1, y1 = inner
    ax, ay = apex
    ye = (y0 + 6) if at_top else (y1 - 6)
    a = (p_end - ax) / (ye - ay)
    b = p_end - a * ye
    pts = []
    for y in np.arange(y0 + 40, y1 - 39, 6):
        xc = a * y + b
        lo_c = max(int(x0) + 10, int(round(xc - 16)))
        hi_c = min(int(x1) - 10, int(round(xc + 16)))
        if hi_c <= lo_c:
            continue
        yi = int(y)
        row = cyan[yi, lo_c:hi_c + 1] > 0
        if box_mask is not None:
            row &= box_mask[yi, lo_c:hi_c + 1] == 0
        idx = np.where(row)[0] + lo_c
        if len(idx) == 0:
            continue
        groups = np.split(idx, np.where(np.diff(idx) > 2)[0] + 1)
        best_g = min(groups, key=lambda g: abs(g.mean() - xc))
        if abs(best_g.mean() - xc) < 12.8:
            pts.append((yi, float(best_g.mean())))
    if len(pts) < 35:
        return None
    ys_a = np.array([p[0] for p in pts])
    xs_a = np.array([p[1] for p in pts])
    keep = np.ones(len(pts), dtype=bool)
    c = None
    for _ in range(3):
        if keep.sum() < 25:
            return None
        c = np.polyfit(ys_a[keep], xs_a[keep], 1)
        keep = np.abs(xs_a - np.polyval(c, ys_a)) < 4.0
    if c is None:
        return None
    a2, b2 = float(c[0]), float(c[1])
    cov = _ray_coverage(a2, b2, inner, cyan)
    if abs(a2 * ye + b2 - p_end) > 42.0 or cov < 0.55:
        # 回退到标签与极点确定的初始射线（需自身青色覆盖率足够高）
        a0 = (p_end - ax) / (ye - ay)
        b0 = p_end - a0 * ye
        if _ray_coverage(a0, b0, inner, cyan) < 0.85:
            return None
        a2, b2 = a0, b0
    yy = np.linspace(y0 + 8, y1 - 8, 50)
    xx = a2 * yy + b2
    good = (xx >= x0 + 4) & (xx <= x1 - 4)
    if good.sum() < 30:
        return None
    return {"line": LineString(np.column_stack([xx[good], yy[good]])), "span": float(np.ptp(yy[good]))}


def _find_parallel_arc(yl: float, yr: float, inner: tuple, cyan: np.ndarray, box_mask: np.ndarray | None, dist_to_cyan: np.ndarray):
    """给定左右内框交点纬度位置 yl、yr，搜索二次弧中点垂距 s 使青色像素覆盖率最高。

    圆锥投影纬线为圆弧，二次曲线 y(t) = yl + (yr-yl)*t + s*t*(1-t) 在大跨度下已能极佳逼近圆弧。
    """
    x0, y0, x1, y1 = inner
    h = y1 - y0
    xl, xr = x0 + 6, x1 - 6
    W = xr - xl
    ts = np.linspace(0.04, 0.96, 64)
    s_values = np.arange(-0.15 * h, 0.98 * h, max(6.0, h * 0.004))
    best = None
    for s in s_values:
        xs = xl + W * ts
        ys = yl + (yr - yl) * ts + s * ts * (1 - ts)
        valid = (ys >= y0 + 12) & (ys <= y1 - 12) & (ys > 1) & (ys < cyan.shape[0] - 1) & (xs > 1) & (xs < cyan.shape[1] - 1)
        if valid.sum() < 35:
            continue
        yi = np.round(ys[valid]).astype(int)
        xi = np.round(xs[valid]).astype(int)
        d = dist_to_cyan[yi, xi]
        if box_mask is not None:
            keep = box_mask[yi, xi] == 0
            if keep.sum() < 35:
                continue
            d = d[keep]
        cov = float((d <= 3.2).mean())
        score = cov - abs(s) * 0.00002
        if best is None or score > best[0]:
            best = (score, cov, float(s))
    if best is None or best[1] < 0.55:
        return None, (best[1] if best else 0.0)
    s = best[2]
    xs = np.linspace(x0 + 8, x1 - 8, 80)
    t = (xs - xl) / W
    ys = yl + (yr - yl) * t + s * t * (1 - t)
    good = (ys >= y0 + 4) & (ys <= y1 - 4)
    if good.sum() < 40:
        return None, best[1]
    return {"line": LineString(np.column_stack([xs[good], ys[good]])), "span": float(np.ptp(xs[good])), "s": s}, best[1]


def _poly_design(pts: np.ndarray, params: tuple) -> np.ndarray:
    xc, yc, xs, ys, deg = params
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    u = (p[:, 0] - xc) / xs
    v = (p[:, 1] - yc) / ys
    cols = []
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            cols.append((u ** i) * (v ** j))
    return np.column_stack(cols)


def _fit_poly_scalar(pts, vals, inner, weights, deg: int = 2):
    x0, y0, x1, y1 = inner
    params = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, (x1 - x0) / 2.0, (y1 - y0) / 2.0, deg)
    A = _poly_design(np.asarray(pts, float), params)
    w = np.asarray(weights, float)
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(A * sw[:, None], np.asarray(vals, float) * sw, rcond=None)
    return {"coef": coef.tolist(), "params": list(params)}


def _eval_poly_scalar(model: dict, x, y) -> np.ndarray:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    sh = xa.shape
    pts = np.stack([xa.ravel(), ya.ravel()], axis=-1)
    out = _poly_design(pts, tuple(model["params"])) @ np.asarray(model["coef"], dtype=np.float64)
    return out.reshape(sh)


def _border_pos_residuals(inl: list, model: dict, inner: tuple, side: str) -> list[float]:
    x0, y0, x1, y1 = inner
    res = []
    for p, v, _ in inl:
        if side in ("top", "bottom"):
            yr = (y0 + 6.0) if side == "top" else (y1 - 6.0)
            xs = np.linspace(x0, x1, 3000)
            pred = _eval_poly_scalar(model, xs, np.full_like(xs, yr))
            pos_hat = xs[int(np.argmin(np.abs(pred - v)))]
        else:
            xr = (x0 + 6.0) if side == "left" else (x1 - 6.0)
            ys = np.linspace(y0, y1, 3000)
            pred = _eval_poly_scalar(model, np.full_like(ys, xr), ys)
            pos_hat = ys[int(np.argmin(np.abs(pred - v)))]
        res.append(round(float(pos_hat - p), 2))
    return res


def _border_only_meridians(lt_inl: list, lb_inl: list, inner: tuple) -> dict[float, dict]:
    """关闭经纬网时的降级经线：仅由顶/底边框度数内点连接（或按共同度数收敛斜率外推）生成直线经线。

    这些线不是被验证的网格曲线，仅用于给二次多项式标量场提供最低限度的经度约束；
    弧度/经线收敛主要由高权重的边框内点决定。
    """
    x0, y0, x1, y1 = [float(v) for v in inner]
    ya, yb = y0 + 6.0, y1 - 6.0
    top = {v: p for p, v, _ in lt_inl}
    bot = {v: p for p, v, _ in lb_inl}
    common = sorted(set(top) & set(bot))
    slopes = [(bot[v] - top[v]) / (yb - ya) for v in common]
    slope = float(np.median(slopes)) if slopes else 0.0
    out: dict[float, dict] = {}
    for v in sorted(set(top) | set(bot)):
        if v in top and v in bot:
            pa, pb = top[v], bot[v]
        elif v in top:
            pa, pb = top[v], top[v] + slope * (yb - ya)
        else:
            pb, pa = bot[v], bot[v] - slope * (yb - ya)
        a = (pb - pa) / (yb - ya)
        ys = np.linspace(ya, yb, 25)
        xs = pa + a * (ys - ya)
        out[v] = {
            "line": LineString(np.column_stack([xs, ys])),
            "coef": np.array([a, pa - a * ya]),
            "span": float(yb - ya), "rms": 0.0,
            "obs_lo": ya, "obs_hi": yb,
            "top_x": float(pa), "bot_x": float(pb),
        }
    return out


def _border_only_parallels(ll_inl: list, lr_inl: list, inner: tuple) -> dict[float, dict]:
    """关闭经纬网时的降级纬线：仅由左/右边框度数内点连接（或按共同度数收敛斜率外推）生成直线纬线。

    与 _border_only_meridians 对称，不依赖青色像素覆盖率搜索；这些线不是被验证的网格曲线，
    仅用于给二次多项式标量场提供最低限度的纬度约束，弧度主要由高权重边框内点决定。
    """
    x0, y0, x1, y1 = [float(v) for v in inner]
    xa, xb = x0 + 6.0, x1 - 6.0
    left = {v: p for p, v, _ in ll_inl}
    right = {v: p for p, v, _ in lr_inl}
    common = sorted(set(left) & set(right))
    slopes = [(right[v] - left[v]) / (xb - xa) for v in common]
    slope = float(np.median(slopes)) if slopes else 0.0
    out: dict[float, dict] = {}
    for v in sorted(set(left) | set(right)):
        if v in left and v in right:
            pa, pb = left[v], right[v]
        elif v in left:
            pa, pb = left[v], left[v] + slope * (xb - xa)
        else:
            pb, pa = right[v], right[v] - slope * (xb - xa)
        a = (pb - pa) / (xb - xa)
        xs = np.linspace(xa, xb, 25)
        ys = pa + a * (xs - xa)
        out[v] = {
            "line": LineString(np.column_stack([xs, ys])),
            "coef": np.array([a, pa - a * xa]),
            "span": float(xb - xa), "rms": 0.0,
            "obs_lo": xa, "obs_hi": xb,
            "left_y": float(pa), "right_y": float(pb),
        }
    return out


def build_georeferencing(
    bgr: np.ndarray,
    inner: tuple[int, int, int, int],
    graticule_lines: list,
    engine,
    border_cache: dict | None = None,
    box_mask: np.ndarray | None = None,
    border_weight: float = 100.0,
    gate: dict | None = None,
    tiers=None,
    cyan_cfg: dict | None = None,
    allow_border_only: bool = False,
) -> dict[str, Any]:
    """基于四边度数内点 + 极点射线经线 + 圆弧垂距搜索纬线的二次多项式标量场配准。

    cyan_cfg 为 profiles.yaml 的 river_cyan 分支，须与经纬网检测（graticule.detect_graticule_lines）
    和阶段 2 线条提取使用同一份配置，否则阶段 3 的精验网格会用另一套阈值“回流”。

    allow_border_only=True（features.graticule=false 时传入）用于降级：不依赖经纬网曲线，
    仅以四边框度数内点构造直线经线与纬线参与二次多项式拟合，并强制质量不高于 fair 且标注降级原因。
    """
    import graticule as grd

    x0, y0, x1, y1 = [float(v) for v in inner]
    border_nums = border_cache if border_cache is not None else read_border_numbers(bgr, inner, engine)
    meridians, _ = _classify_graticule_curves(graticule_lines)

    def to_border_cands(side_key: str, vmin: float, vmax: float):
        out = []
        for pos, cross, sc, txt in border_nums[side_key]:
            v = _parse_degrees(txt)
            if v is not None and vmin <= v <= vmax:
                out.append((pos, v, sc))
        return out

    # 纬度下限 18 用于排除外框内侧同时印制的格网序号（1~13）
    lt_inl = _fit_border_inliers(to_border_cands("top", 50, 170), 1)
    lb_inl = _fit_border_inliers(to_border_cands("bottom", 50, 170), 1)
    ll_inl = _fit_border_inliers(to_border_cands("left", 18, 56), -1)
    lr_inl = _fit_border_inliers(to_border_cands("right", 18, 56), -1)

    stats: dict[str, Any] = {
        "method": "border_poly2_v4",
        "ok": False,
        "quality": "fail",
        "qualityLabel": GEOREF_QUALITY_LABELS["fail"],
    }
    if not (len(lt_inl) >= 3 and len(lb_inl) >= 2 and len(ll_inl) >= 2 and len(lr_inl) >= 2):
        stats["failReason"] = f"边框内点不足: lt={len(lt_inl)} lb={len(lb_inl)} ll={len(ll_inl)} lr={len(lr_inl)}"
        return {"ok": False, "stats": stats}

    # 1. 经线：已追踪直线匹配 + 极点射线走廊补全边框有注记的经线
    mdata = [d for m in meridians for d in [_fit_meridian_candidate(m, inner)] if d is not None]
    lon_curves = _match_meridians_neatline(mdata, inner, lt_inl, lb_inl)
    border_only = False
    if allow_border_only and len(lon_curves) < 3:
        # 关闭经纬网时的降级：没有已验证网格曲线，仅由边框读数构造直线经线参与拟合
        lon_curves = _border_only_meridians(lt_inl, lb_inl, inner)
        border_only = True
        stats["method"] = "border_poly2_v4_border_only"
        stats["graticuleDisabled"] = True
    cyan = grd.cyan_teal_mask(bgr, cyan_cfg)
    # 附图/图例框区域在射线吸附和圆弧覆盖率计算中作为遮挡扣除，不计入分母
    if box_mask is None:
        box_mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
    apex = None if border_only else _estimate_meridian_apex(lon_curves, inner)
    ray_added = []
    if apex is not None:
        for p_t, val, _ in lt_inl:
            if val in lon_curves:
                continue
            d = _fit_ray_from_apex(apex, p_t, inner, cyan, box_mask, at_top=True)
            if d is not None:
                lon_curves[val] = d
                ray_added.append(val)
        for p_b, val, _ in lb_inl:
            if val in lon_curves:
                continue
            d = _fit_ray_from_apex(apex, p_b, inner, cyan, box_mask, at_top=False)
            if d is not None:
                lon_curves[val] = d
                ray_added.append(val)

    # 2. 纬线：border_only 时纯由左右边框读数构造直线；正常模式则搜索圆弧垂距使青色覆盖率最高
    lat_curves = {}
    arc_cov = {}
    if border_only:
        lat_curves = _border_only_parallels(ll_inl, lr_inl, inner)
    else:
        dist_to_cyan = cv2.distanceTransform((1 - (cyan > 0).astype(np.uint8)).astype(np.uint8), cv2.DIST_L2, 3)
        all_lats = sorted({v for _, v, _ in ll_inl + lr_inl}, reverse=True)
        for lv in all_lats:
            l_pts = [p for p, v, _ in ll_inl if abs(v - lv) < 1e-3]
            r_pts = [p for p, v, _ in lr_inl if abs(v - lv) < 1e-3]
            yl = l_pts[0] if l_pts else float(np.polyval(np.polyfit([v for _, v, _ in ll_inl], [p for p, _, _ in ll_inl], 1), lv))
            yr = r_pts[0] if r_pts else float(np.polyval(np.polyfit([v for _, v, _ in lr_inl], [p for p, _, _ in lr_inl], 1), lv))
            if not (y0 - 0.05 * (y1 - y0) <= yl <= y1 + 0.05 * (y1 - y0) and y0 - 0.05 * (y1 - y0) <= yr <= y1 + 0.05 * (y1 - y0)):
                continue
            d, cov = _find_parallel_arc(yl, yr, inner, cyan, box_mask, dist_to_cyan)
            arc_cov[lv] = round(cov, 3)
            if d is not None:
                lat_curves[lv] = d

    # 3. 二次多项式标量场拟合（边框点高权重 + 网格曲线采样点低权重），剔除个别离群边框点后精修
    def build_models(lt_use, lb_use, ll_use, lr_use):
        lp, lv, lw = [], [], []
        for p, v, _ in lt_use:
            lp.append((p, y0 + 6.0)); lv.append(v); lw.append(border_weight)
        for p, v, _ in lb_use:
            lp.append((p, y1 - 6.0)); lv.append(v); lw.append(border_weight)
        for v, d in lon_curves.items():
            arr = np.array(d["line"].coords)
            for x, y in arr[::5]:
                lp.append((x, y)); lv.append(v); lw.append(1.0)
        tp, tv, tw = [], [], []
        for p, v, _ in ll_use:
            tp.append((x0 + 6.0, p)); tv.append(v); tw.append(border_weight)
        for p, v, _ in lr_use:
            tp.append((x1 - 6.0, p)); tv.append(v); tw.append(border_weight)
        for v, d in lat_curves.items():
            arr = np.array(d["line"].coords)
            for x, y in arr[::5]:
                tp.append((x, y)); tv.append(v); tw.append(1.0)
        return _fit_poly_scalar(lp, lv, inner, lw, deg=2), _fit_poly_scalar(tp, tv, inner, tw, deg=2)

    m_lon, m_lat = build_models(lt_inl, lb_inl, ll_inl, lr_inl)

    # 单调性（投影无折叠）检查
    gx, gy = np.meshgrid(np.linspace(x0 + 4, x1 - 4, 45), np.linspace(y0 + 4, y1 - 4, 45))
    mono_lon = bool(np.all(np.diff(_eval_poly_scalar(m_lon, gx, gy), axis=1) > 0))
    mono_lat = bool(np.all(np.diff(_eval_poly_scalar(m_lat, gx, gy), axis=0) < 0))

    res_t = _border_pos_residuals(lt_inl, m_lon, inner, "top")
    res_b = _border_pos_residuals(lb_inl, m_lon, inner, "bottom")
    res_l = _border_pos_residuals(ll_inl, m_lat, inner, "left")
    res_r = _border_pos_residuals(lr_inl, m_lat, inner, "right")
    all_res = [abs(r) for r in (res_t + res_b + res_l + res_r)]
    max_abs = max(all_res) if all_res else 999.0
    med_abs = float(np.median(all_res)) if all_res else 999.0

    # 整图四角经纬度范围
    corners = []
    for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        corners.append((float(_eval_poly_scalar(m_lon, px, py)), float(_eval_poly_scalar(m_lat, px, py))))
    lons = [c[0] for c in corners]
    lats = [c[1] for c in corners]

    stats.update({
        "meridiansDetected": len(meridians),
        "verifiedMeridians": len(lon_curves), "verifiedParallels": len(lat_curves),
        "rayAddedLonValues": sorted(ray_added),
        "lonStep": _grid_step_from_values([v for _, v, _ in lt_inl + lb_inl]),
        "latStep": _grid_step_from_values([v for _, v, _ in ll_inl + lr_inl]),
        "lonValues": sorted(lon_curves.keys()),
        "latValues": sorted(lat_curves.keys(), reverse=True),
        "latArcCoverage": arc_cov,
        "monotonic": bool(mono_lon and mono_lat),
        "borderPosResidualPx": {
            "top": res_t, "bottom": res_b, "left": res_l, "right": res_r,
            "medianAbs": round(med_abs, 2), "maxAbs": round(max_abs, 2),
        },
        "lonRange": [round(min(lons), 2), round(max(lons), 2)],
        "latRange": [round(min(lats), 2), round(max(lats), 2)],
        "borderNumbers": {k: [(round(a, 1), round(b, 1), round(sc, 2), t) for a, b, sc, t in v] for k, v in border_nums.items()},
    })
    if border_only:
        # 降级经/纬线来自边框读数而非验证过的网格曲线，不计入「验证经线/纬线」
        stats["borderOnlyMeridians"] = stats["verifiedMeridians"]
        stats["borderOnlyParallels"] = stats["verifiedParallels"]
        stats["borderOnlyLonValues"] = stats["lonValues"]
        stats["borderOnlyLatValues"] = stats["latValues"]
        stats["verifiedMeridians"] = 0
        stats["verifiedParallels"] = 0
        stats["lonValues"] = []
        stats["latValues"] = []
        stats["latArcCoverage"] = {}
    g = {**GEOREF_GATE, **(gate or {})}
    gate_ok = bool(
        mono_lon and mono_lat
        and len(lon_curves) >= 3 and len(lat_curves) >= 2
        and med_abs < g["medianAbsMax"] and max_abs < g["maxAbsMax"]
        and stats["lonRange"][1] - stats["lonRange"][0] >= 1.5
        and stats["latRange"][1] - stats["latRange"][0] >= 1.0
    )
    stats["ok"] = gate_ok
    stats["quality"] = _georef_quality(med_abs, max_abs, gate_ok, tiers)
    stats["qualityLabel"] = GEOREF_QUALITY_LABELS[stats["quality"]]
    if border_only and gate_ok:
        # 无经纬网交叉验证，仅符合边框残差门禁，质量不高于 fair 并如实标注
        stats["quality"] = "fair"
        stats["qualityLabel"] = "仅边框读数降级配准（未启用经纬网，需复核）"
    if not stats["ok"]:
        stats["failReason"] = (
            f"校验未通过: mono=({mono_lon},{mono_lat}) mer={len(lon_curves)} par={len(lat_curves)} "
            f"medResPx={stats['borderPosResidualPx']['medianAbs']} maxResPx={stats['borderPosResidualPx']['maxAbs']}"
        )
        return {"ok": False, "stats": stats}

    mer_out = [(v, lon_curves[v]["line"]) for v in sorted(lon_curves.keys())]
    par_out = [(v, lat_curves[v]["line"]) for v in sorted(lat_curves.keys(), reverse=True)]
    return {
        "ok": True, "m_lon": m_lon, "m_lat": m_lat, "stats": stats,
        "graticule_lon_lines": mer_out, "graticule_lat_lines": par_out,
    }


def pixel_transform_fn(georef: dict[str, Any]):
    """返回 shapely transform 回调：(x, y) 数组 -> (lon, lat) 数组。"""
    if "m_lon" in georef:
        m_lon, m_lat = georef["m_lon"], georef["m_lat"]

        def fn(x, y, z=None):
            xa = np.asarray(x, dtype=np.float64)
            ya = np.asarray(y, dtype=np.float64)
            sh = xa.shape
            pts = np.stack([xa.ravel(), ya.ravel()], axis=-1)
            lon = _eval_poly_scalar(m_lon, pts[:, 0], pts[:, 1]).reshape(sh)
            lat = _eval_poly_scalar(m_lat, pts[:, 0], pts[:, 1]).reshape(sh)
            return lon, lat

        return fn

    rbf = georef["rbf"]
    scale_xy = georef.get("scale_xy", 1000.0)

    def fn(x, y, z=None):
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        orig_shape = xa.shape
        pts = np.stack([xa.ravel() / scale_xy, ya.ravel() / scale_xy], axis=-1)
        out = rbf(pts)
        return out[:, 0].reshape(orig_shape), out[:, 1].reshape(orig_shape)

    return fn


def graticule_to_geojson_features(georef: dict[str, Any], fn) -> list[dict]:
    feats = []
    for lon_val, ls in georef.get("graticule_lon_lines", []):
        lon, lat = fn([p[0] for p in ls.coords], [p[1] for p in ls.coords])
        coords = [[float(a), float(b)] for a, b in zip(lon, lat)]
        feats.append({"type": "Feature", "properties": {"kind": "meridian", "value": round(lon_val, 3)}, "geometry": {"type": "LineString", "coordinates": coords}})
    for lat_val, ls in georef.get("graticule_lat_lines", []):
        lon, lat = fn([p[0] for p in ls.coords], [p[1] for p in ls.coords])
        coords = [[float(a), float(b)] for a, b in zip(lon, lat)]
        feats.append({"type": "Feature", "properties": {"kind": "parallel", "value": round(lat_val, 3)}, "geometry": {"type": "LineString", "coordinates": coords}})
    return feats
