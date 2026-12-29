#!/usr/bin/env python3
"""经纬网检测与窄走廊擦除（v3）：Hough 长直线段 + 质心精化 + 直线覆盖率/最大缺口校验。

只擦除理想直线 2.5px 邻域内的青色像素，不膨胀掩膜，避免误吞交叉河流与平行水系。
保留精化后的网格直线参数供后续配准（georef）匹配边框度数使用。
"""
from __future__ import annotations

import math
import cv2
import numpy as np


def cyan_teal_mask(bgr: np.ndarray) -> np.ndarray:
    """青色河道/水系掩膜：排除浅蓝色海域底色（海水 S 约 45~57、L 约 226~240，河道笔画 S 更高或更暗）。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_, s = hsv[:, :, 0], hsv[:, :, 1]
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    b, g, r = [bgr[:, :, i].astype(np.float32) for i in range(3)]
    m = (h_ >= 58) & (h_ <= 104) & (g - r > 18) & (b - r > 14) & ((s > 62) | (L < 212))
    return m.astype(np.uint8)


def _measure_line(cyan: np.ndarray, x1: float, y1: float, x2: float, y2: float, half_w: int = 1) -> tuple[float, int]:
    h, w = cyan.shape
    L = float(math.hypot(x2 - x1, y2 - y1))
    if L < 10:
        return 0.0, 10**9
    n = max(16, int(L))
    xs = np.round(np.linspace(x1, x2, n)).astype(int)
    ys = np.round(np.linspace(y1, y2, n)).astype(int)
    ok = np.zeros(n, dtype=bool)
    for dx in range(-half_w, half_w + 1):
        for dy in range(-half_w, half_w + 1):
            xx = np.clip(xs + dx, 0, w - 1)
            yy = np.clip(ys + dy, 0, h - 1)
            ok |= cyan[yy, xx] > 0
    max_gap = 0
    cur = 0
    for v in (~ok).tolist():
        if v:
            cur += 1
            if cur > max_gap:
                max_gap = cur
        else:
            cur = 0
    return float(ok.mean()), int(max_gap)


def _refine_line_centroid(cyan: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    """沿线每隔若干像素，在法向 ±5px 内寻找青色像素质心并拟合直线，降低 Hough 偏移。"""
    h, w = cyan.shape
    L = math.hypot(x2 - x1, y2 - y1)
    nx, ny = -(y2 - y1) / L, (x2 - x1) / L
    ts = np.linspace(0.02, 0.98, max(40, int(L / 10)))
    offsets, ts_used = [], []
    for t in ts:
        cx, cy = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
        pts = []
        for d in np.linspace(-5, 5, 21):
            xx, yy = int(round(cx + nx * d)), int(round(cy + ny * d))
            if 0 <= xx < w and 0 <= yy < h and cyan[yy, xx]:
                pts.append(d)
        if pts and max(pts) - min(pts) <= 6.5:
            offsets.append(float(np.median(pts)))
            ts_used.append(t)
    if len(offsets) < 30:
        return x1, y1, x2, y2
    ts_arr = np.array(ts_used)
    off_arr = np.array(offsets)
    med = np.median(off_arr)
    keep = np.abs(off_arr - med) < 3.0
    if keep.sum() < 30:
        return x1, y1, x2, y2
    slope, intercept = np.polyfit(ts_arr[keep], off_arr[keep], 1)
    ox1, oy1 = x1 + nx * intercept, y1 + ny * intercept
    ox2, oy2 = x2 + nx * (slope + intercept), y2 + ny * (slope + intercept)
    return float(ox1), float(oy1), float(ox2), float(oy2)


def _seg_angle_diff(a1: float, a2: float) -> float:
    d = abs(a1 - a2) % 180.0
    return min(d, 180.0 - d)


def _polyline_coverage(cyan: np.ndarray, poly: list[tuple[float, float]], half_w: int = 2) -> tuple[float, float, float]:
    h, w = cyan.shape
    ok_cnt = 0
    tot_cnt = 0
    # 折线覆盖采样
    xs_all, ys_all = [], []
    for i in range(len(poly) - 1):
        x1, y1 = poly[i]
        x2, y2 = poly[i + 1]
        L = math.hypot(x2 - x1, y2 - y1)
        n = max(2, int(L))
        for k in range(n):
            t = k / n
            xs_all.append(x1 + (x2 - x1) * t)
            ys_all.append(y1 + (y2 - y1) * t)
    if not xs_all:
        return 0.0, 0.0, 0.0
    xs = np.round(xs_all).astype(int)
    ys = np.round(ys_all).astype(int)
    ok = np.zeros(len(xs), dtype=bool)
    for dx in range(-half_w, half_w + 1):
        for dy in range(-half_w, half_w + 1):
            ok |= cyan[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)] > 0
    xs_span = max(xs_all) - min(xs_all)
    ys_span = max(ys_all) - min(ys_all)
    length = sum(math.hypot(xs_all[i + 1] - xs_all[i], ys_all[i + 1] - ys_all[i]) for i in range(len(xs_all) - 1))
    return float(ok.mean()), float(max(xs_span, ys_span)), float(length)


def _horizontal_run_lengths(mask_row: np.ndarray) -> np.ndarray:
    # 每个位置所属连续 True 段的水平长度
    padded = np.concatenate(([0], mask_row.astype(np.int32), [0]))
    diff = np.diff(padded)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    out = np.zeros(len(mask_row), dtype=np.int32)
    for s0, e0 in zip(starts.tolist(), ends.tolist()):
        out[s0:e0] = e0 - s0
    return out


def _vertical_run_lengths(mask_col: np.ndarray) -> np.ndarray:
    return _horizontal_run_lengths(mask_col)


def _measure_ridge_at(cyan_run, run_map, grp: int, tv: float, pred_u: float, half_win: float = 13.0) -> float | None:
    if not (np.isfinite(tv) and np.isfinite(pred_u)):
        return None
    umax = (cyan_run.shape[0] - 1) if grp == 0 else (cyan_run.shape[1] - 1)
    u_lo, u_hi = int(round(pred_u - half_win)), int(round(pred_u + half_win))
    u_lo_c, u_hi_c = max(0, u_lo), min(umax, u_hi)
    if u_hi_c <= u_lo_c:
        return None
    if grp == 0:
        tcol = max(0, min(cyan_run.shape[1] - 1, int(round(tv))))
        seg_v = cyan_run[u_lo_c : u_hi_c + 1, tcol]
        wts = run_map[u_lo_c : u_hi_c + 1, tcol][seg_v]
    else:
        trow = max(0, min(cyan_run.shape[0] - 1, int(round(tv))))
        seg_v = cyan_run[trow, u_lo_c : u_hi_c + 1]
        wts = run_map[trow, u_lo_c : u_hi_c + 1][seg_v]
    if seg_v.sum() < 2:
        return None
    us_idx = np.arange(u_lo_c, u_hi_c + 1)[seg_v].astype(np.float64)
    u_mean = float(np.sum(us_idx * wts) / np.sum(wts))
    if abs(u_mean - pred_u) > 9.5:
        return None
    return u_mean


def _trace_ridge_curve(
    cyan: np.ndarray,
    inner: tuple[int, int, int, int],
    grp: int,
    seed_poly: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """从 Hough 种子出发向两端顺序步进的自适应曲线追踪（支持圆锥投影大弯弧与收敛经线）。"""
    h, w = cyan.shape
    x0, y0, x1f, y1f = inner
    t_max = (x1f - x0) if grp == 0 else (y1f - y0)
    # 水平/竖直游程长度图
    run_map = np.zeros_like(cyan)
    if grp == 0:
        for y in range(max(0, y0), min(h, y1f)):
            run_map[y, :] = _horizontal_run_lengths(cyan[y] > 0)
    else:
        for x in range(max(0, x0), min(w, x1f)):
            run_map[:, x] = _vertical_run_lengths(cyan[:, x] > 0)
    valid_w = (run_map >= 3)

    # 种子归一化为 (t, u)
    pts = [(p[0], p[1]) if grp == 0 else (p[1], p[0]) for p in seed_poly]
    pts.sort(key=lambda p: p[0])
    ts_seed = np.array([p[0] for p in pts])
    us_seed = np.array([p[1] for p in pts])

    # 在种子内部细采样拟合初始位置与斜率（用稳健线性回归）
    samples_t, samples_u = [], []
    for tv in np.linspace(ts_seed.min(), ts_seed.max(), max(12, int((ts_seed.max() - ts_seed.min()) / 10))):
        up = float(np.interp(tv, ts_seed, us_seed))
        um = _measure_ridge_at(valid_w, run_map, grp, tv, up, half_win=10.0)
        if um is not None:
            samples_t.append(float(tv))
            samples_u.append(um)
    if len(samples_t) < 6:
        return []
    slope, inter = np.polyfit(np.array(samples_t), np.array(samples_u), 1)
    if not (np.isfinite(slope) and np.isfinite(inter)) or abs(slope) > 0.45:
        return []

    def march(t_start: float, direction: int, slope_init: float) -> list[tuple[float, float]]:
        step = 12.0 * direction
        t_cur = t_start
        slope = slope_init
        u_cur = slope * t_cur + inter
        # 初始斜率取种子局部斜率
        ds = 40.0 * direction
        s_t, s_u = [], []
        for k in range(8):
            tv = t_start + k * 6.0 * direction
            um = _measure_ridge_at(valid_w, run_map, grp, tv, slope * tv + inter, half_win=12.0)
            if um is not None:
                s_t.append(tv); s_u.append(um)
        if len(s_t) >= 3:
            sl = float(np.polyfit(s_t, s_u, 1)[0])
            if np.isfinite(sl) and abs(sl) < 0.6:
                slope = sl
        out = []
        misses = 0
        for _ in range(int(t_max / 12) + 40):
            if not (np.isfinite(u_cur) and np.isfinite(slope)):
                break
            pred_u = u_cur + slope * step
            um = _measure_ridge_at(valid_w, run_map, grp, t_cur + step, pred_u, half_win=13.0)
            t_cur += step
            if um is not None:
                new_slope = (um - u_cur) / step
                # 平滑局部导数，避免交叉点瞬时斜率带偏
                slope = 0.82 * slope + 0.18 * new_slope
                u_cur = um
                out.append((t_cur, u_cur))
                misses = 0
            else:
                # 遮挡滑步（沿预测走），限制连续滑步距离
                u_cur = pred_u
                misses += 1
                out.append((t_cur, u_cur))  # 暂存预测点，后面只保留实际检测比例高的连续段
                if misses > 10:
                    break
        return out

    slope_local = slope
    forward = march(float(np.median(ts_seed)), 1, slope_local)
    backward = march(float(np.median(ts_seed)), -1, slope_local)
    # 合并：backward 逆序 + 种子中心 + forward
    all_tu = list(reversed(backward)) + [(float(np.median(ts_seed)), slope * float(np.median(ts_seed)) + inter)] + forward
    # 重新用线性偏移修正 inter（以 seed 内部实测中位残差为准）
    if len(samples_t) >= 6:
        res = np.array(samples_u) - (np.array(samples_t) * slope + inter)
        inter += float(np.median(res))
    return [(float(t), float(u)) if grp == 0 else (float(u), float(t)) for t, u in all_tu]


def detect_graticule_lines(
    bgr: np.ndarray,
    inner: tuple[int, int, int, int],
    exclude_mask: np.ndarray | None = None,
) -> list[list[tuple[float, float]]]:
    """检测经纬网曲线：Hough 种子 + 游程脊线追踪 + 长跨度与覆盖率校验。"""
    cyan = cyan_teal_mask(bgr)
    if exclude_mask is not None:
        cyan[exclude_mask > 0] = 0
    h, w = cyan.shape
    min_side = min(w, h)

    raw = cv2.HoughLinesP(
        cyan * 255, 1, np.pi / 1800,
        threshold=max(55, int(min_side * 0.035)),
        minLineLength=int(min_side * 0.16),
        maxLineGap=int(min_side * 0.025),
    )
    seeds = []
    if raw is not None:
        for xa, ya, xb, yb in np.asarray(raw).reshape(-1, 4).astype(float).tolist():
            L = math.hypot(xb - xa, yb - ya)
            if L < min_side * 0.15:
                continue
            ang = math.degrees(math.atan2(yb - ya, xb - xa)) % 180.0
            if ang < 14 or ang > 166:
                grp = 0
            elif 76 < ang < 104:
                grp = 1
            else:
                continue
            seeds.append((grp, L, [(xa, ya), (xb, yb)]))

    seeds.sort(key=lambda s: -s[1])
    traced: list[tuple[int, list[tuple[float, float]]]] = []
    for grp, _, spoly in seeds:
        # 与已有追踪曲线去重：采样点位置接近
        curve = _trace_ridge_curve(cyan, inner, grp, spoly)
        if not curve:
            continue
        coords = np.array(curve)
        span = max(coords[:, 0].max() - coords[:, 0].min(), coords[:, 1].max() - coords[:, 1].min())
        if span < min_side * 0.42:
            continue
        cov, _, _ = _polyline_coverage(cyan, curve, half_w=2)
        if cov < 0.60:
            continue
        # 去重：中点位置接近且方向一致
        mx, my = float(np.median(coords[:, 0])), float(np.median(coords[:, 1]))
        dup = False
        for egrp, ec in traced:
            if egrp != grp:
                continue
            ec_arr = np.array(ec)
            if grp == 0 and abs(my - float(np.median(ec_arr[:, 1]))) < 22:
                # 重叠区间内的距离均值
                lo = max(coords[:, 0].min(), ec_arr[:, 0].min())
                hi = min(coords[:, 0].max(), ec_arr[:, 0].max())
                if hi - lo > min_side * 0.3:
                    xs = np.linspace(lo, hi, 20)
                    d = np.mean(np.abs(np.interp(xs, coords[:, 0], coords[:, 1]) - np.interp(xs, ec_arr[:, 0], ec_arr[:, 1])))
                    if d < 18:
                        dup = True
                        break
            if grp == 1 and abs(mx - float(np.median(ec_arr[:, 0]))) < 22:
                lo = max(coords[:, 1].min(), ec_arr[:, 1].min())
                hi = min(coords[:, 1].max(), ec_arr[:, 1].max())
                if hi - lo > min_side * 0.3:
                    ys = np.linspace(lo, hi, 20)
                    d = np.mean(np.abs(np.interp(ys, coords[:, 1], coords[:, 0]) - np.interp(ys, ec_arr[:, 1], ec_arr[:, 0])))
                    if d < 18:
                        dup = True
                        break
        if not dup:
            traced.append((grp, curve))

    # 剔除图框线本身（距离 inner 边缘 < 10px）
    out = []
    x0, y0, x1f, y1f = inner
    for grp, curve in traced:
        arr = np.array(curve)
        mx, my = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        if grp == 1 and (abs(mx - x0) < 10 or abs(mx - x1f) < 10):
            continue
        if grp == 0 and (abs(my - y0) < 10 or abs(my - y1f) < 10):
            continue
        out.append(curve)
    return out


def build_grid_removal_mask(
    bgr: np.ndarray,
    inner: tuple[int, int, int, int],
    exclude_mask: np.ndarray | None = None,
    return_lines: bool = False,
):
    cyan = cyan_teal_mask(bgr)
    lines = detect_graticule_lines(bgr, inner, exclude_mask=exclude_mask)
    band = np.zeros_like(cyan)
    for poly in lines:
        pts = np.round(np.array(poly)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(band, [pts], False, 1, thickness=7)
    mask = ((band > 0) & (cyan > 0)).astype(np.uint8)
    out = np.zeros_like(mask)
    x0, y0, x1, y1 = inner
    out[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    if return_lines:
        return out, lines
    return out
