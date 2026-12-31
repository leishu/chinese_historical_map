#!/usr/bin/env python3
"""骨架细化、光栅端点桥接、平滑贯通节点图追踪、去毛刺与折线简化。"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import cv2
from scipy.spatial import cKDTree
from shapely.geometry import LineString

NEIGHBORS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def disk_kernel(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def directional_close(
    mask: np.ndarray,
    length_px: float = 9.0,
    n_dirs: int = 12,
    max_halfwidth: float = 3.0,
) -> tuple[np.ndarray, int]:
    """方向核闭运算：用每 180/n_dirs 度一个、1px 粗、长 length_px 的线核逐个 MORPH_CLOSE 后取并集。

    各向同性圆核会把相邻平行河道粘成块、又把斜线抹断；方向核沿笔画补小断口，
    保持线宽基本不变。闭运算后对新增像素做距离变换，半宽 > max_halfwidth 的区域
    判定为「把两条平行河道并了」，回退到闭运算前的掩膜。返回 (结果掩膜, 回退像素数)。
    """
    src = (mask > 0).astype(np.uint8)
    L = max(3, int(round(length_px)))
    if L % 2 == 0:
        L += 1
    if not src.any() or L < 3 or n_dirs < 1:
        return src, 0

    union = np.zeros_like(src)
    c = (L - 1) / 2.0
    steps = max(L * 2, 16)
    ts = np.linspace(-c, c, steps)
    for k in range(int(n_dirs)):
        ang = math.pi * k / float(n_dirs)
        ca, sa = math.cos(ang), math.sin(ang)
        kern = np.zeros((L, L), np.uint8)
        xs = np.clip(np.round(c + ts * ca).astype(int), 0, L - 1)
        ys = np.clip(np.round(c + ts * sa).astype(int), 0, L - 1)
        kern[ys, xs] = 1
        closed = cv2.morphologyEx(src * 255, cv2.MORPH_CLOSE, kern) // 255
        union |= closed

    added = (union > 0) & (src == 0)
    rolled_back = 0
    if added.any() and max_halfwidth > 0:
        dt = cv2.distanceTransform(union, cv2.DIST_L2, 5)
        bleed = added & (dt > float(max_halfwidth))
        if bleed.any():
            bleed = (cv2.dilate(bleed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & added
            rolled_back = int(bleed.sum())
            union[bleed] = 0
    return union, rolled_back


def thin_mask(mask: np.ndarray) -> np.ndarray:
    # 注意：cv2.ximgproc.thinning(ZHANGSUEN) 在斜线上会残留 2px 宽像素对导致海量伪分叉，统一用 skimage 的细化
    from skimage.morphology import skeletonize

    return skeletonize(np.asarray(mask) > 0, method="zhang").astype(np.uint8)


def hysteresis_grow(
    core_mask: np.ndarray,
    low_mask: np.ndarray,
    max_grow_px: int = 2,
    max_thin_px: float = 0.0,
) -> np.ndarray:
    """双阈值（hysteresis）生长：以高置信核心为种子，只在低阈值掩膜内逐像素膨胀。

    用于回收淡墨/抗锯齿边缘被固定颜色阈值切断的笔画，避免颜色连通性断裂；
    低阈值像素若与核心不连通则不会被纳入。max_thin_px>0 时还要在低阈值掩膜里“薄”（
    到背景距离 ≤ max_thin_px），防止向海域/湖泊底色等大片浅色区域涨大。
    """
    out = (core_mask > 0).astype(np.uint8)
    low = (low_mask > 0).astype(np.uint8) | out
    if max_thin_px > 0:
        dt = cv2.distanceTransform(low, cv2.DIST_L2, 5)
        low = (low & (dt <= float(max_thin_px))).astype(np.uint8) | out
    k = disk_kernel(1)
    for _ in range(max(0, int(max_grow_px))):
        grown = cv2.dilate(out, k) & low
        new = out | grown
        if np.array_equal(new, out):
            break
        out = new
    return out


def _neighbors_count(skel: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    kernel[1, 1] = 0
    return cv2.filter2D(skel, cv2.CV_16U, kernel, borderType=cv2.BORDER_CONSTANT)


def adjacency_dir_masks(skel: np.ndarray) -> list[np.ndarray]:
    """8 个方向的邻接布尔掩膜（索引 k 对应 NEIGHBORS8[k]=(dr,dc)，True 表示 (r,c) 沿该方向有有效邻居）。
    采用反三角形规则：当对角方向的两侧正交像素都在骨架上时，忽略该对角连接，消除阶梯拐角伪三分叉。
    """
    s = (skel > 0)
    h, w = s.shape
    shifts = {}
    for dr, dc in NEIGHBORS8:
        m = np.zeros_like(s)
        # 使 m[r, c] == s[r + dr, c + dc]
        r_m = slice(max(0, -dr), min(h, h - dr))
        c_m = slice(max(0, -dc), min(w, w - dc))
        r_s = slice(max(0, dr), min(h, h + dr))
        c_s = slice(max(0, dc), min(w, w + dc))
        m[r_m, c_m] = s[r_s, c_s]
        shifts[(dr, dc)] = m
    out = []
    for dr, dc in NEIGHBORS8:
        m = shifts[(dr, dc)].copy()
        if dr != 0 and dc != 0:
            orth1 = shifts[(dr, 0)]
            orth2 = shifts[(0, dc)]
            m &= ~(orth1 & orth2)
        out.append(m)
    return out


def skeleton_endpoints(skel: np.ndarray, walk_px: int = 8) -> list[tuple[float, float, float, float]]:
    """返回 (y, x, 外向切向量tx, ty) 列表（切向量指向骨架外侧空隙方向）。"""
    nbrs = _neighbors_count(skel)
    eps = np.argwhere((skel == 1) & (nbrs == 1))
    out = []
    h, w = skel.shape
    for y0, x0 in eps.tolist():
        visited = {(y0, x0)}
        r, c = y0, x0
        path = [(r, c)]
        for _ in range(walk_px + 4):
            moved = False
            for dr, dc in NEIGHBORS8:
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w and skel[rr, cc] and (rr, cc) not in visited:
                    visited.add((rr, cc))
                    r, c = rr, cc
                    path.append((r, c))
                    moved = True
                    break
            if not moved:
                break
        end_r, end_c = path[min(len(path) - 1, len(path) // 2)] if len(path) > 2 else path[-1]
        vy, vx = float(y0 - end_r), float(x0 - end_c)  # 外向：从内点指向端点
        n = float(np.hypot(vx, vy))
        if n < 1e-6:
            continue
        out.append((float(y0), float(x0), vx / n, vy / n))
    return out


def raster_bridge(
    mask: np.ndarray,
    text_mask: np.ndarray | None,
    paper_mask: np.ndarray,
    max_bridge_px: float = 30.0,
    max_angle_deg: float = 45.0,
    width_px: int = 3,
    bridge_over_other_lines_ok: bool = False,
    text_weight_min: float = 0.25,
    forbid_crossing: bool = False,
    text_corridor_mask: np.ndarray | None = None,
    text_corridor_max_px: float = 0.0,
    text_corridor_angle_deg: float = 55.0,
    text_corridor_min_ratio: float = 0.45,
) -> tuple[np.ndarray, int]:
    """把方向对齐且距离合适的骨架端点桥接直接画进二值图，返回新掩膜与桥接条数。

    text_corridor_*：按断因分级的可选第二轮——沿河文字把线切成 40~100px 长缺口时，
    常规 max_bridge_px 够不到；对「桥下大部分落在文字走廊内」的端点对放宽距离与角度，
    仍受 forbid_crossing 约束，避免把放宽转成跨河错连。默认全部关闭。
    """
    skel = thin_mask(mask)
    eps = skeleton_endpoints(skel)
    if len(eps) < 2:
        return (mask > 0).astype(np.uint8), 0, skel

    h, w = mask.shape
    cos_lim = float(np.cos(np.deg2rad(max_angle_deg)))
    corridor_on = text_corridor_mask is not None and text_corridor_max_px > max_bridge_px
    cos_lim_corr = float(np.cos(np.deg2rad(text_corridor_angle_deg)))
    search_px = max(max_bridge_px, text_corridor_max_px) if corridor_on else max_bridge_px
    text_dil = None
    if text_mask is not None:
        text_dil = cv2.dilate((text_mask > 0).astype(np.uint8), disk_kernel(3)) > 0

    # 交叉检测用的「去端点邻域骨架」：桥接线不得撞到其它骨架（端点自身除外），防止跨河错连
    skel_no_ep = None
    if forbid_crossing:
        ep_map = np.zeros((h, w), np.uint8)
        for ey, ex, _, _ in eps:
            iy, ix = int(round(ey)), int(round(ex))
            if 0 <= iy < h and 0 <= ix < w:
                ep_map[iy, ix] = 1
        skel_no_ep = (skel > 0) & (cv2.dilate(ep_map, disk_kernel(3)) == 0)

    coords = np.array([[e[0], e[1]] for e in eps], dtype=float)
    pairs = cKDTree(coords).query_pairs(search_px)
    cands = []
    for ia, ib in pairs:
        y1, x1, ux1, uy1 = eps[ia]
        y2, x2, ux2, uy2 = eps[ib]
        dx, dy = x2 - x1, y2 - y1
        d = float(np.hypot(dx, dy))
        if d < 3.0 or d > max_bridge_px and not corridor_on:
            continue
        nx, ny = dx / d, dy / d  # 从 ep1 指向 ep2
        # 外向切向量 u1 应指向 ep2（dot(u1, n) > cos），u2 应指向 ep1（dot(u2, -n) > cos）
        dot1, dot2 = ux1 * nx + uy1 * ny, ux2 * (-nx) + uy2 * (-ny)
        is_corridor = corridor_on and d > max_bridge_px
        if is_corridor:
            if d > text_corridor_max_px or dot1 < cos_lim_corr or dot2 < cos_lim_corr:
                continue
        elif dot1 < cos_lim or dot2 < cos_lim:
            continue
        ts = np.linspace(0.15, 0.85, 9)
        xs = np.clip(np.round(x1 + dx * ts).astype(int), 0, w - 1)
        ys = np.clip(np.round(y1 + dy * ts).astype(int), 0, h - 1)
        in_text = text_dil[ys, xs] if text_dil is not None else np.zeros(len(ts), dtype=bool)
        in_paper = paper_mask[ys, xs] > 0
        ok_ratio = (in_text | in_paper).mean()
        text_ratio = float(in_text.mean())
        if is_corridor:
            # 文字走廊桥：桥下大部分必须是真实文字走廊，且两端朝向仍对齐；交叉检测随后仍会拦截
            corr_ratio = float((text_corridor_mask[ys, xs] > 0).mean())
            if corr_ratio < text_corridor_min_ratio:
                continue
        elif ok_ratio < 0.75 or text_ratio < text_weight_min and d > max_bridge_px * 0.45:
            continue
        if skel_no_ep is not None:
            p1, p2 = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
            bx0, bx1 = max(0, min(p1[0], p2[0]) - 1), min(w, max(p1[0], p2[0]) + 2)
            by0, by1 = max(0, min(p1[1], p2[1]) - 1), min(h, max(p1[1], p2[1]) + 2)
            probe = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
            cv2.line(probe, (p1[0] - bx0, p1[1] - by0), (p2[0] - bx0, p2[1] - by0), 1, 1, lineType=cv2.LINE_8)
            if np.any(probe > 0) and np.any((probe > 0) & skel_no_ep[by0:by1, bx0:bx1]):
                continue
        # 桥接打分：越短、越顺直越优先，落在文字上的桥接优先；文字走廊桥加惩罚让常规短桥先配对
        score = d * (1.6 - 0.6 * (dot1 + dot2)) - 8.0 * text_ratio + (30.0 if is_corridor else 0.0)
        cands.append((score, ia, ib, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))))

    cands.sort(key=lambda c: c[0])
    used = set()
    bridges = []
    for _, ia, ib, p1, p2 in cands:
        if ia in used or ib in used:
            continue
        used.add(ia)
        used.add(ib)
        bridges.append((p1, p2))

    out = (mask > 0).astype(np.uint8) * 255
    skel_out = skel.copy()
    for p1, p2 in bridges:
        cv2.line(out, p1, p2, 255, max(1, int(round(width_px))), lineType=cv2.LINE_8)
        cv2.line(skel_out, p1, p2, 1, 1, lineType=cv2.LINE_8)
    return (out > 0).astype(np.uint8), len(bridges), skel_out


def glyph_ink_mask(
    bgr: np.ndarray,
    items: list[dict],
    kind: str = "brown",
    dilate_px: int = 1,
) -> np.ndarray:
    """从 OCR 框内只提取真实字墨迹像素（暗笔画 + 颜色匹配），不整块抠矩形，避免切断字缝里的线条。

    kind='brown' 用于棕色线去字（匹配偏黄褐的暗笔画）；kind='cyan' 用于河流去蓝字（匹配青色暗笔画）；
    kind='purple' 用于紫界去字（匹配紫色/暗笔画，避免粗 text_mask 整框把字缝里的紫界切断）。
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    a, b = lab[:, :, 1].astype(np.float32), lab[:, :, 2].astype(np.float32)
    h, w = L.shape
    out = np.zeros((h, w), np.uint8)
    for it in items:
        poly = it.get("poly")
        if not poly:
            continue
        pts = np.array(poly, dtype=np.float32)
        x0, y0 = max(0, int(np.floor(pts[:, 0].min())) - 1), max(0, int(np.floor(pts[:, 1].min())) - 1)
        x1, y1 = min(w, int(np.ceil(pts[:, 0].max())) + 2), min(h, int(np.ceil(pts[:, 1].max())) + 2)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        local = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(local, [(pts - [x0, y0]).reshape(-1, 1, 2).astype(np.int32)], 1)
        subL = L[y0:y1, x0:x1]
        vals = subL[local > 0]
        if len(vals) < 4:
            continue
        med = float(np.median(vals))
        dark = (subL < min(med - 10.0, 212.0)) & (local > 0)
        if kind == "cyan":
            sb = bgr[y0:y1, x0:x1, 0].astype(np.float32)
            sg = bgr[y0:y1, x0:x1, 1].astype(np.float32)
            sr = bgr[y0:y1, x0:x1, 2].astype(np.float32)
            col_ok = (sg - sr > 12) & (sb - sr > 8)
        elif kind == "purple":
            sb = bgr[y0:y1, x0:x1, 0].astype(np.float32)
            sg = bgr[y0:y1, x0:x1, 1].astype(np.float32)
            sr = bgr[y0:y1, x0:x1, 2].astype(np.float32)
            # 紫色/洋红暗笔画，外加通用深色字墨迹（黑字常压断紫界）
            col_ok = ((sb - sg > 6) & (sr - sg > 3)) | (subL < 130)
        else:
            # 棕色字或深色字边缘（LAB b 偏黄或中性偏暗）
            col_ok = (b[y0:y1, x0:x1] - a[y0:y1, x0:x1] > 4) | (L[y0:y1, x0:x1] < 130)
        m = (dark & col_ok).astype(np.uint8)
        out[y0:y1, x0:x1] |= m
    if dilate_px > 0 and out.sum() > 0:
        out = cv2.dilate(out, disk_kernel(dilate_px)) & 1
    return out


def _end_tangent(pts: list[tuple[float, float]], at_start: bool, walk: float = 14.0):
    """返回端点 (x,y) 与外向切向量（指向线外）。"""
    seq = pts if at_start else list(reversed(pts))
    x0, y0 = seq[0]
    acc = 0.0
    ref = seq[-1]
    prev = seq[0]
    for p in seq[1:]:
        acc += float(np.hypot(p[0] - prev[0], p[1] - prev[1]))
        prev = p
        if acc >= walk:
            ref = p
            break
    dx, dy = x0 - ref[0], y0 - ref[1]
    n = float(np.hypot(dx, dy))
    if n < 1e-6:
        dx, dy = (seq[0][0] - seq[-1][0]), (seq[0][1] - seq[-1][1])
        n = float(np.hypot(dx, dy)) or 1.0
    return (float(x0), float(y0)), (dx / n, dy / n)


def stitch_polylines(lines: list[LineString], max_gap_px: float, max_turn_deg: float = 36.0) -> list[LineString]:
    """矢量折线端点缝合（端口唯一 + 并查集防环 + 邻接遍历）：只连接不同连通分量，端点各用一次。"""
    chains: list[list[tuple[float, float]]] = []
    for ls in lines:
        if ls.geom_type != "LineString":
            continue
        pts = [(float(x), float(y)) for x, y in ls.coords]
        if len(pts) >= 2:
            chains.append(pts)
    n_c = len(chains)
    if n_c < 2:
        return [LineString(c) for c in chains]
    cos_lim = float(np.cos(np.deg2rad(max_turn_deg)))

    endpoints = []  # (cid, side, (x,y), (ux,uy))
    for cid, pts in enumerate(chains):
        p0, u0 = _end_tangent(pts, True)
        p1, u1 = _end_tangent(pts, False)
        endpoints.append((cid, 0, p0, u0))
        endpoints.append((cid, 1, p1, u1))

    coords = np.array([[e[2][0], e[2][1]] for e in endpoints])
    pairs = cKDTree(coords).query_pairs(max_gap_px)
    cands = []
    for ia, ib in pairs:
        ca, sa, pa, ua = endpoints[ia]
        cb, sb, pb, ub = endpoints[ib]
        if ca == cb:
            continue
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        d = float(np.hypot(dx, dy))
        if d < 1.0:
            continue
        nx, ny = dx / d, dy / d
        a1 = ua[0] * nx + ua[1] * ny
        a2 = -(ub[0] * nx + ub[1] * ny)
        if a1 >= cos_lim and a2 >= cos_lim:
            cands.append((d - 12.0 * (a1 + a2), ca, sa, cb, sb))
    cands.sort(key=lambda x: x[0])

    parent = list(range(n_c))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adj: dict[tuple[int, int], tuple[int, int]] = {}
    used_port: set[tuple[int, int]] = set()
    for _, ca, sa, cb, sb in cands:
        if (ca, sa) in used_port or (cb, sb) in used_port:
            continue
        ra, rb = find(ca), find(cb)
        if ra == rb:
            continue
        parent[ra] = rb
        used_port.add((ca, sa))
        used_port.add((cb, sb))
        adj[(ca, sa)] = (cb, sb)
        adj[(cb, sb)] = (ca, sa)

    # 沿连通分量走一遍：从每个分量中找有未占用端口的链作为起点，或纯闭环任取一条
    comp_members: dict[int, list[int]] = defaultdict(list)
    for cid in range(n_c):
        comp_members[find(cid)].append(cid)

    out: list[LineString] = []
    visited_c: set[int] = set()
    for root, members in comp_members.items():
        start_cid, start_side = None, None
        for cid in members:
            for side in (0, 1):
                if (cid, side) not in used_port:
                    start_cid, start_side = cid, side
                    break
            if start_cid is not None:
                break
        if start_cid is None:
            start_cid, start_side = members[0], 0

        pts_acc: list[tuple[float, float]] = []
        cur_cid, cur_side = start_cid, start_side
        # cur_side 表示进入当前链的端口所在侧（0=从首端进入 -> 正序走，1=从尾端进入 -> 逆序走）
        for _ in range(len(members) + 2):
            if cur_cid in visited_c:
                break
            visited_c.add(cur_cid)
            seq = chains[cur_cid] if cur_side == 0 else list(reversed(chains[cur_cid]))
            if pts_acc:
                pts_acc.extend(seq[1:] if np.allclose(pts_acc[-1], seq[0]) else seq)
            else:
                pts_acc.extend(seq)
            exit_side = 1 - cur_side
            nxt = adj.get((cur_cid, exit_side))
            if nxt is None:
                break
            next_cid, next_port_side = nxt
            cur_cid = next_cid
            # 到达下一条链的端口是 next_port_side，进入侧即该端口侧
            cur_side = next_port_side
        clean: list[tuple[float, float]] = []
        for p in pts_acc:
            rp = (round(p[0], 2), round(p[1], 2))
            if not clean or rp != clean[-1]:
                clean.append(rp)
        if len(clean) >= 2:
            out.append(LineString(clean))
    return out


def _poly_pts_length(pts: list[tuple[float, float]]) -> float:
    return float(sum(np.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)))


def skeleton_graph_lines(
    mask: np.ndarray,
    spur_len: float = 7.0,
    min_len: float = 20.0,
    simplify_tol: float = 0.9,
    skel: np.ndarray | None = None,
) -> list[LineString]:
    """骨架节点图追踪（反三角形邻接消除伪分叉）+ 度2直通与平滑贯通配对。"""
    if skel is None:
        skel = thin_mask(mask)
    else:
        skel = (skel > 0).astype(np.uint8)
    h, w = skel.shape
    if skel.sum() == 0:
        return []

    dirs_valid = adjacency_dir_masks(skel)
    deg = sum(m.astype(np.int32) for m in dirs_valid)
    junction = ((skel == 1) & (deg >= 3)).astype(np.uint8)
    j_dil = (cv2.dilate(junction, np.ones((3, 3), np.uint8)) > 0) & (skel == 1)
    n_jcl, j_labels = cv2.connectedComponents(j_dil.astype(np.uint8), connectivity=8)

    node_id_map = j_labels.astype(np.int32)
    node_pixels: dict[int, list[tuple[int, int]]] = defaultdict(list)
    ys_j, xs_j = np.where(node_id_map > 0)
    for r, c in zip(ys_j.tolist(), xs_j.tolist()):
        node_pixels[int(node_id_map[r, c])].append((r, c))

    node_pts: dict[int, tuple[float, float]] = {}
    for nid, pix in node_pixels.items():
        arr = np.array(pix, dtype=float)
        node_pts[nid] = (float(arr[:, 1].mean()), float(arr[:, 0].mean()))  # (x, y)

    ep_mask = (skel == 1) & (deg == 1) & (node_id_map == 0)
    next_id = n_jcl
    for r, c in np.argwhere(ep_mask).tolist():
        node_id_map[r, c] = next_id
        node_pts[next_id] = (float(c), float(r))  # (x, y)
        node_pixels[next_id] = [(r, c)]
        next_id += 1

    def valid_nbrs(r: int, c: int):
        for k, (dr, dc) in enumerate(NEIGHBORS8):
            if dirs_valid[k][r, c]:
                yield r + dr, c + dc

    visited = np.zeros_like(skel, dtype=bool)
    visited[node_id_map > 0] = True
    raw_edges: dict[int, tuple[int, int, list[tuple[int, int]]]] = {}

    def trace_from(src_node: int, r: int, c: int) -> None:
        path = [(r, c)]
        visited[r, c] = True
        end_node = -1
        for _ in range(200000):
            nds = [(r + dr, c + dc) for k, (dr, dc) in enumerate(NEIGHBORS8) if dirs_valid[k][r, c]]
            hit_node = -1
            for rr, cc in nds:
                onid = int(node_id_map[rr, cc])
                if onid > 0 and onid != src_node:
                    hit_node = onid
                    break
            if hit_node > 0:
                end_node = hit_node
                break
            nxt = None
            for rr, cc in nds:
                if not visited[rr, cc]:
                    nxt = (rr, cc)
                    break
            if nxt is None:
                break
            r, c = nxt
            visited[r, c] = True
            path.append((r, c))
        if end_node > 0 and end_node != src_node:
            eid = len(raw_edges)
            raw_edges[eid] = (src_node, end_node, path)

    for nid, pix in list(node_pixels.items()):
        for r0, c0 in pix:
            for rr, cc in valid_nbrs(r0, c0):
                if not visited[rr, cc]:
                    trace_from(nid, rr, cc)

    # 纯环/残余小分量：直接复用 visited 与 lab_rem 标签索引，零全图分配、O(N)
    rem_mask = ((skel == 1) & (~visited)).astype(np.uint8)
    n_rem, lab_rem = cv2.connectedComponents(rem_mask, connectivity=8)
    ys_rem, xs_rem = np.where(rem_mask > 0)
    for r, c in zip(ys_rem.tolist(), xs_rem.tolist()):
        if visited[r, c]:
            continue
        rid = lab_rem[r, c]
        path = [(r, c)]
        visited[r, c] = True
        cr, cc_ = r, c
        for _ in range(200000):
            nxt = None
            for k, (dr, dc) in enumerate(NEIGHBORS8):
                if dirs_valid[k][cr, cc_]:
                    rr, cc2 = cr + dr, cc_ + dc
                    if lab_rem[rr, cc2] == rid and not visited[rr, cc2]:
                        nxt = (rr, cc2)
                        break
            if nxt is None:
                break
            cr, cc_ = nxt
            path.append((cr, cc_))
            visited[cr, cc_] = True
        if len(path) >= 6:
            raw_edges[len(raw_edges)] = (-1, -1, path)

    node_half: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for eid, (a, b, _) in raw_edges.items():
        if a >= 0:
            node_half[a].append((eid, 0))
        if b >= 0:
            node_half[b].append((eid, 1))

    def edge_len(p):
        return float(sum(np.hypot(p[i + 1][1] - p[i][1], p[i + 1][0] - p[i][0]) for i in range(len(p) - 1)))

    alive_e = set(raw_edges.keys())
    for _ in range(4):
        cur_deg: dict[int, int] = {}
        for eid in alive_e:
            a, b, _ = raw_edges[eid]
            if a >= 0 and b >= 0:
                cur_deg[a] = cur_deg.get(a, 0) + 1
                cur_deg[b] = cur_deg.get(b, 0) + 1
        removed = set()
        for eid in alive_e:
            a, b, p = raw_edges[eid]
            if a < 0 or b < 0:
                continue
            plen = edge_len(p)
            # 悬挂短枝：一端度为1且长度短；或两端都是度1且极短（孤立小毛刺段）
            if ((cur_deg.get(a, 0) == 1 and cur_deg.get(b, 0) > 1) or (cur_deg.get(b, 0) == 1 and cur_deg.get(a, 0) > 1)) and plen < spur_len:
                removed.add(eid)
            elif cur_deg.get(a, 0) == 1 and cur_deg.get(b, 0) == 1 and plen < spur_len * 1.6:
                removed.add(eid)
        if not removed:
            break
        alive_e -= removed

    def outward_tangent(eid: int, side: int, steps: int = 12) -> tuple[float, float] | None:
        a, b, p = raw_edges[eid]
        seq = p if side == 0 else list(reversed(p))
        if len(seq) < 1:
            return None
        p0 = np.array([seq[0][1], seq[0][0]], dtype=float)
        ref = np.array([seq[min(len(seq) - 1, steps)][1], seq[min(len(seq) - 1, steps)][0]], dtype=float)
        v = p0 - ref
        n = float(np.linalg.norm(v))
        if n < 1e-6:
            return None
        return float(v[0] / n), float(v[1] / n)

    partner: dict[tuple[int, int], tuple[int, int]] = {}
    for nid, halves in node_half.items():
        halves = [(eid, s) for (eid, s) in halves if eid in alive_e]
        if len(halves) == 2:
            h1, h2 = halves[0], halves[1]
            partner[h1] = h2
            partner[h2] = h1
            continue
        if len(halves) < 2:
            continue
        opts = []
        for i in range(len(halves)):
            t1 = outward_tangent(halves[i][0], halves[i][1])
            if t1 is None:
                continue
            for j in range(i + 1, len(halves)):
                t2 = outward_tangent(halves[j][0], halves[j][1])
                if t2 is None:
                    continue
                dot = t1[0] * t2[0] + t1[1] * t2[1]
                if dot < -0.25:
                    opts.append((dot, halves[i], halves[j]))
        opts.sort(key=lambda x: x[0])
        used_h = set()
        for dot, h1, h2 in opts:
            if h1 in used_h or h2 in used_h:
                continue
            partner[h1] = h2
            partner[h2] = h1
            used_h.add(h1)
            used_h.add(h2)

    def walk_half(eid: int, side: int) -> tuple[list[tuple[float, float]], tuple[int, int]]:
        a, b, p = raw_edges[eid]
        if side == 0:
            seq = ([node_pts[a]] if a in node_pts else []) + [(float(x), float(y)) for y, x in p]
        else:
            seq = ([node_pts[b]] if b in node_pts else []) + [(float(x), float(y)) for y, x in reversed(p)]
        end_half = (eid, 1 - side)
        return seq, end_half

    used_edges: set[int] = set()
    chains: list[list[tuple[float, float]]] = []
    unpaired_starts = [(eid, s) for eid in sorted(alive_e) for s in (0, 1) if (eid, s) not in partner]
    remaining_starts = [(eid, s) for eid in sorted(alive_e) for s in (0, 1)]

    for sh in unpaired_starts + remaining_starts:
        if sh[0] in used_edges:
            continue
        full_pts: list[tuple[float, float]] = []
        cur_e, cur_s = sh
        steps_guard = 0
        while cur_e not in used_edges and steps_guard < 100000:
            steps_guard += 1
            used_edges.add(cur_e)
            seq, end_half_key = walk_half(cur_e, cur_s)
            # 去掉首点若与上一点过近（节点中心偏移）
            if full_pts and np.hypot(full_pts[-1][0] - seq[0][0], full_pts[-1][1] - seq[0][1]) < 6.0:
                full_pts.extend(seq[1:])
            else:
                full_pts.extend(seq)
            nxt = partner.get(end_half_key)
            if nxt is None:
                break
            cur_e, cur_s = nxt
        if len(full_pts) >= 2:
            clean: list[tuple[float, float]] = []
            for p in full_pts:
                rp = (round(p[0], 2), round(p[1], 2))
                if not clean or rp != clean[-1]:
                    clean.append(rp)
            if len(clean) >= 2 and _poly_pts_length(clean) >= min_len:
                ls = LineString(clean)
                if ls.length >= min_len:
                    ls_s = ls.simplify(simplify_tol, preserve_topology=False)
                    if isinstance(ls_s, LineString) and ls_s.length >= min_len:
                        chains.append(ls_s)
    return chains
