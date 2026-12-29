#!/usr/bin/env python3
"""PaddleOCR PP-OCRv5 server 文字提取（古地图横排、斜排、竖排正立字与高可靠散字合并）。"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

PAPER_BG = (242, 246, 235)


@dataclass
class BoxItem:
    poly: np.ndarray
    det_score: float
    text: str = ""
    rec_score: float = 0.0
    color: str = "black"
    orient: str = "h"  # h / v / single
    width_px: float = 0.0
    height_px: float = 0.0
    merged: bool = False
    char_polys: list[np.ndarray] = field(default_factory=list)
    char_texts: list[str] = field(default_factory=list)

    @property
    def cx(self) -> float:
        return float(self.poly[:, 0].mean())

    @property
    def cy(self) -> float:
        return float(self.poly[:, 1].mean())


def principal_axis(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """返回主轴单位向量 u（指向右方）、法向 v（满足右手图像系 u×v>0，指向下方）、沿轴长度、法向宽度。"""
    p = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    c = p.mean(axis=0)
    centered = p - c
    cov = centered.T @ centered / max(1, len(p))
    evals, evecs = np.linalg.eigh(cov)
    u = evecs[:, int(np.argmax(evals))].astype(np.float32)
    if u[0] < -1e-6 or (abs(u[0]) < 1e-6 and u[1] < 0):
        u = -u
    # 法向 v：图像坐标系中 u 逆时针（屏幕顺时针）90 度 -> (u_y, -u_x)? 需要使 u->v 顺时针旋转 90 度（屏幕坐标顺时针）：(x,y)->(-y,x)
    v = np.array([-u[1], u[0]], dtype=np.float32)
    proj_u = centered @ u
    proj_v = centered @ v
    L = float(proj_u.max() - proj_u.min())
    W = float(proj_v.max() - proj_v.min())
    return u, v, max(4.0, L), max(4.0, W)


def warp_along_axis(bgr: np.ndarray, poly: np.ndarray, pad: int = 3, force_long_horizontal: bool = True) -> np.ndarray:
    """沿 quad 主方向展开：长轴 -> 横图左右方向（u 向右），短轴 -> 上下。"""
    u, v, L, W = principal_axis(poly)
    # 为保持正立字形，短边映射到高度方向
    c = np.asarray(poly, dtype=np.float32).reshape(-1, 2).mean(axis=0)
    halfL, halfW = L / 2.0, W / 2.0
    tl = c - u * halfL - v * halfW
    tr = c + u * halfL - v * halfW
    br = c + u * halfL + v * halfW
    bl = c - u * halfL + v * halfW
    w_px, h_px = max(8, int(round(L))), max(8, int(round(W)))
    dst = np.array([[0, 0], [w_px, 0], [w_px, h_px], [0, h_px]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    crop = cv2.warpPerspective(bgr, M, (w_px, h_px), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=PAPER_BG)
    if pad > 0:
        crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=PAPER_BG)
    return crop


def warp_tall_upright(bgr: np.ndarray, poly: np.ndarray, pad: int = 0) -> np.ndarray:
    """沿竖向展开，保持原图上边在上（用于正立竖排字切格）。"""
    p = np.asarray(poly, dtype=np.float32).reshape(4, 2)
    # 用长轴方向且 y 分量向下作为切分方向
    u, v, L, W = principal_axis(poly)
    # 选 y 向下为正的方向作为纵向轴 d
    d = u if abs(u[1]) >= abs(v[1]) else v
    if d[1] < 0:
        d = -d
    # 横向法向 e 满足指向右方（e[0]>=0）
    e = np.array([-d[1], d[0]], dtype=np.float32)
    if e[0] < 0:
        e = -e
    c = p.mean(axis=0)
    proj_d = (p - c) @ d
    proj_e = (p - c) @ e
    hL, hW = float(proj_d.max() - proj_d.min()) / 2, float(proj_e.max() - proj_e.min()) / 2
    tl = c - d * hL - e * hW
    tr = c - d * hL + e * hW
    br = c + d * hL + e * hW
    bl = c + d * hL - e * hW
    w_px = max(8, int(round(2 * hW)))
    h_px = max(8, int(round(2 * hL)))
    dst = np.array([[0, 0], [w_px, 0], [w_px, h_px], [0, h_px]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    crop = cv2.warpPerspective(bgr, M, (w_px, h_px), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=PAPER_BG)
    if pad > 0:
        crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=PAPER_BG)
    return crop


def square_crop(bgr: np.ndarray, poly: np.ndarray, pad: int = 3) -> np.ndarray:
    p = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    cx, cy = float(p[:, 0].mean()), float(p[:, 1].mean())
    _, _, L, W = principal_axis(p)
    s = min(L, W)
    q = np.array([[cx - s / 2, cy - s / 2], [cx + s / 2, cy - s / 2], [cx + s / 2, cy + s / 2], [cx - s / 2, cy + s / 2]], dtype=np.float32)
    return warp_along_axis(bgr, q, pad=pad)


def cells_to_horizontal_strip(cells: list[np.ndarray]) -> np.ndarray:
    if not cells:
        return np.full((20, 40, 3), PAPER_BG, np.uint8)
    max_h = max(c.shape[0] for c in cells)
    row = []
    sep = np.full((max_h, 3, 3), PAPER_BG, np.uint8)
    for c in cells:
        cc = c
        if c.shape[0] < max_h:
            cc = cv2.copyMakeBorder(c, 0, max_h - c.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=PAPER_BG)
        row.extend([cc, sep])
    return np.concatenate(row[:-1], axis=1)


def pad_img(img: np.ndarray, pad: int = 3) -> np.ndarray:
    if img.size == 0:
        return np.full((16, 32, 3), PAPER_BG, np.uint8)
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=PAPER_BG)


def ink_color_class(bgr: np.ndarray, poly: np.ndarray, cfg: dict | None = None) -> str:
    x0 = max(0, int(math.floor(poly[:, 0].min())) - 1)
    y0 = max(0, int(math.floor(poly[:, 1].min())) - 1)
    x1 = min(bgr.shape[1], int(math.ceil(poly[:, 0].max())) + 2)
    y1 = min(bgr.shape[0], int(math.ceil(poly[:, 1].max())) + 2)
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return "black"
    m = np.zeros(crop.shape[:2], np.uint8)
    lp = (poly - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(m, [lp], 1)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    vals_l = L[m > 0]
    if len(vals_l) < 4:
        return "black"
    c = cfg or {}
    thr = np.percentile(vals_l, c.get("L_percentile", 25))
    sel = (m > 0) & (L <= max(thr, c.get("L_abs_cap", 55.0)))
    if sel.sum() < 3:
        sel = m > 0
    da = float(np.median(a[sel])) - 128.0
    db = float(np.median(b[sel])) - 128.0
    if da <= c.get("cyan_da_le", -23.5) and db < c.get("cyan_db_lt", 14.0):
        return "cyan"
    if db < c.get("black_db_lt", 26.0):
        return "black"
    return "brown"


def is_noise_text(txt: str) -> bool:
    t = txt.strip()
    if not t:
        return True
    return bool(re.fullmatch(r"[\W_]+", t))


class PaddleTextEngine:
    def __init__(self, models_dir: str | Path, cpu_threads: int = 8):
        from paddleocr import TextDetection, TextLineOrientationClassification, TextRecognition

        md = Path(models_dir)
        self.det = TextDetection(
            model_name="PP-OCRv5_server_det",
            model_dir=str(md / "PP-OCRv5_server_det_infer"),
            limit_side_len=1200,
            limit_type="max",
            thresh=0.26,
            box_thresh=0.40,
            unclip_ratio=1.25,
            cpu_threads=cpu_threads,
            enable_mkldnn=True,
            mkldnn_cache_capacity=32,
        )
        self.rec = TextRecognition(
            model_name="PP-OCRv5_server_rec",
            model_dir=str(md / "PP-OCRv5_server_rec_infer"),
            cpu_threads=cpu_threads,
            enable_mkldnn=True,
            mkldnn_cache_capacity=48,
        )
        self.ori = TextLineOrientationClassification(
            model_name="PP-LCNet_x1_0_textline_ori",
            model_dir=str(md / "PP-LCNet_x1_0_textline_ori_infer"),
            cpu_threads=4,
            enable_mkldnn=True,
        )

    def rec_batch(self, crops: list[np.ndarray], batch_size: int = 16) -> list[tuple[str, float]]:
        if not crops:
            return []
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1])
        sorted_crops = [crops[i] for i in order]
        sorted_res = list(self.rec.predict(sorted_crops, batch_size=batch_size))
        results: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        for idx, r in zip(order, sorted_res):
            results[idx] = (str(r["rec_text"]), float(r["rec_score"]))
        return results

    def ori_batch(self, crops: list[np.ndarray], batch_size: int = 16) -> list[bool]:
        if not crops:
            return []
        res = list(self.ori.predict(crops, batch_size=batch_size))
        return [r["label_names"][0] == "180_degree" for r in res]

    @staticmethod
    def nms_polys(polys_scores: list[tuple[np.ndarray, float]], iou_thr: float = 0.40) -> list[tuple[np.ndarray, float]]:
        if not polys_scores:
            return []
        polys = [Polygon(p) for p, _ in polys_scores]
        scores = [s for _, s in polys_scores]
        tree = STRtree(polys)
        order = sorted(range(len(polys)), key=lambda i: -scores[i])
        suppressed = [False] * len(polys)
        kept_idx: list[int] = []
        for i in order:
            if suppressed[i]:
                continue
            kept_idx.append(i)
            for j in tree.query(polys[i]):
                j = int(j)
                if j == i or suppressed[j]:
                    continue
                inter = polys[i].intersection(polys[j]).area
                min_area = max(1.0, min(polys[i].area, polys[j].area))
                union_area = max(1.0, polys[i].union(polys[j]).area)
                # 中心距很近且重叠也抑制（防止一字被出两个不同形状框）
                ci = np.array(polys[i].centroid.coords[0])
                cj = np.array(polys[j].centroid.coords[0])
                cdist = float(np.linalg.norm(ci - cj))
                min_side = min(math.sqrt(polys[i].area), math.sqrt(polys[j].area))
                if inter / union_area >= iou_thr or inter / min_area >= 0.70 or (cdist < 0.32 * min_side and inter / min_area > 0.25):
                    suppressed[j] = True
        kept_idx.sort()
        return [polys_scores[i] for i in kept_idx]

    def det_tiles(self, bgr: np.ndarray, tile_size: int = 1200, overlap: int = 220, keep_mask: np.ndarray | None = None) -> list[tuple[np.ndarray, float]]:
        h, w = bgr.shape[:2]
        stride = tile_size - overlap
        xs = sorted(set(list(range(0, max(1, w - overlap), stride)) + ([max(0, w - tile_size)] if w > tile_size else [])))
        ys = sorted(set(list(range(0, max(1, h - overlap), stride)) + ([max(0, h - tile_size)] if h > tile_size else [])))

        all_ps: list[tuple[np.ndarray, float]] = []
        for y0 in ys:
            for x0 in xs:
                tile = bgr[y0 : y0 + tile_size, x0 : x0 + tile_size]
                th, tw = tile.shape[:2]
                if tw < tile_size or th < tile_size:
                    tile = cv2.copyMakeBorder(tile, 0, tile_size - th, 0, tile_size - tw, cv2.BORDER_CONSTANT, value=PAPER_BG)
                res = list(self.det.predict(tile, batch_size=1))[0]
                for p, s in zip(res["dt_polys"], res["dt_scores"]):
                    if float(s) < 0.40:
                        continue
                    poly = np.asarray(p, dtype=np.float32).reshape(4, 2)
                    poly[:, 0] += x0
                    poly[:, 1] += y0
                    if keep_mask is not None:
                        cx = int(np.clip(poly[:, 0].mean(), 0, w - 1))
                        cy = int(np.clip(poly[:, 1].mean(), 0, h - 1))
                        if keep_mask[cy, cx] == 0:
                            continue
                    all_ps.append((poly, float(s)))
        return self.nms_polys(all_ps, iou_thr=0.40)

    def recognize_boxes(self, bgr: np.ndarray, items: list[BoxItem]) -> None:
        h_crops, h_idx = [], []
        s_crops, s_idx = [], []
        # 陡长框候选：方形单字 / 竖向切格横拼 / CCW 旋转
        t_sq, t_sq_idx = [], []
        t_comp, t_comp_idx, t_comp_n = [], [], []
        t_ccw, t_ccw_idx = [], []

        for i, it in enumerate(items):
            u, v, L, W = principal_axis(it.poly)
            angle = math.degrees(math.atan2(u[1], u[0]))  # (-90, 90]
            bw = float(it.poly[:, 0].max() - it.poly[:, 0].min())
            bh = float(it.poly[:, 1].max() - it.poly[:, 1].min())
            it.width_px, it.height_px = W, L

            if abs(angle) < 58 or bw >= 1.3 * bh:
                # 横排/缓斜排：主轴水平展开 + 0/180 分类
                it.orient = "h"
                it.extra_angle = angle
                h_crops.append(warp_along_axis(bgr, it.poly, pad=3))
                h_idx.append(i)
            elif min(L, W) > 0 and L < 1.65 * W:
                # 近方形单字
                it.orient = "single"
                s_crops.append(square_crop(bgr, it.poly, pad=3))
                s_idx.append(i)
            else:
                # 陡长框（可能是竖排、大角度斜排或单字外扩框）：三候选比置信度
                it.orient = "tall_pending"
                t_sq.append(square_crop(bgr, it.poly, pad=3))
                t_sq_idx.append(i)

                tall = warp_tall_upright(bgr, it.poly, pad=0)
                th, tw = tall.shape[:2]
                n = max(2, int(round(th / max(tw, 8.0))))
                n = min(n, 10)
                cell_h = th / n
                cells = []
                for k in range(n):
                    cy0, cy1 = int(round(k * cell_h)), int(round((k + 1) * cell_h))
                    cell = tall[max(0, cy0) : min(th, cy1), :]
                    cell_sq = cv2.resize(cell, (max(8, int(round(cell_h))), max(8, int(round(cell_h)))), interpolation=cv2.INTER_LINEAR)
                    cells.append(pad_img(cell_sq, 2))
                t_comp.append(cells_to_horizontal_strip(cells))
                t_comp_idx.append(i)
                t_comp_n.append(n)

                t_ccw.append(pad_img(cv2.rotate(tall, cv2.ROTATE_90_COUNTERCLOCKWISE), 3))
                t_ccw_idx.append(i)

        if h_crops:
            flip = self.ori_batch(h_crops)
            h_fixed = [cv2.rotate(c, cv2.ROTATE_180) if f else c for c, f in zip(h_crops, flip)]
            for i, (txt, sc) in zip(h_idx, self.rec_batch(h_fixed)):
                items[i].text, items[i].rec_score = txt, sc

        if s_crops:
            for i, (txt, sc) in zip(s_idx, self.rec_batch(s_crops)):
                items[i].text, items[i].rec_score = txt, sc

        # 陡长框三类候选汇总（按 t_sq 的顺序对齐三批结果）
        if t_sq:
            sq_res = self.rec_batch(t_sq)
            comp_res = self.rec_batch(t_comp)
            ccw_res = self.rec_batch(t_ccw)
            # t_comp_idx 与 t_ccw_idx 顺序同 t_sq_idx
            for k, i in enumerate(t_sq_idx):
                sq_t, sq_s = sq_res[k]
                cp_t, cp_s = comp_res[k]
                cc_t, cc_s = ccw_res[k]
                best = None  # (score_bonus, text, score, kind)
                if sq_t:
                    best = (sq_s + (0.03 if len(sq_t) == 1 else 0.0), sq_t, sq_s, "sq")
                if len(cp_t) >= 2 and (cp_s > (best[0] if best else 0)):
                    best = (cp_s, cp_t, cp_s, "comp")
                if len(cc_t) >= 2 and (cc_s > (best[0] if best else 0)):
                    best = (cc_s, cc_t, cc_s, "ccw")

                if best is None:
                    it = items[i]
                    it.text, it.rec_score, it.orient = sq_t, sq_s, "single"
                    continue
                _, txt, sc, kind = best
                it = items[i]
                it.text, it.rec_score = txt, sc
                if kind == "sq":
                    it.orient = "single"
                    # 缩小 poly 到方形框，避免过大外扩框干扰后续重叠去重
                    s = min(it.width_px, it.height_px)
                    it.poly = np.array([[it.cx - s / 2, it.cy - s / 2], [it.cx + s / 2, it.cy - s / 2],
                                        [it.cx + s / 2, it.cy + s / 2], [it.cx - s / 2, it.cy + s / 2]], np.float32)
                    it.width_px, it.height_px = s, s
                elif kind == "ccw":
                    it.orient = "h"
                    u, v, L, W = principal_axis(it.poly)
                    it.angle = math.degrees(math.atan2(u[1], u[0]))
                else:
                    n = t_comp_n[k]
                    if len(txt) == n and n >= 2:
                        it.orient = "v"
                        # 沿纵向主轴等分生成 n 个字位置
                        p = it.poly
                        oy = np.argsort(p[:, 1])
                        top_mid = p[oy[:2]].mean(axis=0)
                        bot_mid = p[oy[2:]].mean(axis=0)
                        for idx_c in range(n):
                            frac = (idx_c + 0.5) / n
                            cc = top_mid * (1 - frac) + bot_mid * frac
                            hw = it.width_px * 0.55
                            it.char_polys.append(np.array([[cc[0] - hw, cc[1] - hw], [cc[0] + hw, cc[1] - hw],
                                                           [cc[0] + hw, cc[1] + hw], [cc[0] - hw, cc[1] + hw]], np.float32))
                    else:
                        it.orient = "h"


def merge_uniform_char_chains(bgr: np.ndarray, engine: PaddleTextEngine, items: list[BoxItem]) -> list[BoxItem]:
    """严格横/竖分离的等距散字合并：同色、字号接近、共线、字间距均匀且合成识别分 >=0.80 才采纳。"""
    from scipy.spatial import cKDTree

    if len(items) < 3:
        return items
    small_sizes = [min(it.width_px, it.height_px) for it in items if 7 <= min(it.width_px, it.height_px) <= 60]
    med_s = float(np.median(small_sizes)) if small_sizes else 14.0
    # 只考虑单字/双字小框
    cand_idx = [
        i for i, it in enumerate(items)
        if len(it.text) <= 2 and max(it.width_px, it.height_px) <= med_s * 2.4 and it.rec_score >= 0.5
    ]
    if len(cand_idx) < 2:
        return items

    to_remove: set[int] = set()
    added: list[BoxItem] = []
    jobs = []

    for axis in ("h", "v"):
        parent = {i: i for i in cand_idx}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        pts = np.array([[items[i].cx, items[i].cy] for i in cand_idx], dtype=float)
        pairs = cKDTree(pts).query_pairs(med_s * 4.2)
        for ia, ib in pairs:
            i, j = cand_idx[ia], cand_idx[ib]
            if items[i].color != items[j].color:
                continue
            s1, s2 = items[i].width_px, items[j].width_px
            # 用短边尺寸衡量字大小
            sz1 = min(items[i].width_px, items[i].height_px)
            sz2 = min(items[j].width_px, items[j].height_px)
            if not (0.82 <= sz1 / sz2 <= 1.22):
                continue
            savg = (sz1 + sz2) / 2.0
            dx, dy = items[j].cx - items[i].cx, items[j].cy - items[i].cy
            if axis == "h":
                if abs(dy) < 0.24 * savg and savg * 1.1 < abs(dx) < savg * 4.2:
                    union(i, j)
            else:
                if abs(dx) < 0.24 * savg and savg * 1.1 < abs(dy) < savg * 4.2:
                    union(i, j)

        groups: dict[int, list[int]] = {}
        for i in cand_idx:
            groups.setdefault(find(i), []).append(i)

        for gids in groups.values():
            if len(gids) < 2 or len(gids) > 12:
                continue
            # 检查是否已被其他非本组成员的大多字框覆盖（避免和已识别整词重复）
            gids_sorted = sorted(gids, key=(lambda i: items[i].cx) if axis == "h" else (lambda i: items[i].cy))
            coords_along = np.array([items[i].cx if axis == "h" else items[i].cy for i in gids_sorted], dtype=float)
            gaps = np.diff(coords_along)
            mean_gap = float(np.mean(gaps))
            if mean_gap <= 0 or float(np.std(gaps)) / mean_gap > 0.26:
                continue
            # 字尺寸一致性再校验（组内变异系数）
            szs = np.array([min(items[i].width_px, items[i].height_px) for i in gids_sorted])
            if float(np.std(szs)) / float(np.mean(szs)) > 0.14:
                continue

            # 用各单字正立裁剪拼横排
            cells = []
            for i in gids_sorted:
                cells.append(pad_img(cv2.resize(square_crop(bgr, items[i].poly, pad=2), (32, 32)), 2))
            comp = cells_to_horizontal_strip(cells)

            # 外接多边形
            all_pts = np.vstack([items[i].poly for i in gids_sorted])
            rect = cv2.boxPoints(cv2.minAreaRect(all_pts)).astype(np.float32)
            jobs.append((gids_sorted, axis, comp, rect, [items[i].poly for i in gids_sorted]))

    if not jobs:
        return items
    res = engine.rec_batch([j[2] for j in jobs])
    for (gids_sorted, axis, _comp, rect, cp), (txt, sc) in zip(jobs, res):
        if len(txt) >= 2 and sc >= 0.80 and len(txt) >= len(gids_sorted) - 1:
            # 不能混入数字边界乱码
            if is_noise_text(txt):
                continue
            added.append(BoxItem(
                poly=rect,
                det_score=float(np.mean([items[i].det_score for i in gids_sorted])),
                text=txt, rec_score=sc,
                color=items[gids_sorted[0]].color,
                orient="v" if axis == "v" else "h",
                width_px=float(np.max([items[i].width_px for i in gids_sorted])),
                height_px=float(np.max([min(items[i].width_px, items[i].height_px) for i in gids_sorted])),
                merged=True,
                char_polys=cp if axis == "v" else [],
            ))
            to_remove.update(gids_sorted)

    kept = [it for i, it in enumerate(items) if i not in to_remove]
    return kept + added


def dedup_final_items(items: list[BoxItem]) -> list[BoxItem]:
    """识别完成后再做一次语义位置去重（防止同一处字出两个不同尺寸框）。"""
    items = [it for it in items if it.text.strip() and not is_noise_text(it.text.strip()) and it.rec_score >= 0.40]
    polys = [Polygon(it.poly) for it in items]
    tree = STRtree(polys)
    drop = [False] * len(items)
    # 按置信度优先处理
    order = sorted(range(len(items)), key=lambda i: -items[i].rec_score)
    for i in order:
        if drop[i]:
            continue
        for j in tree.query(polys[i]):
            j = int(j)
            if j == i or drop[j]:
                continue
            a, b = items[i], items[j]
            cdist = math.hypot(a.cx - b.cx, a.cy - b.cy)
            inter = polys[i].intersection(polys[j]).area
            min_a = max(1.0, min(polys[i].area, polys[j].area))
            overlap = inter / min_a
            # 同一位置同一文字 -> 去重；中心很近且一方文字完全包含另一方 -> 保留更完整的高分结果
            if a.text == b.text and cdist < max(a.width_px, b.width_px) * 0.85:
                drop[j] = True
            elif overlap > 0.55 and (a.text in b.text or b.text in a.text):
                # 若短的是高置信单字（如大郡名中的单字）而长的是低分拼接怪词，保留短的高分
                if a.rec_score >= b.rec_score + 0.12 and len(a.text) < len(b.text):
                    drop[i] = True
                    break
                else:
                    drop[j] = True
    return [it for i, it in enumerate(items) if not drop[i]]


def build_text_mask(shape: tuple[int, int], items: list[BoxItem], pad: int = 2) -> np.ndarray:
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    for it in items:
        cv2.fillPoly(m, [np.round(it.poly).astype(np.int32)], 1)
    if pad > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        m = cv2.dilate(m, k)
    return m


def items_to_features(items: list[BoxItem], inner: tuple[int, int, int, int], boxes: list[dict], next_id_start: int = 1) -> list[dict]:
    feats = []
    fid = next_id_start
    for it in items:
        t = it.text.strip()
        if is_noise_text(t) or it.rec_score < 0.42:
            continue
        region = "main"
        if not (inner[0] <= it.cx <= inner[2] and inner[1] <= it.cy <= inner[3]):
            region = "margin"
        else:
            for b in boxes:
                x0, y0, x1, y1 = b["bboxPx"]
                if x0 <= it.cx <= x1 and y0 <= it.cy <= y1:
                    region = b.get("boxType", "inset_or_legend")
                    break

        angle = 0.0
        if it.orient in ("h", "h_rotated"):
            u, v, L, W = principal_axis(it.poly)
            angle = float(np.degrees(np.arctan2(u[1], u[0])))

        # 竖排逐字输出条件：v 且字数与原位字框一一对应
        if it.orient == "v" and len(t) == len(it.char_polys) and len(it.char_polys) >= 2:
            for k, ch in enumerate(t):
                cp = it.char_polys[k]
                feats.append({
                    "id": f"l-{fid}", "wordId": f"w-{fid}", "x": float(cp[:, 0].mean()), "y": float(cp[:, 1].mean()),
                    "text": ch, "word": t, "angle": 0.0, "orient": "v", "charIndex": k, "wordLength": len(t),
                    "heightPx": float(min(it.width_px, it.height_px)), "colorClass": it.color,
                    "score": round(float(it.rec_score), 4), "region": region,
                })
                fid += 1
        else:
            feats.append({
                "id": f"l-{fid}", "wordId": f"w-{fid}", "x": float(it.cx), "y": float(it.cy),
                "text": t, "word": t, "angle": round(angle, 1), "orient": "h", "charIndex": 0, "wordLength": len(t),
                "heightPx": float(min(it.width_px, it.height_px)), "colorClass": it.color,
                "score": round(float(it.rec_score), 4), "region": region,
            })
            fid += 1
    return feats
