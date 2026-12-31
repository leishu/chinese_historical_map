#!/usr/bin/env python3
"""河流真断口归因诊断：把每条断口归到「去字挖断 / 其他掩膜擦除 / 超桥接上限 / 骨架丢失」等断因。

“真断口”口径：
- 端点分属最终河网的不同连通分量（排除同一网络的环/岔点重复端点）；
- 两两端点外向切向相对（各 ≤70°）、间距 ≤60px（覆盖当前 31px 桥接上限及文字走廊尺度）；
- 端点邻域无第三个端点（排除岔点），连线中线附近无其它河道线段（排除交叉误配）。

仅读取阶段 1/2 产物与 profiles.yaml，不改任何缓存/导出。
用法: python diag_gap_attribution.py [slug ...] [--out path.json]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, shape
from shapely.strtree import STRtree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import core
import frame_grid as fg
import graticule
import lines as L
import profiles
from diag_gaps import tangent


def build_masks(slug: str) -> dict:
    """按 lines.extract_lines 的顺序重建主图中间掩膜（不含桥接/骨架化的最终矢量）。"""
    out = ROOT / "vectorizer" / "out" / slug
    rel_path, _ = profiles.get_target(slug)
    cfg = profiles.get_profile(slug)
    bgr = cv2.imread(str(ROOT / "original" / rel_path))
    assert bgr is not None, rel_path
    h, w = bgr.shape[:2]
    scale = max(0.65, min(2.2, max(h, w) / 2600.0))
    tm = cv2.imread(str(out / "text_mask.png"), 0)
    if tm is None:
        tm = np.zeros((h, w), np.uint8)
    tm_u = (tm > 0).astype(np.uint8)
    tm_d = cv2.dilate(tm_u, core.disk_kernel(3)) > 0
    ocr = json.loads((out / "ocr_items.json").read_text()) if (out / "ocr_items.json").exists() else []
    boxes = json.loads((out / "boxes.json").read_text()) if (out / "boxes.json").exists() else []
    inner = tuple(int(v) for v in (fg.detect_outer_frame(bgr) or (0, 0, w, h)))
    ver_path = out / "graticule_verified_px.json"
    verified = [LineString(c) for c in json.loads(ver_path.read_text()) if len(c) >= 2] if ver_path.exists() else []

    rv = cfg.get("river_cyan") or {}
    grat = cfg.get("graticule_erase") or {}
    pcfg = cfg.get("purple_core") or {}

    box_mask = fg.boxes_to_mask(boxes, (h, w), pad=int(round(4 * scale))) if boxes else np.zeros((h, w), np.uint8)
    margin = int(round(10 * scale))
    exclude = box_mask.copy()
    exclude[: inner[1] + margin, :] = 1
    exclude[inner[3] - margin :, :] = 1
    exclude[:, : inner[0] + margin] = 1
    exclude[:, inner[2] - margin :] = 1
    neat = fg.neatline_exclusion_mask(bgr, inner, rv, cfg.get("neatline_erase"), scale=scale)
    exclude = np.clip(exclude | neat, 0, 1).astype(np.uint8)

    paper = (cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0] > 185).astype(np.uint8)
    # 注意：glyph_ink_mask 对全部 OCR 框调用（与 lines.extract_lines 一致），不按 color 过滤
    gc = core.glyph_ink_mask(bgr, ocr, kind="cyan", dilate_px=1)
    gb = core.glyph_ink_mask(bgr, ocr, kind="brown", dilate_px=1)
    gp = core.glyph_ink_mask(bgr, ocr, kind="purple", dilate_px=1)
    gall = np.clip(gc | gb | gp, 0, 1).astype(np.uint8)

    cyan_base = graticule.cyan_teal_mask(bgr, rv)
    cyan_all = (cyan_base & (exclude == 0)).astype(np.uint8)
    grid_rem = np.zeros((h, w), np.uint8)
    grid_lines: list = []
    if profiles.feature_enabled(cfg, "graticule"):
        grid_rem, grid_lines = graticule.build_grid_removal_mask(
            bgr, inner, exclude, return_lines=True, cyan_cfg=rv,
            band_px=int(grat.get("band_px", 7)), guard_span=int(grat.get("guard_span_px", 3)),
        )
        grid_rem = grid_rem.copy()
    ver_band = max(7, int(round(float(grat.get("verified_band_scale", 9.0)) * scale)))
    if verified:
        ver_rem = graticule.grid_pixel_removal(
            cyan_all, verified, thickness=ver_band, guard_span=int(grat.get("guard_span_px", 3))
        )
        grid_rem = np.clip(grid_rem | ver_rem, 0, 1).astype(np.uint8)
    grid_corridor = graticule.grid_corridor(
        list(grid_lines) + verified, (h, w), thickness=max(int(grat.get("band_px", 7)), ver_band)
    )
    cyan_low = (graticule.cyan_teal_low_mask(bgr, rv) & (grid_corridor == 0)).astype(np.uint8)
    cyan_hyst = core.hysteresis_grow(
        cyan_all, cyan_low, int(round(rv.get("hyst_grow_px", 2) * scale)),
        max_thin_px=float(rv.get("hyst_max_thin_px", 6.0)) * scale,
    )

    do_purple = profiles.feature_enabled(cfg, "purple_boundary")
    pc = L.purple_core_mask(bgr, exclude, pcfg) if do_purple else np.zeros((h, w), np.uint8)
    pb = L.purple_band_mask(pc, scale) if do_purple else np.zeros((h, w), np.uint8)
    pb_support = (
        (exclude == 0).astype(np.uint8)
        if pcfg.get("pb_bridge_allow_color")
        else np.clip(paper | grid_rem | cyan_all | cv2.dilate(tm_u, core.disk_kernel(3)), 0, 1).astype(np.uint8)
    )
    pb_text = gall if pcfg.get("pb_bridge_glyph_text") else tm_u
    pb_bridged = core.raster_bridge(
        pb, pb_text, pb_support,
        max_bridge_px=38 * scale, max_angle_deg=42, width_px=max(3, int(round(5 * scale))), text_weight_min=0.0,
        forbid_crossing=bool(pcfg.get("pb_bridge_forbid_crossing", False)),
    )[0]
    sup_r = int(round(float(pcfg.get("cyan_suppress_px_scale", 10.0)) * scale))
    purple_supp = cv2.dilate(pb_bridged, core.disk_kernel(sup_r)) if sup_r > 0 else np.zeros((h, w), np.uint8)

    swamp_mask = np.zeros((h, w), np.uint8)
    if profiles.feature_enabled(cfg, "swamp"):
        swamp_base = (cyan_all & (grid_rem == 0) & (pb_bridged == 0) & (purple_supp == 0) & (gc == 0)).astype(np.uint8)
        swamp_mask, _ = L._detect_swamp_dashes(bgr, swamp_base, cfg.get("swamp") or {}, scale=scale)
    sw_dil = int(round(float((cfg.get("swamp") or {}).get("remove_dilate_px", 1))))
    sw_excl = cv2.dilate(swamp_mask, core.disk_kernel(max(0, sw_dil))) if sw_dil > 0 else swamp_mask

    river_pre = (cyan_hyst & (exclude == 0) & (grid_rem == 0) & (pb_bridged == 0) & (purple_supp == 0)).astype(np.uint8)
    river_pre[gc > 0] = 0
    if swamp_mask.any():
        river_pre[sw_excl > 0] = 0
    river_small = L.remove_small_components(river_pre, int(10 * scale))

    boxc = {}
    for col in ("cyan", "brown", "black"):
        m = np.zeros((h, w), np.uint8)
        for it in ocr:
            if it.get("color") == col and it.get("poly"):
                cv2.fillPoly(m, [np.array(it["poly"], np.int32)], 1)
        boxc[col] = m > 0
    return dict(
        slug=slug, out=out, bgr=bgr, h=h, w=w, scale=scale, tm_u=tm_u, tm_d=tm_d,
        gc=gc, cyan_base=cyan_base, cyan_all=cyan_all, cyan_low=cyan_low, cyan_hyst=cyan_hyst,
        grid_rem=grid_rem, purple_supp=purple_supp, swamp=sw_excl,
        river_pre=river_pre, river_small=river_small, boxc=boxc, ocr=ocr, cfg=cfg,
        bridge_max_px=28.0 * scale,
    )


def _samples(a, b, h, w, n=25):
    ts = np.linspace(0.08, 0.92, n)
    xs = np.clip(np.round(a[0] + (b[0] - a[0]) * ts).astype(int), 0, w - 1)
    ys = np.clip(np.round(a[1] + (b[1] - a[1]) * ts).astype(int), 0, h - 1)
    return xs, ys


def analyze_map(slug: str) -> dict:
    M = build_masks(slug)
    h, w, out, scale = M["h"], M["w"], M["out"], M["scale"]
    bridge_max = M["bridge_max_px"]
    feats = [f for f in json.loads((out / "lines_pixel.json").read_text()) if f.get("region", "main") == "main"]
    river = [shape(f["geometry"]) for f in feats if f["kind"] == "river"]
    river = [g for g in river if g.geom_type == "LineString" and not g.is_empty]
    tree = STRtree(river)

    final_mask = np.zeros((h, w), np.uint8)
    for g in river:
        pts = np.round(np.array(g.coords)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(final_mask, [pts], False, 1, thickness=1)
    _, fin_lab, _, _ = cv2.connectedComponentsWithStats(final_mask, 8)

    eps = []
    for cid, g in enumerate(river):
        pts = list(g.coords)
        p, u = tangent(pts, True)
        eps.append((cid, p, u))
        p, u = tangent(pts, False)
        eps.append((cid, p, u))
    coords = np.array([e[1] for e in eps])
    ep_dense = np.zeros(len(eps), bool)
    ep_tree = cKDTree(coords)
    for i in range(len(eps)):
        if len(ep_tree.query_ball_point(coords[i], 8.0)) >= 3:
            ep_dense[i] = True

    rs = M["river_small"]
    _, pre_lab, _, _ = cv2.connectedComponentsWithStats(rs, 8)

    def comp(p, arr, labs):
        x, y = int(round(p[0])), int(round(p[1]))
        x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        ys, xs = np.where(arr[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5] > 0)
        if not len(xs):
            return 0
        return int(labs[max(0, y - 4) + ys[0], max(0, x - 4) + xs[0]])

    cats: dict[str, int] = {}
    rows = []
    for ia, ib in cKDTree(coords).query_pairs(60.0):
        ca, pa, ua = eps[ia]
        cb, pb, ub = eps[ib]
        if ca == cb or ep_dense[ia] or ep_dense[ib]:
            continue
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        d = math.hypot(dx, dy)
        if d < 1:
            continue
        nx, ny = dx / d, dy / d
        a1 = ua[0] * nx + ua[1] * ny
        a2 = -(ub[0] * nx + ub[1] * ny)
        ang = max(math.degrees(math.acos(max(-1, min(1, a1)))), math.degrees(math.acos(max(-1, min(1, a2)))))
        if not (a1 > 0 and a2 > 0 and ang <= 70 and d <= 60):
            continue
        fa = comp(pa, final_mask, fin_lab)
        fb = comp(pb, final_mask, fin_lab)
        if fa != 0 and fa == fb:
            continue
        seg = LineString([(pa[0], pa[1]), (pb[0], pb[1])])
        mid = seg.interpolate(0.5)
        if any(j != ca and j != cb and river[j].distance(mid) <= 1.5 for j in tree.query(seg.buffer(1.5))):
            continue

        xs, ys = _samples(pa, pb, h, w)
        f = lambda m: float(m[ys, xs].mean())
        over = (d > bridge_max) or (ang > 42.0)
        gfrac = f(M["gc"] > 0)
        tfrac = float(M["tm_d"][ys, xs].mean())
        same_pre = comp(pa, rs, pre_lab) != 0 and comp(pa, rs, pre_lab) == comp(pb, rs, pre_lab)

        if same_pre:
            cat = "mask_connected_lost_in_skeleton/stitch"
        elif f(M["purple_supp"]) >= 0.05 or f(M["grid_rem"]) >= 0.05 or f(M["swamp"]) >= 0.05:
            cat = "other_mask_erase(purple_supp/grid/swamp)"
        elif gfrac >= 0.08 and not over:
            cat = "glyph_cyan_cut_within_bridge_limit"
        elif gfrac >= 0.08 and over:
            cat = "glyph_cyan_involved + over_bridge_limit"
        elif over and tfrac >= 0.5:
            cat = "over_bridge_limit + text_box_under_gap(no glyph)"
        elif over and f(M["cyan_base"]) >= 0.15:
            cat = "over_bridge_limit + faint_pigment(未过阈值/未成核)"
        elif over:
            cat = "over_bridge_limit + bare_paper/other_occluder"
        else:
            cat = "within_bridge_limit_other(端点弱/被拦)"
        cats[cat] = cats.get(cat, 0) + 1
        rows.append(dict(cat=cat, d=round(d, 1), ang=round(ang, 1), text=round(tfrac, 2), glyph=round(gfrac, 2),
                         a=[float(pa[0]), float(pa[1])], b=[float(pb[0]), float(pb[1])]))

    gc = M["gc"] > 0
    gc_n = max(1, int(gc.sum()))
    boxc = M["boxc"]
    pigment = M["cyan_base"] > 0
    glyph_stats = {
        "glyph_cyan_px": int(gc.sum()),
        "in_cyan_box_frac": round(float((gc & boxc["cyan"]).sum()) / gc_n, 3),
        "in_brown_box_frac": round(float((gc & boxc["brown"]).sum()) / gc_n, 3),
        "in_black_box_frac": round(float((gc & boxc["black"]).sum()) / gc_n, 3),
        "outside_any_box_frac": round(float((gc & ~(boxc["cyan"] | boxc["brown"] | boxc["black"])).sum()) / gc_n, 3),
        "overlap_cyan_pigment_frac": round(float((gc & pigment).sum()) / gc_n, 3),
        "overlap_pigment_in_cyan_box_frac": round(float((gc & pigment & boxc["cyan"]).sum()) / max(1, int((gc & pigment).sum())), 3),
    }
    n = len(rows)
    print(f"\n=== {slug} 真断口 n={n} (bridge max={bridge_max:.0f}px, angle=42°)")
    for k, v in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {v:3d} ({v / max(1, n):4.0%})  {k}")
    print(f"  glyph_cyan {glyph_stats['glyph_cyan_px']}px | 位于青字框 {glyph_stats['in_cyan_box_frac']:.0%} / "
          f"棕字框 {glyph_stats['in_brown_box_frac']:.0%} / 黑字框 {glyph_stats['in_black_box_frac']:.0%} / "
          f"框外 {glyph_stats['outside_any_box_frac']:.0%} | 与青河颜料重叠 {glyph_stats['overlap_cyan_pigment_frac']:.0%}"
          f"（其中 {glyph_stats['overlap_pigment_in_cyan_box_frac']:.0%} 在青字框内）")
    return {"slug": slug, "true_gaps": n, "bridge_max_px": round(bridge_max, 1),
            "categories": cats, "glyph_cyan": glyph_stats, "gaps": rows}


def main():
    argv = sys.argv[1:]
    out_path = ""
    if "--out" in argv:
        i = argv.index("--out")
        out_path = argv[i + 1]
        del argv[i : i + 2]
    slugs = argv or profiles.all_slugs()
    res = {slug: analyze_map(slug) for slug in slugs}
    if out_path:
        Path(out_path).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("wrote", out_path)


if __name__ == "__main__":
    main()
