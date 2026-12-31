#!/usr/bin/env python3
"""运行线条与色块提取阶段（读取 OCR 阶段缓存的文字掩膜与框信息），输出缓存与检查图。

体例规则（用户确认）：
- 青色线/字=古河道/历史水系；蓝色短横虚线簇=沼泽（swamp）；
- 棕色细实线+旁字=今河流（river-brown 单列层）；棕色点横线=行政界线（boundary-admin）；
- 蓝色面=湖泊（lake）；附图框内部独立矢量化（region=inset）；图例框保留全部文字与符号色块（region=legend）。
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, mapping, shape

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lines as lines_mod
import frame_grid as fg
import feature_ids
import profiles
from render_preview import render_vector_canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_ROOT = ROOT / "vectorizer" / "out"

CACHE_META_NAME = "lines_cache_meta.json"
# 缓存格式/语义版本；算法代码指纹已自动纳入 lines_cache_key，只有缓存结构变化才需递增
CACHE_VERSION = 3
# 阶段 2 线条/多边形提取依赖的算法模块，文件内容哈希自动随代码修改失效旧缓存
# （含入口脚本自身：图例符号提取、湖滩晕线过滤等后处理逻辑仍在 run_lines_stage.py 内）
CACHE_CODE_FILES = ("lines.py", "graticule.py", "core.py", "frame_grid.py", "feature_ids.py", "run_lines_stage.py")


def _file_digest(path: Path) -> str | None:
    """不存在返回 None，存在返回文件 SHA-256（用于缓存失效判定）。"""
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def lines_cache_key(slug: str, rel_path: str, inner: tuple, boxes: list[dict], out_dir: Path) -> str:
    """阶段 2 缓存键：覆盖配置、算法代码、knownBoxes/boxes、外框、OCR 结果与精验网格等全部输入。"""
    payload = {
        "version": CACHE_VERSION,
        "slug": slug,
        "sourceImage": rel_path,
        "sourceSha256": _file_digest(ROOT / "original" / rel_path),
        "profilesSha256": _file_digest(profiles.CONFIG_PATH),
        "codeSha256": {fn: _file_digest(HERE / fn) for fn in CACHE_CODE_FILES},
        "inner": list(inner),
        "boxes": boxes,
        "textMaskSha256": _file_digest(out_dir / "text_mask.png"),
        "ocrItemsSha256": _file_digest(out_dir / "ocr_items.json"),
        "verifiedGridSha256": _file_digest(out_dir / "graticule_verified_px.json"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def classify_boxes(boxes: list[dict], labels: list[dict]) -> list[dict]:
    """依据框内 OCR 文本是否含「图例 / Legend」区分 legend 与 inset，并回写 boxType。"""
    out = []
    for b in boxes:
        x0, y0, x1, y1 = b["bboxPx"]
        inside_texts = [f.get("text", "") for f in labels if x0 <= f.get("x", -1) <= x1 and y0 <= f.get("y", -1) <= y1]
        is_legend = any(("图例" in t) or ("legend" in t.lower()) for t in inside_texts)
        nb = dict(b)
        nb["boxType"] = "legend" if is_legend else "inset"
        out.append(nb)
    return out


def _shift_poly_list(poly: list, dx: float, dy: float) -> list[list[float]]:
    return [[float(p[0]) + dx, float(p[1]) + dy] for p in poly]


def _bgr_hex(arr: np.ndarray) -> str:
    b, g, r = [int(round(float(v))) for v in arr]
    return f"#{r:02x}{g:02x}{b:02x}"


def extract_legend_symbols(bgr: np.ndarray, box: dict, text_mask: np.ndarray | None, ocr_items: list[dict] | None = None) -> list[dict]:
    """按符号墨水颜色提取图例符号（蓝色符号与黑色示例地名单独分开；棕色符号避开多字说明词框），保留空心环。"""
    x0, y0, x1, y1 = [int(round(v)) for v in box["bboxPx"]]
    pad = 8
    crop = bgr[y0 + pad : max(y0 + pad + 1, y1 - pad), x0 + pad : max(x0 + pad + 1, x1 - pad)]
    if crop.size == 0:
        return []
    ch, cw = crop.shape[:2]
    b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
    L = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)

    tmask = np.zeros((ch, cw), np.uint8)
    for it in ocr_items or []:
        poly = it.get("poly") or []
        if not poly:
            continue
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        if not (x0 + pad <= cx <= x1 - pad and y0 + pad <= cy <= y1 - pad):
            continue
        t = it.get("text", "")
        is_black = it.get("color") == "black"
        if len(t) >= 2 or (len(t) == 1 and is_black and t not in ("0", "o", "O", "e")):
            pts = np.round(np.array(poly) - np.array([x0 + pad, y0 + pad])).astype(np.int32)
            cv2.fillPoly(tmask, [pts], 1)
    tmask = cv2.dilate(tmask, np.ones((3, 3), np.uint8))

    blue_m = ((b - r > 14) & (b - g > -10) & (b > 150) & (L < 232)).astype(np.uint8)
    brown_m = ((r - b > 24) & (r - g > 10) & (L < 212) & (tmask == 0)).astype(np.uint8)

    from shapely.geometry import Point
    out = []
    for raw_m, proc_m in (
        (blue_m, cv2.morphologyEx(blue_m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))),
        (brown_m, cv2.morphologyEx(brown_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))),
    ):
        n, lab_cc, st, _ = cv2.connectedComponentsWithStats(proc_m, 8)
        for i in range(1, n):
            x, y, w, h, area = [int(v) for v in st[i]]
            if area < 16 or area > 1500 or w < 4 or h < 4 or w > 30 or h > 30:
                continue
            if max(w, h) / min(w, h) > 2.0:
                continue
            comp_u = (lab_cc[y : y + h, x : x + w] == i)
            sub_bgr = crop[y : y + h, x : x + w]
            vals = sub_bgr[comp_u]
            lvals = L[y : y + h, x : x + w][comp_u]
            ink_vals = vals[lvals <= np.percentile(lvals, 55)]
            col = _bgr_hex(np.median(ink_vals if len(ink_vals) else vals, axis=0))
            ccx, ccy = x0 + pad + x + w / 2.0, y0 + pad + y + h / 2.0
            # 用闭运算前原始掩膜判断中心是否空心，画规整的圆环或实心圆矢量
            center_raw = raw_m[int(round(y + h / 2)), int(round(x + w / 2))]
            r_out = max(3.0, min(w, h) / 2.0)
            if center_raw == 0 and r_out >= 3.5:
                outer = Point(ccx, ccy).buffer(r_out, resolution=24)
                inner_c = Point(ccx, ccy).buffer(r_out * 0.52, resolution=24)
                p = outer.difference(inner_c)
            else:
                p = Point(ccx, ccy).buffer(r_out * 0.8, resolution=24)
            out.append({"kind": "legend-symbol", "color": col, "poly": p, "region": "legend"})
    return out


def run_lines_for_map(slug: str, force: bool = False) -> None:
    rel_path, _ = profiles.get_target(slug)
    cfg = profiles.get_profile(slug)
    bgr = cv2.imread(str(ROOT / "original" / rel_path))
    assert bgr is not None, rel_path
    h, w = bgr.shape[:2]
    out_dir = OUT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_path = out_dir / "labels_pixel.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else []
    inner = (0, 0, w, h)
    try:
        inner_list = fg.detect_outer_frame(bgr)
        if inner_list:
            inner = tuple(inner_list)
    except Exception as e:
        print(f"[{slug}] outer frame fallback: {e}")

    # 附注框来源优先级：profiles.yaml 的 knownBoxes（人工确认）> boxes.json 缓存 > 自动检测
    known_boxes = profiles.get_known_boxes(slug)
    boxes_cache = out_dir / "boxes.json"
    if known_boxes:
        boxes = fg.boxes_from_known(known_boxes, w, h)
    elif boxes_cache.exists():
        boxes = json.loads(boxes_cache.read_text(encoding="utf-8"))
    else:
        boxes = fg.detect_inner_boxes(bgr, inner)
    boxes = classify_boxes(boxes, labels)
    boxes_cache.write_text(json.dumps(boxes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{slug}] inner={inner} boxes={[(b['bboxPx'], b['boxType']) for b in boxes]}", flush=True)

    tmask_path = out_dir / "text_mask.png"
    text_mask = cv2.imread(str(tmask_path), cv2.IMREAD_GRAYSCALE) if tmask_path.exists() else None

    lines_cache = out_dir / "lines_pixel.json"
    polys_cache = out_dir / "polygons_pixel.json"
    meta_cache = out_dir / CACHE_META_NAME
    cache_key_new = lines_cache_key(slug, rel_path, inner, boxes, out_dir)
    cache_ok = False
    if not force and lines_cache.exists() and polys_cache.exists() and meta_cache.exists():
        try:
            cache_ok = json.loads(meta_cache.read_text(encoding="utf-8")).get("_cache_key") == cache_key_new
        except Exception:
            cache_ok = False
    if cache_ok:
        try:
            ldata = json.loads(lines_cache.read_text(encoding="utf-8"))
            pdata = json.loads(polys_cache.read_text(encoding="utf-8"))
            if not (ldata and pdata and ldata[0].get("id") and pdata[0].get("id")):
                raise ValueError("缓存缺少稳定 id 元数据")
            tlines = [(it["kind"], shape(it["geometry"]), it["width"], it.get("region", "main")) for it in ldata]
            polys = [{"kind": it["kind"], "color": it["color"], "poly": shape(it["geometry"]), "region": it.get("region", "main")} for it in pdata]
            stats = {"cached": True, "lines": len(tlines), "polys": len(polys)}
            print(f"[{slug}] 加载 lines/polygons 缓存（{len(tlines)}线 / {len(polys)}面）...", flush=True)
        except Exception as e:
            print(f"[{slug}] lines/polygons 缓存损坏或缺元数据（{e}），重新提取...", flush=True)
            cache_ok = False
    if not cache_ok:
        # 重算前先移走旧元数据，避免中途崩溃留下一半新数据 + 旧 key 被下次误判命中
        try:
            meta_cache.unlink(missing_ok=True)
        except Exception:
            pass
        t0 = time.time()
        items_path = out_dir / "ocr_items.json"
        ocr_items = json.loads(items_path.read_text(encoding="utf-8")) if items_path.exists() else []
        # 配准阶段导出的精验经纬网像素折线，用于精准擦除经纬网残留
        ver_path = out_dir / "graticule_verified_px.json"
        verified_grid = []
        if ver_path.exists():
            for coords in json.loads(ver_path.read_text(encoding="utf-8")):
                if len(coords) >= 2:
                    verified_grid.append(LineString(coords))
        print(f"[{slug}] verified grid lines loaded: {len(verified_grid)}", flush=True)

        # 1. 主图区（排除所有附图/图例框内部）
        lmeta_main: list[dict] = []
        t_main, st_main = lines_mod.extract_lines(
            bgr, inner, boxes, text_mask=text_mask, ocr_items=ocr_items, region_tag="main",
            verified_grid=verified_grid, cfg=cfg, meta_out=lmeta_main,
        )
        pmeta_main: list[dict] = []
        p_main = lines_mod.extract_polygons(
            bgr, inner, boxes, region_tag="main", cfg=cfg, text_mask=text_mask, meta_out=pmeta_main,
        )
        # 剔除湖沼水面内的短水平晕线符号（点彩湖滩上的短青横线，不是河道）
        lake_geoms = [p["poly"] for p in p_main if p["kind"] == "lake"]
        if lake_geoms:
            from shapely.ops import unary_union as _uu
            lake_band = _uu(lake_geoms).buffer(18.0)
            keep = [
                i for i, (k, ls, wd, rg) in enumerate(t_main)
                if not (k == "river" and ls.length < 70.0 and ls.intersection(lake_band).length / max(1.0, ls.length) > 0.6)
            ]
            t_main = [t_main[i] for i in keep]
            lmeta_main = [lmeta_main[i] for i in keep]
        tlines: list[tuple] = list(t_main)
        tmeta: list[dict] = list(lmeta_main)
        polys: list[dict] = list(p_main)
        pmeta: list[dict] = list(pmeta_main)
        stats_all = {"main": st_main}

        # 2. 附图框：内部独立矢量化（色块 + 线 + 局部海水/湖泊），排除内部经纬网
        inset_pad = 12
        for b in boxes:
            if b.get("boxType", "inset") != "inset":
                continue
            x0, y0, x1, y1 = [int(round(v)) for v in b["bboxPx"]]
            # 先在整个附注框内检出青色内图框（neatline），再裁剪到框内内容区，避免图框边线被当河道
            sx0, sy0, sx1, sy1 = fg.inset_content_bbox(
                bgr, (x0, y0, x1, y1),
                cyan_cfg=cfg.get("river_cyan"),
                cfg=cfg.get("neatline_erase"),
                fallback_pad=inset_pad,
            )
            if sx1 - sx0 < 40 or sy1 - sy0 < 40:
                continue
            crop = bgr[sy0:sy1, sx0:sx1]
            ch, cw = crop.shape[:2]
            sub_tm = text_mask[sy0:sy1, sx0:sx1].copy() if text_mask is not None else None
            sub_ocr = []
            for it in ocr_items:
                poly = it.get("poly") or []
                if not poly:
                    continue
                cx = sum(p[0] for p in poly) / len(poly)
                cy = sum(p[1] for p in poly) / len(poly)
                if sx0 <= cx <= sx1 and sy0 <= cy <= sy1:
                    nit = dict(it)
                    nit["poly"] = _shift_poly_list(poly, -sx0, -sy0)
                    sub_ocr.append(nit)
            sub_inner = (3, 3, cw - 3, ch - 3)
            it_meta: list[dict] = []
            it_t, it_st = lines_mod.extract_lines(
                crop, sub_inner, [], text_mask=sub_tm, ocr_items=sub_ocr, region_tag="inset",
                verified_grid=None, cfg=cfg, meta_out=it_meta,
            )
            it_pmeta: list[dict] = []
            it_p = lines_mod.extract_polygons(
                crop, sub_inner, [], region_tag="inset", cfg=cfg, text_mask=sub_tm, meta_out=it_pmeta,
            )
            for (k, ls, wd, rg), m in zip(it_t, it_meta):
                ls_g = shapely.transform(ls, lambda x, y: (x + sx0, y + sy0), interleaved=False)
                tlines.append((k, ls_g, wd, "inset"))
                tmeta.append(m)
            for p, m in zip(it_p, it_pmeta):
                pg = shapely.transform(p["poly"], lambda x, y: (x + sx0, y + sy0), interleaved=False)
                polys.append({"kind": p["kind"], "color": p["color"], "poly": pg, "region": "inset"})
                pmeta.append(m)
            stats_all[f"inset_{sx0}_{sy0}"] = it_st

        # 3. 图例框：保留符号色块（文字由 labels-legend 全量绘制）
        for b in boxes:
            if b.get("boxType") == "legend":
                sym_polys = extract_legend_symbols(bgr, b, text_mask, ocr_items=ocr_items)
                polys.extend(sym_polys)
                for p in sym_polys:
                    pmeta.append({
                        "source": "legend_symbol", "level": "low", "rules": ["legend_symbol"],
                        "signals": {"area_px": round(float(p["poly"].area), 2), "color": p["color"], "morph_filter": None},
                    })
                stats_all["legend_symbols"] = len(sym_polys)

        # 沼泽短横本身就短（3~18px），不能按普通线最小长度 5px 截掉；仅过滤退化空线
        keep_t = [
            i for i, (k, ls, wd, rg) in enumerate(tlines)
            if not ls.is_empty and (ls.length >= 5 or (k == "swamp" and ls.length >= 1.0))
        ]
        tlines = [tlines[i] for i in keep_t]
        tmeta = [tmeta[i] for i in keep_t]
        keep_p = [i for i, p in enumerate(polys) if not p["poly"].is_empty and p["poly"].area >= 20]
        polys = [polys[i] for i in keep_p]
        pmeta = [pmeta[i] for i in keep_p]

        # 稳定主键、像素锚点与结构化置信度在阶段 2 生成；阶段 3 只透传，配准重跑不改 id
        assert len(tlines) == len(tmeta) and len(polys) == len(pmeta), "并行元数据与几何数量不一致"
        line_ids = feature_ids.assign_stable_ids(slug, [
            {"kind": k, "payload": feature_ids.geom_payload(ls.geom_type, mapping(ls)["coordinates"])}
            for k, ls, wd, rg in tlines
        ])
        poly_ids = feature_ids.assign_stable_ids(slug, [
            {"kind": p["kind"], "payload": feature_ids.geom_payload(p["poly"].geom_type, mapping(p["poly"])["coordinates"])}
            for p in polys
        ])
        lines_out = []
        for (k, ls, wd, rg), lid, m in zip(tlines, line_ids, tmeta):
            px_ref, px_bbox = feature_ids.line_anchor(ls)
            lines_out.append({
                "kind": k, "width": wd, "region": rg, "id": lid,
                "px_ref": px_ref, "px_bbox": px_bbox,
                "conf": feature_ids.make_confidence(m["level"], m["rules"], m["signals"]),
                "geometry": mapping(ls),
            })
        polys_out = []
        for p, pid, m in zip(polys, poly_ids, pmeta):
            px_ref, px_bbox = feature_ids.poly_anchor(p["poly"])
            polys_out.append({
                "kind": p["kind"], "color": p["color"], "region": p.get("region", "main"),
                "id": pid, "px_ref": px_ref, "px_bbox": px_bbox,
                "conf": feature_ids.make_confidence(m["level"], m["rules"], m["signals"]),
                "geometry": mapping(p["poly"]),
            })
        stats = {"regions": stats_all, "totalLines": len(tlines), "totalPolys": len(polys), "elapsedSec": round(time.time() - t0, 2)}
        _write_json_atomic(lines_cache, lines_out)
        _write_json_atomic(polys_cache, polys_out)
        # 元数据最后落盘，避免中途失败留下“看似有效”的缓存
        _write_json_atomic(meta_cache, {"_cache_key": cache_key_new, "stats": stats})
    print(f"[{slug}] lines+polys stats: {stats}", flush=True)

    # 预览：0.5x 全图对比 + 1:1 局部对比
    scale = 0.5
    left = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))))
    vec = np.array(render_vector_canvas(w, h, labels, tlines, polys, scale=scale, boxes=boxes, draw_text=True))[:, :, ::-1]
    both = np.hstack([left, vec])
    cv2.imwrite(str(out_dir / "full_vector.jpg"), both, [cv2.IMWRITE_JPEG_QUALITY, 88])

    cx0, cy0, cx1, cy1 = int(w * 0.2), int(h * 0.12), int(w * 0.2) + 900, int(h * 0.12) + 900
    crop_orig = bgr[cy0:cy1, cx0:cx1]
    tlabels = []
    for it in labels:
        d = dict(it)
        d["x"] = d["x"] - cx0
        d["y"] = d["y"] - cy0
        tlabels.append(d)
    tlines_c = [(k, shapely.transform(ls, lambda x, y: (x - cx0, y - cy0), interleaved=False), wd, rg) for k, ls, wd, rg in tlines]
    polys_c = [{"kind": p["kind"], "color": p["color"], "region": p.get("region", "main"), "poly": shapely.transform(p["poly"], lambda x, y: (x - cx0, y - cy0), interleaved=False)} for p in polys]
    vec_crop = np.array(render_vector_canvas(cx1 - cx0, cy1 - cy0, tlabels, tlines_c, polys_c, scale=1.0, boxes=[], draw_text=True))[:, :, ::-1]
    both_c = np.hstack([crop_orig, vec_crop])
    cv2.imwrite(str(out_dir / "crop_detail.jpg"), both_c, [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    slugs = sys.argv[1:] or profiles.all_slugs()
    force = "--force" in slugs
    slugs = [s for s in slugs if s != "--force"]
    for s in slugs:
        run_lines_for_map(s, force=force)
