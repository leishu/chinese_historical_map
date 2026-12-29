#!/usr/bin/env python3
"""配准与 GeoJSON / SVG 导出阶段：读取 OCR 与线条缓存，计算经纬网配准并导出 WGS84 GeoJSON 与像素 SVG。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import shapely

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import ocr_text as ot
import frame_grid as fg
import graticule
import georef as gr
import profiles
from render_preview import export_svg, render_vector_canvas, label_group, declutter_labels, text_color_group


def run_georef_for_map(slug: str, engine, force: bool = False) -> dict:
    rel_path, title = profiles.get_target(slug)
    cfg = profiles.get_profile(slug)
    bgr = cv2.imread(str(ROOT / "original" / rel_path))
    h, w = bgr.shape[:2]
    out_dir = HERE / "out" / slug

    labels = json.loads((out_dir / "labels_pixel.json").read_text(encoding="utf-8"))
    ldata = json.loads((out_dir / "lines_pixel.json").read_text(encoding="utf-8"))
    pdata = json.loads((out_dir / "polygons_pixel.json").read_text(encoding="utf-8"))
    boxes = json.loads((out_dir / "boxes.json").read_text(encoding="utf-8"))
    inner = tuple(fg.detect_outer_frame(bgr))

    from shapely.geometry import shape, mapping
    tlines = [(it["kind"], shape(it["geometry"]), it["width"], it.get("region", "main")) for it in ldata]
    polys = [{"kind": p["kind"], "color": p["color"], "poly": shape(p["geometry"]), "region": p.get("region", "main")} for p in pdata]

    # 经纬网检测用仅排除附图框的掩膜（图框内侧小留边），让网格曲线尽量覆盖到图幅边缘
    box_mask = fg.boxes_to_mask(boxes, (h, w), pad=4)
    gl_lines = graticule.detect_graticule_lines(bgr, inner, exclude_mask=box_mask)

    # 优先复用缓存的边框 OCR 结果（边框读数与配准算法解耦，便于快速迭代配准）
    dbg_path = out_dir / "georef_debug.json"
    border_cache = None
    if dbg_path.exists():
        try:
            dbg_old = json.loads(dbg_path.read_text(encoding="utf-8"))
            if isinstance(dbg_old.get("border"), dict) and all(k in dbg_old["border"] for k in ("top", "bottom", "left", "right")):
                border_cache = {k: [tuple(x) for x in v] for k, v in dbg_old["border"].items()}
        except Exception:
            border_cache = None

    geo = gr.build_georeferencing(
        bgr, inner, gl_lines, engine,
        border_cache=border_cache, box_mask=box_mask,
        gate=cfg.get("georef_gate"),
    )
    if border_cache is None and geo["stats"].get("borderNumbers"):
        border_cache = {k: [tuple(x) for x in v] for k, v in geo["stats"]["borderNumbers"].items()}
    dbg_path.write_text(json.dumps({"border": border_cache, "inner": list(inner), "georefStats": geo["stats"]}, ensure_ascii=False), encoding="utf-8")

    st = geo["stats"]
    bres = st.get("borderPosResidualPx", {})
    print(
        f"[{slug}] georef: ok={geo['ok']} quality={st.get('quality')}({st.get('qualityLabel')}) "
        f"验证经线={st.get('verifiedMeridians')}条{st.get('lonValues')} "
        f"验证纬线={st.get('verifiedParallels')}条{st.get('latValues')} 步长 lon={st.get('lonStep')} lat={st.get('latStep')} "
        f"边框位置残差px med={bres.get('medianAbs')} max={bres.get('maxAbs')}",
        flush=True,
    )
    if geo.get("failReason"):
        print(f"[{slug}] failReason: {geo['failReason']}", flush=True)

    # SVG 与像素核对图无论配准成功与否都导出（像素 SVG 含主图 + 附图内部矢量 + 图例文字/符号）
    clean_labels = [f for f in labels]
    export_svg(out_dir / "vector_pixel.svg", w, h, clean_labels, tlines, polys, boxes=boxes)

    # 纯矢量渲染（0.6x 便于网页浏览）与 50/50 原图叠加核对图
    vec_img = render_vector_canvas(w, h, clean_labels, tlines, polys, scale=0.6, boxes=boxes)
    vec_bgr = np.array(vec_img)[:, :, ::-1].copy()
    cv2.imwrite(str(out_dir / "vector_only.jpg"), vec_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    orig_06 = cv2.resize(bgr, (vec_bgr.shape[1], vec_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    overlay_06 = cv2.addWeighted(orig_06, 0.5, vec_bgr, 0.5, 0.0)
    cv2.imwrite(str(out_dir / "overlay_blend.jpg"), overlay_06, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 并排对比：左原图、右纯矢量
    comp = np.hstack([orig_06, vec_bgr])
    cv2.imwrite(str(out_dir / "full_vector.jpg"), comp, [cv2.IMWRITE_JPEG_QUALITY, 90])

    if not geo["ok"]:
        (out_dir / "meta.json").write_text(json.dumps({
            "slug": slug, "title": title, "georefOk": False,
            "georefQuality": st.get("quality", "fail"),
            "georefQualityLabel": st.get("qualityLabel", "未通过"),
            "georef": st,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return geo

    # 导出配准精验通过的经纬网像素折线，供下一轮 lines --force 精准擦除经纬网残留
    ver_px = []
    for _val, ls in list(geo.get("graticule_lon_lines", [])) + list(geo.get("graticule_lat_lines", [])):
        ver_px.append([[float(x), float(y)] for x, y in ls.coords])
    (out_dir / "graticule_verified_px.json").write_text(json.dumps(ver_px), encoding="utf-8")

    fn = gr.pixel_transform_fn(geo)

    def to_ll(x, y):
        lo, la = fn(x, y)
        return np.asarray(lo), np.asarray(la)
    # 估算每像素对应的经纬度跨度（供前端 symbol 字号按缩放换算）
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    lon_c, lat_c = fn(cx, cy)
    lon_dx, lat_dx = fn(cx + 10.0, cy)
    lon_dy, lat_dy = fn(cx, cy + 10.0)
    deg_per_px_lon = abs(float(lon_dx - lon_c)) / 10.0
    deg_per_px_lat = abs(float(lat_dy - lat_c)) / 10.0

    # 标签 GeoJSON：仅导出主图要素（附图/图例文字经主图投影会变成错误经纬度，保留在像素 SVG 与 labels_pixel.json）
    label_features = []
    main_labels_for_geo = [f for f in labels if label_group(f, boxes) == "labels"]
    for f in main_labels_for_geo:
        lo, la = fn(f["x"], f["y"])
        props = {
            "kind": "label",
            "text": f["text"],
            "word": f.get("word", f["text"]),
            "angle": f.get("angle", 0.0),
            "orient": f.get("orient", "h"),
            "colorClass": f.get("colorClass", "black"),
            "textLayer": text_color_group(f),
            "score": f.get("score", 0.6),
            "region": f.get("region", "main"),
            "heightPx": round(float(f.get("heightPx", 14)), 2),
            "sizeDeg": round(float(f.get("heightPx", 14)) * deg_per_px_lat * 1.15, 6),
        }
        label_features.append({"type": "Feature", "properties": props, "geometry": {"type": "Point", "coordinates": [round(float(lo), 6), round(float(la), 6)]}})

    # 线 GeoJSON（在经纬度下轻度简化减小体积）
    tol_deg = max(deg_per_px_lon, deg_per_px_lat) * 0.65
    line_features = []
    for kind, ls, wd, rg in tlines:
        if rg != "main":
            continue
        ls_ll = shapely.transform(ls, to_ll, interleaved=False).simplify(tol_deg, preserve_topology=False)
        if ls_ll.is_empty or ls_ll.length < tol_deg:
            continue
        coords = [[round(float(x), 6), round(float(y), 6)] for x, y in ls_ll.coords]
        line_features.append({
            "type": "Feature",
            "properties": {"kind": kind, "widthPx": wd, "widthDeg": round(wd * deg_per_px_lat * 1.4, 6)},
            "geometry": {"type": "LineString", "coordinates": coords},
        })

    # 面 GeoJSON：仅主图
    poly_features = []
    for p in polys:
        if p.get("region", "main") != "main" or p["kind"] == "legend-symbol":
            continue
        pg = shapely.transform(p["poly"], to_ll, interleaved=False).simplify(tol_deg * 1.6, preserve_topology=True)
        if pg.is_empty or pg.area < tol_deg * tol_deg * 4:
            continue
        poly_features.append({
            "type": "Feature",
            "properties": {"kind": p["kind"], "color": p["color"]},
            "geometry": mapping(pg),
        })

    (out_dir / "labels.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": label_features}, ensure_ascii=False), encoding="utf-8")
    (out_dir / "lines.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": line_features}, ensure_ascii=False), encoding="utf-8")
    (out_dir / "polygons.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": poly_features}, ensure_ascii=False), encoding="utf-8")
    (out_dir / "graticule.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": gr.graticule_to_geojson_features(geo, fn)}, ensure_ascii=False), encoding="utf-8")

    # 计算整图四角经纬度包围盒
    corners_lonlat = []
    for px, py in ((inner[0], inner[1]), (inner[2], inner[1]), (inner[2], inner[3]), (inner[0], inner[3])):
        lo, la = fn(px, py)
        corners_lonlat.append([round(float(lo), 4), round(float(la), 4)])
    lons = [c[0] for c in corners_lonlat]
    lats = [c[1] for c in corners_lonlat]
    meta = {
        "slug": slug,
        "title": title,
        "sourceImage": rel_path,
        "pixelSize": [w, h],
        "innerPx": list(inner),
        "boxes": boxes,
        "georefOk": True,
        "georefQuality": st["quality"],
        "georefQualityLabel": st["qualityLabel"],
        "profile": {"features": cfg["features"], "note": cfg.get("note", "")},
        "boundsWgs84": [min(lons), min(lats), max(lons), max(lats)],
        "cornersWgs84": corners_lonlat,
        "degPerPx": [deg_per_px_lon, deg_per_px_lat],
        "georef": st,
        "counts": {
            "labels": len(labels), "labelsMainVisible": len(label_features),
            "labelsMainKept": len(declutter_labels(main_labels_for_geo)),
            "labelsInsetLegend": len(labels) - len(label_features),
            "labelsByColorClass": {
                c: sum(1 for f in labels if f.get("colorClass", "black") == c)
                for c in ("black", "brown", "cyan")
            },
            "lines": len(line_features), "polygons": len(poly_features),
            "lineKinds": {k: sum(1 for f in line_features if f["properties"]["kind"] == k) for k in sorted({f["properties"]["kind"] for f in line_features})},
            "polyKinds": {k: sum(1 for f in poly_features if f["properties"]["kind"] == k) for k in sorted({f["properties"]["kind"] for f in poly_features})},
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 配准校验图：淡黄=检出的未赋值曲线，绿=已验证经线（标经度），橙=已验证纬线（标纬度）
    chk = bgr.copy()
    for poly in gl_lines:
        pts = np.round(np.array(poly)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(chk, [pts], False, (0, 220, 255), 1)
    for lon_val, ls in geo["graticule_lon_lines"]:
        pts = np.round(np.array(ls.coords)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(chk, [pts], False, (20, 175, 20), 2)
        # 在上部放标签
        lx, ly = ls.coords[min(5, len(ls.coords) - 1)]
        cv2.rectangle(chk, (int(lx) - 28, int(ly) - 16), (int(lx) + 32, int(ly) + 8), (255, 255, 255), -1)
        cv2.putText(chk, f"{lon_val:.0f}E", (int(lx) - 25, int(ly) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 120, 15), 2)
    for lat_val, ls in geo["graticule_lat_lines"]:
        pts = np.round(np.array(ls.coords)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(chk, [pts], False, (0, 140, 235), 2)
        lx, ly = ls.coords[min(5, len(ls.coords) - 1)]
        cv2.rectangle(chk, (int(lx) - 10, int(ly) - 24), (int(lx) + 52, int(ly) - 2), (255, 255, 255), -1)
        cv2.putText(chk, f"{lat_val:.0f}N", (int(lx) - 6, int(ly) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 100, 200), 2)
    cv2.imwrite(str(out_dir / "georef_check.jpg"), cv2.resize(chk, (int(w * 0.55), int(h * 0.55))), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return geo


if __name__ == "__main__":
    t0 = time.time()
    slugs = sys.argv[1:] or profiles.all_slugs()
    engine = ot.PaddleTextEngine(ROOT / "models" / "ocr", cpu_threads=8)
    print(f"OCR 引擎加载完成，耗时 {time.time() - t0:.1f}s", flush=True)
    for s in slugs:
        run_georef_for_map(s, engine)
