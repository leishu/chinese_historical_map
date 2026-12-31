#!/usr/bin/env python3
"""轻量级 report-only 质检阶段（不阻断导出）。

硬性低误报检查（失败时 status=warn，但不修改任何 GeoJSON / meta）：
- GeoJSON schema 合法；
- 空几何 / 零长度线 / 空面；
- 重复 id（同类及跨类）；
- 经纬度范围、主图边界越界；
- 属性字段完整性（id / px_ref / confidence / kind）；
- meta.json 与导出 GeoJSON 的计数一致性（以导出结果为准）。

软性观察指标只记录数值，不作门禁：
- 逐要素自相交 / 非简单线、重复点 / 极短段；
- 面有效性、面积分布、面重叠；
- 湖面与河线重叠率、名称缺失率、低置信比例；
- id 稳定性（与上一次报告快照对比）。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

from shapely.geometry import shape
from shapely.strtree import STRtree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import feature_ids
import profiles

GEO_FILES = ("lines.geojson", "polygons.geojson", "labels.geojson")
REQUIRED_PROPS = ("id", "kind", "px_ref", "confidence")
BOUNDS_TOL_DEG = 0.25  # 主图边界越界容差，容忍边缘渲染与简化误差


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_schema(doc, name: str, issues: list[dict]) -> list[dict]:
    if not isinstance(doc, dict) or doc.get("type") != "FeatureCollection" or not isinstance(doc.get("features"), list):
        issues.append({"check": "schema", "layer": name, "detail": "非合法 FeatureCollection"})
        return []
    feats = doc["features"]
    for i, f in enumerate(feats):
        if not isinstance(f, dict) or f.get("type") != "Feature" or not isinstance(f.get("geometry"), dict) or not isinstance(f.get("properties"), dict):
            issues.append({"check": "schema", "layer": name, "index": i, "detail": "Feature 结构缺失"})
    return feats


def _check_bound(coords, name: str, i: int, issues: list[dict]) -> None:
    stack = [coords]
    while stack:
        c = stack.pop()
        if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
            lo, la = float(c[0]), float(c[1])
            if not (-180 <= lo <= 180 and -90 <= la <= 90):
                issues.append({"check": "coord_range", "layer": name, "index": i, "detail": f"经纬度越界 {[lo, la]}"})
                return
        elif isinstance(c, (list, tuple)):
            stack.extend(c)


def _out_of_bounds(coords, bounds: list[float], tol: float) -> bool:
    x0, y0, x1, y1 = bounds[0] - tol, bounds[1] - tol, bounds[2] + tol, bounds[3] + tol
    stack = [coords]
    while stack:
        c = stack.pop()
        if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
            if not (x0 <= float(c[0]) <= x1 and y0 <= float(c[1]) <= y1):
                return True
        elif isinstance(c, (list, tuple)):
            stack.extend(c)
    return False


def run_qc_for_map(slug: str) -> dict:
    out_dir = HERE / "out" / slug
    meta = _load_json(out_dir / "meta.json")
    issues: list[dict] = []
    docs: dict[str, list[dict]] = {}
    geoms: dict[str, list] = {}

    if not isinstance(meta, dict):
        issues.append({"check": "meta", "layer": "meta.json", "detail": "缺失或不可解析"})
        meta = {}

    if not meta.get("georefOk"):
        return {
            "slug": slug, "pipelineVersion": feature_ids.PIPELINE_VERSION,
            "checkedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
            "status": "warn", "blocking": False,
            "hardIssues": issues + [{"check": "georef", "layer": "meta.json", "detail": "georefOk=false，跳过导出检查"}],
            "counts": {}, "observations": {}, "idStability": {},
        }

    for fn in GEO_FILES:
        doc = _load_json(out_dir / fn)
        feats = _check_schema(doc, fn, issues)
        docs[fn] = feats
        gs = []
        for i, f in enumerate(feats):
            props = f.get("properties", {})
            geom = f.get("geometry", {})
            for k in REQUIRED_PROPS:
                if k not in props or props[k] is None:
                    issues.append({"check": "required_prop", "layer": fn, "index": i, "detail": f"缺少 {k}"})
            if not isinstance(props.get("id"), str) or not props["id"]:
                issues.append({"check": "id_format", "layer": fn, "index": i, "detail": "id 非非空字符串"})
            pr = props.get("px_ref")
            if not (isinstance(pr, list) and len(pr) == 2 and all(_is_number(v) for v in pr)):
                issues.append({"check": "px_ref", "layer": fn, "index": i, "detail": "px_ref 非 [x,y] 数值对"})
            cf = props.get("confidence")
            if not (isinstance(cf, dict) and cf.get("level") in ("low", "medium", "high") and isinstance(cf.get("rules"), list)):
                issues.append({"check": "confidence", "layer": fn, "index": i, "detail": "confidence 结构不合法"})
            gtype = geom.get("type")
            coords = geom.get("coordinates")
            if gtype not in ("Point", "LineString", "Polygon", "MultiLineString", "MultiPolygon") or coords is None:
                issues.append({"check": "geometry_type", "layer": fn, "index": i, "detail": f"几何类型非法 {gtype}"})
                gs.append(None)
                continue
            _check_bound(coords, fn, i, issues)
            ref_bounds = meta.get("boundsWgs84Sampled") or meta.get("boundsWgs84")
            if ref_bounds and _out_of_bounds(coords, ref_bounds, BOUNDS_TOL_DEG):
                issues.append({"check": "main_bounds", "layer": fn, "index": i, "detail": "超出主图投影包络"})
            try:
                g = shape(geom)
            except Exception as e:
                issues.append({"check": "geometry_parse", "layer": fn, "index": i, "detail": str(e)})
                gs.append(None)
                continue
            if g.is_empty:
                issues.append({"check": "empty_geometry", "layer": fn, "index": i, "detail": "空几何"})
            elif fn == "lines.geojson" and g.length <= 0:
                issues.append({"check": "zero_length_line", "layer": fn, "index": i, "detail": "零长度线"})
            elif fn == "polygons.geojson" and g.area <= 0:
                issues.append({"check": "empty_polygon", "layer": fn, "index": i, "detail": "零面积面"})
            gs.append(g)
        geoms[fn] = gs

    # 重复 id：分图层与全局
    seen: dict[str, str] = {}
    for fn in GEO_FILES:
        for i, f in enumerate(docs[fn]):
            fid = f.get("properties", {}).get("id")
            if not isinstance(fid, str) or not fid:
                continue
            if fid in seen:
                issues.append({
                    "check": "duplicate_id", "layer": fn, "index": i,
                    "detail": f"id 重复 {fid}（首次出现于 {seen[fid]}）",
                })
            else:
                seen[fid] = f"{fn}#{i}"

    # 导出/meta 计数一致性：严格按导出结果口径
    counts = meta.get("counts") or {}
    pairs = [
        ("lines.geojson", "lines", "lineKinds"),
        ("polygons.geojson", "polygons", "polyKinds"),
        ("labels.geojson", "labelsMainVisible", None),
    ]
    for fn, meta_key, kind_key in pairs:
        actual = len(docs.get(fn, []))
        expected = counts.get(meta_key)
        if expected is not None and actual != expected:
            issues.append({"check": "count_mismatch", "layer": fn, "detail": f"导出 {actual} vs meta.counts.{meta_key}={expected}"})
        if kind_key and isinstance(counts.get(kind_key), dict):
            ksum = sum(counts[kind_key].values())
            if actual != ksum:
                issues.append({"check": "count_mismatch", "layer": fn, "detail": f"导出 {actual} vs sum(meta.counts.{kind_key})={ksum}"})

    # ---- 软性观察指标（不触发 warn）----
    obs: dict = {}
    lf, pf, tf = docs["lines.geojson"], docs["polygons.geojson"], docs["labels.geojson"]
    lg, pg, tg = geoms["lines.geojson"], geoms["polygons.geojson"], geoms["labels.geojson"]

    non_simple = 0
    dup_points = 0
    short_segments = 0
    for g in lg:
        if g is None or g.is_empty:
            continue
        if not g.is_simple:
            non_simple += 1
        coords = list(g.coords)
        for a, b in zip(coords, coords[1:]):
            if a == b:
                dup_points += 1
            elif (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 < 1e-12:
                short_segments += 1
    obs["lines"] = {"non_simple": non_simple, "duplicate_points": dup_points, "degenerate_segments": short_segments}

    invalid_polys = 0
    areas = []
    for g in pg:
        if g is None or g.is_empty:
            continue
        if not g.is_valid:
            invalid_polys += 1
        areas.append(float(g.area))
    poly_overlaps = 0
    valid_idx = [i for i, g in enumerate(pg) if g is not None and not g.is_empty and g.is_valid and g.geom_type == "Polygon"]
    if len(valid_idx) > 1:
        tree = STRtree([pg[i] for i in valid_idx])
        for pos, i in enumerate(valid_idx):
            for j in tree.query(pg[i]):
                j = int(j)
                if j <= pos:
                    continue
                if pg[i].intersection(pg[j]).area > 1e-10:
                    poly_overlaps += 1
    obs["polygons"] = {
        "invalid": invalid_polys,
        "overlap_pairs": poly_overlaps,
        "area_min": round(min(areas), 10) if areas else None,
        "area_median": round(sorted(areas)[len(areas) // 2], 10) if areas else None,
        "area_max": round(max(areas), 10) if areas else None,
    }

    # 湖面与河线重叠率（河线落在湖面 buffer 内的长度占比）
    lake_geoms = [g for f, g in zip(pf, pg) if f.get("properties", {}).get("kind") == "lake" and g is not None and not g.is_empty]
    river_geoms = [g for f, g in zip(lf, lg) if f.get("properties", {}).get("kind") == "river" and g is not None and not g.is_empty]
    if lake_geoms and river_geoms:
        from shapely.ops import unary_union
        lake_u = unary_union(lake_geoms).buffer(1e-5)
        r_tot = sum(g.length for g in river_geoms)
        r_in = sum(g.intersection(lake_u).length for g in river_geoms)
        obs["lake_river_overlap_frac"] = round(r_in / max(r_tot, 1e-12), 4)
    else:
        obs["lake_river_overlap_frac"] = None

    blank_names = sum(1 for f in tf if not str(f.get("properties", {}).get("text", "")).strip())
    obs["label_blank_name_rate"] = round(blank_names / max(1, len(tf)), 4)
    all_confs = [f["properties"]["confidence"] for fn in GEO_FILES for f in docs[fn] if isinstance(f["properties"].get("confidence"), dict)]
    low = sum(1 for c in all_confs if c.get("level") == "low")
    obs["low_confidence_count"] = low
    obs["low_confidence_rate"] = round(low / max(1, len(all_confs)), 4)
    obs["pixel_cache_counts"] = {
        fn: len(_load_json(out_dir / fn) or [])
        for fn in ("lines_pixel.json", "polygons_pixel.json", "labels_pixel.json")
    }

    # id 稳定性：与上一次快照对比，快照单独存，避免报告膨胀
    snap_path = out_dir / "qc_id_snapshot.json"
    prev = _load_json(snap_path) or []
    curr = sorted(seen.keys())
    prev_set, curr_set = set(prev), set(curr)
    stability = {
        "previous_count": len(prev_set), "current_count": len(curr_set),
        "added": len(curr_set - prev_set), "removed": len(prev_set - curr_set),
        "retained": len(prev_set & curr_set),
        "note": "id 变化可能来自配准重跑（不应变化）或阶段 2 提取算法调整（预期变化）",
    }
    snap_path.write_text(json.dumps(curr, ensure_ascii=False), encoding="utf-8")
    obs["idStability"] = stability

    report = {
        "slug": slug,
        "pipelineVersion": feature_ids.PIPELINE_VERSION,
        "checkedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "warn" if issues else "pass",
        "blocking": False,
        "hardIssueCount": len(issues),
        "hardIssues": issues[:200],
        "counts": {
            fn: {
                "exported": len(docs[fn]),
                "meta": counts.get({"lines.geojson": "lines", "polygons.geojson": "polygons", "labels.geojson": "labelsMainVisible"}[fn]),
            }
            for fn in GEO_FILES
        },
        "observations": obs,
    }
    (out_dir / "qc_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    slugs = [a for a in sys.argv[1:] if not a.startswith("-")]
    slugs = slugs or profiles.all_slugs()
    for s in slugs:
        r = run_qc_for_map(s)
        print(f"[{s}] qc status={r['status']} hardIssues={r['hardIssueCount']} "
              f"lowConf={r['observations'].get('low_confidence_rate')} "
              f"idStable(added/removed)={r['observations'].get('idStability', {}).get('added')}/"
              f"{r['observations'].get('idStability', {}).get('removed')}", flush=True)
