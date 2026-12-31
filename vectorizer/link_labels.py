#!/usr/bin/env python3
"""低风险文字-要素空间弱关联，输出 relations.json，不修改现有 GeoJSON。

第一轮范围（严格不含政区面化）：
- 青字 → 最近 river / lake；
- 棕字 → 最近 river-brown / boundary-admin；
- 黑字 → 地名点定位 + 最近任意线/面的弱关联（低置信，供人工抽检）；
- 同字色先验 + 距离惩罚，输出 link_confidence 与可追溯 rules。
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

from shapely.geometry import Point, shape
from shapely.strtree import STRtree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import feature_ids
import profiles

THRESHOLDS = {"cyan": 140.0, "brown": 140.0, "black": 60.0}
TARGETS = {
    "cyan": {"river", "lake"},
    "brown": {"river-brown", "boundary-admin"},
    "black": None,  # 任意线/面，弱关联
}
RELATION = {
    "cyan": "water_name_for_feature",
    "brown": "modern_name_for_feature",
    "black": "weak_near_feature",
}


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def link_for_map(slug: str) -> dict:
    out_dir = HERE / "out" / slug
    meta = _load(out_dir / "meta.json") or {}
    labels = (_load(out_dir / "labels.geojson") or {}).get("features", [])
    lines = (_load(out_dir / "lines.geojson") or {}).get("features", [])
    polys = (_load(out_dir / "polygons.geojson") or {}).get("features", [])

    dpp = meta.get("degPerPx") or [0.004, 0.004]
    deg_per_px = math.sqrt((float(dpp[0]) ** 2 + float(dpp[1]) ** 2) / 2.0) or 0.004

    targets = []
    for f in lines + polys:
        p = f.get("properties", {})
        try:
            g = shape(f["geometry"])
        except Exception:
            continue
        if g.is_empty:
            continue
        targets.append((p.get("id"), p.get("kind"), g))
    tree = STRtree([t[2] for t in targets]) if targets else None
    target_px_ref = {f.get("properties", {}).get("id"): f.get("properties", {}).get("px_ref") for f in lines + polys}

    links, unlinked = [], []
    for f in labels:
        p = f.get("properties", {})
        cc = p.get("colorClass", "black")
        fid = p.get("id")
        try:
            pt = Point(f["geometry"]["coordinates"])
        except Exception:
            continue
        allowed = TARGETS.get(cc)
        cands = [i for i, t in enumerate(targets) if allowed is None or t[1] in allowed]
        if not tree or not cands:
            unlinked.append({"label_id": fid, "label_text": p.get("text", ""), "colorClass": cc, "reason": "no_candidate_layer"})
            continue
        idx = tree.nearest(pt)
        idx = int(idx)
        if idx not in cands:
            # 在允许图层内重新找最近
            best = min(cands, key=lambda i: targets[i][2].distance(pt))
            idx = best
        tid, tkind, tgeom = targets[idx]
        dist_deg = float(pt.distance(tgeom))
        dist_px = round(dist_deg / deg_per_px, 1)
        max_d = THRESHOLDS.get(cc, 60.0)
        if dist_px > max_d:
            unlinked.append({
                "label_id": fid, "label_text": p.get("text", ""), "colorClass": cc,
                "reason": "beyond_distance_threshold", "nearest_kind": tkind, "distance_px_approx": dist_px,
            })
            continue
        rules = [f"{cc}_color_prior", "nearest_feature"]
        if dist_px <= 30:
            conf = "high" if cc != "black" else "medium"
            rules.append("close_distance")
        elif dist_px <= 80:
            conf = "medium" if cc != "black" else "low"
            rules.append("moderate_distance")
        else:
            conf = "low"
            rules.append("far_distance")
        if cc == "black":
            rules.append("weak_association_no_admin_polygon")
        links.append({
            "label_id": fid,
            "label_text": p.get("text", ""),
            "colorClass": cc,
            "target_id": tid,
            "target_kind": tkind,
            "relation": RELATION.get(cc, "weak_near_feature"),
            "distance_px_approx": dist_px,
            "link_confidence": conf,
            "rules": rules,
            "label_px_ref": p.get("px_ref"),
            "target_px_ref": target_px_ref.get(tid),
        })

    by_color = {c: sum(1 for l in links if l["colorClass"] == c) for c in ("black", "brown", "cyan")}
    report = {
        "slug": slug,
        "pipelineVersion": feature_ids.PIPELINE_VERSION,
        "builtAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "policy": "low_risk_color_prior_only; admin_polygon_linking_excluded",
        "stats": {
            "labels": len(labels), "linked": len(links), "unlinked": len(unlinked),
            "linkedByColorClass": by_color,
            "lowConfidence": sum(1 for l in links if l["link_confidence"] == "low"),
        },
        "links": links,
        "unlinked": unlinked,
    }
    (out_dir / "relations.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    slugs = [a for a in sys.argv[1:] if not a.startswith("-")] or profiles.all_slugs()
    for s in slugs:
        r = link_for_map(s)
        print(f"[{s}] relations linked={r['stats']['linked']}/{r['stats']['labels']} "
              f"lowConf={r['stats']['lowConfidence']} byColor={r['stats']['linkedByColorClass']}", flush=True)
