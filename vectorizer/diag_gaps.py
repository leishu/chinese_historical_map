#!/usr/bin/env python3
"""断口诊断：统计各类线的候选断口、端点间隙、短段与误连代理指标。

用法: python diag_gaps.py <lines_pixel.json> [--region main] [--out metrics.json]
前后对比请用同一套参数，保证口径一致。
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.strtree import STRtree

KINDS = ("river", "river-brown", "boundary-major", "boundary-admin",
         "coastline-modern", "coastline-ancient", "purple", "swamp")


def tangent(pts, at_start: bool, walk: float = 14.0):
    seq = pts if at_start else list(reversed(pts))
    x0, y0 = seq[0]
    acc, ref, prev = 0.0, seq[-1], seq[0]
    for p in seq[1:]:
        acc += math.hypot(p[0] - prev[0], p[1] - prev[1])
        prev = p
        if acc >= walk:
            ref = p
            break
    dx, dy = x0 - ref[0], y0 - ref[1]
    n = math.hypot(dx, dy) or 1.0
    return (x0, y0), (dx / n, dy / n)


def analyze(features: list[dict]) -> dict:
    by_kind = defaultdict(list)
    for it in features:
        g = shape(it["geometry"])
        if g.geom_type == "LineString" and not g.is_empty:
            by_kind[it["kind"]].append(g)

    # 用于误连代理：所有非 swamp 线的整体自交/互交数
    all_geom = [g for k, gs in by_kind.items() if k != "swamp" for g in gs]
    tree = STRtree(all_geom)
    cross_pairs = 0
    for i, g in enumerate(all_geom):
        for j in tree.query(g):
            if j <= i:
                continue
            if g.intersects(all_geom[j]):
                cross_pairs += 1

    out: dict = {"_crossings_all_lines": cross_pairs, "kinds": {}}
    for kind in KINDS:
        geoms = by_kind.get(kind) or []
        if not geoms:
            continue
        chains = [list(g.coords) for g in geoms]
        eps = []
        for cid, pts in enumerate(chains):
            p, u = tangent(pts, True)
            eps.append((cid, p, u))
            p, u = tangent(pts, False)
            eps.append((cid, p, u))
        coords = np.array([e[1] for e in eps])
        pairs = cKDTree(coords).query_pairs(60.0)
        cnt = Counter()
        for ia, ib in pairs:
            ca, pa, ua = eps[ia]
            cb, pb, ub = eps[ib]
            if ca == cb:
                continue
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            d = math.hypot(dx, dy)
            if d < 1:
                continue
            nx, ny = dx / d, dy / d
            a1 = ua[0] * nx + ua[1] * ny
            a2 = -(ub[0] * nx + ub[1] * ny)
            ang = max(math.degrees(math.acos(max(-1, min(1, a1)))),
                      math.degrees(math.acos(max(-1, min(1, a2)))))
            if a1 > 0 and a2 > 0 and ang <= 42 and d <= 38:
                cnt["A_straight_gap"] += 1
            elif a1 > 0 and a2 > 0 and ang <= 70 and d <= 60:
                cnt["B_curved_gap"] += 1
            elif a1 > 0 and a2 > 0:
                cnt["C_other_bidirectional"] += 1
            else:
                cnt["D_junction"] += 1
        lengths = [g.length for g in geoms]
        out["kinds"][kind] = {
            "segments": len(geoms),
            "total_len_px": round(sum(lengths), 1),
            "short_lt50": sum(x < 50 for x in lengths),
            "short_lt30": sum(x < 30 for x in lengths),
            "endpoints": len(eps),
            "A_straight_gap": cnt["A_straight_gap"],
            "B_curved_gap": cnt["B_curved_gap"],
            "gap_candidates_AB": cnt["A_straight_gap"] + cnt["B_curved_gap"],
            "D_junction": cnt["D_junction"],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--region", default="all", help="all 或 main")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    data = json.load(open(args.path, encoding="utf-8"))
    feats = data if isinstance(data, list) else data["features"]
    if args.region != "all":
        feats = [f for f in feats if (f.get("region") or (f.get("properties") or {}).get("region", "main")) == args.region]
    res = analyze(feats)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(txt)
        print("wrote", args.out)
    else:
        print(txt)


if __name__ == "__main__":
    main()
