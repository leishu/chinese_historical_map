#!/usr/bin/env python3
"""导出断线治理前后差异 SVG：并排显示 before/after，并高亮新增连线（红）。

用法: python diff_gaps_svg.py <before.json> <after.json> <pixelSize W H> <out.svg>
只比较 region=main 的 river / river-brown / boundary-major 三类，避免附图干扰。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from shapely.geometry import shape
from shapely.ops import unary_union

KINDS = ("river", "river-brown", "boundary-major")
COLORS = {
    "river": "#1D9E75",
    "river-brown": "#BA7517",
    "boundary-major": "#7F77DD",
}


def load(path: str) -> dict[str, list]:
    data = json.load(open(path, encoding="utf-8"))
    feats = data if isinstance(data, list) else data["features"]
    out = {k: [] for k in KINDS}
    for f in feats:
        rg = f.get("region") or (f.get("properties") or {}).get("region", "main")
        k = f.get("kind") or (f.get("properties") or {}).get("kind")
        if rg == "main" and k in out:
            g = shape(f["geometry"])
            if not g.is_empty:
                out[k].append(g)
    return out


def geom_to_svg(g) -> str:
    if g.is_empty:
        return ""
    parts = []
    stack = [g]
    while stack:
        cur = stack.pop()
        if cur.geom_type == "LineString":
            coords = list(cur.coords)
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            parts.append(f'<polyline points="{pts}" fill="none"/>')
        elif cur.geom_type in ("MultiLineString", "GeometryCollection"):
            stack.extend(cur.geoms)
    return "".join(parts)


def main():
    before_p, after_p, wh, out_p = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    label = sys.argv[5] if len(sys.argv) > 5 else Path(before_p).stem
    if label in ("lines_pixel", "before", "after"):
        label = Path(before_p).resolve().parent.name
    W, H = (float(v) for v in wh.split())
    b, a = load(before_p), load(after_p)
    pane_w, pane_h = 460.0, 720.0
    scale = min(pane_w / W, pane_h / H)
    ox1, ox2, oy = 20.0, 500.0, 60.0
    out_w, out_h = ox2 + pane_w + 20, oy + pane_h + 50

    el = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {out_w:.0f} {out_h:.0f}" width="{out_w:.0f}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="20" y="30" font-size="15" font-family="sans-serif" font-weight="600">断线治理前后对比 · {label}（主图 · river / river-brown / boundary-major）</text>',
        f'<text x="{ox1}" y="50" font-size="13" font-family="sans-serif">改动前（基线）</text>',
        f'<text x="{ox2}" y="50" font-size="13" font-family="sans-serif">改动后（断口治理）</text>',
    ]
    for ox, data in ((ox1, b), (ox2, a)):
        for k in KINDS:
            el.append(f'<g transform="translate({ox},{oy}) scale({scale:.6f})" stroke="{COLORS[k]}" stroke-width="{0.8 / scale:.2f}" stroke-opacity="0.75" stroke-linecap="round">')
            for g in data[k]:
                el.append(geom_to_svg(g))
            el.append("</g>")
        el.append(f'<rect x="{ox}" y="{oy}" width="{W * scale:.1f}" height="{H * scale:.1f}" fill="none" stroke="#888" stroke-width="0.5"/>')

    # 在 after 面板上高亮「新增连线」：after 中未被 before 缓冲带覆盖的几何
    g_add = {}
    for k in KINDS:
        bu = unary_union(b[k]).buffer(1.6) if b[k] else None
        au = unary_union(a[k]) if a[k] else None
        g_add[k] = au.difference(bu) if (au is not None and bu is not None) else None
    el.append(f'<g transform="translate({ox2},{oy}) scale({scale:.6f})" stroke="#E24B4A" stroke-width="{1.8 / scale:.2f}" stroke-linecap="round">')
    for k in KINDS:
        if g_add[k] is not None and not g_add[k].is_empty:
            el.append(geom_to_svg(g_add[k]))
    el.append("</g>")

    el.append(f'<text x="{ox1}" y="{out_h - 18}" font-size="12" font-family="sans-serif">绿=青河 · 橙=棕河 · 紫=主界 · 红=改动后新增连接（未被基线 1.6px 缓冲带覆盖）</text>')
    el.append("</svg>")
    Path(out_p).write_text("".join(el), encoding="utf-8")
    print("wrote", out_p, "added_len:", {k: round(v.length, 1) if v is not None and not v.is_empty else 0 for k, v in g_add.items()})


if __name__ == "__main__":
    main()
