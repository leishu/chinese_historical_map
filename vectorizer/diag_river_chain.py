#!/usr/bin/env python3
"""诊断：主图 extract_lines 两种河流层（river / river-brown）与 boundary-admin 的产出概览，
用于修改河流链路前后对比（不写缓存，只打印统计）。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vectorizer"))
import frame_grid as fg
import lines as L
import profiles

OUT_ROOT = ROOT / "vectorizer" / "out"


def run(slug: str, with_lines: bool = False) -> dict:
    rel, _ = profiles.get_target(slug)
    cfg = profiles.get_profile(slug)
    bgr = cv2.imread(str(ROOT / "original" / rel))
    h, w = bgr.shape[:2]
    out_dir = OUT_ROOT / slug
    inner = fg.detect_outer_frame(bgr)
    inner = tuple(inner) if inner else (0, 0, w, h)
    boxes = json.loads((out_dir / "boxes.json").read_text(encoding="utf-8"))
    ocr_items = json.loads((out_dir / "ocr_items.json").read_text(encoding="utf-8"))
    tmask_p = out_dir / "text_mask.png"
    text_mask = cv2.imread(str(tmask_p), cv2.IMREAD_GRAYSCALE) if tmask_p.exists() else None
    vg = []
    ver_p = out_dir / "graticule_verified_px.json"
    if ver_p.exists():
        for coords in json.loads(ver_p.read_text(encoding="utf-8")):
            if len(coords) >= 2:
                vg.append(LineString(coords))
    tlines, stats = L.extract_lines(bgr, inner, boxes, text_mask=text_mask, ocr_items=ocr_items,
                                    region_tag="main", verified_grid=vg, cfg=cfg)
    lens: dict[str, list[float]] = {}
    for k, ls, _wd, _rg in tlines:
        lens.setdefault(k, []).append(round(ls.length, 1))
    out = {"stats": stats, "lengths": lens}
    if with_lines:
        out["lines"] = tlines
    return out


if __name__ == "__main__":
    slugs = [a for a in sys.argv[1:] if not a.startswith("-")] or profiles.all_slugs()
    out = {}
    for s in slugs:
        r = run(s)
        out[s] = r
        st = r["stats"]
        print(f"[{s}] counts={st['lineCounts']} bridges={st['bridges']}")
        for k in ("river", "river-brown", "boundary-admin"):
            v = sorted(r["lengths"].get(k, []), reverse=True)
            print(f"   {k}: n={len(v)} sum={round(sum(v),1)} top={v[:8]}")
    if "--json" in sys.argv:
        # 遵循 README 的 TMPDIR 约定（本机 /tmp 仅 10MB tmpfs），并主动创建目录
        tmp_root = Path(os.environ.get("TMPDIR") or "/home/leishu/workspace/.tmp")
        dg_dir = tmp_root / "dg"
        dg_dir.mkdir(parents=True, exist_ok=True)
        (dg_dir / "river_chain.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
