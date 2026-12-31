#!/usr/bin/env python3
"""2× 放大补检：找回阶段 1 在 1200 tile 下漏检的小字/单字框，仅用于去字底图。

阶段 1 的检测以 1200×1200 tile 原尺度推理，地图上 10px 上下的单字（尤其青色水系名、湖名）
容易被漏检。本脚本把原图切成 600×600 tile 后放大 2× 再送检测，收集阶段 1 未覆盖的新框，
用识别置信度过滤后写入 `out/<slug>/ocr_supplement_items.json`（不改动阶段 1 缓存与下游产物）。

用法: python supplement_ocr_boxes.py [slug ...] [--scale 2] [--tile 600] [--overlap 100]
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_ROOT = HERE / "out"
sys.path.insert(0, str(HERE))
import ocr_text as ot
import profiles

REC_MIN = 0.50  # 补检框的识别置信度下限（滤掉线条/符号误检）


def detect_upscaled(engine: ot.PaddleTextEngine, bgr: np.ndarray, tile: int = 600, overlap: int = 100, scale: float = 2.0) -> list[tuple[np.ndarray, float]]:
    h, w = bgr.shape[:2]
    stride = tile - overlap
    xs = sorted(set(list(range(0, max(1, w - overlap), stride)) + ([max(0, w - tile)] if w > tile else [])))
    ys = sorted(set(list(range(0, max(1, h - overlap), stride)) + ([max(0, h - tile)] if h > tile else [])))
    all_ps: list[tuple[np.ndarray, float]] = []
    for y0 in ys:
        for x0 in xs:
            crop = bgr[y0 : y0 + tile, x0 : x0 + tile]
            ch, cw = crop.shape[:2]
            if cw < tile or ch < tile:
                crop = cv2.copyMakeBorder(crop, 0, tile - ch, 0, tile - cw, cv2.BORDER_CONSTANT, value=ot.PAPER_BG)
            up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            res = list(engine.det.predict(up, batch_size=1))[0]
            for p, s in zip(res["dt_polys"], res["dt_scores"]):
                if float(s) < 0.40:
                    continue
                poly = np.asarray(p, dtype=np.float32).reshape(4, 2) / scale
                poly[:, 0] += x0
                poly[:, 1] += y0
                all_ps.append((poly, float(s)))
    return engine.nms_polys(all_ps, iou_thr=0.40)


def supplement_for_map(slug: str, rel_path: str, force: bool = False, scale: float = 2.0, tile: int = 600, overlap: int = 100, out_name: str = "ocr_supplement_items.json") -> dict:
    out_dir = OUT_ROOT / slug
    out_path = out_dir / out_name
    if not force and out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[{slug}] {out_name} 已存在：{len(data)} 条（--force 重跑）", flush=True)
        return {"slug": slug, "items": len(data)}

    bgr = cv2.imread(str(ROOT / "original" / rel_path))
    if bgr is None:
        raise FileNotFoundError(rel_path)
    base_items = json.loads((out_dir / "ocr_items.json").read_text(encoding="utf-8"))
    base_polys = [Polygon(it["poly"]) for it in base_items]
    tree = STRtree(base_polys)
    base_centers = np.array([[p.centroid.x, p.centroid.y] for p in base_polys]) if base_polys else np.zeros((0, 2))

    t0 = time.time()
    engine = ot.PaddleTextEngine(ROOT / "models" / "ocr", cpu_threads=8)
    cands = detect_upscaled(engine, bgr, tile=tile, overlap=overlap, scale=scale)

    new_ps: list[tuple[np.ndarray, float]] = []
    for poly, s in cands:
        p = Polygon(poly)
        c = p.centroid
        covered = False
        for j in tree.query(c.buffer(2.0)):
            bp = base_polys[int(j)]
            if bp.contains(c) or bp.buffer(2.0).contains(c):
                covered = True
                break
            inter = p.intersection(bp).area
            if inter / max(1.0, min(p.area, bp.area)) > 0.5:
                covered = True
                break
        if not covered:
            new_ps.append((poly, s))

    if new_ps:
        cand_items = [ot.BoxItem(poly=p, det_score=s) for p, s in new_ps]
        engine.recognize_boxes(bgr, cand_items)
        kept = []
        for it in cand_items:
            txt = (it.text or "").strip()
            if it.rec_score < REC_MIN or not txt or ot.is_noise_text(txt):
                continue
            # 单字符拉丁字母/数字多为城市圆点、岛屿等符号的误识别，只保留含汉字或度数符号的
            if not (re.search(r"[\u4e00-\u9fff]", txt) or "°" in txt):
                continue
            it.color = ot.ink_color_class(bgr, it.poly, profiles.get_profile(slug).get("ink_color"))
            kept.append({
                "poly": np.round(it.poly, 1).tolist(),
                "det_score": round(float(it.det_score), 4),
                "text": txt,
                "rec_score": round(float(it.rec_score), 4),
                "color": it.color,
            })
    else:
        kept = []

    out_path.write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"[{slug}] 补检：det 候选 {len(cands)} → 未覆盖 {len(new_ps)} → 识别通过 {len(kept)}，"
        f"耗时 {time.time() - t0:.1f}s",
        flush=True,
    )
    return {"slug": slug, "candidates": len(cands), "uncovered": len(new_ps), "items": len(kept)}



def merge_supplements(slug: str) -> None:
    """把 ocr_supplement_*.json（多轮补检）合并去重写入 ocr_supplement_items.json。"""
    out_dir = OUT_ROOT / slug
    files = sorted(f for f in out_dir.glob("ocr_supplement_*.json") if f.name != "ocr_supplement_items.json")
    merged: list[dict] = []
    for f in files:
        items = json.loads(f.read_text(encoding="utf-8"))
        for it in items:
            c = np.asarray(it["poly"], dtype=np.float32).mean(axis=0)
            dup = False
            for m in merged:
                mc = np.asarray(m["poly"], dtype=np.float32).mean(axis=0)
                if float(np.hypot(c[0] - mc[0], c[1] - mc[1])) < 8.0:
                    dup = True
                    if float(it.get("rec_score", 0)) > float(m.get("rec_score", 0)):
                        m.update(it)
                    break
            if not dup:
                merged.append(dict(it))
    (out_dir / "ocr_supplement_items.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"[{slug}] 合并补检：{len(files)} 份 → {len(merged)} 条", flush=True)


def main() -> None:
    raw = [a for a in sys.argv[1:]]
    force = "--force" in raw
    merge = "--merge" in raw
    scale, tile, overlap = 2.0, 600, 100
    out_name = "ocr_supplement_items.json"
    slugs = []
    i = 0
    while i < len(raw):
        a = raw[i]
        if a == "--scale":
            scale = float(raw[i + 1]); i += 2; continue
        if a == "--tile":
            tile = int(raw[i + 1]); i += 2; continue
        if a == "--overlap":
            overlap = int(raw[i + 1]); i += 2; continue
        if a == "--out":
            out_name = raw[i + 1]; i += 2; continue
        if a not in ("--force", "--merge"):
            slugs.append(a)
        i += 1
    targets = [(s, profiles.get_target(s)[0]) for s in profiles.all_slugs()]
    if slugs:
        targets = [t for t in targets if t[0] in slugs] or [(slugs[0], profiles.get_target(slugs[0])[0])]
    for slug, rel in targets:
        if merge:
            merge_supplements(slug)
        else:
            supplement_for_map(slug, rel, force=force, scale=scale, tile=tile, overlap=overlap, out_name=out_name)


if __name__ == "__main__":
    main()
