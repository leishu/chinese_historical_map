#!/usr/bin/env python3
"""阶段 1.5：去字底图 —— 基于阶段 1 OCR 框，把地图上的文字墨迹从原图擦除并修补纸底。

设计要点：
- 不去整块矩形框（会把框内的线一起挖断），而是在每个 OCR 框内只挑「字墨迹」：
  1) 框内像素 L 低于局部纸色中位（暗笔画）；2) 再按框内暗像素的主色 (LAB a*, b* 中位)
     做色相容差筛选，只擦与该框文字同色的像素，保留经过字框的其它颜色线条。
- 字墨迹膨胀 2px 覆盖抗锯齿边缘，再用 Telea inpaint 回填。
- 只使用阶段 1 已产出的 OCR 框，不新增检框；OCR 漏检的极少数小字会残留（见 stats 与报告说明）。

用法: python run_text_removal_stage.py [slug ...] [--force] [--dilate 2] [--radius 3]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_ROOT = HERE / "out"

sys.path.insert(0, str(HERE))
import profiles

DEFAULT_DILATE_PX = 2
DEFAULT_INPAINT_RADIUS = 3
COLOR_TOL_AB = 22.0  # 与框内主色在 (a*, b*) 上的最大容差
L_DARK_DELTA = 10.0  # 暗于局部纸色中位的裕量
L_DARK_CAP = 212.0  # 绝对亮度上限，避免浅纸色区域把纸纹当墨


def build_text_ink_mask(bgr: np.ndarray, items: list[dict]) -> tuple[np.ndarray, dict]:
    """按 OCR 框逐个提取字墨迹，返回 (二值掩膜 0/1, 统计)。"""
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[:, :, 0], lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0
    mask = np.zeros((h, w), np.uint8)
    per_color: dict[str, dict] = {}
    covered_items = 0

    for it in items:
        poly = it.get("poly")
        if not poly:
            continue
        pts = np.asarray(poly, dtype=np.float32)
        if pts.shape[0] < 3:
            continue
        x0 = max(0, int(np.floor(pts[:, 0].min())) - 1)
        y0 = max(0, int(np.floor(pts[:, 1].min())) - 1)
        x1 = min(w, int(np.ceil(pts[:, 0].max())) + 2)
        y1 = min(h, int(np.ceil(pts[:, 1].max())) + 2)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        local = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(local, [(pts - [x0, y0]).reshape(-1, 1, 2).astype(np.int32)], 1)
        subL = L[y0:y1, x0:x1]
        vals = subL[local > 0]
        if len(vals) < 4:
            continue
        med = float(np.median(vals))
        dark = (subL < min(med - L_DARK_DELTA, L_DARK_CAP)) & (local > 0)
        if int(dark.sum()) < 5:
            continue
        subA = A[y0:y1, x0:x1]
        subB = B[y0:y1, x0:x1]
        ma = float(np.median(subA[dark]))
        mb = float(np.median(subB[dark]))
        dist = np.sqrt((subA - ma) ** 2 + (subB - mb) ** 2)
        m = (dark & (dist < COLOR_TOL_AB)).astype(np.uint8)
        mask[y0:y1, x0:x1] |= m
        covered_items += 1
        cc = it.get("color") or "unknown"
        st = per_color.setdefault(cc, {"items": 0, "inkPx": 0})
        st["items"] += 1
        st["inkPx"] += int(m.sum())

    stats = {
        "items": len(items),
        "itemsWithInk": covered_items,
        "rawInkPx": int(mask.sum()),
        "perColor": per_color,
    }
    return mask, stats


def remove_text_for_map(
    slug: str,
    rel_path: str,
    force: bool = False,
    dilate_px: int = DEFAULT_DILATE_PX,
    inpaint_radius: int = DEFAULT_INPAINT_RADIUS,
) -> dict:
    out_dir = OUT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = ROOT / "original" / rel_path
    ocr_path = out_dir / "ocr_items.json"
    if not ocr_path.exists():
        raise FileNotFoundError(f"[{slug}] 缺少 OCR 产物 {ocr_path}，请先运行阶段 1")

    bgr = cv2.imread(str(src_path))
    if bgr is None:
        raise FileNotFoundError(f"无法读取原图 {src_path}")
    items = json.loads(ocr_path.read_text(encoding="utf-8"))
    # 可选：2× 放大补检框（supplement_ocr_boxes.py），仅补召回、不改阶段 1 缓存
    sup_path = out_dir / "ocr_supplement_items.json"
    supplement = json.loads(sup_path.read_text(encoding="utf-8")) if sup_path.exists() else []
    all_items = list(items) + list(supplement)

    stats_path = out_dir / "text_removal_stats.json"
    png_path = out_dir / "text_removed.png"
    params = {"dilatePx": dilate_px, "inpaintRadius": inpaint_radius, "method": "telea"}
    if not force and png_path.exists() and stats_path.exists():
        old = json.loads(stats_path.read_text(encoding="utf-8"))
        if old.get("params") == params and old.get("ocrItems") == len(items) and old.get("supplementItems", 0) == len(supplement):
            print(f"[{slug}] 去字底图已存在，跳过（--force 可重跑）", flush=True)
            return old

    t0 = time.time()
    ink, st = build_text_ink_mask(bgr, all_items)
    if dilate_px > 0 and int(ink.sum()) > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(ink, k)
    else:
        mask = ink
    cleaned = cv2.inpaint(bgr, mask, inpaint_radius, cv2.INPAINT_TELEA)

    cv2.imwrite(str(png_path), cleaned)
    cv2.imwrite(str(out_dir / "text_removed.jpg"), cleaned, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out_dir / "text_removal_mask.png"), mask * 255)

    stats = {
        "slug": slug,
        "sourceImage": rel_path,
        "ocrItems": len(items),
        "supplementItems": len(supplement),
        "params": params,
        "maskPx": int(mask.sum()),
        "maskRatio": round(float(mask.sum()) / float(mask.size), 5),
        "elapsedSec": round(time.time() - t0, 2),
        "elapsed": round(time.time() - t0, 2),
        **st,
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[{slug}] 去字完成：OCR框 {st['items']}（有墨 {st['itemsWithInk']}）· "
        f"墨迹 {st['rawInkPx']} px → 掩膜 {stats['maskPx']} px ({stats['maskRatio']*100:.2f}%) · "
        f"{stats['elapsedSec']}s",
        flush=True,
    )
    return stats


def main() -> None:
    args = [a for a in sys.argv[1:]]
    force = "--force" in args
    dilate_px = DEFAULT_DILATE_PX
    inpaint_radius = DEFAULT_INPAINT_RADIUS
    slugs: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--dilate":
            dilate_px = int(args[i + 1]); i += 2; continue
        if a == "--radius":
            inpaint_radius = int(args[i + 1]); i += 2; continue
        if a != "--force":
            slugs.append(a)
        i += 1
    targets = [(s, profiles.get_target(s)[0]) for s in profiles.all_slugs()]
    if slugs:
        targets = [t for t in targets if t[0] in slugs] or [(slugs[0], profiles.get_target(slugs[0])[0])]
    results = {}
    for slug, rel in targets:
        results[slug] = remove_text_for_map(slug, rel, force=force, dilate_px=dilate_px, inpaint_radius=inpaint_radius)
    print(json.dumps({k: {"maskPx": v["maskPx"], "maskRatio": v["maskRatio"]} for k, v in results.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
