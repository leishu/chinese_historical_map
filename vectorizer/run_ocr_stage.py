#!/usr/bin/env python3
"""单独运行 OCR 阶段并缓存结果（text_mask.png + ocr_items.json + labels_pixel.json），便于迭代调优其他模块。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import frame_grid as fg
import ocr_text as ot
import render_preview as rp
import profiles


def run_ocr_for_map(slug: str, rel_path: str, force: bool = False) -> dict:
    out_dir = HERE / "out" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "ocr_items.json"
    mask_path = out_dir / "text_mask.png"
    labels_path = out_dir / "labels_pixel.json"

    ink_cfg = profiles.get_profile(slug)["ink_color"]
    bgr = cv2.imread(str(ROOT / "original" / rel_path))
    h, w = bgr.shape[:2]
    outer = fg.detect_outer_frame(bgr)
    boxes = fg.detect_inner_boxes(bgr, outer)
    inner = (outer[0] + 4, outer[1] + 4, outer[2] - 4, outer[3] - 4)

    if cache_path.exists() and mask_path.exists() and labels_path.exists() and not force:
        print(f"[{slug}] 加载 OCR 缓存...", flush=True)
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        items = []
        for r in raw:
            items.append(ot.BoxItem(
                poly=np.array(r["poly"], np.float32),
                det_score=r["det_score"], text=r["text"], rec_score=r["rec_score"],
                color=r["color"], orient=r["orient"], width_px=r["width_px"], height_px=r["height_px"],
                merged=r.get("merged", False),
                char_polys=[np.array(p, np.float32) for p in r.get("char_polys", [])],
            ))
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        tmask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        return {"bgr": bgr, "outer": outer, "inner": inner, "boxes": boxes, "items": items, "text_mask": tmask, "labels": labels, "out_dir": out_dir}

    t0 = time.time()
    engine = ot.PaddleTextEngine(ROOT / "models" / "ocr", cpu_threads=8)
    print(f"[{slug}] 引擎加载完成 {time.time() - t0:.1f}s，开始切块检测...", flush=True)
    t1 = time.time()
    det_results = engine.det_tiles(bgr, tile_size=1200, overlap=200)
    print(f"[{slug}] det 检出 {len(det_results)} 框，耗时 {time.time() - t1:.1f}s", flush=True)

    items = [ot.BoxItem(poly=p, det_score=s) for p, s in det_results]
    t2 = time.time()
    engine.recognize_boxes(bgr, items)
    print(f"[{slug}] 初次识别完成，耗时 {time.time() - t2:.1f}s", flush=True)
    # 初次识别检查点落盘，避免后处理异常导致重跑推理
    (out_dir / "ocr_raw_checkpoint.json").write_text(json.dumps([
        {"poly": np.round(it.poly, 1).tolist(), "det_score": it.det_score, "text": it.text,
         "rec_score": it.rec_score, "orient": it.orient, "width_px": it.width_px, "height_px": it.height_px,
         "char_polys": [np.round(cp, 1).tolist() for cp in it.char_polys]}
        for it in items
    ], ensure_ascii=False), encoding="utf-8")

    for it in items:
        it.color = ot.ink_color_class(bgr, it.poly, ink_cfg)

    t3 = time.time()
    merged_items = ot.merge_uniform_char_chains(bgr, engine, items)
    for it in merged_items:
        if not it.color:
            it.color = ot.ink_color_class(bgr, it.poly, ink_cfg)
    merged_items = ot.dedup_final_items(merged_items)
    print(f"[{slug}] 散字合并与去重完成：{len(items)} -> {len(merged_items)}，耗时 {time.time() - t3:.1f}s", flush=True)

    # 文字掩膜：用所有 OCR 框（含未识别出的字框），防止线条把字当线
    tmask = ot.build_text_mask((h, w), merged_items, pad=2)
    cv2.imwrite(str(mask_path), tmask * 255)

    # 框类型细分：含“图例/Legend”文本的框标为 legend，其余为 inset
    for b in boxes:
        x0, y0, x1, y1 = b["bboxPx"]
        txts = [it.text for it in merged_items if x0 <= it.cx <= x1 and y0 <= it.cy <= y1]
        joined = "".join(txts)
        b["boxType"] = "legend" if ("图例" in joined or "Legend" in joined or "legend" in joined) else "inset"

    labels = ot.items_to_features(merged_items, inner, boxes)
    labels_path.write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    cache_path.write_text(json.dumps([
        {
            "poly": np.round(it.poly, 1).tolist(), "det_score": round(it.det_score, 4),
            "text": it.text, "rec_score": round(it.rec_score, 4), "color": it.color,
            "orient": it.orient, "width_px": round(it.width_px, 2), "height_px": round(it.height_px, 2),
            "merged": it.merged, "char_polys": [np.round(p, 1).tolist() for p in it.char_polys],
        }
        for it in merged_items
    ], ensure_ascii=False), encoding="utf-8")

    # 分类统计
    from collections import Counter
    cnt_col = Counter(f["colorClass"] for f in labels)
    cnt_reg = Counter(f["region"] for f in labels)
    cnt_orient = Counter(f["orient"] for f in labels)
    print(f"[{slug}] 输出文字要素 {len(labels)}：颜色 {dict(cnt_col)} 方向 {dict(cnt_orient)} 区域 {dict(cnt_reg)}，总耗时 {time.time() - t0:.1f}s", flush=True)
    return {"bgr": bgr, "outer": outer, "inner": inner, "boxes": boxes, "items": merged_items, "text_mask": tmask, "labels": labels, "out_dir": out_dir}


def main() -> None:
    targets = [(s, profiles.get_target(s)[0]) for s in profiles.all_slugs()]
    force = "--force" in sys.argv[1:]
    slugs = [a for a in sys.argv[1:] if a != "--force"]
    if slugs:
        targets = [t for t in targets if t[0] in slugs] or [(slugs[0], profiles.get_target(slugs[0])[0])]
    for slug, rel in targets:
        res = run_ocr_for_map(slug, rel, force=force)
        labels = res["labels"]
        bgr = res["bgr"]
        # 生成纯文字预览与叠加核对图
        pure_text = rp.render_vector_canvas(bgr.shape[1], bgr.shape[0], labels, [], [], draw_fill=False, draw_lines=False, draw_text=True)
        pure_text.save(res["out_dir"] / "preview_text_only.png")
        # 叠加核对：原图压淡 + 高置信文字用醒目色标位置
        base = Image.open(ROOT / "original" / rel).convert("RGBA")
        from PIL import ImageDraw
        overlay = base.copy()
        ov = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for f in labels:
            c = {"black": (0, 160, 60, 90), "brown": (240, 140, 0, 90), "cyan": (0, 120, 255, 90)}.get(f["colorClass"], (0, 0, 0, 80))
            if f["orient"] == "h" and abs(f["angle"]) < 45:
                w_box = max(12, len(f["text"]) * f["heightPx"] * 0.9)
            else:
                w_box = f["heightPx"]
            h_box = f["heightPx"]
            od.rectangle([f["x"] - w_box / 2, f["y"] - h_box / 2, f["x"] + w_box / 2, f["y"] + h_box / 2], outline=c[:3] + (220,), width=2, fill=c)
        overlay = Image.alpha_composite(overlay, ov).convert("RGB")
        # 缩小并排：原图 vs 纯文字渲染
        w0, h0 = bgr.shape[1], bgr.shape[0]
        small_o = overlay.resize((w0 // 2, h0 // 2))
        small_t = pure_text.resize((w0 // 2, h0 // 2))
        comb = Image.new("RGB", (small_o.width * 2 + 16, small_o.height), (255, 255, 255))
        comb.paste(small_o, (0, 0))
        comb.paste(small_t, (small_o.width + 16, 0))
        comb.save(res["out_dir"] / "ocr_check_compare.jpg", quality=90)

        # 打印若干高置信与竖排样本供检查
        print("  样本（高置信）：", [f["text"] for f in labels if f["score"] > 0.95][:60])
        v_words = sorted(set(f["word"] for f in labels if f["orient"] == "v"))
        print("  竖排整词样本：", v_words[:40])


if __name__ == "__main__":
    main()
