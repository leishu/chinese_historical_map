#!/usr/bin/env python3
import re
import time
from pathlib import Path
import cv2
import numpy as np

from paddleocr import TextDetection, TextLineOrientationClassification, TextRecognition

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "models/ocr"

det = TextDetection(model_name="PP-OCRv5_server_det", model_dir=str(M / "PP-OCRv5_server_det_infer"),
                    limit_side_len=1280, limit_type="max", cpu_threads=8)
ori = TextLineOrientationClassification(model_name="PP-LCNet_x1_0_textline_ori",
                                        model_dir=str(M / "PP-LCNet_x1_0_textline_ori_infer"), cpu_threads=4)
rec = TextRecognition(model_name="PP-OCRv5_server_rec", model_dir=str(M / "PP-OCRv5_server_rec_infer"),
                      cpu_threads=8, enable_mkldnn=True, mkldnn_cache_capacity=32)


def run_simple(bgr):
    res = list(det.predict(bgr))[0]
    polys = res["dt_polys"]
    scores = res["dt_scores"]
    crops = []
    metas = []
    for p, s in zip(polys, scores):
        p = np.asarray(p, dtype=np.float32)
        x0, y0 = int(p[:, 0].min()), int(p[:, 1].min())
        x1, y1 = int(p[:, 0].max()) + 1, int(p[:, 1].max()) + 1
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        pad = 3
        c = bgr[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad]
        c = cv2.copyMakeBorder(c, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(245, 248, 240))
        crops.append(c)
        metas.append((x0, y0, x1, y1, float(s)))
    # 方向分类
    ores = list(ori.predict(crops, batch_size=16))
    fixed = []
    for c, o in zip(crops, ores):
        if o["label_names"][0] == "180_degree":
            c = cv2.rotate(c, cv2.ROTATE_180)
        fixed.append(c)
    rres = list(rec.predict(fixed, batch_size=16))
    return [(m, r["rec_text"], float(r["rec_score"])) for m, r in zip(metas, rres)]


def ink_color_stats(bgr, bbox):
    x0, y0, x1, y1 = bbox
    crop = bgr[max(0, y0) : y1, max(0, x0) : x1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    if L.size == 0:
        return (0, 0, 0)
    q = np.percentile(L, 25)
    sel = L <= max(q, 60)
    if sel.sum() < 3:
        sel = np.ones_like(L, dtype=bool)
    return (float(np.median(a[sel])) - 128.0, float(np.median(b[sel])) - 128.0, float(np.median(L[sel])))


print("=== A. 荆州字色统计 ===", flush=True)
jz = cv2.imread(str(ROOT / "original/西汉/荆州刺史部.jpg"))
out = run_simple(jz[500:1500, 600:1600])
samples = []
for (x0, y0, x1, y1, s), txt, sc in out:
    if len(txt) >= 2 and sc > 0.75:
        da, db, ml = ink_color_stats(jz[500:1500, 600:1600], (x0, y0, x1, y1))
        samples.append((txt, round(sc, 2), round(da, 1), round(db, 1), round(ml, 1)))
for s in samples[:80]:
    print("  txt=%s sc=%.2f da=%.1f db=%.1f L=%.0f (b-a=%.1f)" % (s[0], s[1], s[2], s[3], s[4], s[3] - s[2]), flush=True)

print("=== B. 边框度数 OCR ===", flush=True)
for name, rel in [("jz", "西汉/荆州刺史部.jpg"), ("cq", "春秋/春秋时期全图.jpg")]:
    img = cv2.imread(str(ROOT / "original" / rel))
    h, w = img.shape[:2]
    strips = [
        ("top", img[0:70, :], 0, 0, False),
        ("bottom", img[h - 75 :, :], 0, h - 75, False),
        ("left", img[:, 0:70], 0, 0, True),
        ("right", img[:, w - 70 :], w - 70, 0, True),
    ]
    for sname, strip, ox, oy, rot in strips:
        up = cv2.resize(strip, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        # 不旋转直接跑一次，左/右边框数字若是横排小数字可直接出
        items = run_simple(up)
        vals = []
        for (x0, y0, x1, y1, ds), txt, sc in items:
            t = re.sub(r"[°oO\s]", "", txt)
            if re.fullmatch(r"\d{1,3}", t):
                cx = (x0 + x1) / 2 / 1.5 + ox
                cy = (y0 + y1) / 2 / 1.5 + oy
                vals.append((t, round(cx), round(cy), round(sc, 2)))
        print(f"  {name} {sname} numeric count={len(vals)}: {vals[:30]}", flush=True)
