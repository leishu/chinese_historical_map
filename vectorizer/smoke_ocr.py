#!/usr/bin/env python3
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "models" / "ocr"

from paddleocr import TextDetection, TextLineOrientationClassification, TextRecognition

t0 = time.time()
det = TextDetection(
    model_name="PP-OCRv5_server_det",
    model_dir=str(M / "PP-OCRv5_server_det_infer"),
    limit_side_len=1024,
    limit_type="max",
)
print("det loaded in", round(time.time() - t0, 1), "s", flush=True)

t0 = time.time()
rec = TextRecognition(
    model_name="PP-OCRv5_server_rec",
    model_dir=str(M / "PP-OCRv5_server_rec_infer"),
)
print("rec loaded in", round(time.time() - t0, 1), "s", flush=True)

t0 = time.time()
ori = TextLineOrientationClassification(
    model_name="PP-LCNet_x1_0_textline_ori",
    model_dir=str(M / "PP-LCNet_x1_0_textline_ori_infer"),
)
print("ori loaded in", round(time.time() - t0, 1), "s", flush=True)

img = cv2.imread(str(ROOT / "original" / "西汉" / "荆州刺史部.jpg"))[500:1500, 600:1600]
t0 = time.time()
res = list(det.predict(img))
t1 = time.time()
print("det predict time:", round(t1 - t0, 2), "s, n_batches:", len(res), flush=True)
d0 = res[0]
print("det keys:", list(d0.keys()), flush=True)
polys = d0["dt_polys"]
scores = d0["dt_scores"]
print("num polys:", len(polys), "first poly:", polys[0].tolist(), "score:", scores[0], flush=True)

crops = []
for p in polys[:40]:
    pts = p.astype("float32")
    # 简单水平外接框裁剪
    x0 = max(0, int(pts[:, 0].min()) - 2)
    x1 = min(img.shape[1], int(pts[:, 0].max()) + 3)
    y0 = max(0, int(pts[:, 1].min()) - 2)
    y1 = min(img.shape[0], int(pts[:, 1].max()) + 3)
    if x1 - x0 > 3 and y1 - y0 > 3:
        crops.append(img[y0:y1, x0:x1])

t0 = time.time()
ores = list(ori.predict(crops))
print("ori predict 40 time:", round(time.time() - t0, 2), "sample keys:", list(ores[0].keys()), flush=True)
print("ori sample:", ores[0].get("label_names"), ores[0].get("scores"), flush=True)

t0 = time.time()
rres = list(rec.predict(crops))
print("rec predict 40 time:", round(time.time() - t0, 2), "sample keys:", list(rres[0].keys()), flush=True)
for r in rres[:25]:
    print("  rec:", repr(r["rec_text"]), round(float(r["rec_score"]), 3), flush=True)
