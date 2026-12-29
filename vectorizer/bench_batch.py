#!/usr/bin/env python3
import time
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
from paddleocr import TextRecognition

rec = TextRecognition(
    model_name="PP-OCRv5_server_rec",
    model_dir=str(ROOT / "models/ocr/PP-OCRv5_server_rec_infer"),
    batch_size=16,
)
img = cv2.imread(str(ROOT / "original/西汉/荆州刺史部.jpg"))[500:1500, 600:1600]
crops = []
for y in range(0, 900, 30):
    for x in range(0, 900, 80):
        c = img[y : y + 24, x : x + 72]
        if c.size:
            crops.append(c)
print("crops:", len(crops))
t0 = time.time()
r = list(rec.predict(crops))
print("batch_size=16 rec 450 crops time:", round(time.time() - t0, 2), "s")
print("sample:", [(x["rec_text"], round(float(x["rec_score"]), 2)) for x in r[:15]])
