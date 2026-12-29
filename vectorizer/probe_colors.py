#!/usr/bin/env python3
"""采样紫带横截面、经纬网直线覆盖率与棕色线宽，辅助设定阈值。"""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
bgr = cv2.imread(str(ROOT / "original/西汉/荆州刺史部.jpg"))
h, w = bgr.shape[:2]
lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.int32)
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int32)

# 找一条竖向切线穿过左侧紫界（x ~ 250~330, y=1500）附近
for y0 in (600, 1050, 1600):
    row = bgr[y0, 100:600]
    r, g, b = row[:, 2].astype(int), row[:, 1].astype(int), row[:, 0].astype(int)
    purple_like = (r - g > 8) & (b - g > 4)
    xs = np.where(purple_like)[0] + 100
    print(f"y={y0} purple_like xs:", xs.tolist()[:40])

# 打印 y=1050 处一条横截面的 RGB / LAB
y0 = 1050
xs = [x for x in range(120, 420) if (int(bgr[y0, x, 2]) - int(bgr[y0, x, 1]) > 6 and int(bgr[y0, x, 0]) - int(bgr[y0, x, 1]) > 2)]
print("sample cross-section at y=", y0)
for x in xs[:35]:
    b_, g_, r_ = bgr[y0, x]
    print(f"x={x} BGR=({b_},{g_},{r_}) LAB={lab[y0,x].tolist()} HSV={hsv[y0,x].tolist()}")

# 经纬网直线：直接用 HoughLinesP 在 cyan 上（不闭运算）找长段并统计沿线原图青色覆盖密度
b, g, r = bgr[:, :, 0].astype(float), bgr[:, :, 1].astype(float), bgr[:, :, 2].astype(float)
cyan = ((g - r > 18) & (b - r > 12) & (hsv[:, :, 1] > 25) & (hsv[:, :, 0] >= 58) & (hsv[:, :, 0] <= 104)).astype(np.uint8)
print("looser cyan pixels:", cyan.sum())
lines = cv2.HoughLinesP(cyan * 255, 1, np.pi / 1800, threshold=120, minLineLength=500, maxLineGap=18)
segs = np.asarray(lines).reshape(-1, 4) if lines is not None else np.zeros((0, 4))
print("long cyan straight segs (>=500px):", len(segs))
segs_info = []
for xa, ya, xb, yb in segs.tolist():
    L = np.hypot(xb - xa, yb - ya)
    n = int(L)
    xs = np.round(np.linspace(xa, xb, n)).astype(int)
    ys = np.round(np.linspace(ya, yb, n)).astype(int)
    xs = np.clip(xs, 1, w - 2)
    ys = np.clip(ys, 1, h - 2)
    # 检查 3px 邻域是否有青色
    ok = np.zeros(n, dtype=bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            ok |= cyan[ys + dy, xs + dx] > 0
    # 分段最大连续断口
    off = ~ok
    runs = []
    cur = 0
    for v in off:
        if v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    max_gap = max(runs) if runs else 0
    segs_info.append((round(L), round(float(ok.mean()), 3), max_gap, round(np.degrees(np.arctan2(yb - ya, xb - xa)), 1), (xa, ya, xb, yb)))
segs_info.sort(key=lambda t: -t[0])
for s in segs_info[:35]:
    print("seg len,cov,maxgap,ang:", s[:4], s[4])
