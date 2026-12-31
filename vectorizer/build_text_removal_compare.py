#!/usr/bin/env python3
"""生成「原图 vs 去字后」对照页：三图滑块对比、擦除掩膜叠加、局部 1:1 检视。

用法: python build_text_removal_compare.py
输出: out/text_removal_compare/index.html 与同目录资源
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_ROOT = HERE / "out"
PAGE_DIR = OUT_ROOT / "text_removal_compare"
sys.path.insert(0, str(HERE))
import profiles

CROP_W, CROP_H = 320, 220


def pick_crop_centers(slug: str, items: list[dict], supplements: list[dict], w: int, h: int) -> list[dict]:
    """选 2 个文字最密集且相互分离的区域 + 1 个补检找回小字的区域。"""
    centers = []
    for it in items:
        p = np.asarray(it["poly"], dtype=np.float32)
        centers.append((float(p[:, 0].mean()), float(p[:, 1].mean())))

    cell = 160
    grid: dict[tuple[int, int], list] = {}
    for cx, cy in centers:
        k = (int(cx // cell), int(cy // cell))
        grid.setdefault(k, []).append((cx, cy))
    ranked = sorted(grid.values(), key=len, reverse=True)
    picked: list[dict] = []
    for grp in ranked:
        cx = float(np.mean([p[0] for p in grp]))
        cy = float(np.mean([p[1] for p in grp]))
        cx = min(max(cx, CROP_W / 2 + 8), w - CROP_W / 2 - 8)
        cy = min(max(cy, CROP_H / 2 + 8), h - CROP_H / 2 - 8)
        if any(abs(cx - p["cx"]) < 420 and abs(cy - p["cy"]) < 320 for p in picked):
            continue
        picked.append({"cx": cx, "cy": cy, "n": len(grp), "tag": "文字密集区"})
        if len(picked) >= 1:
            break

    if supplements:
        # 选补检字周围文字最密的一处作为「补检找回区」代表
        best = None
        for it in supplements:
            sp = np.asarray(it["poly"], dtype=np.float32)
            sx, sy = float(sp[:, 0].mean()), float(sp[:, 1].mean())
            n_near = sum(1 for (cx, cy) in centers if abs(cx - sx) < 200 and abs(cy - sy) < 200)
            if best is None or n_near > best[0]:
                best = (n_near, sx, sy, it.get("text", ""))
        if best is not None:
            cx = min(max(best[1], CROP_W / 2 + 8), w - CROP_W / 2 - 8)
            cy = min(max(best[2], CROP_H / 2 + 8), h - CROP_H / 2 - 8)
            picked.append({"cx": cx, "cy": cy, "n": best[0], "tag": f"补检找回区（含“{best[3]}”）"})
    return picked


def build_assets() -> list[dict]:
    PAGE_DIR.mkdir(parents=True, exist_ok=True)
    # 清掉上一轮生成的局部裁剪，避免残留旧文件
    for old in PAGE_DIR.glob("*_crop*.jpg"):
        old.unlink()
    maps = []
    for slug in profiles.all_slugs():
        out_dir = OUT_ROOT / slug
        src_rel, title = profiles.get_target(slug)
        stats = json.loads((out_dir / "text_removal_stats.json").read_text(encoding="utf-8"))
        before_src = ROOT / "original" / src_rel
        after_src = out_dir / "text_removed.jpg"
        if not after_src.exists():
            continue
        bgr = cv2.imread(str(before_src))
        after = cv2.imread(str(after_src))
        h, w = bgr.shape[:2]

        shutil.copyfile(before_src, PAGE_DIR / f"{slug}_before.jpg")
        shutil.copyfile(after_src, PAGE_DIR / f"{slug}_after.jpg")

        # 擦除掩膜 → 红色半透明 RGBA（叠加在图上）
        mask = cv2.imread(str(out_dir / "text_removal_mask.png"), cv2.IMREAD_GRAYSCALE)
        overlay = np.zeros((h, w, 4), np.uint8)
        m = mask > 0
        overlay[m] = (60, 60, 255, 170)  # BGRA: 红色半透明
        cv2.imwrite(str(PAGE_DIR / f"{slug}_mask.png"), overlay)

        # 局部 1:1 对照（原图 | 去字后）
        items = json.loads((out_dir / "ocr_items.json").read_text(encoding="utf-8"))
        sup_path = out_dir / "ocr_supplement_items.json"
        supplements = json.loads(sup_path.read_text(encoding="utf-8")) if sup_path.exists() else []
        crops = []
        for i, c in enumerate(pick_crop_centers(slug, items, supplements, w, h)):
            x0 = int(round(c["cx"] - CROP_W / 2)); y0 = int(round(c["cy"] - CROP_H / 2))
            ob = bgr[y0 : y0 + CROP_H, x0 : x0 + CROP_W]
            oa = after[y0 : y0 + CROP_H, x0 : x0 + CROP_W]
            sep = np.full((CROP_H, 4, 3), 35, np.uint8)
            comb = np.hstack([ob, sep, oa])
            name = f"{slug}_crop{i + 1}.jpg"
            cv2.imwrite(str(PAGE_DIR / name), comb, [cv2.IMWRITE_JPEG_QUALITY, 92])
            crops.append({
                "file": name,
                "tag": c["tag"],
                "cx": int(c["cx"]), "cy": int(c["cy"]),
                "n": c["n"],
            })

        maps.append({
            "slug": slug,
            "title": title,
            "w": w, "h": h,
            "stats": stats,
            "crops": crops,
        })
    return maps


def fmt_int(n: int) -> str:
    return f"{n:,}"


def render_html(maps: list[dict]) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_ocr = sum(m["stats"]["ocrItems"] for m in maps)
    total_sup = sum(m["stats"].get("supplementItems", 0) for m in maps)
    total_ink = sum(m["stats"]["rawInkPx"] for m in maps)

    rows = []
    for m in maps:
        s = m["stats"]
        rows.append(
            "<tr>"
            f"<td><b>{m['title']}</b><br><code>{m['slug']}</code></td>"
            f"<td>{m['w']}×{m['h']}</td>"
            f"<td>{fmt_int(s['ocrItems'])}</td>"
            f"<td>{fmt_int(s.get('supplementItems', 0))}</td>"
            f"<td>{fmt_int(s['rawInkPx'])}</td>"
            f"<td>{fmt_int(s['maskPx'])} <span class='muted'>({s['maskRatio']*100:.2f}%)</span></td>"
            f"<td>{s['elapsedSec']:.1f}s</td>"
            "</tr>"
        )
    stat_table = (
        "<table><thead><tr><th>图幅</th><th>尺寸(px)</th><th>OCR 框</th><th>放大补检(2×/3×)</th>"
        "<th>字墨迹像素</th><th>擦除掩膜(占比)</th><th>耗时</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )

    tabs, panels = [], []
    for idx, m in enumerate(maps):
        s = m["stats"]
        slug = m["slug"]
        active = " active" if idx == 0 else ""
        tabs.append(
            f"<button class='tab{active}' data-tab='{slug}'>{m['title']} <small>{m['w']}×{m['h']}</small></button>"
        )
        crops_html = "".join(
            "<figure>"
            f"<a href='{c['file']}' target='_blank'><img src='{c['file']}' width='{CROP_W*2+4}' alt='局部对照'></a>"
            f"<figcaption>{c['tag']} · 中心 ({c['cx']}, {c['cy']}) · 含 {c['n']} 处文字 · 左原图 / 右去字后</figcaption>"
            "</figure>"
            for c in m["crops"]
        )
        panels.append(
            f"""
<section class='card map-panel{active}' id='panel-{slug}' data-slug='{slug}' data-w='{m['w']}' data-h='{m['h']}'>
  <div class='toolbar'>
    <div class='seg'>
      <button data-mode='before'>原图</button>
      <button data-mode='compare' class='on'>对比</button>
      <button data-mode='after'>去字后</button>
    </div>
    <label class='chk'><input type='checkbox' class='mask-toggle'> 显示擦除掩膜</label>
    <button class='zoom-btn'>1:1 原始像素</button>
    <span class='hint'>拖动分界线或滑块左右对比 · 滚轮/方向键微调</span>
  </div>
  <div class='viewer'>
    <div class='stage' style='--split:50%'>
      <img class='img-before' src='{slug}_before.jpg' alt='原图' draggable='false'>
      <img class='img-after' src='{slug}_after.jpg' alt='去字后' draggable='false'>
      <img class='img-mask' src='{slug}_mask.png' alt='擦除掩膜' draggable='false'>
      <div class='split-line' title='拖动对比'></div>
    </div>
  </div>
  <input class='slider' type='range' min='0' max='100' value='50' aria-label='对比位置'>
  <div class='slider-labels'><span>← 原图</span><span>去字后 →</span></div>
  <div class='statsline'>
    OCR 框 <b>{fmt_int(s['ocrItems'])}</b> + 放大补检 <b>{fmt_int(s.get('supplementItems', 0))}</b> ·
    字墨迹 <b>{fmt_int(s['rawInkPx'])}</b> px · 擦除掩膜 <b>{fmt_int(s['maskPx'])}</b> px（{s['maskRatio']*100:.2f}%）·
    修正参数 dilate={s['params']['dilatePx']}px / inpaint={s['params']['inpaintRadius']}px · 耗时 {s['elapsedSec']:.1f}s ·
    <a href='../{slug}/text_removed.png'>下载去字底图 PNG</a> · <a href='../{slug}/text_removal_mask.png'>掩膜 PNG</a>
  </div>
  <h2>局部 1:1 检视 <small>（未缩放，直接看像素级效果）</small></h2>
  <div class='crops'>{crops_html}</div>
</section>"""
        )

    return f"""<!doctype html>
<html lang='zh-CN'>
<head>
<meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>去字底图对照｜原图 vs 去字后</title>
<style>
:root {{ --bg:#f5f6f8; --panel:#fff; --line:#e3e6eb; --text:#1f2937; --muted:#6b7280; --accent:#2563eb; --accent-soft:#e8efff; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:24px 30px 60px; background:var(--bg); color:var(--text);
  font:14px/1.65 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
h1 {{ font-size:22px; margin:0 0 4px; }}
h2 {{ font-size:15px; margin:20px 0 10px; }}
h2 small {{ color:var(--muted); font-weight:400; font-size:12px; }}
.sub {{ color:var(--muted); font-size:12.5px; margin-bottom:16px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-bottom:16px; }}
table {{ border-collapse:collapse; width:100%; font-size:12.5px; }}
th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
th {{ background:#f3f4f6; color:#374151; font-weight:600; white-space:nowrap; }}
tr:last-child td {{ border-bottom:none; }}
code {{ background:#f3f4f6; padding:1px 5px; border-radius:4px; font-size:12px; }}
.muted {{ color:var(--muted); }}
.note {{ color:var(--muted); font-size:12.5px; margin-top:10px; }}
.tabs {{ display:flex; gap:8px; margin:4px 0 14px; flex-wrap:wrap; }}
.tab {{ border:1px solid var(--line); background:#fff; color:var(--text); padding:9px 16px; border-radius:9px;
  cursor:pointer; font-size:13.5px; }}
.tab small {{ color:var(--muted); font-size:11.5px; margin-left:4px; }}
.tab.active {{ background:var(--accent); border-color:var(--accent); color:#fff; }}
.tab.active small {{ color:#dbe7ff; }}
.map-panel {{ display:none; }}
.map-panel.active {{ display:block; }}
.toolbar {{ display:flex; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:10px; }}
.seg {{ display:inline-flex; border:1px solid var(--line); border-radius:8px; overflow:hidden; }}
.seg button {{ border:0; background:#fff; padding:7px 14px; cursor:pointer; font-size:13px; color:var(--text); }}
.seg button + button {{ border-left:1px solid var(--line); }}
.seg button.on {{ background:var(--accent-soft); color:var(--accent); font-weight:600; }}
.chk {{ font-size:13px; display:inline-flex; align-items:center; gap:5px; cursor:pointer; user-select:none; }}
.zoom-btn {{ border:1px solid var(--line); background:#fff; border-radius:8px; padding:7px 12px; cursor:pointer; font-size:13px; }}
.zoom-btn.on {{ background:var(--accent-soft); color:var(--accent); border-color:#b9ccff; font-weight:600; }}
.hint {{ color:var(--muted); font-size:12px; margin-left:auto; }}
.viewer {{ position:relative; background:#22262b; border-radius:10px; overflow:hidden; height:70vh; min-height:420px; }}
.viewer.zoomed {{ overflow:auto; }}
.stage {{ position:relative; margin:0 auto; line-height:0; user-select:none; }}
.stage img {{ position:absolute; inset:0; width:100%; height:100%; display:block; }}
.stage .img-before {{ position:relative; }}
.stage .img-after {{ clip-path: inset(0 0 0 var(--split)); }}
.stage .img-mask {{ opacity:0; pointer-events:none; transition:opacity .15s; }}
.stage.show-mask .img-mask {{ opacity:.9; }}
.split-line {{ position:absolute; top:0; bottom:0; left:var(--split); width:2px; margin-left:-1px; background:#fff;
  box-shadow:0 0 0 1px rgba(0,0,0,.55); cursor:ew-resize; }}
.split-line::after {{ content:'⇔'; position:absolute; top:50%; left:50%; transform:translate(-50%,-50%);
  background:#fff; color:#111; border-radius:50%; width:34px; height:34px; line-height:34px; text-align:center;
  font-size:15px; box-shadow:0 2px 8px rgba(0,0,0,.4); }}
.stage.no-line .split-line {{ display:none; }}
.slider {{ width:100%; margin:12px 0 2px; accent-color:var(--accent); }}
.slider-labels {{ display:flex; justify-content:space-between; color:var(--muted); font-size:12px; }}
.statsline {{ margin-top:8px; font-size:12.5px; color:#374151; }}
a {{ color:var(--accent); }}
.crops {{ display:flex; gap:14px; flex-wrap:wrap; }}
.crops figure {{ margin:0; background:#fafbfc; border:1px solid var(--line); border-radius:9px; padding:8px; }}
.crops img {{ display:block; max-width:100%; height:auto; border-radius:4px; }}
.crops figcaption {{ font-size:12px; color:var(--muted); margin-top:6px; }}
@media (max-width:760px) {{ body {{ padding:14px; }} .hint {{ display:none; }} .viewer {{ height:60vh; }} }}
</style>
</head>
<body>
<h1>去字底图对照：原图 vs 去字后</h1>
<div class='sub'>生成时间 {now} · 三张实测图 · 阶段 1 OCR 框 + 2×/3× 放大补检框 → 字墨迹级擦除（非整框）→ Telea 修补</div>

<div class='card'>
  {stat_table}
  <div class='note'>
    <b>方法</b>：① 阶段 1 OCR 已检出 {fmt_int(total_ocr)} 个文字框；② 2×/3× 放大补检找回漏检小字 {fmt_int(total_sup)} 个（仅用于去字，不改阶段 1 缓存）；
    ③ 逐框提取字墨迹：框内暗像素 + 以框内主色为基准的色相容差，只擦同色笔画，尽量不伤框内经过的其它颜色线条；
    ④ 墨迹膨胀 2px 覆盖抗锯齿后做 Telea inpaint 回填纸底。三图共擦除字墨迹 {fmt_int(total_ink)} px。
  </div>
  <div class='note'>
    <b>已知边界</b>：OCR 与两轮放大补检均未覆盖的极小字（如春秋图小号单字国名/水系名）仍可能残留；图例 / 附图框内文字与主图同样按 OCR 框处理；擦除处为修补纸底，放大后可能有轻微平滑痕迹。
  </div>
</div>

<nav class='tabs'>{''.join(tabs)}</nav>
{''.join(panels)}

<script>
(function () {{
  function stagePct(panel, pct) {{
    pct = Math.max(0, Math.min(100, pct));
    var stage = panel.querySelector('.stage');
    stage.style.setProperty('--split', pct + '%');
    panel.querySelector('.slider').value = pct;
    stage.classList.toggle('no-line', pct <= 0.5 || pct >= 99.5);
    panel.querySelectorAll('.seg button').forEach(function (b) {{
      var m = b.dataset.mode;
      b.classList.toggle('on', (m === 'before' && pct >= 99.5) || (m === 'after' && pct <= 0.5) || (m === 'compare' && pct > 0.5 && pct < 99.5));
    }});
  }}
  function layout(panel) {{
    var viewer = panel.querySelector('.viewer');
    var stage = panel.querySelector('.stage');
    if (!viewer.clientWidth) return;
    var W = +panel.dataset.w, H = +panel.dataset.h;
    if (panel.classList.contains('zoomed')) {{
      stage.style.width = W + 'px';
      stage.style.height = H + 'px';
    }} else {{
      var s = Math.min(viewer.clientWidth / W, viewer.clientHeight / H);
      stage.style.width = Math.round(W * s) + 'px';
      stage.style.height = Math.round(H * s) + 'px';
    }}
  }}
  function activePanel() {{ return document.querySelector('.map-panel.active'); }}

  document.querySelectorAll('.panel, .map-panel').forEach(function (panel) {{
    if (!panel.classList.contains('map-panel')) return;
    var viewer = panel.querySelector('.viewer');
    var stage = panel.querySelector('.stage');
    var slider = panel.querySelector('.slider');
    var line = panel.querySelector('.split-line');

    slider.addEventListener('input', function () {{ stagePct(panel, +slider.value); }});
    panel.querySelectorAll('.seg button').forEach(function (b) {{
      b.addEventListener('click', function () {{
        var m = b.dataset.mode;
        stagePct(panel, m === 'before' ? 100 : m === 'after' ? 0 : 50);
      }});
    }});
    panel.querySelector('.mask-toggle').addEventListener('change', function (e) {{
      stage.classList.toggle('show-mask', e.target.checked);
    }});
    var zb = panel.querySelector('.zoom-btn');
    zb.addEventListener('click', function () {{
      var on = panel.classList.toggle('zoomed');
      viewer.classList.toggle('zoomed', on);
      zb.classList.toggle('on', on);
      zb.textContent = on ? '适应窗口' : '1:1 原始像素';
      layout(panel);
      if (on && +slider.value > 30 && +slider.value < 70) {{
        stagePct(panel, 50);
      }}
    }});

    function dragFromEvent(e) {{
      var rect = stage.getBoundingClientRect();
      if (!rect.width) return;
      stagePct(panel, ((e.clientX - rect.left) / rect.width) * 100);
    }}
    var dragging = false;
    line.addEventListener('pointerdown', function (e) {{
      dragging = true; e.preventDefault(); line.setPointerCapture(e.pointerId);
      dragFromEvent(e);
    }});
    line.addEventListener('pointermove', function (e) {{ if (dragging) dragFromEvent(e); }});
    line.addEventListener('pointerup', function (e) {{ dragging = false; }});

    stagePct(panel, 50);
  }});

  document.querySelectorAll('.tab').forEach(function (tab) {{
    tab.addEventListener('click', function () {{
      document.querySelectorAll('.tab').forEach(function (t) {{ t.classList.toggle('active', t === tab); }});
      document.querySelectorAll('.map-panel').forEach(function (p) {{
        p.classList.toggle('active', p.dataset.slug === tab.dataset.tab);
      }});
      var p = activePanel(); if (p) layout(p);
    }});
  }});

  var cur = activePanel(); if (cur) layout(cur);
  window.addEventListener('resize', function () {{ var p = activePanel(); if (p) layout(p); }});
}})();
</script>
</body>
</html>
"""


def main() -> None:
    maps = build_assets()
    html = render_html(maps)
    (PAGE_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"[compare] 生成 {PAGE_DIR / 'index.html'}，包含 {len(maps)} 张图")


if __name__ == "__main__":
    main()
