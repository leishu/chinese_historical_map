#!/usr/bin/env python3
"""生成 3 张标杆图的离线交互验收页（纯矢量 SVG 分层、原图叠加核对、并排对比、经纬网配准核查）。"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import cv2
from PIL import Image

import profiles

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def _img_data_uri(path: Path, max_w: int = 1500, quality: int = 84) -> str:
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, int(round(im.height * max_w / im.width))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
def main() -> None:
    out_dir = OUT / "benchmark_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for slug in profiles.all_slugs():
        p = profiles.get_profile(slug)
        rel, title = profiles.get_target(slug)
        note = p.get("note", "")
        d = OUT / slug
        meta_path = d / "meta.json"
        if not meta_path.exists():
            print(f"[skip] {slug}: 缺少 meta.json")
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # 配准失败的图幅不进入地理验收页（无 GeoJSON / boundsWgs84）
        if not meta.get("georefOk"):
            print(f"[skip] {slug}: 配准未通过（georefOk=false）")
            continue
        if not (d / "vector_pixel.svg").exists():
            print(f"[skip] {slug}: 缺少 vector_pixel.svg")
            continue
        svg_text = (d / "vector_pixel.svg").read_text(encoding="utf-8")
        qc_path = d / "qc_report.json"
        qc = json.loads(qc_path.read_text(encoding="utf-8")) if qc_path.exists() else None
        st = meta.get("georef", {})
        items.append({
            "slug": slug,
            "title": title,
            "rel": rel,
            "note": note,
            "meta": meta,
            "georefBrief": {
                "ok": meta["georefOk"],
                "verifiedMeridians": st.get("verifiedMeridians"),
                "verifiedParallels": st.get("verifiedParallels"),
                "lonValues": st.get("lonValues"),
                "latValues": st.get("latValues"),
                "borderPosResidualPx": st.get("borderPosResidualPx"),
                "latArcCoverage": st.get("latArcCoverage"),
            },
            "svg": svg_text,
            "qc": qc,
            "origImg": _img_data_uri(d / "original_preview.jpg", max_w=1500, quality=85) if (d / "original_preview.jpg").exists() else "",
            "georefImg": _img_data_uri(d / "georef_check.jpg", max_w=1600, quality=86) if (d / "georef_check.jpg").exists() else "",
        })

    if not items:
        stale_html = out_dir / "index.html"
        if stale_html.exists():
            stale_html.unlink()
        print("[skip] 没有可展示的配准通过图幅，未生成验收页")
        return

    payload = json.dumps(items, ensure_ascii=False).replace("</script>", "<\\/script>")
    html = HTML_TEMPLATE.replace("__PAYLOAD__", payload)
    html_path = out_dir / "index.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"written: {html_path} ({html_path.stat().st_size / 1024:.0f} KB)")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>中国古代地图矢量化 — 3 张标杆图验收</title>
<style>
  :root { --bg:#f5f7f2; --panel:#ffffff; --ink:#1d251e; --muted:#5b665d; --line:#dfe5dc; --accent:#2b6e52; --accent-soft:#e6f2eb; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:"Noto Sans CJK SC","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--ink); }
  header { padding:14px 22px 10px; background:var(--panel); border-bottom:1px solid var(--line); }
  header h1 { margin:0 0 4px; font-size:19px; font-weight:700; }
  header p { margin:0; font-size:12.5px; color:var(--muted); }
  .tabs { display:flex; gap:8px; padding:10px 22px 0; flex-wrap:wrap; }
  .tab { padding:8px 16px; border:1px solid var(--line); background:var(--panel); border-radius:8px 8px 0 0; cursor:pointer; font-size:14px; font-weight:600; color:var(--muted); }
  .tab.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  .wrap { padding:0 22px 22px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:0 8px 8px 8px; padding:12px 14px; }
  .toolbar { display:flex; flex-wrap:wrap; gap:10px 16px; align-items:center; padding-bottom:10px; border-bottom:1px solid var(--line); }
  .modes button { margin-right:6px; padding:6px 12px; border:1px solid #c8d3c8; background:#f7faf7; border-radius:6px; cursor:pointer; font-size:13px; }
  .modes button.active { background:var(--accent-soft); border-color:var(--accent); color:var(--accent); font-weight:700; }
  .checks { display:flex; flex-wrap:wrap; gap:10px; font-size:12.5px; color:#2b352d; align-items:center; }
  .checks label { display:flex; align-items:center; gap:4px; cursor:pointer; user-select:none; }
  .swatch { display:inline-block; width:11px; height:11px; border-radius:2px; }
  .slider-box { display:flex; align-items:center; gap:6px; font-size:12.5px; }
  .zoom-btns button { margin-right:4px; padding:4px 9px; font-size:12px; border:1px solid #c8d3c8; background:#fff; border-radius:5px; cursor:pointer; }
  .dl a { font-size:12px; color:var(--accent); text-decoration:none; margin-right:9px; border-bottom:1px dashed var(--accent); }
  .stats { display:flex; flex-wrap:wrap; gap:8px 18px; font-size:12px; color:var(--muted); padding:8px 0; }
  .stats b { color:var(--ink); font-weight:600; }
  .note { font-size:12px; color:#5b5a42; background:#fbf9ec; border:1px solid #eee5b8; padding:7px 10px; border-radius:6px; margin-bottom:8px; line-height:1.55; }
  #stage { position:relative; height:calc(100vh - 285px); min-height:460px; background:#e9ede6; border:1px solid var(--line); border-radius:8px; overflow:hidden; display:none; }
  #world { position:absolute; left:0; top:0; transform-origin:0 0; }
  #world img.orig { position:absolute; left:0; top:0; width:100%; height:100%; display:block; user-select:none; pointer-events:none; }
  #world svg { position:absolute; left:0; top:0; width:100%; height:100%; display:block; }
  #georefBox { display:none; height:calc(100vh - 285px); min-height:460px; overflow:auto; background:#e9ede6; border:1px solid var(--line); border-radius:8px; padding:10px; }
  #georefBox img { display:block; max-width:100%; height:auto; margin:0 auto 10px; border:1px solid #ccc; background:#fff; }
  #sideBox { display:none; height:calc(100vh - 285px); min-height:460px; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:10px; }
  #sideBox .pane { overflow:hidden; background:#e9ede6; border:1px solid var(--line); border-radius:8px; position:relative; min-width:0; cursor:grab; }
  #sideBox .pane:active { cursor:grabbing; }
  #sideBox .pane .cap { position:absolute; left:0; right:0; top:0; z-index:2; background:rgba(255,255,255,.92); padding:5px 10px; font-size:12px; font-weight:600; border-bottom:1px solid var(--line); }
  #sideBox .scontent { position:absolute; left:0; top:0; transform-origin:0 0; }
  #sideBox .scontent img, #sideBox .scontent svg { position:absolute; left:0; top:0; display:block; user-select:none; }
  .hint { position:absolute; right:12px; bottom:10px; font-size:11.5px; color:#556; background:rgba(255,255,255,.88); padding:3px 8px; border-radius:4px; pointer-events:none; }
</style>
</head>
<body>
<header>
  <h1>中国古代地图矢量化 — 3 张标杆图验收</h1>
  <p>方案：PaddleOCR（PP-OCRv5 server det/rec）提取文字 · 颜色/骨架化/图追踪提取线条与色块 · 经纬网内点配准输出 WGS84 GeoJSON · 纯矢量 SVG 可分层渲染。数据与脚本均在本地，无外网依赖。</p>
</header>
<div class="tabs" id="tabs"></div>
<div class="wrap">
  <div class="card">
    <div class="toolbar">
      <div class="modes" id="modes">
        <button data-mode="vector" class="active">纯矢量 SVG</button>
        <button data-mode="overlay">原图核对（叠加）</button>
        <button data-mode="side">并排对比</button>
        <button data-mode="georef">经纬网配准核查</button>
        <button data-mode="original">原图</button>
      </div>
      <div class="slider-box" id="sliderBox" style="display:none">
        矢量浓度 <input type="range" id="alphaSlider" min="0" max="100" value="70"> <span id="alphaVal">70%</span>
      </div>
      <div class="checks" id="layerChecks">
        <label><input type="checkbox" data-layer="fills" checked><span class="swatch" style="background:#d2eec4"></span>色块</label>
        <label><input type="checkbox" data-layer="lakes" checked><span class="swatch" style="background:#b5e3f5;border:1px solid #6aa"></span>蓝色湖泊</label>
        <label><input type="checkbox" data-layer="boundary-major" checked><span class="swatch" style="background:#7e3a96"></span>紫界/主界</label>
        <label><input type="checkbox" data-layer="river" checked><span class="swatch" style="background:#00a2cc"></span>古河道(青)</label>
        <label><input type="checkbox" data-layer="swamp" checked><span class="swatch" style="background:repeating-linear-gradient(90deg,#2e9b8a 0 4px,transparent 4px 6px)"></span>沼泽(蓝虚线)</label>
        <label><input type="checkbox" data-layer="river-brown" checked><span class="swatch" style="background:#a6762a"></span>今河流(棕实线)</label>
        <label><input type="checkbox" data-layer="boundary-admin" checked><span class="swatch" style="background:repeating-linear-gradient(90deg,#845a2a 0 4px,transparent 4px 6px)"></span>行政界(棕点划)</label>
        <label><input type="checkbox" data-layer="coastline-modern" checked><span class="swatch" style="background:#76522a"></span>今海岸线</label>
        <label><input type="checkbox" data-layer="coastline-ancient" checked><span class="swatch" style="background:#38985c"></span>古海岸线(保守)</label>
        <label><input type="checkbox" data-layer="labels-black" checked><span class="swatch" style="background:#1c201a"></span>黑字</label>
        <label><input type="checkbox" data-layer="labels-brown" checked><span class="swatch" style="background:#926620"></span>棕字</label>
        <label><input type="checkbox" data-layer="labels-cyan" checked><span class="swatch" style="background:#167a92"></span>青字(河名)</label>
        <label><input type="checkbox" data-layer="legend-symbols" checked><span class="swatch" style="background:#fff;border:2px solid #6b8c5a;border-radius:50%"></span>图例符号</label>
        <label><input type="checkbox" data-layer="panels" checked>附注框边线</label>
      </div>
      <div class="zoom-btns">
        <button id="zin">放大</button><button id="zout">缩小</button><button id="zfit">适应窗口</button>
        <button id="blinkBtn" data-blink="off">A/B 闪烁：关</button>
      </div>
      <div class="dl" id="downloads"></div>
    </div>
    <div class="stats" id="stats"></div>
    <div class="note" id="note"></div>
    <div id="stage">
      <div id="world"></div>
      <div class="hint">拖拽平移 · 滚轮缩放（聚焦鼠标位置）</div>
      <div id="blinkBadge" style="display:none;position:absolute;left:12px;bottom:10px;font-size:12px;font-weight:700;color:#fff;background:#2b6e52;padding:4px 10px;border-radius:4px;pointer-events:none"></div>
    </div>
    <div id="sideBox">
      <div class="pane" id="paneL"><div class="cap">左：原图扫描件（拖拽/滚轮可同步缩放平移）</div><div class="scontent" id="sideContentL"></div></div>
      <div class="pane" id="paneR"><div class="cap">右：纯矢量渲染（SVG 实时分层，与左图同步）</div><div class="scontent" id="sideContentR"></div></div>
    </div>
    <div id="georefBox"></div>
  </div>
  <div class="note" style="margin-top:12px; background:#f3f6f1; border-color:#d6e2d5; color:#3f4c41">
    <b>当前版本已知边界（供验收参考）：</b>
    ① 图例按「保留全部文字 + 符号小色块」处理（图例行中的线型小样以文字说明为主，不逐条追踪符号线段）；② 古海岸线为与今海岸平行、离海距离稳定的高置信弧段子集，平原淤积段恢复较好、岩石/城市密集海岸召回有限（宁缺毋滥，避免内陆乱线）；
    ③ 附图内部经纬网已用局部网格追踪+平行线剔除清理，个别短残留仍可能混入附图细线；④ GeoJSON（WGS84）仅导出主图区要素，附图/图例的文字与线面完整保存在像素 SVG（vector_pixel.svg / 下载 SVG）与 labels_pixel.json 中；
    ⑤ 每张古地图的图例体例不统一，后续 308 张批处理需配「按图符号规则表」。
  </div>
</div>
<script>
const DATA = __PAYLOAD__;
let cur = 0, mode = 'vector';
let scale = 1, tx = 0, ty = 0;
let blinkOn = false, blinkPhase = false, blinkTimer = null;
const world = document.getElementById('world');
const stage = document.getElementById('stage');
const tabsEl = document.getElementById('tabs');
const modesEl = document.getElementById('modes');

DATA.forEach((it, i) => {
  const b = document.createElement('button');
  b.className = 'tab' + (i === 0 ? ' active' : '');
  b.textContent = it.title;
  b.onclick = () => selectMap(i);
  tabsEl.appendChild(b);
});

function applyTransform() {
  world.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
}

function fitView() {
  const it = DATA[cur];
  const [w, h] = it.meta.pixelSize;
  world.style.width = w + 'px';
  world.style.height = h + 'px';
  const sw = stage.clientWidth - 40, sh = stage.clientHeight - 40;
  scale = Math.min(sw / w, sh / h);
  tx = (stage.clientWidth - w * scale) / 2;
  ty = (stage.clientHeight - h * scale) / 2;
  applyTransform();
}

function applyLayersAndAlpha() {
  const svgs = [];
  const s1 = world.querySelector('svg'); if (s1) svgs.push(s1);
  const s2 = document.querySelector('#sideContentR svg'); if (s2) svgs.push(s2);
  const alpha = document.getElementById('alphaSlider').value / 100;
  const origImg = world.querySelector('img.orig');
  const blinking = blinkOn && (mode === 'vector' || mode === 'overlay' || mode === 'original');
  if (origImg) origImg.style.display = (mode === 'overlay' || blinking) ? 'block' : 'none';
  const badge = document.getElementById('blinkBadge');
  if (badge) { badge.style.display = blinking ? 'block' : 'none'; badge.textContent = blinkPhase ? 'A · 原图扫描件' : 'B · 纯矢量 SVG'; }
  svgs.forEach(svg => {
    const inMainStage = svg.closest('#world') !== null;
    svg.style.opacity = blinking ? (blinkPhase ? 0 : 1) : ((inMainStage && mode === 'overlay') ? alpha : 1.0);
    const mapIds = {
      'fills': ['#fills'],
      'lakes': ['#lakes'],
      'boundary-major': ['#boundary-major'],
      'river': ['#river'],
      'swamp': ['#swamp'],
      'river-brown': ['#river-brown'],
      'boundary-admin': ['#boundary-admin'],
      'coastline-modern': ['#coastline-modern'],
      'coastline-ancient': ['#coastline-ancient'],
      'labels-black': ['#labels-black'],
      'labels-brown': ['#labels-brown'],
      'labels-cyan': ['#labels-cyan'],
      'legend-symbols': ['#legend-symbols'],
      'panels': ['#panels'],
    };
    document.querySelectorAll('#layerChecks input').forEach(cb => {
      const show = cb.checked;
      (mapIds[cb.dataset.layer] || []).forEach(sel => {
        const el = svg.querySelector(sel);
        if (el) el.style.display = show ? '' : 'none';
      });
    });
  });
}

function prepSvg(svg, w, h) {
  svg.removeAttribute('width');
  svg.removeAttribute('height');
  svg.style.width = w + 'px';
  svg.style.height = h + 'px';
  svg.style.position = 'absolute';
  svg.style.left = '0';
  svg.style.top = '0';
}

const sideView = { s: 1, tx: 0, ty: 0 };
function applySideTransform() {
  document.getElementById('sideContentL').style.transform = `translate(${sideView.tx}px, ${sideView.ty}px) scale(${sideView.s})`;
  document.getElementById('sideContentR').style.transform = `translate(${sideView.tx}px, ${sideView.ty}px) scale(${sideView.s})`;
}
function fitSide() {
  const it = DATA[cur];
  const [w, h] = it.meta.pixelSize;
  const pane = document.getElementById('paneL');
  const pw = pane.clientWidth - 16, ph = pane.clientHeight - 52;
  if (pw <= 0 || ph <= 0) return;
  sideView.s = Math.min(pw / w, ph / h);
  sideView.tx = (pane.clientWidth - w * sideView.s) / 2;
  sideView.ty = 42 + (pane.clientHeight - 44 - h * sideView.s) / 2;
  applySideTransform();
}

function renderStage() {
  const it = DATA[cur];
  const base = `../${it.slug}`;
  stage.style.display = (mode === 'vector' || mode === 'overlay' || mode === 'original') ? 'block' : 'none';
  document.getElementById('sideBox').style.display = (mode === 'side') ? 'grid' : 'none';
  document.getElementById('georefBox').style.display = (mode === 'georef') ? 'block' : 'none';
  document.getElementById('sliderBox').style.display = (mode === 'overlay') ? 'flex' : 'none';
  document.getElementById('layerChecks').style.visibility = (mode === 'georef') ? 'hidden' : 'visible';
  document.getElementById('note').textContent = it.note;

  document.querySelectorAll('#modes button').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));

  if (mode === 'vector' || mode === 'overlay' || mode === 'original') {
    const [w, h] = it.meta.pixelSize;
    world.innerHTML = `<img class="orig" src="${it.origImg}">${it.svg}`;
    const innerSvg = world.querySelector('svg');
    prepSvg(innerSvg, '100%', '100%');
    applyLayersAndAlpha();
    fitView();
  } else if (mode === 'side') {
    const [w, h] = it.meta.pixelSize;
    document.getElementById('sideContentL').innerHTML = `<img src="${it.origImg}" width="${w}" height="${h}" style="width:${w}px;height:${h}px">`;
    document.getElementById('sideContentR').innerHTML = it.svg;
    const rSvg = document.querySelector('#sideContentR svg');
    prepSvg(rSvg, w, h);
    applyLayersAndAlpha();
    fitSide();
  } else if (mode === 'georef') {
    const gb = document.getElementById('georefBrief');
    const g = it.georefBrief;
    const r = g.borderPosResidualPx || {};
    const cov = g.latArcCoverage || {};
    document.getElementById('georefBox').innerHTML = `
      <div style="background:#fff;padding:10px 12px;border-radius:6px;margin-bottom:10px;font-size:13px;line-height:1.7">
        <b>判读说明：</b>绿线为已赋予经度的经线（标 xxE），橙线为已赋予纬度的纬线（标 xxN），两者应分别贴合原图青色经/纬线并与四边印刷度数对应。<br>
        验证经线（经度值）：<b>${(g.lonValues||[]).join('、')}</b>　｜　验证纬线（纬度值）：<b>${(g.latValues||[]).join('、')}</b><br>
        边框度数注记位置残差：四边中位数 <b>${r.medianAbs}</b> px、最大 <b>${r.maxAbs}</b> px；各纬度弧线青色像素覆盖率：${Object.entries(cov).map(([k,v])=>k+'N:'+Math.round(v*100)+'%').join('，')}<br>
        图幅四角经纬度包围盒（WGS84）：<b>${it.meta.boundsWgs84.map(v=>v.toFixed(3)).join(', ')}</b>
      </div>
      <img src="${it.georefImg}" alt="配准核查图">`;
  }

  const svgBlob = new Blob([it.svg], { type: 'image/svg+xml;charset=utf-8' });
  const svgUrl = URL.createObjectURL(svgBlob);

  document.getElementById('stats').innerHTML = `
    <span>原图：<b>${it.rel}</b>（${it.meta.pixelSize[0]}×${it.meta.pixelSize[1]}px）</span>
    <span>OCR 标签：<b>${it.meta.counts.labels}</b> 个（主图 ${it.meta.counts.labelsMainVisible}，主图实画 ${it.meta.counts.labelsMainKept ?? '-'}，附图/图例 ${it.meta.counts.labelsInsetLegend ?? '-'}）</span>
    <span>主线分段：<b>${it.meta.counts.lines}</b></span>
    <span>主色块/湖泊：<b>${it.meta.counts.polygons}</b>（${it.meta.counts.polyKinds ? '湖'+ (it.meta.counts.polyKinds.lake||0) : ''}）</span>
    <span>配准：<b style="color:${it.meta.georefOk?'#1f7a4d':'#b00'}">${it.meta.georefOk ? '成功（WGS84）' : '未通过'}</b></span>
    <span>经纬范围：<b>${it.meta.boundsWgs84 ? it.meta.boundsWgs84[0].toFixed(2)+'°E~'+it.meta.boundsWgs84[2].toFixed(2)+'°E, '+it.meta.boundsWgs84[1].toFixed(2)+'°N~'+it.meta.boundsWgs84[3].toFixed(2)+'°N' : '-'}</b></span>
    ${it.qc ? `<span>QC 报告：<b style="color:${it.qc.status==='pass'?'#1f7a4d':'#b26a00'}">${it.qc.status}（${it.qc.hardIssueCount} 项硬问题）</b></span>` : '<span>QC 报告：<b>未生成</b></span>'}`;

  document.getElementById('downloads').innerHTML = `
    <a href="${svgUrl}" download="${it.slug}_vector.svg">SVG</a>
    <a href="${base}/labels.geojson" download>文字GeoJSON</a>
    <a href="${base}/lines.geojson" download>线条GeoJSON</a>
    <a href="${base}/polygons.geojson" download>色块GeoJSON</a>
    <a href="${base}/graticule.geojson" download>经纬网GeoJSON</a>
    <a href="${base}/meta.json" download>meta.json</a>
    ${it.qc ? `<a href="${base}/qc_report.json" download>qc_report.json</a>` : ''}`;
}

function selectMap(i) {
  cur = i;
  document.querySelectorAll('.tab').forEach((t, j) => t.classList.toggle('active', i === j));
  renderStage();
}

modesEl.querySelectorAll('button').forEach(b => {
  b.onclick = () => { mode = b.dataset.mode; renderStage(); };
});
// 像素空间 A/B 闪烁：原图扫描件与纯矢量 SVG 快速交替（独立于地理配准核查）
document.getElementById('blinkBtn').onclick = () => {
  blinkOn = !blinkOn;
  const btn = document.getElementById('blinkBtn');
  btn.dataset.blink = blinkOn ? 'on' : 'off';
  btn.textContent = blinkOn ? 'A/B 闪烁：开' : 'A/B 闪烁：关';
  btn.style.background = blinkOn ? 'var(--accent-soft)' : '';
  if (blinkOn) {
    if (!(mode === 'vector' || mode === 'overlay' || mode === 'original')) { mode = 'overlay'; renderStage(); }
    blinkPhase = false;
    applyLayersAndAlpha();
    if (!blinkTimer) blinkTimer = setInterval(() => { blinkPhase = !blinkPhase; applyLayersAndAlpha(); }, 650);
  } else {
    if (blinkTimer) { clearInterval(blinkTimer); blinkTimer = null; }
    applyLayersAndAlpha();
  }
};
document.querySelectorAll('#layerChecks input').forEach(cb => cb.addEventListener('change', applyLayersAndAlpha));
document.getElementById('alphaSlider').addEventListener('input', e => {
  document.getElementById('alphaVal').textContent = e.target.value + '%';
  applyLayersAndAlpha();
});
document.getElementById('zin').onclick = () => {
  if (mode === 'side') { sideView.s *= 1.25; applySideTransform(); } else { scale *= 1.25; applyTransform(); }
};
document.getElementById('zout').onclick = () => {
  if (mode === 'side') { sideView.s /= 1.25; applySideTransform(); } else { scale /= 1.25; applyTransform(); }
};
document.getElementById('zfit').onclick = () => { if (mode === 'side') fitSide(); else fitView(); };

// 并排模式左右同步拖拽与滚轮缩放
let sDrag = false, sX = 0, sY = 0;
document.querySelectorAll('#sideBox .pane').forEach(pane => {
  pane.addEventListener('mousedown', e => {
    sDrag = true; sX = e.clientX - sideView.tx; sY = e.clientY - sideView.ty;
  });
  pane.addEventListener('wheel', e => {
    e.preventDefault();
    const r = pane.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const ns = Math.min(20, Math.max(0.05, sideView.s * factor));
    sideView.tx = mx - (mx - sideView.tx) * (ns / sideView.s);
    sideView.ty = my - (my - sideView.ty) * (ns / sideView.s);
    sideView.s = ns;
    applySideTransform();
  }, { passive: false });
});
window.addEventListener('mouseup', () => { sDrag = false; });
window.addEventListener('mousemove', e => {
  if (!sDrag) return;
  sideView.tx = e.clientX - sX; sideView.ty = e.clientY - sY;
  applySideTransform();
});

let dragging = false, sx = 0, sy = 0;
stage.addEventListener('mousedown', e => { dragging = true; sx = e.clientX - tx; sy = e.clientY - ty; stage.style.cursor = 'grabbing'; });
window.addEventListener('mouseup', () => { dragging = false; stage.style.cursor = 'default'; });
window.addEventListener('mousemove', e => { if (!dragging) return; tx = e.clientX - sx; ty = e.clientY - sy; applyTransform(); });
stage.addEventListener('wheel', e => {
  e.preventDefault();
  const rect = stage.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  const ns = Math.min(20, Math.max(0.05, scale * factor));
  tx = mx - (mx - tx) * (ns / scale);
  ty = my - (my - ty) * (ns / scale);
  scale = ns;
  applyTransform();
}, { passive: false });
window.addEventListener('resize', () => { if (stage.style.display !== 'none') fitView(); if (mode === 'side') fitSide(); });
window.onerror = (msg) => { document.title = 'JSERR:' + msg; };
const qs = new URLSearchParams(location.search);
if (qs.has('map')) cur = Math.min(DATA.length - 1, Math.max(0, parseInt(qs.get('map'), 10) || 0));
if (qs.get('mode')) mode = qs.get('mode');
document.querySelectorAll('.tab').forEach((t, j) => t.classList.toggle('active', j === cur));
renderStage();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
