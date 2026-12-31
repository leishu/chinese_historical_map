import * as maplibregl from '/vendor/maplibre-gl.mjs';

maplibregl.setWorkerUrl('/vendor/maplibre-gl-worker.mjs');

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const LAYER_DEFS = [
  { group: '面状要素', key: 'fills', label: '陆地色块', color: '#d8f0d6', svgIds: ['fills'], geoIds: ['poly-land'] },
  { group: '面状要素', key: 'lakes', label: '蓝色湖泊 / 水面', color: '#b5e3f5', svgIds: ['lakes'], geoIds: ['poly-lake', 'poly-water'] },
  { group: '线状要素', key: 'boundary-major', label: '紫界 / 主政区界', color: '#7e3a96', svgIds: ['boundary-major'], geoIds: ['line-boundary-major'] },
  { group: '线状要素', key: 'river', label: '古河道（青）', color: '#00a2cc', svgIds: ['river'], geoIds: ['line-river'] },
  { group: '线状要素', key: 'swamp', label: '沼泽（蓝虚线）', color: '#2e9b8a', svgIds: ['swamp'], geoIds: ['line-swamp'] },
  { group: '线状要素', key: 'river-brown', label: '今河流（棕实线）', color: '#a6762a', svgIds: ['river-brown'], geoIds: ['line-river-brown'] },
  { group: '线状要素', key: 'boundary-admin', label: '行政界（棕点划）', color: '#845a2a', dash: true, svgIds: ['boundary-admin'], geoIds: ['line-boundary-admin'] },
  { group: '线状要素', key: 'coastline-modern', label: '今海岸线', color: '#76522a', svgIds: ['coastline-modern'], geoIds: ['line-coastline-modern'] },
  { group: '线状要素', key: 'coastline-ancient', label: '古海岸线（保守）', color: '#38985c', svgIds: ['coastline-ancient'], geoIds: ['line-coastline-ancient'] },
  { group: '文字注记', key: 'labels-black', label: '黑字（历史地名）', color: '#1c201a', svgIds: ['labels-black'], geoIds: [] },
  { group: '文字注记', key: 'labels-brown', label: '棕字（今地名）', color: '#926620', svgIds: ['labels-brown'], geoIds: [] },
  { group: '文字注记', key: 'labels-cyan', label: '青字（河名）', color: '#167a92', svgIds: ['labels-cyan'], geoIds: [] },
  { group: '参考层', key: 'graticule', label: '经纬网', color: '#5b8794', dash: true, svgIds: [], geoIds: ['graticule'] },
  { group: '参考层', key: 'panels', label: '附注框边线', color: '#8a8a7a', svgIds: ['panels'], geoIds: [] },
  { group: '参考层', key: 'legend-symbols', label: '图例符号', color: '#6b8c5a', svgIds: ['legend-symbols'], geoIds: [] },
];

const LINE_STYLE = {
  'boundary-major': { color: '#7e3a96', width: [3.5, 5.5] },
  'river': { color: '#00a2cc', width: [1.8, 3.2] },
  'swamp': { color: '#2e9b8a', width: [1.2, 2.2] },
  'river-brown': { color: '#a6762a', width: [1.4, 2.6] },
  'boundary-admin': { color: '#845a2a', width: [2, 3.4], dash: [5, 3] },
  'coastline-modern': { color: '#76522a', width: [1.6, 2.8] },
  'coastline-ancient': { color: '#38985c', width: [1.4, 2.6], dash: [4, 2] },
};

const COLOR_CLASS_COLOR = { black: '#1c201a', brown: '#926620', cyan: '#167a92' };
const COLOR_CLASS_NAME = { black: '黑字', brown: '棕字', cyan: '青字' };

const state = {
  maps: [],
  map: null,
  slug: null,
  meta: null,
  mode: 'geo',
  visible: Object.fromEntries(LAYER_DEFS.map((d) => [d.key, true])),
  origStrength: 0,
  labels: [],
  labelCoords: [],
  highlighted: null,
  geoWarning: '',
  svgCache: new Map(),
  transform: { scale: 1, tx: 0, ty: 0 },
  panZoom: null,
  raf: 0,
  qc: null,
  relations: null,
  geoBlink: false,
  pxBlink: false,
  blinkPhase: false,
  blinkTimer: null,
  reviewNotes: [],
  reviewTag: null,
  relationsMap: new Map(),
};

const REVIEW_KEY = 'chmap_review_notes_v1';
function loadAllReviewNotes() {
  try { return JSON.parse(localStorage.getItem(REVIEW_KEY) || '{}'); } catch { return {}; }
}
function persistReviewNotes() {
  const all = loadAllReviewNotes();
  all[state.slug] = state.reviewNotes;
  try { localStorage.setItem(REVIEW_KEY, JSON.stringify(all)); } catch {}
}

const dataUrl = (slug, file) => `/data/${slug}/${file}`;

function setStatus(msg) {
  $('#statusBar').innerHTML = `<span>${msg}</span><span class="mono" id="cursorCoord"></span>`;
}

function showDetail(title, rows, actions = []) {
  $('#detailPanel').hidden = false;
  const body = $('#detailBody');
  body.innerHTML = `<div class="detail-title">${escapeHtml(title)}</div>
    <div class="kv">${rows.map(([k, v]) => `<div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(String(v))}</div>`).join('')}</div>
    <div class="detail-actions">${actions.map((a) => `<button data-act="${a.act}">${escapeHtml(a.label)}</button>`).join('')}</div>`;
  body.querySelectorAll('button[data-act]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.dataset.act === 'locate' && state.highlighted) {
        setMode('geo');
        state.map.flyTo({ center: state.highlighted.coord, zoom: 9 });
      }
      if (btn.dataset.act === 'close') $('#detailPanel').hidden = true;
    });
  });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

async function fetchJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} → ${r.status}`);
  return r.json();
}

async function fetchText(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} → ${r.status}`);
  return r.text();
}

/* ---------- 图幅与控件渲染 ---------- */

function renderTabs() {
  $('#mapTabs').innerHTML = state.maps.map((m) =>
    `<button data-slug="${m.slug}" class="${m.slug === state.slug ? 'active' : ''}">${escapeHtml(m.title)}</button>`
  ).join('');
  $$('#mapTabs button').forEach((btn) => btn.addEventListener('click', () => loadMap(btn.dataset.slug)));
}

function renderInfo() {
  const m = state.meta;
  const g = m.georef || {};
  const c = m.counts || {};
  const res = g.borderPosResidualPx || {};
  const q = m.georefQuality || (m.georefOk ? 'good' : 'fail');
  const qClass = q === 'fail' ? 'warn' : q === 'fair' ? 'fair' : '';
  const qLabel = m.georefQualityLabel || (m.georefOk ? '通过' : '未通过');
  const qc = state.qc;
  const qcLine = qc
    ? `质检：<span class="badge ${qc.status === 'warn' ? 'warn' : ''}" title="report-only，硬性问题 ${qc.hardIssueCount} 项；不阻断导出">${escapeHtml(qc.status)}</span> · 低置信 <b>${Math.round((qc.observations?.low_confidence_rate || 0) * 100)}%</b>${qc.hardIssueCount ? ` · 硬问题 <b>${qc.hardIssueCount}</b>` : ''}<br>`
    : '质检：<span class="badge">未生成</span><br>';
  $('#mapInfo').innerHTML = `
    <div class="info-title">${escapeHtml(m.title)}</div>
    <div class="info-meta">
      原图：<b>${escapeHtml(m.sourceImage)}</b> · ${m.pixelSize ? m.pixelSize.join(' × ') : '?'} px<br>
      配准：<span class="badge ${qClass}" title="按边框位置残差分档（阈值见 vectorizer/profiles.yaml 的 georef_quality_tiers），fair 为勉强通过需复核">${escapeHtml(qLabel)}</span>
      ${g.method ? escapeHtml(g.method) : ''} · 边界残差中位 <b>${res.medianAbs ?? '-'}</b> / 最大 <b>${res.maxAbs ?? '-'}</b> px<br>
      ${qcLine}
      版本：<b>${escapeHtml(m.pipelineVersion || '-')}</b> · ${escapeHtml((m.builtAt || '').replace('T', ' ').slice(0, 19))}<br>
      经纬度范围：${m.boundsWgs84 ? m.boundsWgs84.map((v) => v.toFixed(2)).join(', ') : '-'}
    </div>
    <div class="stat-grid">
      <div class="stat-cell"><div class="k">文字注记</div><div class="v">${c.labels ?? '-'}</div></div>
      <div class="stat-cell"><div class="k">线条要素</div><div class="v">${c.lines ?? '-'}</div></div>
      <div class="stat-cell"><div class="k">面状要素</div><div class="v">${c.polygons ?? '-'}</div></div>
      <div class="stat-cell"><div class="k">验证经纬线</div><div class="v">${g.verifiedMeridians ?? '-'} / ${g.verifiedParallels ?? '-'}</div></div>
    </div>`;
}

function renderLayerControls() {
  const groups = new Map();
  for (const def of LAYER_DEFS) {
    if (!groups.has(def.group)) groups.set(def.group, []);
    groups.get(def.group).push(def);
  }
  $('#layerControls').innerHTML = Array.from(groups, ([g, defs]) => `
    <div class="layer-group">
      <div class="layer-group-title">${g}</div>
      ${defs.map((d) => `
        <label class="layer-item">
          <input type="checkbox" data-layer="${d.key}" ${state.visible[d.key] ? 'checked' : ''}>
          <span class="swatch ${d.dash ? 'dash' : ''}" style="${d.dash ? '' : `background:${d.color}`}"></span>
          <span>${d.label}</span>
        </label>`).join('')}
    </div>`).join('');
  $$('#layerControls input').forEach((input) => input.addEventListener('change', () => {
    state.visible[input.dataset.layer] = input.checked;
    applyLayerVisibility();
  }));
}

function renderLegend() {
  $('#legend').innerHTML = Object.entries(LINE_STYLE).map(([kind, st]) => `
    <div class="legend-row">
      <span class="legend-line" style="border-top-color:${st.color};${st.dash ? 'border-top-style:dashed;' : ''}"></span>
      <span>${kind}</span>
    </div>`).join('');
}

function renderDownloads() {
  const m = state.meta;
  const files = [
    ['labels.geojson', '文字注记 GeoJSON'],
    ['lines.geojson', '线条要素 GeoJSON'],
    ['polygons.geojson', '面状要素 GeoJSON'],
    ['graticule.geojson', '经纬网 GeoJSON'],
    ['vector_pixel.svg', '完整像素矢量 SVG'],
    ['meta.json', '配准元数据'],
    ...(state.qc ? [['qc_report.json', 'QC 报告']] : []),
    ...(state.relations ? [['relations.json', '文字-要素关联']] : []),
    ['original_preview.jpg', '原图预览'],
    ['georef_check.jpg', '配准核查图'],
  ];
  $('#downloadMenu').innerHTML = files.map(([f, label]) =>
    `<a href="${dataUrl(m.slug, f)}" download="${m.slug}-${f}">${label}</a>`
  ).join('');
}

/* ---------- MapLibre 地理矢量视图 ---------- */

function initMap() {
  state.map = new maplibregl.Map({
    container: 'map',
    style: {
      version: 8,
      sources: {},
      layers: [{ id: 'bg', type: 'background', paint: { 'background-color': '#f4f1e6' } }],
    },
    center: [112, 29],
    zoom: 5,
    attributionControl: false,
    dragRotate: false,
    pitchWithRotate: false,
  });
  state.map.on('render', scheduleLabelDraw);
  state.map.on('mousemove', (e) => {
    const el = $('#cursorCoord');
    if (el) el.textContent = `${e.lngLat.lng.toFixed(4)}°E, ${e.lngLat.lat.toFixed(4)}°N`;
  });
  // 点击详情统一在 onMapClick 内处理：先命中画布文字，再回退到 queryRenderedFeatures 查线面，
  // 全局只绑一次，避免每次切图重新 addLayer 后重复注册监听。
  state.map.on('click', onMapClick);
}

async function loadGeoLayers() {
  const map = state.map;
  const slug = state.slug;
  const emptyFC = { type: 'FeatureCollection', features: [] };
  const [polygons, lines, graticule, labels] = await Promise.all([
    fetchJson(dataUrl(slug, 'polygons.geojson')).catch(() => null),
    fetchJson(dataUrl(slug, 'lines.geojson')).catch(() => null),
    fetchJson(dataUrl(slug, 'graticule.geojson')).catch(() => null),
    fetchJson(dataUrl(slug, 'labels.geojson')).catch(() => null),
  ]);
  state.geoWarning = (!polygons || !lines || !labels)
    ? `${slug} 缺少主图地理矢量（可能配准未通过），仅显示原图与像素矢量`
    : '';

  // 清理旧图层与源
  for (const id of listDynamicLayerIds()) {
    if (map.getLayer(id)) map.removeLayer(id);
  }
  for (const id of ['polygons', 'lines', 'graticule', 'orig-image']) {
    if (map.getSource(id)) map.removeSource(id);
  }

  map.addSource('polygons', { type: 'geojson', data: polygons || emptyFC });
  map.addSource('lines', { type: 'geojson', data: lines || emptyFC });
  if (graticule) map.addSource('graticule', { type: 'geojson', data: graticule });

  // 原图四角叠加（无配准结果时跳过）
  if (state.meta?.cornersWgs84) {
    map.addSource('orig-image', {
      type: 'image',
      url: dataUrl(slug, 'original_preview.jpg'),
      coordinates: state.meta.cornersWgs84,
    });
    map.addLayer({
      id: 'orig-image', type: 'raster', source: 'orig-image',
      paint: { 'raster-opacity': state.origStrength / 100, 'raster-fade-duration': 0 },
    });
  }

  const polyLayers = [
    ['poly-land', ['land-primary', 'land-secondary'], 0.88],
    ['poly-water', ['water'], 0.85],
    ['poly-lake', ['lake'], 0.95],
  ];
  for (const [id, kinds, opacity] of polyLayers) {
    map.addLayer({
      id, type: 'fill', source: 'polygons',
      filter: ['in', ['get', 'kind'], ['literal', kinds]],
      paint: { 'fill-color': ['coalesce', ['get', 'color'], '#d8f0d6'], 'fill-opacity': opacity },
    });
  }

  if (graticule) {
    map.addLayer({
      id: 'graticule', type: 'line', source: 'graticule',
      paint: { 'line-color': '#5b8794', 'line-width': 1, 'line-dasharray': [3, 3], 'line-opacity': 0.65 },
    });
  }

  for (const [kind, st] of Object.entries(LINE_STYLE)) {
    map.addLayer({
      id: `line-${kind}`, type: 'line', source: 'lines',
      filter: ['==', ['get', 'kind'], kind],
      layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: {
        'line-color': st.color,
        'line-width': ['interpolate', ['linear'], ['zoom'], 4, st.width[0], 9, st.width[1]],
        ...(st.dash ? { 'line-dasharray': st.dash } : {}),
      },
    });
  }

  state.labels = (labels?.features || []).map((f) => ({
    ...f.properties,
    coord: f.geometry.coordinates,
  }));
  state.labelCoords = state.labels;
  applyLayerVisibility();
  scheduleLabelDraw();
  fitMap();
}

function listDynamicLayerIds() {
  const ids = [];
  for (const d of LAYER_DEFS) ids.push(...d.geoIds);
  ids.push('orig-image');
  return ids;
}

function fitMap() {
  const b = state.meta?.boundsWgs84;
  if (!b || !state.map) return;
  state.map.fitBounds([[b[0], b[1]], [b[2], b[3]]], { padding: 28, duration: 0 });
}

function applyLayerVisibility() {
  if (state.map) {
    for (const d of LAYER_DEFS) {
      for (const id of d.geoIds) {
        if (state.map.getLayer(id)) state.map.setLayoutProperty(id, 'visibility', state.visible[d.key] ? 'visible' : 'none');
      }
    }
    if (state.map.getLayer('orig-image')) {
      const op = state.geoBlink ? (state.blinkPhase ? 1 : 0) : state.origStrength / 100;
      state.map.setPaintProperty('orig-image', 'raster-opacity', op);
    }
  }
  syncSvgVisibility();
  scheduleLabelDraw();
}

function scheduleLabelDraw() {
  if (state.raf) return;
  state.raf = requestAnimationFrame(() => {
    state.raf = 0;
    drawLabels();
  });
}

function drawLabels() {
  const canvas = $('#labelCanvas');
  const map = state.map;
  if (!canvas || !map || !state.labels.length) return;
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  ctx.globalAlpha = state.geoBlink
    ? (state.blinkPhase ? 0 : 1)
    : Math.max(0, 1 - state.origStrength / 100);
  if (ctx.globalAlpha <= 0.01) return;

  const zoom = map.getZoom();
  const degPerPxLon = 360 / (512 * Math.pow(2, zoom));
  const font = '"Noto Serif CJK SC", SimSun, "Songti SC", serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.lineJoin = 'round';

  for (const f of state.labels) {
    if (!state.visible['labels-' + (f.colorClass || 'black')]) continue;
    const lon = f.coord[0], lat = f.coord[1];
    const degPerPx = degPerPxLon * Math.max(0.2, Math.cos(lat * Math.PI / 180));
    const size = Math.min(34, Math.max(8, (f.sizeDeg || 0.03) / degPerPx));
    const pt = map.project([lon, lat]);
    if (pt.x < -60 || pt.y < -60 || pt.x > rect.width + 60 || pt.y > rect.height + 60) continue;
    const isHi = state.highlighted && state.highlighted.text === f.text &&
      state.highlighted.coord[0] === lon && state.highlighted.coord[1] === lat;
    ctx.save();
    ctx.translate(pt.x, pt.y);
    ctx.rotate(((f.angle || 0) * Math.PI) / 180);
    ctx.font = `${isHi ? '700' : '500'} ${size}px ${font}`;
    ctx.lineWidth = isHi ? 5 : 3;
    ctx.strokeStyle = isHi ? 'rgba(255, 220, 120, .95)' : 'rgba(244, 241, 230, .82)';
    ctx.strokeText(f.text, 0, 0);
    ctx.fillStyle = isHi ? '#b24b2a' : (COLOR_CLASS_COLOR[f.colorClass] || '#1c201a');
    ctx.fillText(f.text, 0, 0);
    ctx.restore();
  }
}

function onMapClick(e) {
  // 先检测画布文字（屏幕距离最近）
  let best = null, bestDist = 18;
  for (const f of state.labels) {
    const key = `labels-${f.colorClass}`;
    if (!state.visible[key]) continue;
    const pt = state.map.project(f.coord);
    const d = Math.hypot(pt.x - e.point.x, pt.y - e.point.y);
    if (d < bestDist) { bestDist = d; best = f; }
  }
  if (best) {
    state.highlighted = best;
    scheduleLabelDraw();
    showFeatureDetail({ properties: best, geometry: { type: 'Point', coordinates: best.coord } }, e.lngLat);
    return;
  }
  const map = state.map;
  if (!map) return;
  const ids = listDynamicLayerIds().filter((i) =>
    (i.startsWith('line-') || i.startsWith('poly-'))
    && map.getLayer(i)
    && map.getLayoutProperty(i, 'visibility') !== 'none');
  if (!ids.length) return;
  const feats = map.queryRenderedFeatures(e.point, { layers: ids });
  if (feats.length) showFeatureDetail(feats[0], e.lngLat);
}

function showFeatureDetail(feature, lngLat) {
  const p = feature.properties || {};
  const cf = p.confidence;
  const rows = [
    ['稳定 id', p.id || '-'],
    ['类型', p.kind || '-'],
  ];
  if (p.text) rows.push(['注记', p.text]);
  if (cf) rows.push(['置信度', `${cf.level} · ${(cf.rules || []).join(', ')}`]);
  if (p.px_ref) rows.push(['原图锚点', `(${p.px_ref[0]}, ${p.px_ref[1]}) px`]);
  if (p.score !== undefined) rows.push(['OCR 分值', Number(p.score).toFixed(3)]);
  const rel = state.relationsMap.get(p.id);
  if (rel) rows.push(['空间关联', `${rel.target_kind} · ${rel.distance_px_approx}px · ${rel.link_confidence}`]);
  if (lngLat) rows.push(['点击位置', `${lngLat.lng.toFixed(4)}°E, ${lngLat.lat.toFixed(4)}°N`]);
  showDetail(p.text || p.word || p.kind || '矢量要素', rows, [{ act: 'locate', label: '定位' }, { act: 'close', label: '关闭' }]);
  appendReviewBox(p, lngLat);
}

/* 最小人工校核闭环：标记误检/漏检/名称错误/几何偏移/待确认，
   以稳定 id + px_ref 为主键，记录保存在浏览器 localStorage 并可导出 JSON。 */
const REVIEW_TAGS = ['误检', '漏检', '名称错误', '几何偏移', '待确认'];
function appendReviewBox(p, lngLat) {
  const body = $('#detailBody');
  const box = document.createElement('div');
  box.className = 'review-box';
  box.innerHTML = `
    <h3>人工校核</h3>
    <div class="review-tags">
      ${REVIEW_TAGS.map((t) => `<button data-tag="${t}" class="${state.reviewTag === t ? 'active' : ''}">${t}</button>`).join('')}
    </div>
    <input class="review-note-input" id="reviewNoteInput" placeholder="备注（可选）">
    <div class="review-actions">
      <button id="saveReviewBtn" class="primary">记录校核</button>
      <button id="exportReviewBtn">导出 review notes</button>
    </div>
    <div class="review-count" id="reviewCount">当前图幅已记录 ${state.reviewNotes.length} 条</div>`;
  body.appendChild(box);
  box.querySelectorAll('button[data-tag]').forEach((btn) => btn.addEventListener('click', () => {
    state.reviewTag = btn.dataset.tag;
    box.querySelectorAll('button[data-tag]').forEach((b) => b.classList.toggle('active', b === btn));
  }));
  $('#saveReviewBtn').addEventListener('click', () => {
    const tag = state.reviewTag || '待确认';
    const note = ($('#reviewNoteInput')?.value || '').trim();
    state.reviewNotes.push({
      slug: state.slug,
      id: p.id || null,
      px_ref: p.px_ref || null,
      kind: p.kind || null,
      text: p.text || null,
      tag,
      note,
      coord: lngLat ? [Number(lngLat.lng.toFixed(5)), Number(lngLat.lat.toFixed(5))] : null,
      at: new Date().toISOString(),
    });
    persistReviewNotes();
    $('#reviewCount').textContent = `当前图幅已记录 ${state.reviewNotes.length} 条`;
    $('#reviewNoteInput').value = '';
    setStatus(`已记录校核：${tag}（本图累计 ${state.reviewNotes.length} 条）`);
  });
  $('#exportReviewBtn').addEventListener('click', () => {
    const payload = { slug: state.slug, exportedAt: new Date().toISOString(), notes: state.reviewNotes };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${state.slug}-review_notes.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
}

/* ---------- 像素矢量 SVG / 并排 / 图片视图 ---------- */

async function getSvgText() {
  if (!state.svgCache.has(state.slug)) {
    state.svgCache.set(state.slug, await fetchText(dataUrl(state.slug, 'vector_pixel.svg')));
  }
  return state.svgCache.get(state.slug);
}

function syncSvgVisibility() {
  const roots = [$('#svgInner'), $('#sideRight')].filter(Boolean);
  for (const root of roots) {
    for (const def of LAYER_DEFS) {
      for (const id of def.svgIds) {
        const g = root.querySelector(`#${id}`);
        if (g) g.style.display = state.visible[def.key] ? '' : 'none';
      }
    }
  }
}

function makePanZoom(container, getInner, getSize, onApply = null, getFitRect = null, getLocalPoint = null) {
  const t = { scale: 1, tx: 0, ty: 0 };
  const apply = () => {
    const inner = getInner();
    if (inner) inner.style.transform = `translate(${t.tx}px, ${t.ty}px) scale(${t.scale})`;
    if (onApply) onApply();
  };
  const fit = () => {
    const size = getSize();
    if (!size || !size[0] || !size[1]) return;
    const r = getFitRect ? getFitRect() : container.getBoundingClientRect();
    t.scale = Math.min(r.width / size[0], r.height / size[1]) * 0.96;
    t.tx = (r.width - size[0] * t.scale) / 2;
    t.ty = (r.height - size[1] * t.scale) / 2;
    apply();
  };
  const zoomBy = (factor, cx, cy) => {
    const r = getFitRect ? getFitRect() : container.getBoundingClientRect();
    cx = cx ?? r.width / 2; cy = cy ?? r.height / 2;
    const next = Math.min(8, Math.max(0.05, t.scale * factor));
    const k = next / t.scale;
    t.tx = cx - (cx - t.tx) * k;
    t.ty = cy - (cy - t.ty) * k;
    t.scale = next;
    apply();
  };
  container.onwheel = (e) => {
    e.preventDefault();
    const [cx, cy] = getLocalPoint
      ? getLocalPoint(e)
      : (() => { const r = container.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; })();
    zoomBy(e.deltaY < 0 ? 1.18 : 1 / 1.18, cx, cy);
  };
  let dragging = false, sx = 0, sy = 0, ox = 0, oy = 0;
  container.onpointerdown = (e) => {
    dragging = true; sx = e.clientX; sy = e.clientY; ox = t.tx; oy = t.ty;
    container.setPointerCapture(e.pointerId);
  };
  container.onpointermove = (e) => {
    if (!dragging) return;
    t.tx = ox + (e.clientX - sx); t.ty = oy + (e.clientY - sy);
    apply();
  };
  container.onpointerup = () => { dragging = false; };
  return { fit, zoomBy, state: t };
}

async function prepareSvgView() {
  const svg = await getSvgText();
  const inner = $('#svgInner');
  inner.innerHTML = svg;
  const el = inner.querySelector('svg');
  if (el) {
    const vb = (el.getAttribute('viewBox') || '0 0 1 1').split(/\s+/).map(Number);
    el.style.width = `${vb[2] || state.meta.pixelSize[0]}px`;
    el.style.height = `${vb[3] || state.meta.pixelSize[1]}px`;
  }
  let base = $('#svgInner > img.svg-base');
  if (!base) {
    base = document.createElement('img');
    base.className = 'svg-base';
    base.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;';
    inner.prepend(base);
  }
  base.src = dataUrl(state.slug, 'original_preview.jpg');
  syncSvgVisibility();
  state.panZoom = makePanZoom($('#svgPan'), () => $('#svgInner'), () => getSvgSize());
  state.panZoom.fit();
  updateOrigStrength();
}

function getSvgSize() {
  const el = $('#svgInner svg');
  return el ? [parseFloat(el.style.width), parseFloat(el.style.height)] : null;
}

async function prepareSideView() {
  const svg = await getSvgText();
  const left = $('#sideLeft'), right = $('#sideRight');
  left.innerHTML = `<img src="${dataUrl(state.slug, 'original_preview.jpg')}" alt="原图">`;
  right.innerHTML = svg;
  const el = right.querySelector('svg');
  const [w, h] = state.meta.pixelSize || [2000, 2800];
  if (el) { el.style.width = `${w}px`; el.style.height = `${h}px`; }
  const img = left.querySelector('img');
  if (img) { img.style.width = `${w}px`; img.style.height = `${h}px`; }
  const place = () => {
    const t = state.panZoom.state;
    for (const node of [img, el].filter(Boolean)) {
      node.style.transform = `translate(${t.tx}px, ${t.ty}px) scale(${t.scale})`;
    }
  };
  const paneRect = () => $('#sideLeft').getBoundingClientRect();
  const localPoint = (e) => {
    const l = paneRect(), r = $('#sideRight').getBoundingClientRect();
    return [e.clientX - (e.clientX < l.right ? l.left : r.left), e.clientY - l.top];
  };
  state.panZoom = makePanZoom($('#sidePanes'), () => null, () => [w, h], place, paneRect, localPoint);
  syncSvgVisibility();
  state.panZoom.fit();
}

function showImageView(file) {
  const img = $('#imgShow');
  img.src = dataUrl(state.slug, file);
  state.panZoom = makePanZoom($('#imgPan'), () => img, () => [img.naturalWidth, img.naturalHeight]);
  const applyWhenLoaded = () => state.panZoom.fit();
  if (img.complete && img.naturalWidth) applyWhenLoaded();
  else img.onload = applyWhenLoaded;
}

function updateOrigStrength() {
  const v = state.origStrength / 100;
  $('#origOpacityVal').textContent = `${state.origStrength}%`;
  if (state.map?.getLayer('orig-image') && !state.geoBlink) {
    state.map.setPaintProperty('orig-image', 'raster-opacity', v);
  }
  const svgEl = $('#svgInner svg');
  if (svgEl && !state.pxBlink) svgEl.style.opacity = String(Math.max(0.05, 1 - v));
  scheduleLabelDraw();
}

/* 两个空间各自独立的 A/B 闪烁开关（不共用状态）：
   地理空间 = 原图四角仿射叠加 vs MapLibre 矢量；像素空间 = 原图 vs 纯矢量 SVG。 */
function applyBlink() {
  if (state.map?.getLayer('orig-image')) {
    state.map.setPaintProperty('orig-image', 'raster-opacity', state.geoBlink ? (state.blinkPhase ? 1 : 0) : state.origStrength / 100);
  }
  const svgEl = $('#svgInner svg');
  const baseImg = $('#svgInner > img.svg-base');
  if (state.pxBlink && svgEl) {
    if (baseImg) baseImg.style.opacity = '1';
    svgEl.style.opacity = state.blinkPhase ? '0' : '1';
  }
  const sideSvg = $('#sideRight svg');
  if (state.pxBlink && sideSvg && state.mode === 'side') {
    sideSvg.style.opacity = state.blinkPhase ? '0' : '1';
  }
  const badge = $('#blinkBadge');
  const active = (state.geoBlink && state.mode === 'geo') || (state.pxBlink && (state.mode === 'svg' || state.mode === 'side'));
  badge.hidden = !active;
  if (active) badge.textContent = state.blinkPhase ? 'A · 原图扫描件（仿射叠加）' : 'B · 矢量图层';
  scheduleLabelDraw();
}

function syncBlinkTimer() {
  if ((state.geoBlink || state.pxBlink) && !state.blinkTimer) {
    state.blinkTimer = setInterval(() => {
      state.blinkPhase = !state.blinkPhase;
      applyBlink();
    }, 650);
  } else if (!state.geoBlink && !state.pxBlink && state.blinkTimer) {
    clearInterval(state.blinkTimer);
    state.blinkTimer = null;
    state.blinkPhase = false;
  }
  applyBlink();
}

function setMode(mode) {
  state.mode = mode;
  $$('#modeSwitch button').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
  for (const id of ['geoView', 'svgView', 'sideView', 'imgView']) $(`#${id}`).hidden = true;
  $('#layerControls').style.opacity = '1';
  const run = async () => {
    if (mode === 'geo') {
      $('#geoView').hidden = false;
      state.map.resize();
      scheduleLabelDraw();
    } else if (mode === 'svg') {
      $('#svgView').hidden = false;
      await prepareSvgView();
    } else if (mode === 'side') {
      $('#sideView').hidden = false;
      await prepareSideView();
    } else if (mode === 'georef') {
      $('#imgView').hidden = false;
      showImageView('georef_check.jpg');
    } else if (mode === 'original') {
      $('#imgView').hidden = false;
      showImageView('original_preview.jpg');
    }
    applyBlink();
    const warn = mode === 'geo' && state.geoWarning ? ` · ${state.geoWarning}` : '';
    setStatus(`${state.meta.title} · ${({ geo: '地理矢量', svg: '像素矢量', side: '并排对比', georef: '配准核查', original: '原图' })[mode]}${warn}`);
  };
  run().catch((err) => setStatus(`视图加载失败：${err.message}`));
}

/* ---------- 搜索 ---------- */

function renderSearch(q) {
  const box = $('#searchResults');
  q = q.trim();
  if (!q) { box.innerHTML = ''; return; }
  const hits = state.labels
    .filter((f) => (f.text || '').includes(q) || (f.word || '').includes(q))
    .sort((a, b) => (b.score || 0) - (a.score || 0))
    .slice(0, 40);
  box.innerHTML = hits.length
    ? hits.map((f, i) => `<button class="search-item" data-i="${i}"><span>${escapeHtml(f.text)}</span><span class="cls">${COLOR_CLASS_NAME[f.colorClass] || f.colorClass}</span></button>`).join('')
    : '<div class="search-empty">未找到匹配地名</div>';
  box.querySelectorAll('button').forEach((btn) => btn.addEventListener('click', () => {
    const f = hits[Number(btn.dataset.i)];
    state.highlighted = f;
    setMode('geo');
    state.map.flyTo({ center: f.coord, zoom: 9 });
    showFeatureDetail({ properties: f, geometry: { type: 'Point', coordinates: f.coord } }, { lng: f.coord[0], lat: f.coord[1] });
  }));
}

/* ---------- 加载一张图 ---------- */

async function loadMap(slug) {
  const meta = state.maps.find((m) => m.slug === slug);
  if (!meta) return;
  state.slug = slug;
  state.meta = meta;
  state.qc = await fetchJson(dataUrl(slug, 'qc_report.json')).catch(() => null);
  const relDoc = await fetchJson(dataUrl(slug, 'relations.json')).catch(() => null);
  state.relations = relDoc;
  state.relationsMap = new Map((relDoc?.links || []).map((l) => [l.label_id, l]));
  state.reviewNotes = loadAllReviewNotes()[slug] || [];
  state.highlighted = null;
  $('#detailPanel').hidden = true;
  $('#searchInput').value = '';
  $('#searchResults').innerHTML = '';
  renderTabs();
  renderInfo();
  renderDownloads();
  setStatus(`加载 ${meta.title} 的矢量数据…`);
  try {
    await loadGeoLayers();
    setMode(state.mode);
  } catch (err) {
    setStatus(`加载失败：${err.message}`);
  }
}

/* ---------- 启动 ---------- */

async function main() {
  window.__viewer = state;
  initMap();
  renderLayerControls();
  renderLegend();

  $$('#modeSwitch button').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
  $('#downloadBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    $('#downloadMenu').hidden = !$('#downloadMenu').hidden;
  });
  document.addEventListener('click', () => { $('#downloadMenu').hidden = true; });
  $('#closeDetail').addEventListener('click', () => { $('#detailPanel').hidden = true; });
  $('#origOpacity').addEventListener('input', (e) => {
    state.origStrength = Number(e.target.value);
    updateOrigStrength();
  });
  $('#geoBlink').addEventListener('change', (e) => {
    state.geoBlink = e.target.checked;
    if (state.geoBlink) setMode('geo');
    syncBlinkTimer();
  });
  $('#pxBlink').addEventListener('change', (e) => {
    state.pxBlink = e.target.checked;
    if (state.pxBlink && state.mode !== 'svg' && state.mode !== 'side') setMode('svg');
    syncBlinkTimer();
  });
  $('#searchInput').addEventListener('input', (e) => renderSearch(e.target.value));

  $('#zoomIn').addEventListener('click', () => state.map.zoomIn());
  $('#zoomOut').addEventListener('click', () => state.map.zoomOut());
  $('#fitBounds').addEventListener('click', fitMap);
  $('#svgZoomIn').addEventListener('click', () => state.panZoom?.zoomBy(1.25));
  $('#svgZoomOut').addEventListener('click', () => state.panZoom?.zoomBy(0.8));
  $('#svgFit').addEventListener('click', () => state.panZoom?.fit());
  $('#sideZoomIn').addEventListener('click', () => state.panZoom?.zoomBy(1.25));
  $('#sideZoomOut').addEventListener('click', () => state.panZoom?.zoomBy(0.8));
  $('#sideFit').addEventListener('click', () => state.panZoom?.fit());
  $('#imgZoomIn').addEventListener('click', () => state.panZoom?.zoomBy(1.25));
  $('#imgZoomOut').addEventListener('click', () => state.panZoom?.zoomBy(0.8));
  $('#imgFit').addEventListener('click', () => state.panZoom?.fit());

  try {
    state.maps = await fetchJson('/api/maps');
  } catch (err) {
    setStatus(`无法读取 /api/maps：${err.message}`);
    return;
  }
  if (!state.maps.length) {
    setStatus('vectorizer/out 下没有可展示的图幅（需配准通过且主图 GeoJSON 齐备）');
    return;
  }
  await loadMap(state.maps[0].slug);
}

main();
