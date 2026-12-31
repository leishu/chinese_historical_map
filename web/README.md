# 中国历史地图集 · 矢量地图 Web 服务（`web/`）

基于 `vectorizer/out/` 的纯矢量产物构建的多图 Web 服务，取代旧的荆州单图 MapLibre 工程（旧工程源码已备份至 `web-legacy/`）。零构建、零外部 CDN 依赖，Node 原生 HTTP 服务 + 本地 vendor 化的 MapLibre GL v6。

## 启动

```bash
cd web
npm start                 # 或 node server.mjs
# 打开 http://127.0.0.1:4173/
```

可通过 `PORT=8080 node server.mjs` 修改端口。服务默认绑定 `127.0.0.1`。

## 数据来源

服务直接读取 `../vectorizer/out/`，无需复制数据：

- `GET /api/maps`：扫描 `vectorizer/out/*/meta.json`，返回可用图幅清单（当前 3 张标杆图：`jz_xihan` 西汉·荆州刺史部、`cq_chunqiu` 春秋时期全图、`hb_qing` 清·湖北；后续批处理新增图幅后自动出现，无需改前端）。
- `GET /data/<slug>/<file>`：静态提供 GeoJSON、SVG、meta.json、核对图与预览图（文件名白名单，防路径穿越）。
- 页面、脚本、样式与 MapLibre 资源分别由 `/`、`/static/`、`/vendor/` 提供。

## 视图模式

| 模式 | 说明 |
| --- | --- |
| **地理矢量** | MapLibre GL 加载 `polygons/lines/graticule.geojson` 按 `kind` 分层渲染；`labels.geojson` 用 Canvas 按 `colorClass` 与 `angle/sizeDeg` 绘制（离线无 glyphs 依赖）；支持点击要素、地名检索定位与四角原图叠加核对 |
| **像素矢量** | 直接展示 `vector_pixel.svg`，包含主图 + 附图 + 图例的完整矢量内容，图层开关作用于 SVG `<g id>` |
| **并排对比** | 左原图扫描件、右实时分层 SVG，两侧同步缩放平移 |
| **配准核查** | 展示 `georef_check.jpg` |
| **原图** | 展示 `original_preview.jpg` |

「原图核对强度」滑杆：地理矢量视图下控制四角仿射叠加的扫描图透明度；像素矢量视图下控制原图与矢量的浓度对比。注意四角叠加是仿射近似，配准本身为二次多项式非线性映射，边缘可能有轻微偏差。

**两个独立的 A/B 闪烁开关**（不共用状态）：
- 「地理视图 A/B 闪烁」：原图四角仿射叠加与 MapLibre 矢量快速交替，检验配准效果；因叠加为仿射近似，边缘小偏移不一定是配准模型问题（界面已标注）。
- 「像素视图 A/B 闪烁」：在像素矢量/并排视图交替显示原图与纯矢量 SVG，检验矢量化几何与像素坐标对齐。
- 验收页 `vectorizer/out/benchmark_review/index.html` 另提供同语义的像素空间 A/B 闪烁开关。

## 图层与交互

- 图层开关分面状、线状、文字、参考四组，与 `vectorizer/DESIGN.md` §3 的体例一一对应：`boundary-major` 紫界、`river` 古河道、`swamp` 沼泽（蓝虚线）、`river-brown` 今河流、`boundary-admin` 行政界、`coastline-modern/ancient` 今/古海岸、`labels-black/brown/cyan` 按字色分层。
- 地名检索实时过滤 `labels.geojson`，点击结果飞到对应位置并高亮、显示属性详情（稳定 id、结构化置信度、原图像素锚点与空间关联）。
- 信息栏显示 `pipelineVersion` / `builtAt` 与 `qc_report.json` 的 report-only 质检状态（pass/warn，不阻断导出）。
- 详情面板支持最小人工校核闭环：标记误检 / 漏检 / 名称错误 / 几何偏移 / 待确认，附备注，以稳定 `id + px_ref` 为主键保存在浏览器本地并导出 `<slug>-review_notes.json`。
- 「下载」菜单提供 GeoJSON、SVG、meta.json、qc_report.json、relations.json 与核对图直链。

## 文件

```
web/
├── package.json
├── server.mjs             # Node 原生 HTTP 服务与 /api/maps 扫描
├── public/
│   ├── index.html
│   ├── style.css
│   └── app.js             # 前端全部逻辑
└── vendor/                # maplibre-gl.mjs / worker / css（从旧工程提取）
```

## 与旧工程的关系

旧 `web/`（Python 离线提取 + TS/Vite 单图应用，配准绑定 1215×1732 版本荆州图）源码备份在 `web-legacy/`，其原始提取脚本与精选标签可作为参考，但不再由本服务加载。当前服务的数据源与配准均来自 `vectorizer/` 使用的 2032×2897 原图体系，两者不可混用。
