# 中国历史地图集 · 古地图矢量化与交互展示

以谭其骧主编《中国历史地图集》（`original/` 下按朝代收录的 308 张扫描图）为素材，构建**从古地图扫描件到分层矢量数据、再到交互地图**的纯离线工程。

仓库内包含两条相互衔接的部分：

| 部分 | 目录 | 定位 | 主要产出 |
| --- | --- | --- | --- |
| 通用矢量化管线（v6） | `vectorizer/` | 面向全部 308 张图的文字 OCR、线面矢量化与经纬网配准；已用 3 张标杆图验证 | 纯矢量 `vector_pixel.svg`、WGS84 GeoJSON、核对图与自包含验收页 |
| 多图矢量 Web 服务 | `web/` | 直接读取 `vectorizer/out/` 的 Node 静态服务 + MapLibre GL 前端，零构建、零外部依赖 | `http://127.0.0.1:4173/` 交互地图 |

核心原则：**纯矢量为主、原图核对为辅**；OCR 与线面提取按阶段缓存、解耦迭代；像素空间（含主图 + 附图 + 图例）与经纬度空间（仅主图）双空间并存。

---

## 目录结构

```
.
├── original/                  # 《中国历史地图集》19 个朝代目录，共 308 张扫描 JPG
│   └── README.md              # 完整图目索引与参考资料
├── vectorizer/                # 通用古地图矢量化管线（Python）
│   ├── DESIGN.md              # 完整设计文档：流程、算法、参数、实测数据、已知边界
│   ├── frame_grid.py          # 外图框内边界与内部附注框检测
│   ├── ocr_text.py            # PaddleOCR 封装、竖排处理、字色分类、文字掩膜
│   ├── core.py / graticule.py # 骨架追踪、折线缝合、经纬网检测与窄带擦除
│   ├── lines.py               # 紫界、青河、沼泽、棕线、海岸线、蓝色/浅棕湖泊、色块提取
│   ├── profiles.py / profiles.yaml  # 按图符号规则表（阈值 / 体例开关 / 附注框坐标）
│   ├── georef.py              # 边框读数解析、经纬网编号、二次多项式坐标映射
│   ├── render_preview.py      # 像素核对图渲染与 SVG 分组导出
│   ├── run_ocr_stage.py       # 阶段 1：OCR 入口与缓存
│   ├── run_text_removal_stage.py  # 阶段 1.5：去字底图（OCR 框内字墨迹擦除 + Telea 修补）
│   ├── supplement_ocr_boxes.py    # 2×/3× 放大 OCR 补检（仅补去字召回，不动阶段 1 缓存）
│   ├── build_text_removal_compare.py  # 原图 vs 去字后对照页
│   ├── run_lines_stage.py     # 阶段 2：线条/色块/附图/图例入口
│   ├── run_georef_stage.py    # 阶段 3：配准与 SVG/GeoJSON 导出入口
│   ├── build_benchmark_review.py  # 阶段 4：生成自包含交互验收页
│   ├── feature_ids.py         # 共享稳定 id / 像素锚点 / 结构化置信度
│   ├── run_qc_stage.py        # 轻量 report-only 质检（qc_report.json）
│   └── link_labels.py         # 低风险文字-要素弱关联（relations.json）
│   └── out/                   # 各图产物（缓存、SVG、GeoJSON、核对图、验收页）
├── web/                       # 基于 vectorizer 产物的多图矢量 Web 服务（Node 原生服务）
│   ├── server.mjs             # HTTP 服务、/api/maps 扫描、/data/ 映射 vectorizer/out
│   ├── public/                # index.html / style.css / app.js（MapLibre GL + Canvas 文字）
│   ├── vendor/                # 本地 vendor 化 maplibre-gl.mjs / worker / css
│   └── README.md              # 服务说明与视图模式
├── web-legacy/                # 旧版荆州单图工程备份（Python 提取 + TS/Vite，已停用）
├── models/                    # 本地离线模型（ocr/）与 PaddlePaddle wheel（wheels/）
├── .venv-ocr/                 # vectorizer 所用 Python 3.13 虚拟环境
└── .gitignore
```

---

## 数据来源与配准约束（重要）

- **原始地图仓库**：`original/` 下的扫描图来自 `git@github.com:imbian/chinese_historical_map.git`。
- 图目索引见 `original/README.md`，主要参考资料：[国学导航－中国历史地图集](http://www.guoxue123.com/other/map/zgmap/index.htm)（谭其骧主编扫描版）、[观沧海](https://www.ageeye.cn/)（协作矢量项目）、[osgeo 中国历史地图](https://www.osgeo.cn/list/gzgls)。
- **两套《荆州刺史部》分辨率不同，不可混用配准**：
  - 当前 `web/` 服务直接读取 `vectorizer/out/`，其 `jz_xihan` 绑定 `original/西汉/荆州刺史部.jpg`（**2032 × 2897**）；
  - 停用的 `web-legacy/` 工程绑定的是用户上传的 **1215 × 1732** 版本（含 95 条精选标签坐标），两套坐标不可混用。
  - 更换扫描图分辨率必须按比例重做经纬网配准与坐标缩放。
- 左下角「宛县附近」等局部附图（比例尺与主图不同）在像素空间完整矢量化，但**不进入主图 WGS84 GeoJSON**，否则会投影成错误位置上的假地名、假线。

---

## 环境准备

已在本机预置离线环境，直接可用；换机器时按下列方式重建：

```bash
# 1) 通用矢量化管线：Python 3.13 + .venv-ocr
#    PaddlePaddle 3.2（wheel 见 models/wheels/）、PaddleOCR PP-OCRv5_server_det / rec /
#    PP-LCNet_x1_0_textline_ori（模型见 models/ocr/），CPU 推理、无外网依赖
python3.13 -m venv .venv-ocr
.venv-ocr/bin/pip install models/wheels/paddlepaddle-*.whl
.venv-ocr/bin/pip install paddleocr==3.8.0 opencv-contrib-python-headless shapely scikit-image pillow numpy

# 2) Web 服务：仅需 Node >= 18，零 npm 依赖、无需构建
node -v
```

> 本机 `/tmp` 仅为 10MB tmpfs，运行大图阶段前建议 `export TMPDIR=/home/leishu/workspace/.tmp`（目录需预先创建）。

---

## 快速开始

### A. 通用矢量化管线（`vectorizer/`）

在项目根目录执行。当前 3 张标杆图 slug：`jz_xihan`（西汉·荆州刺史部）、`cq_chunqiu`（春秋时期全图）、`hb_qing`（清·湖北）。

首次运行或规则大改后按标准顺序执行（让精验经纬网回流擦除生效）：

```bash
export TMPDIR=/home/leishu/workspace/.tmp

# 1) OCR（有缓存则秒过；--force 强制重算）
.venv-ocr/bin/python vectorizer/run_ocr_stage.py jz_xihan cq_chunqiu hb_qing

# 1.5) 去字底图：2×/3× 放大补检漏检小字 → 合并 → 按 OCR 框内字墨迹擦除并修补
.venv-ocr/bin/python vectorizer/supplement_ocr_boxes.py jz_xihan cq_chunqiu hb_qing --scale 2 --tile 600 --out ocr_supplement_2x.json --force
.venv-ocr/bin/python vectorizer/supplement_ocr_boxes.py jz_xihan cq_chunqiu hb_qing --scale 3 --tile 400 --out ocr_supplement_3x.json --force
.venv-ocr/bin/python vectorizer/supplement_ocr_boxes.py --merge jz_xihan cq_chunqiu hb_qing
.venv-ocr/bin/python vectorizer/run_text_removal_stage.py jz_xihan cq_chunqiu hb_qing
.venv-ocr/bin/python vectorizer/build_text_removal_compare.py

# 2) 先跑一遍配准，生成/刷新 graticule_verified_px.json
.venv-ocr/bin/python vectorizer/run_georef_stage.py jz_xihan cq_chunqiu hb_qing

# 3) 用精验网格强擦重算线条、色块、附图与图例符号
.venv-ocr/bin/python vectorizer/run_lines_stage.py --force jz_xihan cq_chunqiu hb_qing

# 4) 再跑配准导出最终 SVG / GeoJSON / meta.json / 预览核对图
.venv-ocr/bin/python vectorizer/run_georef_stage.py jz_xihan cq_chunqiu hb_qing

# 5) 生成自包含离线交互验收页
.venv-ocr/bin/python vectorizer/build_benchmark_review.py

# 6) report-only 质检与低风险文字-要素关联（不阻断导出、不改现有 GeoJSON 结构）
.venv-ocr/bin/python vectorizer/run_qc_stage.py jz_xihan cq_chunqiu hb_qing
.venv-ocr/bin/python vectorizer/link_labels.py jz_xihan cq_chunqiu hb_qing
```

注：阶段 3 会复用 `georef_debug.json` 里缓存的四边框经纬度 OCR 读数；改了边框读数代码或替换原图时，在步骤 2/4 加 `--force` 忽略该缓存。阶段 3 配准失败时会删除旧的 `*.geojson` 与 `graticule_verified_px.json`，并在 `meta.json` 写 `georefOk=false` / `artifactsValid=false`，下游不会再误用。

打开 `vectorizer/out/benchmark_review/index.html` 可并排核对原图、纯矢量 SVG 与配准结果，无需启动服务器。
打开 `vectorizer/out/text_removal_compare/index.html` 可查看三图「原图 vs 去字后」对照（滑块对比、擦除掩膜叠加、局部 1:1 检视）。

**单图产物**位于 `vectorizer/out/<slug>/`：

- `vector_pixel.svg`：像素空间完整纯矢量图（主图 + 附图 + 图例）
- `labels.geojson` / `lines.geojson` / `polygons.geojson` / `graticule.geojson`：WGS84 主图矢量
- `meta.json`：配准模型、四角落点、边框残差、各类要素计数、`pipelineVersion` / `builtAt`
- `qc_report.json` / `qc_id_snapshot.json`：report-only 质检报告（status 仅 pass/warn）与稳定 id 快照
- `relations.json`：青/棕字水系挂接与黑字弱关联（不含政区面化）
- `ocr_items.json` / `labels_pixel.json` / `lines_pixel.json` / `polygons_pixel.json` / `boxes.json`：阶段缓存（线/面缓存含稳定 `id`、`px_ref`、`px_bbox`、`conf`）
- `text_removed.png` / `text_removed.jpg` / `text_removal_mask.png` / `text_removal_stats.json`：去字底图、擦除掩膜与统计
- `ocr_supplement_items.json`（含分轮 `ocr_supplement_2x/3x.json`）：去字用补检框（不改阶段 1 缓存）
- `full_vector.jpg` / `overlay_blend.jpg` / `georef_check.jpg` / `ocr_check_compare.jpg` 等核对图

### B. 多图矢量 Web 服务（`web/`）

```bash
cd web
npm start          # 或 node server.mjs，访问 http://127.0.0.1:4173/
```

服务自动扫描 `vectorizer/out/*/meta.json`，只展示 `georefOk = true` 且主图 GeoJSON 齐备的图幅（新增图幅无需改代码；配准失败的图幅及其旧产物会被阶段 3 清理，不会混进推荐列表）。支持 5 种视图：地理矢量（MapLibre GL 分层 GeoJSON + Canvas 文字）、像素矢量（含附图与图例的 SVG）、并排对比、配准核查、原图；并提供图层开关、原图核对强度滑杆、地名检索定位、要素详情与 GeoJSON/SVG 下载。详见 `web/README.md`。

---

## 图层体例与配准

管线按《中国历史地图集》古今同图叠印体例拆分图层（完整表见 `vectorizer/DESIGN.md` §3）：

| 原图符号 | 含义 | 图层 `kind` |
| --- | --- | --- |
| 紫色粗/细线 | 主政区界（部界、省界、府界） | `boundary-major` |
| 青色粗线 + 青色注记 | 历史古河道、古水系 | `river` |
| 蓝色短横虚线簇 | 沼泽（云梦泽等） | `swamp` |
| 棕色细实线 + 棕色河名 | 今河流（现代参考） | `river-brown` |
| 棕色点横线 | 行政区划界线 | `boundary-admin` |
| 浅蓝湖水、浅棕/棕色暖色湖面 / 浅蓝海水外缘 | 湖泊 / 今海岸线 | `lake` / `coastline-modern` |
| 黑 / 棕 / 青文字 | 古地名 / 今地名 / 水系注记 | `labels-black` / `labels-brown` / `labels-cyan` |

经纬网配准先由边框经纬度读数 OCR 解析网格编号与步长，再用二次多项式拟合 `pixel → (lon, lat)`；边界残差与验证经纬线记录在 `meta.json` 中，用于判断该图是否可导出 GeoJSON（`georefOk`）。

---

## 当前进度与已知边界

3 张标杆图均已完成配准与导出（`georefOk = true`）；西汉荆州刺史部边框残差中位 0.69 px / 最大 1.91 px，清湖北 0.61 / 1.78 px，春秋全图 9.36 / 16.88 px。文字主图保留率均在 99% 以上。

已知边界（详见 `vectorizer/DESIGN.md` §8）：

1. 古海岸线召回保守（仅保留高置信弧段）；
2. `boundary-admin` 短碎点划界段召回有限；
3. 成片蓝短横虚线已拆为 `swamp` 图层并从古河道扣除；稀疏沼泽（<40 条短横）与零星湖滩晕线仍可能留在 `river`，可在图层面板分别关闭核对；
4. 图例符号以圆环近似，线型小样未展开；
5. 极小字、异体字、密集竖排注记存在 OCR 固有误差。

面向剩余 308 张批处理：Symbol Profile 规则表已落地为 `vectorizer/profiles.yaml` + `profiles.py`（含 `features` 体例开关、`knownBoxes` 人工附注框、配置键与值/范围校验，阶段 1/2 按输入指纹缓存失效），新增图幅只需在 `overrides` 追加条目。下一步是轻量预扫描按符号体例聚类，再为每簇各补一份规则表分批跑，而非把当前阈值当全局常数硬套。

---

## 文档索引

- [`vectorizer/DESIGN.md`](vectorizer/DESIGN.md) — 矢量化管线完整设计、算法细节、参数与实测数据
- [`web/README.md`](web/README.md) — 多图矢量 Web 服务说明、视图模式与数据来源
- [`original/README.md`](original/README.md) — 《中国历史地图集》完整图目与参考资料
