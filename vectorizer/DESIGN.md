# 中国古代地图矢量化管线设计文档

版本：v6（3 张标杆图验证版）  
适用代码目录：`vectorizer/`（Python 虚拟环境 `.venv-ocr/`）  
文档日期：2026-12-31

---

## 1. 目标与设计原则

把 `original/` 下的《中国历史地图集》扫描图（谭其骧体系，古今同图叠印）转换为**可分层、可核对、可导出的矢量数据**。

已确认的产品与技术原则：

1. **纯矢量为主，原图核对为辅**：展示成果由色块 `<path>`、线条 `<path>`、文字 `<text>` 组成，不依赖原图贴片；同时保留「原图叠加核对」「并排对比」「经纬网配准核查」视图用于验收。
2. **OCR 用全 server 高精度档**：`PP-OCRv5_server_det` + `PP-OCRv5_server_rec`，外加 `PP-LCNet_x1_0_textline_ori` 行方向分类（CPU 推理，模型存于本地 `models/ocr/`，无外网依赖）。
3. **线条/色块不走 OCR 或通用语义分割大模型**，而是用「颜色掩膜 + 形态学 + 骨架图追踪 + 几何后验筛选」的传统 CV 管线：可解释、可按图例体例调参、坐标保持像素级精确。
4. **按阶段缓存、解耦迭代**：OCR、线条/色块、配准各自独立落盘缓存，改配准不用重跑 OCR，改线条阈值不用重跑 Paddle 推理。
5. **坐标双空间并存**：
   - 像素空间（原图像素坐标）：承载主图 + 附图 + 图例的完整内容，输出 `vector_pixel.svg` 与验收页；
   - 经纬度空间（WGS84）：仅承载主图要素（附图若套主图投影会变成错误经纬度上的假地名、假线），输出标准 GeoJSON。

---

## 2. 总体流程与模块分工

```mermaid
flowchart TD
    SRC["original/&lt;朝代&gt;/&lt;图名&gt;.jpg<br/>谭其骧《中国历史地图集》扫描图"]

    FG["公共模块 · frame_grid.py<br/>detect_outer_frame → inner<br/>detect_inner_boxes → bboxPx / boxType<br/>青色内图框 neatline 检测 / 附图内容区裁剪<br/>由阶段 1、2、3 入口各自调用，非独立串行阶段"]

    subgraph P1["阶段 1 · OCR 文字提取 · run_ocr_stage.py / ocr_text.py"]
        O1["1200×1200 切块（重叠 200）<br/>PP-OCRv5_server_det 检测"]
        O2["主轴展开 / 竖排切格拼横条<br/>PP-OCRv5_server_rec 识别<br/>PP-LCNet_x1_0_textline_ori 方向分类"]
        O3["merge_uniform_char_chains 散字链合并<br/>dedup_final_items 去重<br/>ink_color_class → black / brown / cyan"]
        O4[("阶段缓存<br/>ocr_items.json · labels_pixel.json<br/>text_mask.png")]
    end

    subgraph P2["阶段 2 · 线条与色块矢量化 · run_lines_stage.py / lines.py / core.py / graticule.py"]
        L0["经纬网检测与窄走廊擦除<br/>+ 精验经纬网折线窄带擦除<br/>+ 青色内图框 neatline 排除带"]
        L1["紫色政区界 boundary-major<br/>青色古河道 river（紫界邻域抑制 + 河湖晕线过滤）<br/>蓝色短横虚线沼泽 swamp"]
        L2["棕线闭运算贯通追踪 + small_frac 拆分<br/>river-brown 今河流细实线<br/>boundary-admin 行政界点横线"]
        L3["海水多边形 → coastline-modern<br/>沿海高置信平行弧 → coastline-ancient<br/>陆地面色块 + 蓝色/浅棕湖泊 lake"]
        L4["附注框分支<br/>inset：按青色内图框裁内容区后独立跑同管线<br/>legend：符号墨迹圆环/圆点提取"]
        L5[("阶段缓存<br/>lines_pixel.json · polygons_pixel.json<br/>boxes.json")]
    end

    subgraph P3["阶段 3 · 经纬网配准与导出 · run_georef_stage.py / georef.py"]
        R1["边框经纬度读数 OCR<br/>复用 georef_debug.json<br/>网格曲线赋值与验证"]
        R2["二次多项式非线性映射<br/>pixel → (lon, lat)"]
        R3["精验经纬网像素折线<br/>graticule_verified_px.json"]
        R4[["像素空间输出<br/>vector_pixel.svg<br/>核对图 vector_only / overlay_blend /<br/>full_vector / georef_check.jpg"]]
        R5[["WGS84 主图输出（仅 region=main）<br/>labels / lines / polygons / graticule.geojson"]]
        R6[["meta.json<br/>配准角点 · 要素统计 · 附注框"]]
    end

    subgraph P4["阶段 4 · 交互验收页 · build_benchmark_review.py"]
        B1[["内嵌 SVG + base64 原图/核查图 + meta<br/>benchmark_review/index.html"]]
    end

    WEB[["web/ 多图矢量服务<br/>MapLibre GL + Canvas 文字"]]

    SRC --> O1
    FG -. "inner / boxes" .-> O1
    FG -. "inner / boxes.json（阶段 2 写）" .-> L0
    FG -. "附注框 bboxPx" .-> L4
    FG -. "inner" .-> R1
    O1 --> O2 --> O3 --> O4
    O4 --> L0
    L0 --> L1 --> L2 --> L3 --> L4 --> L5
    L5 --> R1
    R1 --> R2 --> R3
    R3 -. "精验网格回流擦除（跨轮）" .-> L0
    R2 --> R4
    R2 --> R5
    R2 --> R6
    R4 --> B1
    R6 --> B1
    R5 --> WEB
    R6 --> WEB

    classDef cache fill:#eef6f7,stroke:#4fb3b8,stroke-dasharray:3 3,color:#1f2937;
    classDef output fill:#f5f0e1,stroke:#c9a24b,color:#1f2937;
    classDef util fill:#f3f4f6,stroke:#9ca3af,stroke-dasharray:3 3,color:#1f2937;
    class O4,L5,R3 cache;
    class R4,R5,R6,B1,WEB output;
    class FG util;
```

图例：实线箭头为主流程与缓存传递；虚线箭头表示公共模块调用（`frame_grid.py` 不是独立串行阶段，而是被阶段 1/2/3 入口各自调用，其中 `boxes.json` 由阶段 2 写、阶段 3 读）、附注框 `bboxPx` 派生，以及**精验经纬网回流擦除**（阶段 3 首轮配准导出的 `graticule_verified_px.json` 供下一轮 `run_lines_stage.py --force` 强擦重算，属跨轮收敛而非单次贯穿）；青色虚框为阶段缓存、灰色虚框为公共模块、琥珀框为最终产物。阶段 3 是唯一同时产出像素空间与 WGS84 空间的节点，两者严格区分：验收页只消费像素空间产物（SVG、原图/核查图 JPG）与 `meta.json`，不消费 GeoJSON；`web/` 服务消费 WGS84 GeoJSON 与 `meta.json`。

**标准执行顺序**（首次或规则大改后，为了让精验经纬网回流擦除生效）：

```bash
export TMPDIR=/home/leishu/workspace/.tmp   # /tmp 仅 10MB tmpfs，必须改临时目录

# 1) OCR（不带 --force 时有缓存则秒过；加 --force 强制重算）
.venv-ocr/bin/python vectorizer/run_ocr_stage.py jz_xihan cq_chunqiu hb_qing

# 2) 先跑一遍配准，生成/刷新 graticule_verified_px.json
.venv-ocr/bin/python vectorizer/run_georef_stage.py jz_xihan cq_chunqiu hb_qing

# 3) 用精验网格强擦重算线条、色块、附图与图例符号
.venv-ocr/bin/python vectorizer/run_lines_stage.py --force jz_xihan cq_chunqiu hb_qing

# 4) 再跑配准导出最终 SVG / GeoJSON / meta.json / 预览核对图
.venv-ocr/bin/python vectorizer/run_georef_stage.py jz_xihan cq_chunqiu hb_qing

# 5) 重新生成自包含验收页
.venv-ocr/bin/python vectorizer/build_benchmark_review.py
```

**为什么是收敛迭代而非线性流程**：阶段 3 首轮配准产出的 `graticule_verified_px.json` 是阶段 2 强擦重算的输入，而阶段 2 重算出的 `lines_pixel.json` / `polygons_pixel.json` 又是阶段 3 末轮导出的输入，形成 `georef → lines --force → georef` 的闭环。阶段 1/2 均已引入独立缓存元数据文件记录输入指纹，命中才读缓存、未命中直接重算（不再先删缓存再读旧文件）：阶段 1 的 `ocr_cache_meta.json` 记录缓存版本号、原图 SHA-256、OCR 代码指纹（`ocr_text.py` / `frame_grid.py` / `run_ocr_stage.py`）以及 `ink_color` / `knownBoxes` / `slug`（不直接哈希整份 `profiles.yaml`，避免注释改动触发无谓重 OCR）；阶段 2 的 `lines_cache_meta.json` 记录缓存版本号、`profiles.yaml` 内容哈希、算法代码指纹（`lines.py` / `graticule.py` / `core.py` / `frame_grid.py` / `run_lines_stage.py`）、原图 SHA-256、knownBoxes/boxes、外框、OCR 结果与精验网格指纹。改配置、换原图或改算法后不传 `--force` 也会自动失效，但标准顺序仍推荐保留 `--force` 以确保精验网格回流生效。两阶段进入重算路径时都会先移走旧缓存元数据，避免重算中途崩溃后旧 key 仍与半新数据匹配。阶段 3 除边框读数缓存外每次全量重算，因此把它放在回流前后各跑一次成本可控。

**阶段 3 的边框读数缓存**：`georef_debug.json` 的 `border` 字段缓存四边框经纬度 OCR 结果（与配准算法解耦，改配准拟合时无需重跑 OCR）。默认只要该字段四边齐备就复用，因此**改边框读数 OCR 逻辑或替换原图后必须传 `--force`**（`run_georef_stage.py --force <slug>` 会忽略该缓存并重新 OCR 边框）。其余产物每次全量重算。

**缓存读写矩阵**（`W` 写、`R` 读、`R/W` 先读缓存或重算再覆写；图中以此判定改动后的最小重跑范围）：

| 缓存 / 产物 | 阶段 1 OCR | 阶段 2 lines | 阶段 3 georef | 阶段 4 review |
| --- | :---: | :---: | :---: | :---: |
| `ocr_items.json` / `text_mask.png` | W | R | — | — |
| `ocr_cache_meta.json` | R/W | — | — | — |
| `labels_pixel.json` | W | R | R | — |
| `boxes.json` | —（现算打 `boxType`；阶段 1 不落盘） | R/W | R | — |
| `lines_cache_meta.json` | — | R/W | — | — |
| `graticule_verified_px.json` | — | R | W（关闭经纬网时写 `[]`） | — |
| `lines_pixel.json` / `polygons_pixel.json` | — | W | R | — |
| `georef_debug.json` | — | — | R/W | — |
| `vector_pixel.svg` / `meta.json` / `georef_check.jpg` | — | — | W | R |
| `original_preview.jpg` | — | — | —（外部维护） | R |
| `benchmark_review/index.html` | — | — | — | W |

**改动 → 最小重跑规则**（`web/` 服务实时读取 `vectorizer/out/`，改前端或规则无需重跑任何阶段；`profiles.yaml` 决定生效体例参数）：

| 改动范围 | 需重跑阶段 |
| --- | --- |
| 仅验收页模板 / `web/` 前端 | 阶段 4（`build_benchmark_review.py`）或无需重跑 |
| `georef_gate` / `georef.py` / 边框读数缓存 | 阶段 3 → 阶段 4（若精验网格有变化再补 `lines --force` + 阶段 3） |
| `purple_core` / `sea` / `lake` / `brown_split` / 线条算法 / `profiles.yaml` 体例阈值 | 阶段 2 `--force` → 阶段 3 → 阶段 4 |
| `ink_color` / OCR 检测识别 / 切块参数 | 阶段 1 `--force` → 阶段 3 → 阶段 2 `--force` → 阶段 3 → 阶段 4 |
| 更换原图或新增图幅 | 完整 5 步标准顺序 |

模块职责一览：

| 文件 | 职责 |
| --- | --- |
| `profiles.yaml` / `profiles.py` | 按图符号规则表（Symbol Profile）：`default` 基线阈值 + `overrides` 按图覆盖体例与元数据；`get_profile` / `get_target` / `all_slugs` 供各入口统一读取 |
| `frame_grid.py` | 外图框内边界检测、主图内部矩形附注框检测与掩膜生成、青色内图框（neatline）覆盖率扫描/排除带与附图内容区裁剪 |
| `ocr_text.py` | PaddleOCR 封装、切块检测、方向/竖排处理、散字合并去重、字色分类、文字掩膜 |
| `run_ocr_stage.py` | 阶段 1 入口与缓存读写，给附注框打 `boxType`（含「图例 / Legend」文本的标为 `legend`，否则 `inset`） |
| `core.py` | 骨架细化、光栅端点桥接、骨架图边追踪去毛刺、折线缝合 `stitch_polylines`、OCR 框内特定颜色墨迹掩膜 `glyph_ink_mask` |
| `graticule.py` | 青色/蓝绿经纬网直线与曲线检测、理想直线窄走廊擦除掩膜 |
| `lines.py` | 各类线条与面状色块（紫界、青河、沼泽、棕实线、棕点划、蓝色/浅棕湖泊、今/古海岸、陆地色块）提取核心算法 |
| `run_lines_stage.py` | 阶段 2 入口：主图/附图/图例分区域调用、附图按内图框裁剪与坐标平移回全局、湖滩短青晕线过滤、沼泽短横保留、图例符号圆环化 |
| `georef.py` | 边框读数 OCR 解析、经纬网曲线整数编号与步长投票、经纬度二次多项式映射模型 |
| `render_preview.py` | PIL 像素渲染（预览核对图）与标准 SVG 分组导出；文字防重叠与分层 |
| `run_georef_stage.py` | 阶段 3 入口：串接配准、精验网格回流、SVG/JPG/GeoJSON/meta 导出 |
| `build_benchmark_review.py` | 阶段 4 入口：生成自包含离线交互验收页 HTML |

---

## 3. 图例体例模型与图层设计

### 3.1 古今同图叠印体例（已核实）

| 原图视觉符号 | 地物含义 | 矢量图层 `kind` / `id` | 矢量样式 |
| --- | --- | --- | --- |
| 紫色粗晕线 / 紫色细线 | 主政区界（部界、省界、府界等） | `boundary-major` | 紫色 `#7e3a96`，线宽 4.0 |
| 青色（青绿）粗线 + 青色河名 | 历史/古河道、历史水系 | `river` | 青色 `#00a2cc`，线宽 2.0 |
| 蓝色短横虚线簇 | 沼泽（云梦泽等成片短横虚线） | `swamp` | 青绿 `#2e9b8a`，线宽 1.4（每条短横为独立线段，UI 按蓝虚线标识） |
| 棕色细实线 + 旁边棕色河名 | **今河流**（现代参考水系） | `river-brown` | 棕色 `#a6762a`，实线，线宽 1.5 |
| 棕色点横线（短划约 4~7px + 点链） | **行政区划界线**（国界、部族界等） | `boundary-admin` | 棕色 `#845a2a`，线宽 2.2，`stroke-dasharray="8 5"` |
| 浅蓝色湖水（含蓝点晕线湖体）/ 浅棕、棕色暖色湖面 | 湖泊水面（含云梦泽褐色水面、咸海等暖色湖） | `lake`（在 `<g id="lakes">` 下） | 浅蓝填充 `#b5e3f5` |
| 浅蓝海水填色外缘 | **今海岸线**（大海外轮廓） | `coastline-modern` | 深棕 `#76522a`，线宽 1.7 |
| 陆地内侧偏青绿的平滑长弧 | **古海岸线**（高置信子集） | `coastline-ancient` | 绿色 `#38985c`，线宽 2.2 |
| 黄褐晕线滩地 | 古湖岸滩地，不是蓝色湖水 | 归入 `land-primary` / `land-secondary` | 原图代表色采样填充 |

### 3.2 文字图层：按字色拆分（与空间区域正交）

文字具有两个独立维度：

- **空间区域**：`main`（主图）、`inset`（附图内部）、`legend`（图例框内部）；
- **字色类别 `colorClass`**：`black`（黑字）、`brown`（棕字）、`cyan`（青字/河名）。

为满足「棕色的字和黑色的字分两个图层」，最终 SVG 按**字色**输出 3 个顶层文字 `<g>`，覆盖主图、附图、图例中所有该颜色的文字：

| SVG `<g id>` | 内容 | 字色与字重 |
| --- | --- | --- |
| `labels-black` | 全部黑字（政区名、城邑名、山名等，含附图/图例黑字） | `#1c201a`，黑体加粗语义 |
| `labels-brown` | 全部棕字（今河流名、今地名、现代注记等，含附图/图例棕字） | `#926620`，中粗 |
| `labels-cyan` | 全部青字（古河道名、水域名，数量少，单独成层避免混入黑/棕或丢失） | `#167a92` |

补充规则：

- 所有 `<text>` 统一带浅色描边光晕（`paint-order:stroke; stroke:#f6f8f0; stroke-width:1.8px`），保证压在线上的字可读。
- 防重叠**只在主图空间**做一次（跨颜色统一竞争，避免黑字棕字互相叠字后再分颜色造成遮挡）：用 PIL 字体 `font.getbbox()` 实测文字宽高框，按「多字词优先 × OCR 置信度 × 字高^0.4」排序，候选框与已保留框交叠面积占较小框比例 `> 0.58` 才舍弃。
- 附图与图例文字**不做丢弃式防重叠，100% 绘制**；若英文长词宽度超过所在附注框宽度的 86%，自动等比缩小字号避免跨框溢出。
- 图例中被 OCR 误识别成 `0`/`o`/`O`/`e` 且位置落在已提取符号圆心 8px 内的单字符，视为圆圈符号的「OCR 回声」剔除，不叠印在矢量圆环上。
- GeoJSON 的 `labels.geojson` 中每个要素带 `colorClass` 与 `textLayer`（如 `labels-brown`）属性，前端 MapLibre 可直接按属性过滤分层。

### 3.3 附注框处理原则

- 附注框**不再画不透明占位灰块盖住内容**。渲染时先铺一层浅纸色底框 `<g id="panels-bg">`（位于色块、线、文字之下），最后在最上层只画透明外框 `<g id="panels" fill="none">`。
- `inset` 附图框：内部按同一管线独立提取线、面、水、湖，线/面标记 `region="inset"`，文字归入字色图层。
- `legend` 图例框：内部不跑主图线河提取，而是提取符号圆环/圆点（`<g id="legend-symbols">`）+ 全量保留说明文字。

---

## 4. 各阶段详细算法与参数

### 4.1 图框与附注框检测（`frame_grid.py`）

- `detect_outer_frame(bgr)`：利用外框深色长直边的投影分布检测外图框内边界 `inner=(x0,y0,x1,y1)`。`frame_grid.py` 是公共模块，三个入口各自调用，对 `inner` 的用法并不相同：
  - `run_ocr_stage.py`：整幅原图切块检测，`inner = outer ± 4` 只用于 `items_to_features` 判定标签归属（`main` / `margin`），不裁切 OCR；
  - `run_lines_stage.py`：主图 `inner = outer`（0 内缩，检测失败时回退整图），外框色带与边框刻度的排除由 `extract_lines` 的 `margin_in = round(10 * scale)` 排除掩膜实现（`scale = clamp(max(h,w)/2600, 0.65, 2.2)`），另加青色内图框排除带（见下）；`extract_polygons` 无此边距，仅在半分辨率 `inner/ds` 上下各收 2px，并对浅棕湖应用同一内图框排除带；
  - `run_georef_stage.py`：直接取 `inner = detect_outer_frame(bgr)` 用于经纬网检测、配准拟合、归一化中心与四角坐标。
- `detect_inner_boxes(bgr, outer)`：检测主图内部包围较规整区域的闭合矩形边框，输出 `bboxPx=[x0,y0,x1,y1]`。`run_ocr_stage.py` 与 `run_lines_stage.py` 各自调用一次（`run_ocr_stage` 现算但不落盘，`boxes.json` 只由 `run_lines_stage` 写入）；优先级为 `profiles.yaml` 的 `knownBoxes`（人工确认坐标，非空即跳过自动检测）> `boxes.json` 缓存 > 自动检测。`boxes_to_mask(..., pad=round(4*scale))` 向外扩边作为掩膜，使主图线条提取跳过框内内容（附图内容后续在子图里单独提取）。
- **青色内图框（neatline）检测与排除**：`detect_cyan_neatline_offsets` 用高阈值 `graticule.cyan_teal_mask`（不用低阈值掩膜，避免 `cq_chunqiu` 右侧浅色背景产生伪长游程）从 `inner` 四边向内扫描 `neatline_erase.scan_scale*scale`（默认 90*scale），按行/列统计青色覆盖率，将覆盖率 `>= coverage_min`（0.35）的偏移按 `gap_tol_px=3` 合并成带，取最靠近边缘且宽度 `>= min_band_px`（2）的第一条带，返回各边 `(起始偏移, 结束偏移)`；`neatline_exclusion_mask` 把从 `inner` 到该边内侧再外扩 `pad_px`（4）的窄带并入主图 `exclude`（`extract_lines`）与浅棕湖有效区（`extract_polygons`），内图框线不再被识别成河道/湖岸。实测三图四边偏移稳定（如 `jz_xihan` top 24~32 / bottom 27~36 / left 26~35 / right 26~34 px）。
- **附图内容区裁剪**：`inset_content_bbox(bgr, box, cyan_cfg, cfg, fallback_pad=12)` 对附注框局部先检青色内图框，返回图框以内内容区；某边未检出则回退 `fallback_pad`。阶段 2 对 `boxType="inset"` 的框先按内容区裁剪再调用 `extract_lines`/`extract_polygons`（平移仍用内容区左上角回全局坐标），避免附图青框线被当河道；图例框无青框时正常回退 12px。

### 4.2 OCR 文字提取与字色判定（`ocr_text.py`）

1. **检测**：`PP-OCRv5_server_det`，`limit_side_len=1200, thresh=0.26, box_thresh=0.40, unclip_ratio=1.25`，在原图上按 `tile_size=1200` 滑窗切块检测后拼回原图坐标（兼顾大图分辨率与小字号注记）；`run_ocr_stage.py` 入口显式传 `overlap=200`（`det_tiles()` 的默认值为 220）。
2. **几何展开与识别**：
   - 用 `principal_axis`（框四角点协方差矩阵特征向量）求文字主轴方向；
   - 横排/斜排用 `warp_along_axis` 单应透视展平成水平条带；
   - 竖排用 `warp_tall_upright` 保持上边朝上逐字切格，再用 `cells_to_horizontal_strip` 横向拼成一行送识别，以适配古地图竖排注记（郡国名、山名、水名）；
   - 行方向由 `PP-LCNet_x1_0_textline_ori` 判别，必要时旋转 180° 保证正立。
3. **散字链合并**：古地图大量地名沿河道/山体分散排布（单字框置信度高但彼此间距大），`merge_uniform_char_chains` 按共线、字高相近、方向一致把单字链合并成词并重识别；随后 `dedup_final_items` 去除切块重叠带来的重复框。
4. **字色分类 `ink_color_class`**：在文字多边形内取 LAB 亮度 **≤ 25% 分位且 ≤ 绝对上限 55** 的像素（`L <= max(percentile(vals_l, 25), 55.0)`，避开浅色纸张底干扰；不足 3 像素时退回多边形全部像素），计算中位数色度偏移 `da = a - 128`、`db = b - 128`：
   - `da <= -23.5` 且 `db < 14` → `cyan`（青字）；
   - `db < 26` → `black`（黑字）；
   - 其余 → `brown`（棕字）。
5. **`text_mask.png` 的双重定位与已知限制**：由全部 OCR 多边形外扩 2px 生成，约覆盖全图 **15%** 面积。它的正确用途是「**光栅桥接时允许跨文字遮挡接续**」与「附图/图例排除区参考」；**绝不能**直接拿它大面积膨胀去豁免线条的 ON/OFF 连续性判断（此前因此把点横线判成实线），棕线分类用的是精确到单字的 `glyph_ink_mask` 清理。

### 4.3 线条矢量化基础设施（`core.py`）

- `thin_mask`：骨架细化（Zhang-Suen / skimage skeletonize）。
- `raster_bridge`：在原掩膜+文字区等「友好像素」上桥接骨架度=1 的断端，参数含 `max_bridge_px`（最大桥距）、`max_angle_deg`（方向容差）、`width_px`（桥接走廊宽）。
  - **局限**：只桥接骨架端点（`nbrs==1`）。棕色点横线里的孤立小圆点没有骨架端点，单靠桥接无法把点链贯通，这是棕线拆分采用「先闭运算再分类」的根本原因。
- `skeleton_graph_lines`：将细化骨架按交叉节点切分成图边，追踪成折线并去短毛刺（`spur_len`）、按弦简化（Douglas-Peucker 容差 `simplify_tol`）。
- `stitch_polylines`：在折线层面按端点距离 `max_gap_px` 与切向转角 `max_turn_deg` 二次拼接跨遮挡断口。
- `glyph_ink_mask(bgr, ocr_items, kind, dilate_px)`：只把属于该类颜色字的**真实墨迹像素**从线掩膜里抠掉，不会误伤穿过文字框下方的线。

### 4.4 经纬网检测、精擦与回流

经纬网与青色古河道同为蓝绿色系，是水系误检的最大来源，采用三道防线：

1. **窄走廊几何检测擦除**（`graticule.py::grid_pixel_removal`）：检测近水平/近竖直长直线（覆盖率与最大缺口校验）与弯曲脊线追踪，只擦除线段走廊（`graticule_erase.band_px`，默认 7px）内、且**沿网格局部主法向及 ±22.5°/±45° 扇面两侧都不延续**（`_crossing_guard_dir`，法向由长度加权段切向求得，检验距离 `band//2+1` 至 `+guard_span_px`）的青色像素 —— 河道穿过经纬网的**交叉点像素被保留**，不再在交点处被切断。
2. **平行线后验剔除**（`lines.py::_drop_grid_parallel_lines`）：折线若落在网格线缓冲走廊内的长度占比 `>= 60%`（容差约 6~6.5px）则判为网格残留删除；但**弦偏差 > 9px 的弯曲折线不剔除**（`keep_curved_px`），避免与经纬网平行的弯曲古河道被整段删掉。
3. **配准精验网格回流（单轮强擦重算）**：阶段 3 首轮配准把通过验证的经线、纬线像素折线（与边框真实读数匹配成功的线）写入 `graticule_verified_px.json`；随后 `run_lines_stage.py --force` 读取这些折线，以 **9*scale 带宽**（`graticule_erase.verified_band_scale`）同时擦除青色河道与棕色线掩膜上的网格像素（同样带交叉点保护）。标准顺序为 `georef → lines --force → georef`：lines 只重跑一轮，georef 跑两轮（首轮产出精验网格、末轮导出最终 SVG / GeoJSON）。
4. **双阈值扩展不得渗回走廊**：青色 `hysteresis_grow` 的低阈值掩膜在扩展前先把整条网格走廊（`graticule.grid_corridor`）扣掉，否则扩展会把刚擦掉的网格线重新长回来。
5. **超直长线兜底**：真实古河道在 350px 长度内必有蜿蜒，若青色折线长度 `>= 350px` 且所有点到首尾弦线的最大垂直偏差 `<= 9px`，直接判为未验证经线/纬线残留剔除。

**`features.graticule=false` 的隔离与降级口径**：关闭时只隔离经纬网本身——不做网格检测、走廊擦除、平行线剔除、精验网格回流，也不导出 `graticule.geojson`；青色颜料掩膜 `cyan_all` / `cyan_cover` / `cyan_hyst` 仍按同一口径计算并产出 `river` / `coastline-ancient`，不因关闭开关而清空河道。阶段 3 在关闭经纬网时以 `allow_border_only=True` 降级：经线与纬线均不依赖青色网格曲线，纯由四边框度数内点构造直线参与二次多项式拟合（`method=border_poly2_v4_border_only`、`graticuleDisabled=true`、`quality` 上限 `fair`、`qualityLabel=仅边框读数降级配准（未启用经纬网，需复核）`；`verifiedMeridians` / `verifiedParallels` 记 0，降级数量另记 `borderOnlyMeridians` / `borderOnlyParallels`），保证 GeoJSON / SVG 仍可导出；同时把 `graticule_verified_px.json` 清空，避免旧精验网格污染后续轮次。

### 4.5 紫色政区界（`boundary-major`）

- `purple_core_mask` 提取紫色核心笔画，`purple_band_mask` 按线宽恢复紫界色带；
- 结合 `paper_mask`（纸色/亮底色）、网格擦除掩膜与 `text_friendly` 做 `raster_bridge`（`max_bridge_px=38*scale`），使被地名黑字压断的长省界/部界连续；
- `skeleton_graph_lines` + `stitch_polylines(40*scale, 38°)`，保留长度 `>= 32*scale` 的折线。输出宽度参数 3.2；SVG 渲染线宽由 `render_preview.py::SVG_STROKE` 统一固定为 4.0。
- **紫界邻域青色抑制**：对 `pb_bridged` 按 `purple_core.cyan_suppress_px_scale`（默认 10.0*scale）膨胀生成 `purple_supp`，从 `cyan_all` / `swamp_base` / `river_mask` 中扣除，避免紧贴紫界的蓝/青色描边被当作古河道；真正穿越紫界的河道依赖 `river_cyan.bridge_over_any=true` 的 `raster_bridge` 在断口处重新连通（实测三图 `river` 中位距紫界 `<8px` 的线段从荆州 45 / 湖北 16 降到 0 / 0）。

### 4.6 青色古河道（`river`）

颜色阈值与拼接参数全部在 `profiles.yaml` 的 `river_cyan` 分支（`h_lo/h_hi/g_minus_r_gt/b_minus_r_gt/s_gt/L_lt` 等，现行调优基线，含双阈值与放宽后的桥接/缝合参数；与历史硬编码并不等价），不同图幅可在 `overrides` 里按图微调。

- **双阈值（hysteresis）**：先用主阈值取高置信核心 `cyan_teal_mask`，再用更宽的低阈值 `cyan_teal_low_mask`（`low_*`）**只在核心邻域内**逐像素膨胀（`core.hysteresis_grow`，`hyst_grow_px=2`），并且要求低阈值像素在低阈值掩膜里“薄”（到背景距离 `<= hyst_max_thin_px*scale`），防止涨进海域/湖泊底色；扩展前扣掉网格走廊。这补回了淡墨、抗锯齿边缘被固定阈值切断的笔画，减少白动断口。
- 青色掩膜扣除：外框/附注框排除区（含主图青色内图框排除带 `neatline_exclusion_mask`）、经纬网擦除掩膜（含精验网格）、紫色界线桥接掩膜 `pb_bridged` 及其邻域抑制 `purple_supp`、青字墨迹 `glyph_cyan`（OCR 判色为 cyan 的字框内青色像素，避免把青色河名当河画）、沼泽短横掩膜（膨胀 `swamp.remove_dilate_px=1` 后从 `river_mask` 扣除）。
- 小连通域去除（`10*scale`）→ 光栅桥接（`bridge_px_scale=36`、`bridge_angle_deg=46`，`bridge_over_any=true` 时桥下不再要求为纸面，可跨过文字/经纬网/其他图层）→ 骨架图追踪 → 折线缝合（`stitch_px_scale=34`, `stitch_angle_deg=42`）→ 长度 `>=24*scale` → 超直长线与网格平行线剔除。
- 注意：拓宽参数后河道总长度明显上升（三个标杆图 `river` 像素长度约 1.6~1.8x），属于补回的断口与被阈值切断的段，不是新增噪声；若某图幅过度连接，下调 `river_cyan.bridge_px_scale` / 置 `bridge_over_any: false` 即可。
- **湖滩晕线过滤与沼泽剥离**：云梦泽等湖滩上成片的短青色水平虚线先由 `_detect_swamp_dashes` 识别为 `swamp`（见 §4.11）并从 `river_mask` 扣除；`run_lines_stage.py` 再对残余短横做湖滩晕线过滤：长度 `< 70px` 且 `>60%` 长度落在已提取湖泊多边形外扩 18px 缓冲内的 `river` 段被剔除。阶段 2 末尾普通线按 `length >= 5px` 截短，但 `swamp` 线单独放宽为 `length >= 1.0px`，避免短横被截掉。

### 4.7 棕线拆分：`river-brown` vs `boundary-admin`（关键算法）

输入是棕色候选掩膜（`brown_candidate_mask`：剔除紫带膨胀区、青色水系膨胀区、棕字真实墨迹 `glyph_brown`、文字掩膜中非黄墨迹像素 `b_lab - a_lab < 20`、精验网格走廊，保留原始纸色对比度）。此外，浅棕/棕色湖体经 `_tan_lake_mask` 检出后并入 `lake`，其外扩 `lake.tan_brown_exclude_scale`（默认 8*scale）邻域会同时从 `brown_core` 与 `brown_grow` 中扣除，避免暖色湖面和湖岸棕轮廓被拆成 `river-brown`。

核心两步：**闭运算负责“连通追踪”，原始掩膜连通域负责“判断实还是点”**。

1. **双阈值（hysteresis）**：`brown_candidate_mask`（主阈值） + `brown_low_mask`（低阈值）用 `core.hysteresis_grow` 在核心邻域生长（参数在 `profiles.yaml` 的 `river_brown` 分支）。
2. **点划原掩膜连通域特征**：对未闭运算的 `brown_raw` 做 8 邻域连通域分析，记每个连通域外接框长边 `span = max(w, h)`。短划与点 `span <= 24*scale`（`span_thresh`），而长实线连通域 `span` 很大。预计算距离变换 `distance_transform_edt(brown_raw == 0, return_indices=True)`，使任意像素都能 O(1) 查到最近原始连通域的 `span` 与距离 `dist`。
3. **闭运算贯通追踪 + 先拼接再分类**：对 `brown_raw` 做椭圆结构元半径 `r_close = round(5*scale)` 的 `MORPH_CLOSE` 闭运算（把 5~8px 的点划间隙和孤立圆点吸进连续带），在其上跑骨架图追踪并做一次 `prestitch_px_scale`（默认 `24*scale`）缝合，得到长折线 `traces`（长度 `>=45*scale`）。**先跨断口拼接再做实/点判定**，避免被截断成几段的河流残段被误判为行政界线。
4. **沿折线回采 `small_frac` / `far_frac` / 短划段数**（每 2px 采样）：
   - `near_ok`：`dist <= 3.5px`（采样点靠近真实原墨）；
   - `small_frac`：`near_ok` 采样点中落在 `span <= span_thresh` 的小短划连通域上的比例；
   - `far_frac`：所有采样点中 `dist > 3.5`（远离原墨的纯闭运算空桥区）的比例。
   - 这两个指标在原图上呈明显双峰：实线 `small_frac` 多为 0.0~0.2；点划 `small_frac` 多在 0.7~0.98。
   - **短划段数 `n_runs`**：用严格贴墨阈值（`dist <= 1.2px`）对采样序列做游程统计，数出墨/空交替的段数。真正的点横线是成串的短划（通常 >= 5 段），而被颜色阈值切碎、只剩几段的实线河道不算点横线。
   - **分类判据**：`small_frac >= 0.58` 且 `far_frac <= 0.36` 且 `n_runs >= river_brown.dash_min_runs`（默认 5）→ 点横线行政界线（`das_raw`）；否则 → 今河流实线（`sol_raw`）。
5. **分侧缝合与后处理**：
   - 点划侧 `boundary-admin`：大间隙缝合（`max_gap_px=24*scale, max_turn_deg=36`），保留 `>=65*scale`，剔除与网格平行度 `>0.6` 段；
   - 实线侧 `river-brown`：较小间隙缝合（`max_gap_px=16*scale`），保留 `>=38*scale`，并剔除与青色古河道缓冲（4.5px）重叠 `>45%` 的段、与今海岸线缓冲（4px）重叠 `>55%` 的段，最后做网格平行剔除（`0.62`）。

### 4.8 今海岸线与古海岸线

- **今海岸线 `coastline-modern` = 大海水多边形外轮廓**，不直接追棕色锯齿线（岩石海岸古今线常重合，且海缘线连续）：
  - 半分辨率上判海水：`b-r>26 & b>=g+2 & g>r+10`；
  - 闭运算 11×11 + 开运算 5×5 平滑，双线性升采样以 `>0.5` 取整；
  - 面积下限：大图幅 `max(130000, 0.03*inner_area)`，小图幅（如附图内部）`max(2500, 0.04*inner_area)`；
  - **必须贴外图框边界（距离外框矩形边 `<=20px`）**：这是关键约束。曾把不贴外框的洞庭湖大湖体误判为海，既在湖边画假 `coastline-modern` 又把湖从 `lake` 里挖掉；加上该约束后内陆湖误判彻底消除（清湖北为内陆图，`coastline-modern=0` 属正确）。
  - 海水多边形外轮廓 `simplify(2.0)` 输出为 `coastline-modern`。
- **古海岸线 `coastline-ancient`（保守高置信子集）**：
  - 只在主图、且仅在与今海相邻的环带（`sea.buffer(4)` 到 `sea.buffer(280)`）内，从青色骨架/水系候选里挑选与今海岸线平行、离海距离稳定的平滑弧段；
  - 缝合（`30*scale, 36°`）后只保留 `>=150*scale` 的弧段；
  - **设计取舍**：古地图绿字/绿线抗锯齿边缘的橄榄色与棕色线边缘极难靠颜色彻底分离，若放宽阈值会把内陆棕线边画成乱线。因此采取「宁缺毋滥、独立图层、可单独开关」策略，当前仅保证高置信弧段（现行默认配置下春秋 20 条弧段；早期保守版本仅 1 条），不承诺高召回。

### 4.9 色块与蓝色湖泊（`extract_polygons` / `_lake_mask`）

- **陆地色块**：半分辨率 Lab 色调分布把陆地面分成暖黄（`land-primary`）与浅绿灰（`land-secondary`）两类，填充色取多边形内像素代表色 `representative_color`。陆地面先挖去海水与湖泊掩膜，避免水体被陆地色盖住。主图最小面积 `max(1800, 0.00025*w*h)`，轮廓简化 `tol=2.8`。
- **蓝色湖泊判据（实测多组 1:1 像素采样得出）**：
  - 湖水/蓝点晕线：`b - r > 10` 且 `g - r > 24` 且 `b - g > -35` 且 `b > 185`。
  - 对比排除项：
    - 绿色陆地 `b-r ≈ -48`；
    - 黄褐滩地 `b-r ≈ -25`；
    - 青色河道 `b-g ≈ -79`（`b-r` 约 -30~-79）；
    - 棕线抗锯齿边 `b-r < 8`；
    - 省外浅蓝纸背景 `g-r ≈ 14 < 24`（这一条防止把湖北省界外的浅蓝背景误当洪湖）。
- **湖泊形态学与假湖过滤顺序**（顺序错误会把河网盆地填成湖）：
  1. 半分辨率 3×3 椭圆开运算先切断细河道连通；
  2. 9×9 椭圆闭运算把湖内蓝点晕线与湖名文字缝隙连成完整湖块；
  3. **只填小孔洞**（`_fill_small_holes(max_hole=220)`，半分辨率面积，仅填湖名黑字大小的洞），**绝不无上限 floodFill 填内孔**（否则河网围成的流域盆地会被整个填死成假湖）；
  4. 栅格化回全分辨率并扣除外海多边形（`sea_polys` 外扩 7px），7×7 开运算去细边；
  5. 连通域形态学后验过滤：长宽比 `<=14`（狭长河流分支剔除，大湖块除外）、`9×9` 腐蚀后残余像素 `>=8`（保证有真实面厚度）、**紧实度/填充度过滤**（凸包实心度 `solidity < 0.45` 且外接框占比 `extent < 0.30` 的分叉河网状连通域剔除）；单块超 `0.05*w*h` 的多为海残余；`_lake_mask` 不做最小面积准入，避免像素连通域与轮廓面积双口径冲突；
  6. 轮廓以 `tol=1.4` 简化、开闭平滑后按**简化后多边形面积**统一门槛 `>= lake.min_area`（主图默认 280）/ `>= lake.min_area_inset`（附图默认 120）输出为 `lake`（无硬编码 250/100 上限截断，调大阈值真实生效），SVG 使用 `fill-rule="evenodd"` 支持内孔。
- **浅棕/棕色湖泊（`_tan_lake_mask`）**：针对云梦泽褐色水面、青海/伊塞克湖/咸海等暖色湖体，先用颜色取候选（HSV `H∈(14,45)`、`S<118`、Lab `L∈(152,224)`、`a∈(-8.5,12)`、`b∈(5,36)`、BGR `r-b>12`、`g-b>8`、`r-g∈(-10,28)`），再做 3×3 开运算 + 9×9 闭运算并回填 `<=180px` 小孔洞；连通域依次按面积 `[80, 0.05*w*h]`、长宽比 `<=14`（小面积块）、文字掩膜重叠率 `<=0.55`、3×3 腐蚀残余 `>=6px`、凸包实心度 `>=0.35` 或外接框填充度 `>=0.22` 过滤，合格块与蓝色湖泊掩膜合并后统一输出为 `lake`（主图提取前同样扣除内图框窄带，避免纸边暖色成伪湖）。`make_valid` 对自相交轮廓（如咸海）返回 `GeometryCollection` 时用 `flatten_collections=True` 递归提取 `Polygon`，避免整块湖面丢失。实测三图新增真实浅棕湖面：荆州 +15（云梦泽群湖等，净 71→86）、春秋 +9（含咸海，10→19）、湖北 +9（大通湖/梁子湖等，156→165）。

### 4.10 附图矢量化与图例符号提取（`run_lines_stage.py`）

- **附图 `inset`**：对每个 `boxType="inset"` 的框，内缩 `pad=12px` 避开框线本身，裁出子图；子图内 `inner=(3,3,cw-3,ch-3)`、`boxes=[]`（不再把子图内的内容当框排除），独立调用 `extract_lines`（`region_tag="inset"`，`verified_grid=None`）与 `extract_polygons`。返回的几何通过 `shapely.transform(ls, lambda x,y: (x+sx0, y+sy0), interleaved=False)` 平移回原图全局像素坐标。附图内部经纬网由局部网格检测与超直剔除清理。
- **图例 `legend` 符号**：图例符号（都城双圈、诸侯国圈、居民点圆点）与示例地名常落在同一水平带，且蓝色圆圈本身被 OCR 当成 `0` 字框，若用 `text_mask` 擦除会把符号一起擦没。方案：
  1. **掩膜分离**：蓝/青符号用 `b-r>14 & b-g>-10 & b>150 & L<232`（天然不受黑色汉字影响）；棕符号用 `r-b>24 & r-g>10 & L<212` 并扣除 OCR 多字词框及非小符号单字黑框（膨胀 3px）。
  2. **连通域与闭运算**：蓝色做 2×2 开运算去噪，棕色做 3×3 椭圆闭运算接回断弧；保留 `area∈[16,1500]`、`w,h∈[4,30]`、长宽比 `<=2.0` 的块（与 `run_lines_stage.py::extract_legend_symbols` 实际阈值一致）。
  3. **规整成圆环/实心圆**：用轮廓的最小外接圆（或外接框尺寸）与真实深色墨迹中位数色，生成规整外圆 + 内孔（`Polygon(shell, [hole])`）的矢量符号。实心小圆内孔小或无孔，空心圈保留明显内孔。最后剔除落在符号圆心 8px 内的 OCR 误读 `0`/`e` 字符回声。
  - 图例里的**线型小样行**当前以「保留全部说明文字 + 保留可识别的符号色块」为主，未逐条追踪小样线段。

### 4.11 沼泽短横虚线（`swamp`）

- 输入为高置信青色掩膜 `cyan_all` 扣除网格擦除、`pb_bridged`、`purple_supp` 与青字墨迹后的结果，仅当 `features.swamp=true` 时执行；
- **短横候选**：8 邻域连通域宽 `swamp.min_dash_w=3` ~ `max_dash_w_scale=18*scale`、高 `<= max_dash_h_scale=4*scale`、面积 `>=3`、填充率 `>=0.32`，且连通域平均颜色满足 `g-b>=3`、`g-r>=35`、`b-r>=12`、HSV `H∈[50,100]`、`S>=30`、`G∈[110,240]`；
- **局部密度聚类**：候选掩膜按 `cluster_radius_scale=12*scale` 圆盘膨胀后做 8 邻域连通聚类，只保留短横数 `>= cluster_min_dashes`（默认 40）的密集簇，丢弃零散干扰与文字/背景伪簇；
- **输出与剥离**：簇内每条短横用 `cv2.fitLine` 拟合中心轴生成独立短 `LineString`（宽度 1.4），同时把簇内掩膜外扩 `remove_dilate_px=1` 后从 `river_mask` 扣除。实测三张标杆图仅西汉荆州保留两片真实沼泽簇（189 条短横，bbox `(1195,943)-(1602,1297)`），春秋/清湖北最大候选簇不足 40 条，输出 0。

---

## 5. 经纬网配准与坐标转换（`georef.py`）

1. **网格曲线分类**：将检测到的经纬网曲线按走向分为经线族（近南北向/放射状）与纬线族（近东西向弧）。
2. **边框读数 OCR**：在外图框上/下/左/右四条窄带内分带切数字框识别经纬度读数（如 `110E`、`30N`），结果缓存于 `georef_debug.json` 的 `border` 字段，与配准算法解耦。
3. **序号与步长匹配**：根据曲线与内图框交点位置聚类排序赋整数序号，与边框读数候选做等差步长匹配（`lonStep`、`latStep`，如荆州 1°、春秋 10°），用边框线性内插拟合筛选 inlier（残差容差 26px）。
4. **全图网格折线几何精化**：经线向共同顶点收敛（射线拟合 + 青色像素覆盖率校验），纬线弧拟合（`_find_parallel_arc`），得到像素空间准确的经纬网曲线几何。
5. **非线性坐标映射**：在归一化像素坐标 `u=(x-cx)/sx, v=(y-cy)/sy` 上分别拟合 `lon(u,v)` 与 `lat(u,v)` 的**二次多项式最小二乘模型**（`_fit_poly_scalar(deg=2)`，采样自边框拟合与已验证经纬网曲线点），权重偏向已验证曲线，用边界读数位置残差中位数/最大值评估配准质量。
   - **质量门禁与分档**（`profiles.yaml` 的 `georef_gate` / `georef_quality_tiers`，回退常量 `georef.GEOREF_GATE` / `GEOREF_QUALITY_TIERS`，由 `_georef_quality` 分档）：硬性通过条件为单调、验证经线 ≥3 且纬线 ≥2、经纬度跨度达标、`med_abs < 12px` 且 `max_abs < 40px`（可由 `georef_gate` 按图放宽）；通过的图仍导出 GeoJSON，但按边框残差分为 `high`（中位 <2 且最大 <6）、`good`（中位 <5 且最大 <12）、`fair`（其余通过项，需复核）、`fail`（硬条件不满足，不导出 GeoJSON）。结果写入 `stats.quality` / `stats.qualityLabel`，并由 `run_georef_stage.py` 提升到 `meta.json` 顶层 `georefQuality` / `georefQualityLabel`，供 `web/` 在地图信息栏提示精度等级；`web/server.mjs` 的 `/api/maps` 同步透传。
   - 注：`georef.py` 文件头 docstring 曾写「TPS」为早期草稿遗留字样，现已更正为二次多项式曲面模型（`pixel_transform_fn` 计算开销小、光滑可导）。
6. **像素 → 经纬度批量转换（Shapely 2.2 注意事项）**：
   - 必须使用 Shapely 2.x 顶层函数 `shapely.transform(geom, callback, interleaved=False)`，回调签名为 `callback(x, y)` 返回 `(lon_arr, lat_arr)`；
   - **不要**用已废弃的 `shapely.ops.transform` 传 `lambda x,y:(x*2,y*2)` 处理 Python tuple（`*2` 会变成元组重复而非数值乘法，坐标静默不变，面积不缩放）；也不要混用默认 `interleaved=True` 时收单个 `c` 数组的写法。

---

## 6. 渲染、SVG 导出与验收页

### 6.1 绘制顺序（`render_preview.py`）

**SVG（`export_svg`）分组顺序**：1. 纸色底 `#f0f3e8` → 2. 附注框浅纸色底框 `panels-bg` → 3. 陆地/水面色块 `fills`（`land-secondary → land-primary → water`）→ 4. 蓝色湖泊 `lakes` → 5. 图例符号 `legend-symbols` → 6. 线条组（由低到高：`coastline-modern → coastline-ancient → swamp → river-brown → river → boundary-admin → boundary-major`）→ 7. 文字层（`labels-black`、`labels-brown`、`labels-cyan`）→ 8. 透明附注框边线 `panels`。

**PIL 预览（`render_vector_canvas`）实际顺序**：1. 纸色底 → 2. 附注框底纸色 `draw_box_backgrounds` → 3. **单个** `sorted(polys, key=POLY_ORDER)` 循环画面（陆地色块、`water`、`lake`、`legend-symbol` 同在这个循环里按 `POLY_ORDER` 排序，不拆成独立步骤）→ 4. 线条组（与 SVG 同序）→ 5. 附注框边线 `draw_panel_frames` → 6. 文字层。即 **PIL 里文字画在面板框之上**，SVG 里面板框在文字之后，两者仅在面板框与文字的先后上不同（其余颜色/线宽/顺序一致）。

`boundary-admin` 在 PIL 预览中用手写等距短划绘制（dash=8, gap=5），在 SVG 中用标准 `stroke-dasharray="8 5"`，保证导出 SVG 是原生矢量属性。

### 6.2 SVG 分组结构（`vector_pixel.svg` / 验收页内嵌 SVG）

所有元素均为矢量标签，无内嵌位图，分组 `id` 如下：

- `panels-bg`：附注框底纸色矩形
- `fills`：陆地与水面 `<path>`（`fill-rule="evenodd"`）
- `lakes`：湖泊 `<path>`
- `legend-symbols`：图例符号圆环 `<path>`
- `lines`（总组）：
  - `<g id="coastline-modern">`、`<g id="coastline-ancient">`
  - `<g id="swamp">`、`<g id="river-brown">`、`<g id="river">`
  - `<g id="boundary-admin">`（带 dasharray）、`<g id="boundary-major">`
  - 内部每条线为一个 `<path d="M...L...">`（`fill="none"`、`stroke-linecap="round"`）
- 文字组（含统一 `font-family="Noto Serif CJK SC, SimSun, serif"` 与光晕样式）：
  - `<g id="labels-black">`、`<g id="labels-brown">`、`<g id="labels-cyan">`
  - 每个标签为一个 `<text>`，支持倾斜旋转 `transform="rotate(angle x y)"`
- `panels`：附注框透明边线 `<rect fill="none">`

### 6.3 GeoJSON 导出边界

`run_georef_stage.py` 只在配准 `ok=True` 时导出经纬度 GeoJSON，且**严格过滤主图要素**：

- `labels.geojson`：只含空间主图标签（`label_group(f, boxes)=="labels"`，即不在附图/图例框内的文字），属性含 `text, word, angle, orient, colorClass, textLayer, score, region, heightPx, sizeDeg`；
- `lines.geojson`：只含 `region=="main"` 的线（附图的 `river`/`boundary-major` 等不导出，避免套用主图经纬度模型），属性 `kind, widthPx, widthDeg`；
- `polygons.geojson`：只含 `region=="main"` 且非 `legend-symbol` 的面；
- `graticule.geojson`：验证通过的经纬网线；
- 经纬度几何在投影后用 `0.65 * deg_per_px` 做轻度简化（`preserve_topology=False` 用于线，`True` 用于面），坐标保留 6 位小数；
- 附图和图例的完整内容保留在 `vector_pixel.svg`、`labels_pixel.json` 和 `meta.json.boxes` 中。如果后续要在 MapLibre 里展示附图，正确做法是给附图框单独配一个**局部仿射矩阵**（附图自身的经纬网/比例尺）或作为独立 inset 地图图层叠加，而不是混进主图 GeoJSON。

### 6.4 自包含验收页（`build_benchmark_review.py`）

- 输出 `vectorizer/out/benchmark_review/index.html`（约 6.4MB），包含：
  - 每张图的完整 `vector_pixel.svg` 文本、base64 JPEG 内嵌原图预览（宽 ≤1500）和配准核查图（宽 ≤1600）。
  - 5 种模式：`纯矢量 SVG`、`原图核对（叠加，带矢量浓度滑杆）`、`并排对比`（左原图右实时分层 SVG，共享 `sideView` 同步缩放平移）、`经纬网配准核查`、`原图`。
  - 图层勾选框通过操作内嵌 SVG 子 `<g id>` 的 `display` 实现，可同时作用于单图视图与并排视图右侧 SVG。
  - 「SVG」下载按钮使用 `Blob([it.svg])` 现场生成 SVG 文件下载（不依赖外部路径）。
- **为什么原图必须 base64 内嵌**：`present_files` 的内置静态预览会把 HTML 挂在 `/static-html/<hash>/index.html` 虚拟子目录下，外链 `../<slug>/original_preview.jpg` 会被解析到不存在的路径导致 404。内嵌后 `file://`、任意静态子路径、根目录挂载均能正常显示。
- GeoJSON / meta 的下载链接使用相对路径 `../<slug>/...`，**需把 HTTP 服务根目录指向 `vectorizer/out` 才有效**，例如 `cd vectorizer/out && python3 -m http.server 8766` 后访问 `http://127.0.0.1:8766/benchmark_review/index.html`（原先常驻的 8766 服务已停用）。直接用内置预览面板打开时看 SVG 与切换图层没问题，但下载 GeoJSON 链接会 404。
- **与 `web/` 多图矢量服务的关系**：验收页是离线自包含的核查工具；日常浏览与多图对比使用 `web/` 服务（`cd web && npm start`，默认 `http://127.0.0.1:4173/`），它直接读取 `vectorizer/out/*/meta.json` 与各 GeoJSON / SVG / 核对图，既不依赖 8766，也不消费验收页 HTML。

---

## 7. 当前 3 张标杆图实测数据

### 7.1 文字分层与保留情况

| 指标 | 荆州刺史部 `jz_xihan` (2032×2897) | 春秋全图 `cq_chunqiu` (2892×2033) | 清湖北 `hb_qing` (2900×2027) |
| --- | --- | --- | --- |
| OCR 标签总数 | 735（主图 680 / 附注框 55） | 568（主图 489 / 图例+附图 79） | 1189（主图 1189） |
| 其中黑字 `colorClass=black` | 370 | 291 | 837 |
| 其中棕字 `colorClass=brown` | 314 | 251 | 339 |
| 其中青字 `colorClass=cyan` | 51 | 26 | 13 |
| 主图经防重叠后保留数 | 677 / 680 | 484 / 489 | 1182 / 1189 |
| SVG `labels-black` 实画 `<text>` | 368 | 288 | 834 |
| SVG `labels-brown` 实画 `<text>` | 313 | 248 | 335 |
| SVG `labels-cyan` 实画 `<text>` | 51 | 26 | 13 |

注：文字层把主图保留标签、附图全量标签、图例全量标签合并后按颜色分桶，因此某颜色层实画数 ≈ 该颜色主图实画数 + 该颜色附图/图例标签数；唯一例外是图例中落在符号圆心 8px 内的 `0`/`o`/`O`/`e` 单字符会被「OCR 回声」规则剔除（§3.2）。例如 `cq_chunqiu` 三层实画合计 288+248+26=562，比主图保留 484 + 附注框 79 = 563 少 1 个。

### 7.2 线面要素（GeoJSON 主图部分）与配准精度

| 指标 | 荆州刺史部 | 春秋全图 | 清湖北 |
| --- | --- | --- | --- |
| `boundary-major`（紫界） | 27 | 0（原图无紫界，体例正常） | 97 |
| `river`（古河道青） | 358 | 303 | 366 |
| `river-brown`（今河流棕实线） | 354 | 280 | 206 |
| `swamp`（沼泽蓝短横） | 189 | 0 | 0 |
| `boundary-admin`（棕点划界） | 27 | 21 | 54 |
| `coastline-modern` / `coastline-ancient` | 0 / 0（内陆图） | 1 / 15 | 0 / 0（内陆图） |
| 主图 `lake` 面数（含浅棕湖） | 86（含 +15） | 19（含 +9） | 165（含 +9） |
| 配准状态 `georefOk` | `True` | `True` | `True` |
| 配准质量 `georefQuality` | `high`（高精度） | `fair`（勉强通过，需复核） | `high`（高精度） |
| 验证经线 / 纬线 | 8 条 / 11 条（步长 1°） | 6 条 / 4 条（步长 10°） | 9 条 / 5 条（步长 1°） |
| 边框位置残差 px（中位 / 最大） | 0.69 / 1.91 | 9.36 / 16.88 | 0.61 / 1.78 |

注：以上为现行 `profiles.yaml` 默认配置（含内图框排除、紫界邻域抑制、浅棕湖并入 `lake`、沼泽拆为 `swamp`）按标准顺序完整重跑（阶段 1 缓存失效全量重 OCR → 阶段 3 首轮 → 阶段 2 `--force` → 阶段 3 末轮 → 阶段 4 验收页）后的 `meta.json` 实绩，与历史硬编码版本（如 river=338/181/339）不同，不可混用。

---

## 8. 已知边界与后续扩展建议

### 8.1 当前已知边界（如实说明）

1. **古海岸线召回有限**：保守策略下春秋仅保留沿海环带内与今海岸平行、离海距离稳定的高置信弧段（现行默认 15 条）。若要进一步提高召回，建议引入「人工框选典型古海岸段 → 学习该图抗锯齿色带阈值 → 区域约束追踪」的半自动流程，而非全局颜色硬阈值。
2. **点划线短碎段召回有限**：`boundary-admin` 偏向抓长弧（现行默认三图分别 27 / 21 / 54 段），短碎的界线段受 `min_len>=65*scale` 与长链 `small_frac` 平均效应影响未检出。
3. **沼泽与湖滩晕线边界**：成片短横虚线已拆为 `swamp` 独立图层并从 `river` 扣除，但沼泽识别要求短横簇 `>=40` 条且满足颜色/尺寸阈值，稀疏沼泽或与湖滩晕线混杂处仍可能漏检为 `river` 细线；可用图层面板分别关闭「沼泽(蓝虚线)」与「古河道(青)」核对。浅棕湖候选同旧纸边/色块边缘颜色相近，极小或严重变形的暖色水体可能漏检。
4. **图例符号正则化近似**：图例符号用外接圆近似为圆环，双圈符号的内圈与外圈若断开较大，近似为一个环；线型小样未展开为线。
5. **OCR 固有误差**：极小字、手写异体字、密集竖排注记仍有少量错字或漏字（这是 PaddleOCR 模型能力边界，非矢量管线丢失）。附图内个别短经纬线残留可能混在细线里。

### 8.2 面向 308 张批处理与前端多图展示的设计建议

> 现状：前端多图展示已在 `web/` 落地（`server.mjs` 自动扫描 `vectorizer/out/*/meta.json`，详见 `web/README.md`）；**按图符号规则表（Symbol Profile）也已落地**为 `vectorizer/profiles.yaml` + `profiles.py`，并接入全部三阶段入口与核心算法阈值。新增图幅只需在 `overrides` 追加条目（含 `sourceImage` / `title` / `note` / `knownBoxes` / `features` 及所需体例阈值覆盖），无需改动入口脚本。

- **批处理核心抽象：按图符号规则表（Symbol Profile，已落地）**。不同朝代图幅的图例并不统一（棕色细实线含义、界线颜色与点划间隔、湖水色深浅、是否有紫界都可能不同），不能把当前阈值当全局常数硬跑 308 张。`profiles.yaml` 的 `default` 是当前 3 张标杆图调优后的基线（不等于历史硬编码常数：河道桥接/拼接与棕线预拼接参数已放宽，河道长度约为旧版 1.6~1.8x，不承诺旧产物零回归），`overrides` 按 slug 深合并覆盖；`ink_color` / `purple_core` / `sea` / `lake` / `brown_split` / `swamp` / `neatline_erase` / `georef_gate` / `georef_quality_tiers` 各分支均由算法实际读取；`features` 体例开关在 `lines.extract_lines` 真实生效（`purple_boundary` / `coastline` / `ancient_coastline` 为 false 则跳过对应提取分支，图层直接为空，同时写入 `meta.json.profile`；`graticule` 为 false 时只隔离经纬网检测/擦除/导出并保留青色河道，配准降级为经/纬线纯边框读数构造，见 §4.4）；`knownBoxes` 非空时跳过 `frame_grid.detect_inner_boxes` 自动检测，直接用人工确认的附注框（并在读入原图后校验坐标不越界）；`swamp` 控制沼泽短横提取，`neatline_erase` / `purple_core.cyan_suppress_px_scale` / `lake.tan_*` 控制内图框排除、紫界邻域抑制与浅棕湖识别。配置由 `profiles.ALLOWED_TOP_KEYS` / `ALLOWED_SECTION_KEYS` 与值校验共同约束，拼错键名、写未实现的开关、给布尔开关写字符串、写非法附注框坐标或写大小倒置的质量档位都会在加载时报错而不是静默回退默认值。阶段 1/2 均以独立缓存元数据文件记录输入指纹（阶段 1：缓存版本 + 原图/OCR 代码哈希（含入口脚本）+ `ink_color`/`knownBoxes`；阶段 2：缓存版本 + 配置/原图/算法代码（含入口脚本）/OCR/精验网格指纹等），保证修改配置、换原图或改算法代码后非 `--force` 也会失效重算。

  ```yaml
  # profiles.yaml 结构节选（真实生效）
  default:
    lake: {b_minus_r_gt: 10, g_minus_r_gt: 24, b_minus_g_gt: -35, b_gt: 185, min_area: 280, min_area_inset: 120, max_area_frac: 0.05}
    brown_split: {small_frac_min: 0.58, far_frac_max: 0.36, span_thresh_scale: 24.0}
    georef_gate: {medianAbsMax: 12.0, maxAbsMax: 40.0}
    georef_quality_tiers: {high: [2.0, 6.0], good: [5.0, 12.0]}
    features: {purple_boundary: true, coastline: true, ancient_coastline: true, graticule: true, swamp: true}
  overrides:
    jz_xihan:   {sourceImage: 西汉/荆州刺史部.jpg, features: {coastline: false, ancient_coastline: false}}
    cq_chunqiu: {sourceImage: 春秋/春秋时期全图.jpg, features: {purple_boundary: false}}
    hb_qing:    {sourceImage: 清/湖北.jpg, features: {coastline: false, ancient_coastline: false}}
  ```

- **先自动抽样归类再批量**：先对 308 张做轻量预扫描（外图框、附图/图例框数、主色直方图、是否有经纬网、是否有图例关键词、是否沿海），自动聚类成若干「体例模板簇」，每簇挑 1~2 张人工确认规则表后再批跑，能大幅降低逐图调参成本。
- **前端 MapLibre 多图展示**：
  - 纯矢量 GeoJSON 图层直接挂 `labels.geojson`（symbol 图层按 `colorClass` / `textLayer` 分 style 或 filter 切换棕字/黑字）、`lines.geojson`（按 `kind` 分线型与颜色，`boundary-admin` 用 `line-dasharray`）、`polygons.geojson`（按 `kind` 填色，`lake` 半透明蓝）。
  - 原图核对用 `image` source 叠加 `meta.json` 的 `cornersWgs84`（四角落点坐标），支持透明度滑杆与原图开关。
  - 附图不进主图地图坐标系；如需要在网页里看附图，直接用 `vector_pixel.svg` 弹窗展示原像素坐标局部矢量（附图已完整矢量化）。
  - 批处理产物建议增加矢量瓦片（MVT / PMTiles）或用分层 GeoJSON 按需加载，避免 308 张同时加载单个超大 GeoJSON。
