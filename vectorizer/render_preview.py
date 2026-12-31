#!/usr/bin/env python3
"""用纯矢量要素渲染像素空间预览图、叠加核对图，并导出 SVG 矢量文件。"""
from __future__ import annotations

import html
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_SERIF_BOLD = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
FONT_SERIF_MED = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Medium.ttc"
FONT_SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"

TEXT_COLORS = {
    "black": (28, 32, 26),
    "brown": (146, 102, 32),
    "cyan": (22, 122, 146),
}
LINE_COLORS = {
    "boundary-major": (126, 58, 150),
    "boundary-admin": (132, 90, 42),
    "river": (0, 162, 204),
    "swamp": (46, 155, 138),
    "river-brown": (166, 118, 42),
    "coastline-modern": (118, 82, 42),
    "coastline-ancient": (56, 152, 92),
}
LINE_WIDTHS_PX = {
    "boundary-major": 4.2,
    "boundary-admin": 2.3,
    "river": 2.2,
    "swamp": 1.4,
    "river-brown": 1.6,
    "coastline-modern": 1.8,
    "coastline-ancient": 2.4,
}
POLY_FALLBACK = {
    "land-primary": (210, 238, 196),
    "land-secondary": (238, 240, 224),
    "water": (201, 238, 248),
    "lake": (191, 230, 245),
}
POLY_ORDER = {"land-secondary": 0, "land-primary": 1, "water": 2, "legend-symbol": 3, "lake": 4}
LINE_ORDER = [
    "coastline-modern",
    "coastline-ancient",
    "swamp",
    "river-brown",
    "river",
    "boundary-admin",
    "boundary-major",
]
SVG_STROKE = {
    "boundary-major": ("#7e3a96", 4.0, None),
    "boundary-admin": ("#845a2a", 2.2, "8 5"),
    "river": ("#00a2cc", 2.0, None),
    "swamp": ("#2e9b8a", 1.4, None),
    "river-brown": ("#a6762a", 1.5, None),
    "coastline-modern": ("#76522a", 1.7, None),
    "coastline-ancient": ("#38985c", 2.2, None),
}


def unpack_tline(t: tuple) -> tuple[str, object, float, str]:
    if len(t) >= 4:
        return t[0], t[1], float(t[2]), t[3]
    return t[0], t[1], float(t[2]), "main"


def label_group(f: dict, boxes: list[dict] | None = None) -> str:
    """按空间位置划分：主图 labels / 附图 labels-inset / 图例 labels-legend。"""
    x, y = f.get("x", -1), f.get("y", -1)
    for b in boxes or []:
        x0, y0, x1, y1 = b["bboxPx"]
        if x0 <= x <= x1 and y0 <= y <= y1:
            return "labels-legend" if b.get("boxType") == "legend" else "labels-inset"
    rg = f.get("region", "main")
    if rg == "legend":
        return "labels-legend"
    if rg in ("inset", "inset_or_legend"):
        return "labels-inset"
    return "labels"


TEXT_COLOR_LAYER_IDS = ("labels-black", "labels-brown", "labels-cyan")


def text_color_group(f: dict) -> str:
    """按字色墨水类别划分图层：黑字 / 棕字 / 青字（河名）。"""
    cc = f.get("colorClass", "black")
    if cc == "brown":
        return "labels-brown"
    if cc == "cyan":
        return "labels-cyan"
    return "labels-black"


def partition_labels_by_color(features_labels: list[dict], boxes: list[dict] | None, polys: list[dict]) -> dict[str, list[dict]]:
    """返回按字色分组的标签字典。主图标签先做跨颜色统一防重叠，再按颜色拆分；附图/图例标签全保留。"""
    spatial = {"labels": [], "labels-inset": [], "labels-legend": []}
    for f in features_labels:
        if f.get("text"):
            spatial[label_group(f, boxes)].append(f)
    spatial["labels-legend"] = _drop_symbol_ocr_echoes(spatial["labels-legend"], polys)
    main_kept = declutter_labels(spatial["labels"])
    out: dict[str, list[dict]] = {gid: [] for gid in TEXT_COLOR_LAYER_IDS}
    for f in main_kept + spatial["labels-inset"] + spatial["labels-legend"]:
        out[text_color_group(f)].append(f)
    return out


def _drop_symbol_ocr_echoes(legend_labels: list[dict], polys: list[dict]) -> list[dict]:
    """图例里被 OCR 误读成 '0'/'e' 等单字符的圆圈符号，若已有矢量符号则不再叠印该误读字。"""
    syms = [p for p in polys if p.get("kind") == "legend-symbol"]
    if not syms:
        return legend_labels
    centers = []
    for s in syms:
        minx, miny, maxx, maxy = s["poly"].bounds
        centers.append(((minx + maxx) / 2, (miny + maxy) / 2))
    out = []
    for f in legend_labels:
        t = f.get("text", "")
        if t in ("0", "o", "O", "e") and any(abs(f["x"] - cx) < 8 and abs(f["y"] - cy) < 8 for cx, cy in centers):
            continue
        out.append(f)
    return out


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    path = FONT_SERIF_BOLD if bold else FONT_SERIF_MED
    try:
        return ImageFont.truetype(path, size=max(8, int(size)))
    except Exception:
        return ImageFont.truetype(FONT_SANS, size=max(8, int(size)))


def _measure_label(f: dict, scale: float = 1.0) -> tuple[float, float, float]:
    txt = f["text"]
    h_px = max(8.0, float(f.get("heightPx", 14)) * 1.02)
    font = _font(h_px * scale, bold=(f.get("colorClass") == "black"))
    bbox = font.getbbox(txt)
    w = max(h_px * 0.7, float(bbox[2] - bbox[0]))
    h = max(h_px * 0.85, float(bbox[3] - bbox[1]))
    return w, h, h_px


def draw_box_backgrounds(draw: ImageDraw.ImageDraw, boxes: list[dict] | None, scale: float) -> None:
    """在线/面绘制前铺框底纸色，避免盖住附图内部矢量内容。"""
    if not boxes:
        return
    for b in boxes:
        x0, y0, x1, y1 = [v * scale for v in b["bboxPx"]]
        draw.rectangle([x0, y0, x1, y1], fill=(241, 245, 236))


def draw_panel_frames(draw: ImageDraw.ImageDraw, boxes: list[dict] | None, scale: float) -> None:
    """最后只画透明外框线（fill=None），不遮挡内部文字与符号。"""
    if not boxes:
        return
    for b in boxes:
        x0, y0, x1, y1 = [v * scale for v in b["bboxPx"]]
        draw.rectangle([x0, y0, x1, y1], outline=(90, 100, 90), width=max(1, int(round(2 * scale))))


def declutter_labels(labels: list[dict], max_overlap: float = 0.58) -> list[dict]:
    """主图标签用真实字体宽度测量做轻量防重叠（宁多留字，少误删）。"""
    items = [f for f in labels if f.get("text")]
    meas = [_measure_label(f) for f in items]

    def prio(i: int) -> float:
        f = items[i]
        t = f["text"]
        multi = 1.4 if len(t) >= 2 else 1.0
        return multi * float(f.get("score", 0.6)) * (float(f.get("heightPx", 14)) ** 0.4)

    order = sorted(range(len(items)), key=lambda i: -prio(i))
    kept: list[dict] = []
    kept_boxes: list[tuple[float, float, float, float]] = []
    for idx in order:
        f = items[idx]
        w, h, _fs = meas[idx]
        cx, cy = f["x"], f["y"]
        b1 = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        skip = False
        for kb in kept_boxes:
            ix = max(0.0, min(b1[2], kb[2]) - max(b1[0], kb[0]))
            iy = max(0.0, min(b1[3], kb[3]) - max(b1[1], kb[1]))
            inter = ix * iy
            a1 = max(1.0, w * h)
            a2 = max(1.0, (kb[2] - kb[0]) * (kb[3] - kb[1]))
            if inter / min(a1, a2) > max_overlap:
                skip = True
                break
        if not skip:
            kept.append(f)
            kept_boxes.append(b1)
    return kept


def _draw_dashed_line(draw: ImageDraw.ImageDraw, pts: list[tuple[float, float]], fill, width: int, dash: float = 8.0, gap: float = 5.0) -> None:
    import math
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1e-3:
            continue
        pos = 0.0
        while pos < seg:
            end = min(seg, pos + dash)
            t0, t1 = pos / seg, end / seg
            draw.line([(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0), (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)], fill=fill, width=width)
            pos += dash + gap


def _fit_font_for_box(f: dict, group: str, boxes: list[dict] | None, scale: float, base_h_px: float):
    """图例/附图中过长英文词若超出所在框宽，适当缩小字号以免串行溢出。"""
    font = _font(base_h_px * scale, bold=(f.get("colorClass") == "black" and group == "labels"))
    w, _, _ = _measure_label(f, scale=scale)
    if group != "labels" and boxes:
        cx, cy = f["x"], f["y"]
        for b in boxes:
            x0, y0, x1, y1 = b["bboxPx"]
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                max_w = (x1 - x0) * 0.86
                if w > max_w:
                    font = _font(max(8.0, base_h_px * (max_w / w)) * scale, bold=False)
                break
    return font


def _draw_one_label(img: Image.Image, draw: ImageDraw.ImageDraw, f: dict, group: str, boxes: list[dict] | None, scale: float) -> None:
    txt = f["text"]
    if not txt:
        return
    h_px = max(8.0, f.get("heightPx", 14) * (1.02 if group == "labels" else 0.94))
    font = _fit_font_for_box(f, group, boxes, scale, h_px)
    col = TEXT_COLORS.get(f.get("colorClass", "black"), (30, 30, 30))
    cx, cy = f["x"] * scale, f["y"] * scale
    angle = float(f.get("angle", 0.0))
    if abs(angle) < 2.0:
        try:
            draw.text((cx, cy), txt, font=font, fill=col, anchor="mm", stroke_width=1, stroke_fill=(246, 248, 240))
        except TypeError:
            draw.text((cx - len(txt) * h_px * 0.5, cy - h_px * 0.5), txt, font=font, fill=col)
    else:
        bbox = font.getbbox(txt)
        tw = max(8, bbox[2] - bbox[0] + 12)
        th = max(8, bbox[3] - bbox[1] + 12)
        tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        td.text((tw / 2, th / 2 - bbox[1] - (bbox[3] - bbox[1]) * 0.5), txt, font=font, fill=col + (255,))
        rot = tile.rotate(-angle, resample=Image.BICUBIC, expand=True)
        img.paste(rot, (int(round(cx - rot.width / 2)), int(round(cy - rot.height / 2))), rot)


def render_vector_canvas(
    width: int,
    height: int,
    features_labels: list[dict],
    tlines: list[tuple],
    polys: list[dict],
    scale: float = 1.0,
    draw_text: bool = True,
    draw_lines: bool = True,
    draw_fill: bool = True,
    boxes: list[dict] | None = None,
) -> Image.Image:
    pw, ph = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    img = Image.new("RGB", (pw, ph), (240, 243, 232))
    draw = ImageDraw.Draw(img)

    draw_box_backgrounds(draw, boxes, scale)

    if draw_fill:
        for item in sorted(polys, key=lambda p: POLY_ORDER.get(p["kind"], 3)):
            geom = item["poly"]
            col = item.get("color", "#e0f0d0")
            pts = [(x * scale, y * scale) for x, y in geom.exterior.coords]
            draw.polygon(pts, fill=col)
            hole_fill = (241, 245, 236) if item.get("kind") == "legend-symbol" else (201, 238, 248)
            for hole in geom.interiors:
                hpts = [(x * scale, y * scale) for x, y in hole.coords]
                draw.polygon(hpts, fill=hole_fill)

    if draw_lines:
        prio = {k: i for i, k in enumerate(LINE_ORDER)}
        for kind, ls, _wd, _rg in sorted([unpack_tline(t) for t in tlines], key=lambda t: prio.get(t[0], 9)):
            pts = [(x * scale, y * scale) for x, y in ls.coords]
            if len(pts) < 2:
                continue
            lw = max(1, int(round(LINE_WIDTHS_PX.get(kind, 2.0) * scale)))
            if kind == "boundary-admin":
                _draw_dashed_line(draw, pts, LINE_COLORS[kind], max(2, lw), dash=8 * scale, gap=5 * scale)
            else:
                draw.line(pts, fill=LINE_COLORS.get(kind, (120, 120, 120)), width=lw, joint="curve")

    draw_panel_frames(draw, boxes, scale)

    if draw_text:
        by_color = partition_labels_by_color(features_labels, boxes, polys)
        draw_groups = [f for gid in TEXT_COLOR_LAYER_IDS for f in by_color[gid]]
        for f in sorted(draw_groups, key=lambda f: f.get("heightPx", 14)):
            g = label_group(f, boxes)
            _draw_one_label(img, draw, f, g, boxes, scale)
    return img


def _poly_path_d(geom) -> str:
    parts = []
    for ring in [geom.exterior] + list(geom.interiors):
        coords = list(ring.coords)
        if len(coords) < 3:
            continue
        parts.append(f"M{coords[0][0]:.1f},{coords[0][1]:.1f}" + "".join(f"L{x:.1f},{y:.1f}" for x, y in coords[1:]) + "Z")
    return " ".join(parts)


def export_svg(
    svg_path: str | Path,
    width: int,
    height: int,
    features_labels: list[dict],
    tlines: list[tuple],
    polys: list[dict],
    boxes: list[dict] | None = None,
) -> None:
    """导出标准 SVG：色块 <path>、线条 <path>、文字 <text>（均为矢量元素，分组 id 供图层开关控制）。"""
    out = []
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" width="{width:.0f}" height="{height:.0f}">')
    out.append('<rect width="100%" height="100%" fill="#f0f3e8"/>')

    # 底框（浅色纸底）
    out.append('<g id="panels-bg" fill="#f1f5ec">')
    for b in boxes or []:
        bx0, by0, bx1, by1 = b["bboxPx"]
        out.append(f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bx1-bx0:.1f}" height="{by1-by0:.1f}"/>')
    out.append('</g>')

    out.append('<g id="fills" stroke="none">')
    for item in sorted([p for p in polys if p["kind"] != "lake" and p["kind"] != "legend-symbol"], key=lambda p: POLY_ORDER.get(p["kind"], 3)):
        d = _poly_path_d(item["poly"])
        out.append(f'<path d="{d}" fill="{item.get("color", "#e0f0d0")}" fill-rule="evenodd"/>')
    out.append('</g>')

    out.append('<g id="lakes" stroke="none">')
    for item in polys:
        if item["kind"] == "lake":
            out.append(f'<path d="{_poly_path_d(item["poly"])}" fill="{item.get("color", "#bfe6f5")}" fill-rule="evenodd"/>')
    out.append('</g>')

    # 图例符号小色块/符号点
    out.append('<g id="legend-symbols" stroke="none">')
    for item in polys:
        if item["kind"] == "legend-symbol":
            out.append(f'<path d="{_poly_path_d(item["poly"])}" fill="{item.get("color", "#333")}"/>')
    out.append('</g>')

    out.append('<g id="lines" fill="none" stroke-linecap="round" stroke-linejoin="round">')
    unpacked = [unpack_tline(t) for t in tlines]
    for kind in LINE_ORDER:
        col, sw, dash = SVG_STROKE[kind]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<g id="{kind}" stroke="{col}" stroke-width="{sw}"{dash_attr}>')
        for k, ls, _w, _rg in unpacked:
            if k != kind:
                continue
            coords = list(ls.coords)
            if len(coords) < 2:
                continue
            d = f"M{coords[0][0]:.1f},{coords[0][1]:.1f}" + "".join(f"L{x:.1f},{y:.1f}" for x, y in coords[1:])
            out.append(f'<path d="{d}"/>')
        out.append('</g>')
    out.append('</g>')

    tcol = {"black": "#1c201a", "brown": "#926620", "cyan": "#167a92"}
    halo = 'font-family="Noto Serif CJK SC, SimSun, serif" font-weight="600" text-anchor="middle" dominant-baseline="central" style="paint-order:stroke;stroke:#f6f8f0;stroke-width:1.8px;stroke-opacity:0.85"'

    by_color = partition_labels_by_color(features_labels, boxes, polys)

    def emit_text_group(gid: str, feats: list[dict]) -> None:
        out.append(f'<g id="{gid}" {halo}>')
        for f in sorted(feats, key=lambda item: item.get("heightPx", 14)):
            is_main = label_group(f, boxes) == "labels"
            txt = html.escape(f["text"])
            fs = max(8.0, f.get("heightPx", 14) * (1.02 if is_main else 0.94))
            # 长词超框缩放（与 PIL 渲染一致）
            if not is_main and boxes:
                _, _, _h0 = _measure_label(f)
                w0, _, _ = _measure_label(f)
                for b in boxes:
                    x0, y0, x1, y1 = b["bboxPx"]
                    if x0 <= f["x"] <= x1 and y0 <= f["y"] <= y1:
                        max_w = (x1 - x0) * 0.86
                        if w0 > max_w:
                            fs = max(8.0, fs * max_w / w0)
                        break
            fill = tcol.get(f.get("colorClass", "black"), "#1c201a")
            x, y = f["x"], f["y"]
            ang = float(f.get("angle", 0.0))
            if abs(ang) >= 2.0:
                out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{fs:.1f}" fill="{fill}" transform="rotate({ang:.1f} {x:.1f} {y:.1f})">{txt}</text>')
            else:
                out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{fs:.1f}" fill="{fill}">{txt}</text>')
        out.append('</g>')

    for gid in TEXT_COLOR_LAYER_IDS:
        emit_text_group(gid, by_color[gid])

    out.append('<g id="panels" fill="none" stroke="#5a645a" stroke-width="2">')
    for b in boxes or []:
        bx0, by0, bx1, by1 = b["bboxPx"]
        out.append(f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bx1-bx0:.1f}" height="{by1-by0:.1f}"/>')
    out.append('</g></svg>')
    Path(svg_path).write_text("\n".join(out), encoding="utf-8")
