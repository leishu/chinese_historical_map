#!/usr/bin/env python3
"""稳定要素主键、像素锚点与可解释置信度的共享模块。

设计约束：
- id 在像素空间生成，阶段 3 只透传，不重新编号；配准模型变化不改变 id。
- 坐标量化到 1px 后做几何哈希，避免浮点抖动导致 id 漂移。
- 同哈希条目按完整 payload 的字典序确定性排序后加消歧尾号，与输入顺序无关。
- 置信度只输出显式规则与真实采集到的信号，未采集的信号显式为 null。
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

PIPELINE_VERSION = "v6.1-metadata"


def _q(v: float) -> int:
    return int(round(float(v)))


def _quantize_coords(coords) -> list:
    """将 GeoJSON 坐标（任意嵌套层级）量化为整数像素坐标。"""
    if not isinstance(coords, (list, tuple)):
        return coords
    if coords and isinstance(coords[0], (int, float)):
        return [_q(coords[0]), _q(coords[1])]
    return [_quantize_coords(c) for c in coords]


def geom_payload(geom_type: str, coordinates) -> str:
    return json.dumps([geom_type, _quantize_coords(coordinates)], separators=(",", ":"), ensure_ascii=False)


def label_payload(slug: str, text: str, color_class: str, region: str, x: float, y: float) -> str:
    return json.dumps(
        ["label", slug, text, color_class, region, _q(x), _q(y)],
        separators=(",", ":"), ensure_ascii=False,
    )


def assign_stable_ids(slug: str, entries: list[dict]) -> list[str]:
    """为一批要素批量生成稳定 id。

    entries 每项需含：
      - "kind": 图层类型（如 river / lake / label）
      - "payload": 量化后的确定性字符串（geom_payload 或 label_payload）
    返回与 entries 等长的 id 列表。同哈希按 payload 字典序加 .01/.02 消歧尾号。
    """
    bases = [
        f"{slug}.{e['kind']}.{hashlib.sha256(str(e['payload']).encode('utf-8')).hexdigest()[:12]}"
        for e in entries
    ]
    groups: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(bases):
        groups[b].append(i)
    out = list(bases)
    for b, idxs in groups.items():
        if len(idxs) > 1:
            order = sorted(idxs, key=lambda i: str(entries[i]["payload"]))
            for rank, i in enumerate(order, 1):
                out[i] = f"{b}.{rank:02d}"
    return out


def line_anchor(ls) -> tuple[list[float], list[float]]:
    """线 px_ref 取线中点，px_bbox 取像素外包框。"""
    mid = ls.interpolate(ls.length / 2.0) if ls.length > 0 else None
    if mid is None:
        mid = ls.geoms[0].interpolate(ls.geoms[0].length / 2.0) if getattr(ls, "geom_type", "") == "MultiLineString" else None
    x, y = (mid.x, mid.y) if mid is not None else ls.bounds[:2]
    return [round(float(x), 2), round(float(y), 2)], [round(float(v), 2) for v in ls.bounds]


def poly_anchor(pg) -> tuple[list[float], list[float]]:
    """面 px_ref 取 representative_point（比质心更适合凹多边形），px_bbox 取外包框。"""
    rp = pg.representative_point()
    return [round(float(rp.x), 2), round(float(rp.y), 2)], [round(float(v), 2) for v in pg.bounds]


def label_anchor(x: float, y: float, height_px: float = 14.0) -> tuple[list[float], list[float]]:
    h = max(2.0, float(height_px)) / 2.0
    return [round(float(x), 2), round(float(y), 2)], [
        round(float(x) - h, 2), round(float(y) - h, 2),
        round(float(x) + h, 2), round(float(y) + h, 2),
    ]


def make_confidence(level: str, rules: list[str], signals: dict[str, Any] | None = None) -> dict:
    """构造结构化置信度；未采集的信号显式写 null，不补造数值。"""
    clean = {}
    for k, v in (signals or {}).items():
        clean[k] = round(float(v), 2) if isinstance(v, float) else v
    return {"level": level, "rules": list(rules), "signals": clean}


def confidence_level_from_signal(level: str, rules: list[str], signals: dict[str, Any]) -> dict:
    return make_confidence(level, rules, signals)
