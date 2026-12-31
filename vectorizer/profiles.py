#!/usr/bin/env python3
"""按图符号规则表（Symbol Profile）加载与合并。

配置源为同目录 profiles.yaml：`default` 给出当前 3 张标杆图调优后的基线阈值，
`overrides` 按 slug 覆盖体例差异与地图元数据。各阶段入口与算法模块通过
`get_profile(slug)` / `get_target(slug)` 读取，不再各自硬编码 TARGETS。

注意：`default` 是现行 tuned 基线，并非历史硬编码常数的严格等价（例如
`river_cyan` 的 hysteresis / 桥接拼接参数、`river_brown` 的 prestitch / dash_min_runs
均较早期版本放宽，河道召回上升），因此不承诺“与 HEAD 零回归”。
新增图幅只需在 profiles.yaml 追加 overrides 条目，无需改动入口脚本。

配置由 `ALLOWED_TOP_KEYS` / `ALLOWED_SECTION_KEYS` 与值校验共同收敛：拼错键名、
写未实现的开关、给布尔开关写字符串（如 `"false"`）、写非法附注框坐标或大小倒置的
配准质量档位都会在加载时直接报错；附注框是否超出原图范围则在读入图像尺寸后由
`frame_grid.boxes_from_known` 校验报错，均不会静默回退默认值。其中 `features`
体例开关与 `knownBoxes` 附注框坐标已被 `lines.py` / `run_lines_stage.py` /
`run_ocr_stage.py` 实际读取（见各自模块注释）。
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "profiles.yaml"

_cache: dict[str, Any] | None = None

# 顶层（default 与每个 override 条目）允许出现的键
ALLOWED_TOP_KEYS = {
    "sourceImage", "title", "note", "knownBoxes",
    "ink_color", "purple_core", "sea", "lake", "brown_split",
    "river_cyan", "river_brown", "swamp", "neatline_erase", "graticule_erase",
    "georef_gate", "georef_quality_tiers", "features",
}
# 各分支允许出现的键（拼错即报错）
ALLOWED_SECTION_KEYS: dict[str, set[str]] = {
    "ink_color": {"L_percentile", "L_abs_cap", "cyan_da_le", "cyan_db_lt", "black_db_lt"},
    "purple_core": {"bl_minus_g_gt", "r_minus_g_gt", "b_lab_lt", "L_lt", "cyan_suppress_px_scale",
                    "pb_bridge_allow_color", "pb_bridge_forbid_crossing", "pb_bridge_glyph_text"},
    "sea": {"b_minus_r_gt", "b_ge_g_plus", "g_minus_r_gt", "min_area_large", "min_area_frac_large",
            "min_area_small", "min_area_frac_small", "frame_dist_px"},
    "lake": {"b_minus_r_gt", "g_minus_r_gt", "b_minus_g_gt", "b_gt", "min_area", "min_area_inset",
             "max_area_frac",
             "tan_h_lo", "tan_h_hi", "tan_s_lt", "tan_L_gt", "tan_L_lt",
             "tan_a_gt", "tan_a_lt", "tan_b_lab_gt", "tan_b_lab_lt",
             "tan_r_minus_b_gt", "tan_g_minus_b_gt", "tan_r_minus_g_gt", "tan_r_minus_g_lt",
             "tan_pixel_min_area", "tan_fill_hole", "tan_text_overlap_max",
             "tan_erode_min_px", "tan_min_solidity", "tan_min_extent",
             "tan_brown_exclude_scale"},
    "brown_split": {"small_frac_min", "far_frac_max", "span_thresh_scale"},
    "river_cyan": {"h_lo", "h_hi", "g_minus_r_gt", "b_minus_r_gt", "s_gt", "L_lt",
                   "low_h_lo", "low_h_hi", "low_g_minus_r_gt", "low_b_minus_r_gt",
                   "low_s_gt", "low_L_lt", "hyst_grow_px", "hyst_max_thin_px",
                   "bridge_px_scale", "bridge_angle_deg", "stitch_px_scale", "stitch_angle_deg",
                   "bridge_over_any", "min_len_scale",
                   "dclose_enabled", "dclose_length_px_scale", "dclose_n_dirs",
                   "dclose_max_halfwidth", "bridge_forbid_crossing", "text_corridor_enabled",
                   "text_corridor_max_px_scale", "text_corridor_angle_deg", "text_corridor_min_ratio"},
    "river_brown": {"b_minus_a_gt", "L_lt", "L_gt", "s_gt",
                    "low_b_minus_a_gt", "low_L_lt", "low_L_gt", "low_s_gt", "hyst_grow_px", "hyst_max_thin_px",
                    "prestitch_px_scale", "prestitch_turn_deg", "stitch_px_scale", "stitch_turn_deg",
                    "dash_min_runs", "min_len_scale", "brown_glyph_dark_text"},
    "swamp": {"min_dash_w", "max_dash_w_scale", "max_dash_h_scale", "min_dash_area",
              "min_fill", "h_lo", "h_hi", "s_gt", "g_minus_b_gt", "g_minus_r_gt",
              "b_minus_r_gt", "g_gt", "g_lt", "cluster_radius_scale",
              "cluster_min_dashes", "remove_dilate_px"},
    "neatline_erase": {"scan_scale", "coverage_min", "gap_tol_px", "min_band_px", "pad_px"},
    "graticule_erase": {"band_px", "verified_band_scale", "guard_span_px"},
    "georef_gate": {"medianAbsMax", "maxAbsMax"},
    "georef_quality_tiers": {"high", "good"},
    "features": {"purple_boundary", "coastline", "ancient_coastline", "graticule", "swamp"},
}


# 数值键的范围约束（确保配置值类型与语义有效，不静默接受字符串/布尔/越界值）
_FRACTION_KEYS = {
    "min_area_frac_large", "min_area_frac_small", "max_area_frac",
    "small_frac_min", "far_frac_max", "coverage_min", "min_fill",
    "tan_text_overlap_max", "tan_min_solidity", "tan_min_extent",
}
_ANGLE_KEYS = {
    "bridge_angle_deg", "stitch_angle_deg",
    "prestitch_turn_deg", "stitch_turn_deg",
}
_POSITIVE_KEYS = {
    "min_area_large", "min_area_small", "min_area", "min_area_inset",
    "band_px", "verified_band_scale", "guard_span_px",
    "bridge_px_scale", "stitch_px_scale", "prestitch_px_scale", "hyst_max_thin_px",
    "min_len_scale", "dash_min_runs", "span_thresh_scale",
    "dclose_length_px_scale", "dclose_n_dirs", "dclose_max_halfwidth",
    "medianAbsMax", "maxAbsMax",
    "tan_pixel_min_area", "tan_fill_hole", "tan_erode_min_px", "tan_brown_exclude_scale",
    "min_dash_w", "max_dash_w_scale", "max_dash_h_scale", "min_dash_area",
    "cluster_radius_scale", "cluster_min_dashes",
    "scan_scale", "min_band_px",
}
_NONNEG_KEYS = {"hyst_grow_px", "frame_dist_px", "cyan_suppress_px_scale", "gap_tol_px", "pad_px", "remove_dilate_px"}
_SCALAR_SECTIONS = set(ALLOWED_SECTION_KEYS) - {"features", "georef_quality_tiers"}
_BOOL_SCALAR_KEYS = {"bridge_over_any", "dclose_enabled", "bridge_forbid_crossing",
                     "pb_bridge_allow_color", "pb_bridge_forbid_crossing", "pb_bridge_glyph_text",
                     "brown_glyph_dark_text", "text_corridor_enabled"}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _validate_scalar_section(name: str, sec: str, val: dict[str, Any]) -> None:
    for k, v in val.items():
        if k in _BOOL_SCALAR_KEYS:
            if not isinstance(v, bool):
                raise ValueError(f"profiles.yaml: {name}.{sec}.{k} 须为布尔值，实际 {v!r}")
            continue
        if not _is_number(v):
            raise ValueError(f"profiles.yaml: {name}.{sec}.{k} 须为有限数值，实际 {v!r}")
        fv = float(v)
        if k in _FRACTION_KEYS and not (0.0 <= fv <= 1.0):
            raise ValueError(f"profiles.yaml: {name}.{sec}.{k} 须在 [0,1]，实际 {v}")
        if k in _ANGLE_KEYS and not (0.0 <= fv <= 180.0):
            raise ValueError(f"profiles.yaml: {name}.{sec}.{k} 须在 [0,180]，实际 {v}")
        if k == "L_percentile" and not (0.0 <= fv <= 100.0):
            raise ValueError(f"profiles.yaml: {name}.{sec}.{k} 须在 [0,100]，实际 {v}")
        if k in _POSITIVE_KEYS and fv <= 0:
            raise ValueError(f"profiles.yaml: {name}.{sec}.{k} 须 > 0，实际 {v}")
        if k in _NONNEG_KEYS and fv < 0:
            raise ValueError(f"profiles.yaml: {name}.{sec}.{k} 须 >= 0，实际 {v}")


def _validate_known_box(name: str, b: Any) -> list[int]:
    if not isinstance(b, (list, tuple)) or len(b) != 4 or not all(_is_number(v) for v in b):
        raise ValueError(f"profiles.yaml: {name} 每项须为 [x0,y0,x1,y1] 数值，实际 {b!r}")
    x0, y0, x1, y1 = [int(v) for v in b]
    if min(x0, y0, x1, y1) < 0:
        raise ValueError(f"profiles.yaml: {name} 坐标须非负，实际 {b!r}")
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"profiles.yaml: {name} 须满足 x0 < x1 且 y0 < y1，实际 {b!r}")
    return [x0, y0, x1, y1]


def _validate_entry(name: str, entry: dict[str, Any]) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"profiles.yaml: {name} 不是映射")
    unknown = set(entry) - ALLOWED_TOP_KEYS
    if unknown:
        raise ValueError(f"profiles.yaml: {name} 出现未知键 {sorted(unknown)}；允许的键见 ALLOWED_TOP_KEYS")
    for key in ("sourceImage", "title", "note"):
        if key in entry and not isinstance(entry[key], str):
            raise ValueError(f"profiles.yaml: {name}.{key} 须为字符串，实际 {entry[key]!r}")
    if "sourceImage" in entry and not entry["sourceImage"].strip():
        raise ValueError(f"profiles.yaml: {name}.sourceImage 不能为空")
    if "knownBoxes" in entry and entry["knownBoxes"] is not None:
        kb = entry["knownBoxes"]
        if not isinstance(kb, list):
            raise ValueError(f"profiles.yaml: {name}.knownBoxes 须为列表")
        for b in kb:
            _validate_known_box(f"{name}.knownBoxes", b)
    for sec, allowed in ALLOWED_SECTION_KEYS.items():
        if sec not in entry:
            continue
        val = entry[sec]
        if not isinstance(val, dict):
            raise ValueError(f"profiles.yaml: {name}.{sec} 必须是映射")
        bad = set(val) - allowed
        if bad:
            raise ValueError(f"profiles.yaml: {name}.{sec} 出现未知键 {sorted(bad)}；允许 {sorted(allowed)}")
        if sec == "features":
            for k, v in val.items():
                if not isinstance(v, bool):
                    raise ValueError(f"profiles.yaml: {name}.features.{k} 须为布尔值，实际 {v!r}")
        elif sec == "georef_quality_tiers":
            for k, v in val.items():
                if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_number(x) and x > 0 for x in v)):
                    raise ValueError(f"profiles.yaml: {name}.georef_quality_tiers.{k} 须为 [medMax, maxMax] 正数对，实际 {v!r}")
                if v[0] > v[1]:
                    raise ValueError(f"profiles.yaml: {name}.georef_quality_tiers.{k} 须满足 medMax <= maxMax，实际 {v!r}")
            if "high" in val and "good" in val:
                h, gd = val["high"], val["good"]
                if h[0] > gd[0] or h[1] > gd[1]:
                    raise ValueError(f"profiles.yaml: {name}.georef_quality_tiers.high 须不宽于 good，实际 high={h!r} good={gd!r}")
        elif sec in _SCALAR_SECTIONS:
            _validate_scalar_section(name, sec, val)


def load_profiles(path: Path | None = None) -> dict[str, Any]:
    """读取 profiles.yaml，返回含 default / overrides 的原始字典（带进程内缓存）。"""
    global _cache
    if path is None and _cache is not None:
        return _cache
    cfg = yaml.safe_load((path or CONFIG_PATH).read_text(encoding="utf-8")) or {}
    cfg.setdefault("default", {})
    cfg.setdefault("overrides", {})
    _validate_entry("default", cfg["default"])
    for slug, entry in cfg["overrides"].items():
        _validate_entry(f"overrides.{slug}", entry)
    if path is None:
        _cache = cfg
    return cfg


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def get_profile(slug: str, path: Path | None = None) -> dict[str, Any]:
    """返回 default 与 overrides[slug] 深合并后的完整规则表。"""
    cfg = load_profiles(path)
    return _deep_merge(cfg["default"], cfg["overrides"].get(slug, {}))


def get_target(slug: str, path: Path | None = None) -> tuple[str, str]:
    """返回 (相对图路径, 标题)，供三个入口统一使用。"""
    p = get_profile(slug, path)
    return p["sourceImage"], p.get("title", slug)


def all_slugs(path: Path | None = None) -> list[str]:
    """按配置文件中的 overrides 顺序返回所有已登记图幅 slug。"""
    return list(load_profiles(path)["overrides"].keys())


def get_known_boxes(slug: str, path: Path | None = None) -> list[list[int]]:
    """返回人工确认的附注框坐标 [[x0,y0,x1,y1], ...]；为空表示不干预自动检测。"""
    kb = get_profile(slug, path).get("knownBoxes") or []
    return [_validate_known_box(f"overrides.{slug}.knownBoxes", b) for b in kb]


def feature_enabled(cfg: dict[str, Any], name: str) -> bool:
    """读取体例开关（lines.py / 入口脚本共用）；未登记的键默认开启，非布尔值直接报错。"""
    v = (cfg.get("features") or {}).get(name, True)
    if not isinstance(v, bool):
        raise ValueError(f"features.{name} 须为布尔值，实际 {v!r}")
    return v


if __name__ == "__main__":
    for s in all_slugs():
        p = get_profile(s)
        print(s, get_target(s), "features=", p["features"], "knownBoxes=", get_known_boxes(s))
