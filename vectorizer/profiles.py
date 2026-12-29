#!/usr/bin/env python3
"""按图符号规则表（Symbol Profile）加载与合并。

配置源为同目录 profiles.yaml：`default` 给出基线阈值（等价于历史硬编码常数），
`overrides` 按 slug 覆盖体例差异与地图元数据。各阶段入口与算法模块通过
`get_profile(slug)` / `get_target(slug)` 读取，不再各自硬编码 TARGETS。

设计约束：默认配置必须与历史行为完全一致，保证 3 张标杆图缓存零回归；
新增图幅只需在 profiles.yaml 追加 overrides 条目，无需改动入口脚本。
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "profiles.yaml"

_cache: dict[str, Any] | None = None


def load_profiles(path: Path | None = None) -> dict[str, Any]:
    """读取 profiles.yaml，返回含 default / overrides 的原始字典（带进程内缓存）。"""
    global _cache
    if path is None and _cache is not None:
        return _cache
    cfg = yaml.safe_load((path or CONFIG_PATH).read_text(encoding="utf-8")) or {}
    cfg.setdefault("default", {})
    cfg.setdefault("overrides", {})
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


if __name__ == "__main__":
    for s in all_slugs():
        p = get_profile(s)
        print(s, get_target(s), "features=", p["features"])
