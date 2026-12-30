"""配置加载：优先 PyYAML，缺失时回退到内置的 YAML 子集解析器（支持本项目配置用到的写法）。"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict


def _parse_scalar(text: str) -> Any:
    s = text.strip()
    if s == "" or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_inline(inner)]
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    try:
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        return float(s)
    except ValueError:
        return s


def _split_inline(text: str):
    """按顶层逗号切分内联列表，忽略引号内与嵌套括号内的逗号。"""
    parts, depth, quote, buf = [], 0, None, []
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in "[{(":
            depth += 1
            buf.append(ch)
        elif ch in "]})":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return [p.strip() for p in parts]


def _strip_comment(line: str) -> str:
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "#":
            return line[:i]
    return line


def _mini_yaml_load(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    stack = [(-1, root)]
    for raw in text.splitlines():
        line = _strip_comment(raw).rstrip()
        if not line.strip():
            continue
        if "\t" in line[: len(line) - len(line.lstrip())]:
            raise ValueError("配置缩进不能使用 Tab: %r" % raw)
        indent = len(line) - len(line.lstrip(" "))
        body = line.strip()
        if ":" not in body:
            raise ValueError("无法解析配置行: %r" % raw)
        key, _, rest = body.partition(":")
        key = key.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if rest.strip() == "":
            node: Dict[str, Any] = {}
            parent[key] = node
            stack.append((indent, node))
        else:
            parent[key] = _parse_scalar(rest)
    return root


def load_config(path: str) -> Dict[str, Any]:
    with open(os.path.abspath(path), "r", encoding="utf-8") as fh:
        text = fh.read()
    try:
        import yaml  # type: ignore

        cfg = yaml.safe_load(text)
    except Exception:
        cfg = _mini_yaml_load(text)
    if not isinstance(cfg, dict):
        raise ValueError("配置文件顶层必须是映射: %s" % path)
    return cfg


def config_hash(cfg: Dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def deep_get(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def resolve_warning_radius(cfg: Dict[str, Any]) -> float:
    """预警圈半径：缺省沿用 command_area.radius（向后兼容），必须严格大于防御圈。"""
    radius = float(deep_get(cfg, "command_area.radius", 20.0))
    warning = deep_get(cfg, "command_area.warning_radius", None)
    warning_radius = radius if warning is None else float(warning)
    defend = float(deep_get(cfg, "command_area.defend_radius", 5.0))
    if warning_radius <= defend + 1e-9:
        raise ValueError(
            "command_area.warning_radius(%s) 必须大于 defend_radius(%s)" % (warning_radius, defend)
        )
    if warning is not None:
        # 显式启用预警圈时校验圈层布局：防御单位在防御圈内，敌人从预警圈外进入
        spawn = deep_get(cfg, "scenario.friendly_spawn_radius", None)
        if spawn is not None and float(spawn[1]) >= defend:
            raise ValueError(
                "scenario.friendly_spawn_radius 上限(%s) 必须小于 defend_radius(%s)" % (spawn[1], defend)
            )
        enemy_dist = deep_get(cfg, "scenario.enemy_distance_range", None)
        if enemy_dist is not None and float(enemy_dist[0]) <= warning_radius:
            raise ValueError(
                "scenario.enemy_distance_range 下限(%s) 必须大于 warning_radius(%s)" % (enemy_dist[0], warning_radius)
            )
    return warning_radius
