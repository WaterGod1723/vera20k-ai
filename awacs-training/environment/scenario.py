"""随机场景生成：固定场景预设 + 随机配置，支持种子复现。"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from .config import deep_get, resolve_warning_radius
from .units import Team


def _is_mobile_type(item: Dict) -> bool:
    return str(item.get("category", "MOBILE")).upper() == "MOBILE"


def _friendly_available(cfg: Dict) -> List[str]:
    out = []
    for name, item in deep_get(cfg, "unit_types", {}).items():
        if _is_mobile_type(item) and "FRIENDLY" in item.get("allowed_teams", []):
            out.append(name)
    return sorted(out)


def _enemy_available(cfg: Dict) -> List[str]:
    out = []
    for name, item in deep_get(cfg, "unit_types", {}).items():
        if _is_mobile_type(item) and "ENEMY" in item.get("allowed_teams", []):
            out.append(name)
    return sorted(out)


# 各预设的固定编制：(己方兵种列表, 敌方兵种列表)
PRESETS: Dict[str, Dict] = {
    "tank_vs_tank": {
        "mission_type": 0,
        "friendly": ["tank", "tank", "tank"],
        "enemy": ["tank", "tank", "tank"],
    },
    "mixed_aa_vs_air": {
        "mission_type": 1,
        "friendly": ["tank", "tank", "anti_air", "anti_air", "infantry"],
        "enemy": ["aircraft", "aircraft", "tank", "tank"],
    },
    "friendly_advantage": {
        "mission_type": 2,
        "friendly": ["tank", "tank", "anti_air", "infantry", "artillery"],
        "enemy": ["tank", "tank", "infantry"],
    },
    "enemy_advantage": {
        "mission_type": 2,
        "friendly": ["tank", "tank", "anti_air"],
        "enemy": ["tank", "tank", "tank", "tank", "aircraft", "aircraft"],
    },
    "multi_direction": {
        "mission_type": 3,
        "friendly": ["tank", "tank", "anti_air", "infantry", "artillery"],
        "enemy": ["tank", "tank", "infantry", "tank", "infantry"],
        "directions": 3,
    },
    "artillery_priority": {
        "mission_type": 4,
        "friendly": ["tank", "tank", "anti_air", "infantry"],
        "enemy": ["artillery", "artillery", "tank", "tank", "aircraft"],
    },
    "after_losses": {
        "mission_type": 5,
        "friendly": ["tank", "anti_air", "infantry"],
        "enemy": ["tank", "tank", "tank"],
    },
    # 镜像场景：双方兵种与数量完全一致，用于衡量初始位置/攻防优势
    "mirror_tank": {
        "mission_type": 7,
        "friendly": ["tank", "tank", "tank", "tank"],
        "enemy": ["tank", "tank", "tank", "tank"],
    },
    "mirror_mixed": {
        "mission_type": 7,
        "friendly": ["tank", "tank", "infantry", "artillery"],
        "enemy": ["tank", "tank", "infantry", "artillery"],
    },
}


def _scenario_count(cfg: Dict, key: str) -> Optional[int]:
    raw = deep_get(cfg, key, None)
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("scenario.%s 必须是正整数" % key.split(".")[-1])
    try:
        count = int(raw)
    except (TypeError, ValueError):
        raise ValueError("scenario.%s 必须是正整数" % key.split(".")[-1])
    if count <= 0:
        raise ValueError("scenario.%s 必须大于 0" % key.split(".")[-1])
    return count


def _scenario_count_range(cfg: Dict, key: str) -> Optional[tuple]:
    """读取兵力数量随机区间 [min, max]；未配置返回 None。"""
    raw = deep_get(cfg, key, None)
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("scenario.%s 必须是 [min, max]" % key.split(".")[-1])
    if isinstance(raw[0], bool) or isinstance(raw[1], bool):
        raise ValueError("scenario.%s 必须是整数区间" % key.split(".")[-1])
    try:
        lo, hi = int(raw[0]), int(raw[1])
    except (TypeError, ValueError):
        raise ValueError("scenario.%s 必须是整数区间" % key.split(".")[-1])
    if lo <= 0 or hi < lo:
        raise ValueError("scenario.%s 必须满足 0 < min <= max" % key.split(".")[-1])
    return lo, hi


def _resize_force(base: List[str], count: Optional[int], pool: List[str], rng: np.random.Generator) -> List[str]:
    """按指定数量调整预设编制：不足则轮转重复原编制，过多则截断；空编制从兵种池随机补足。"""
    if count is None:
        return list(base)
    if not base:
        return [str(rng.choice(pool)) for _ in range(count)]
    if count <= len(base):
        return list(base[:count])
    return [base[i % len(base)] for i in range(count)]


def _random_force(cfg: Dict, rng: np.random.Generator, team: Team, count: Optional[int] = None) -> List[str]:
    if count is None:
        lo, hi = deep_get(cfg, "scenario.friendly_range", [2, 8]) if team is Team.FRIENDLY else deep_get(cfg, "scenario.enemy_range", [2, 8])
        count = int(rng.integers(int(lo), int(hi) + 1))
    pool = _friendly_available(cfg) if team is Team.FRIENDLY else _enemy_available(cfg)
    return [str(rng.choice(pool)) for _ in range(count)]


def _sample_scales(cfg: Dict, rng: np.random.Generator) -> Dict[str, float]:
    def uniform(key, default):
        lo, hi = deep_get(cfg, key, default)
        return float(rng.uniform(float(lo), float(hi)))

    return {
        "hp_scale": uniform("scenario.hp_scale_range", [1.0, 1.0]),
        "speed_scale": uniform("scenario.speed_scale_range", [1.0, 1.0]),
        "damage_scale": uniform("scenario.damage_scale_range", [1.0, 1.0]),
    }


def _assign_dynamic_values(cfg: Dict, units: List[Dict], rng: np.random.Generator) -> None:
    """动态价值模式：在场景生成末尾为每个单位独立抽取价值倍率。

    倍率区间取自 value.multiplier_range（默认 [0.5, 1.5]），实际价值 = 类型价值 × 倍率；
    同一类型不同单位可有不同价值，不同类型价值区间重叠，迫使策略读取观察中的 value 特征。
    只在 value.dynamic=true 时调用，不改变静态模式的随机数序列。
    """
    if not bool(deep_get(cfg, "value.dynamic", False)):
        return
    raw = deep_get(cfg, "value.multiplier_range", [0.5, 1.5])
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("value.multiplier_range 必须是 [min, max]")
    lo, hi = float(raw[0]), float(raw[1])
    if lo <= 0.0 or hi < lo:
        raise ValueError("value.multiplier_range 必须满足 0 < min <= max")
    # 可选 value.mobile_range=[a,b]：机动单位的价值直接从 [a,b] 均匀抽取，与类型解耦，
    # 迫使策略必须读取观察中的价值特征（否则同类型高/低价值单位无法区分）。
    # 固定目标仍按 multiplier_range 围绕类型基础价值抖动。
    mobile_raw = deep_get(cfg, "value.mobile_range", None)
    mobile_range = None
    if mobile_raw is not None:
        if not isinstance(mobile_raw, (list, tuple)) or len(mobile_raw) != 2:
            raise ValueError("value.mobile_range 必须是 [min, max]")
        ml, mh = float(mobile_raw[0]), float(mobile_raw[1])
        if ml <= 0.0 or mh < ml:
            raise ValueError("value.mobile_range 必须满足 0 < min <= max")
        mobile_range = (ml, mh)
    type_cfg = deep_get(cfg, "unit_types", {}) or {}
    for unit in units:
        spec = type_cfg.get(unit["type"], {}) or {}
        base = float(spec.get("value", spec.get("threat", 0.0)))
        is_mobile = str(spec.get("category", "MOBILE")).upper() == "MOBILE"
        if mobile_range is not None and is_mobile:
            unit["value"] = float(rng.uniform(mobile_range[0], mobile_range[1]))
            unit["value_multiplier"] = unit["value"] / base if base > 0.0 else 0.0
        else:
            multiplier = float(rng.uniform(lo, hi))
            unit["value"] = base * multiplier
            unit["value_multiplier"] = multiplier


def generate_scenario(cfg: Dict, seed: int, name: str = None) -> Dict:
    """生成一个场景。name 为 None 时按配置随机挑一个预设。"""
    rng = np.random.default_rng(int(seed))
    names = list(deep_get(cfg, "scenario.names", list(PRESETS.keys())))
    if name is None:
        name = str(rng.choice(names))
    friendly_range_cfg = _scenario_count_range(cfg, "scenario.friendly_count_range")
    enemy_range_cfg = _scenario_count_range(cfg, "scenario.enemy_count_range")
    if friendly_range_cfg is not None:
        friendly_override = int(rng.integers(friendly_range_cfg[0], friendly_range_cfg[1] + 1))
    else:
        friendly_override = _scenario_count(cfg, "scenario.friendly_count")
    if enemy_range_cfg is not None:
        enemy_override = int(rng.integers(enemy_range_cfg[0], enemy_range_cfg[1] + 1))
    else:
        enemy_override = _scenario_count(cfg, "scenario.enemy_count")
    if name == "random":
        preset = {
            "mission_type": 6,
            "friendly": _random_force(cfg, rng, Team.FRIENDLY, friendly_override),
            "enemy": _random_force(cfg, rng, Team.ENEMY, enemy_override),
        }
    elif name in PRESETS:
        preset = dict(PRESETS[name])
        preset["friendly"] = _resize_force(
            list(preset["friendly"]), friendly_override, _friendly_available(cfg), rng
        )
        preset["enemy"] = _resize_force(
            list(preset["enemy"]), enemy_override, _enemy_available(cfg), rng
        )
    else:
        raise ValueError("未知场景: %s" % name)

    max_friendly = int(deep_get(cfg, "action.max_friendly_slots", 12))
    max_enemy = int(deep_get(cfg, "action.max_enemy_slots", 12))
    if len(preset["friendly"]) > max_friendly:
        raise ValueError(
            "己方单位数 %d 超过 max_friendly_slots=%d" % (len(preset["friendly"]), max_friendly)
        )
    if len(preset["enemy"]) > max_enemy:
        raise ValueError(
            "敌方单位数 %d 超过 max_enemy_slots=%d" % (len(preset["enemy"]), max_enemy)
        )

    center_x = float(deep_get(cfg, "command_area.center_x", 0.0))
    center_y = float(deep_get(cfg, "command_area.center_y", 0.0))
    friendly_spawn = deep_get(cfg, "scenario.friendly_spawn_radius", [6.0, 15.0])
    enemy_dist = deep_get(cfg, "scenario.enemy_distance_range", [22.0, 28.0])
    enemy_spawn_mode = str(deep_get(cfg, "scenario.enemy_spawn_mode", "random")).lower()
    if enemy_spawn_mode not in ("random", "fixed"):
        raise ValueError("scenario.enemy_spawn_mode 必须是 random 或 fixed: %s" % enemy_spawn_mode)
    fixed_angle_deg = float(deep_get(cfg, "scenario.enemy_spawn_angle_deg", 0.0))
    fixed_arc_deg = float(deep_get(cfg, "scenario.enemy_spawn_arc_deg", 60.0))
    fixed_dist = deep_get(cfg, "scenario.enemy_spawn_distance", None)
    if fixed_dist is None:
        fixed_dist = 0.5 * (float(enemy_dist[0]) + float(enemy_dist[1]))
    fixed_dist = float(fixed_dist)
    n_enemy = len(preset["enemy"])

    units = []
    for unit_type in preset["friendly"]:
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        radius = float(rng.uniform(float(friendly_spawn[0]), float(friendly_spawn[1])))
        units.append(
            {
                "team": Team.FRIENDLY,
                "type": unit_type,
                "x": center_x + radius * math.cos(angle),
                "y": center_y + radius * math.sin(angle),
                **_sample_scales(cfg, rng),
            }
        )

    directions = int(preset.get("directions", 0))
    base_angles = []
    if enemy_spawn_mode == "random" and directions > 0:
        offset = float(rng.uniform(0.0, 2.0 * math.pi))
        base_angles = [offset + 2.0 * math.pi * i / directions for i in range(directions)]
    for idx, unit_type in enumerate(preset["enemy"]):
        if enemy_spawn_mode == "fixed":
            # 固定从一侧弧线出生：所有攻击单位初始都在同一侧，
            # 不再默认分散在 360°，包围/分兵由策略自行学习。
            if n_enemy > 1:
                angle_deg = fixed_angle_deg + (idx - 0.5 * (n_enemy - 1)) * (
                    fixed_arc_deg / float(n_enemy - 1)
                )
            else:
                angle_deg = fixed_angle_deg
            angle = math.radians(angle_deg)
            dist = fixed_dist
        elif base_angles:
            angle = base_angles[idx % len(base_angles)] + float(rng.normal(0.0, 0.15))
            dist = float(rng.uniform(float(enemy_dist[0]), float(enemy_dist[1])))
        else:
            angle = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(rng.uniform(float(enemy_dist[0]), float(enemy_dist[1])))
        units.append(
            {
                "team": Team.ENEMY,
                "type": unit_type,
                "x": center_x + dist * math.cos(angle),
                "y": center_y + dist * math.sin(angle),
                **_sample_scales(cfg, rng),
            }
        )

    protected_type = str(deep_get(cfg, "command_area.protected_target_type", "") or "")
    if protected_type:
        unit_types_cfg = deep_get(cfg, "unit_types", {}) or {}
        if protected_type not in unit_types_cfg:
            raise ValueError("command_area.protected_target_type 未在 unit_types 中定义: %s" % protected_type)
        spec = unit_types_cfg[protected_type]
        base_hp = float(spec.get("max_hp", 100.0))
        target_hp = float(deep_get(cfg, "command_area.defend_target_hp", base_hp))
        if target_hp <= 0:
            raise ValueError("command_area.defend_target_hp 必须大于 0")
        units.append(
            {
                "team": Team.FRIENDLY,
                "type": protected_type,
                "x": center_x,
                "y": center_y,
                "hp_scale": target_hp / base_hp,
                "speed_scale": 1.0,
                "damage_scale": 1.0,
            }
        )

    # 预警圈内的次级被保护固定目标：数量随机，不影响胜负，被击毁只触发保护奖惩
    secondary_type = str(deep_get(cfg, "command_area.secondary_target_type", "") or "")
    if secondary_type:
        unit_types_cfg = deep_get(cfg, "unit_types", {}) or {}
        if secondary_type not in unit_types_cfg:
            raise ValueError(
                "command_area.secondary_target_type 未在 unit_types 中定义: %s" % secondary_type
            )
        spec = unit_types_cfg[secondary_type]
        if str(spec.get("category", "MOBILE")).upper() != "STRUCTURE":
            raise ValueError("command_area.secondary_target_type 必须是 STRUCTURE 类型")
        count_range = deep_get(cfg, "command_area.secondary_target_count_range", [0, 0])
        if not isinstance(count_range, (list, tuple)) or len(count_range) != 2:
            raise ValueError("command_area.secondary_target_count_range 必须是 [min, max]")
        lo, hi = int(count_range[0]), int(count_range[1])
        if lo < 0 or hi < lo:
            raise ValueError("command_area.secondary_target_count_range 必须满足 0 <= min <= max")
        if hi > 0:
            warning_radius = resolve_warning_radius(cfg)
            defend_radius = float(deep_get(cfg, "command_area.defend_radius", 5.0))
            radius_range = deep_get(
                cfg,
                "command_area.secondary_target_radius_range",
                [min(defend_radius, warning_radius), max(0.0, warning_radius - 1.0)],
            )
            if not isinstance(radius_range, (list, tuple)) or len(radius_range) != 2:
                raise ValueError("command_area.secondary_target_radius_range 必须是 [min, max]")
            rmin, rmax = float(radius_range[0]), float(radius_range[1])
            if rmin < 0.0 or rmax < rmin or rmax > warning_radius + 1e-9:
                raise ValueError(
                    "command_area.secondary_target_radius_range 必须位于预警圈内且满足 0 <= min <= max"
                )
            base_hp = float(spec.get("max_hp", 100.0))
            target_hp = float(deep_get(cfg, "command_area.secondary_target_hp", base_hp))
            if target_hp <= 0:
                raise ValueError("command_area.secondary_target_hp 必须大于 0")
            count = int(rng.integers(lo, hi + 1))
            occupied = [(center_x, center_y)] + [(u["x"], u["y"]) for u in units if u["team"] is Team.FRIENDLY]
            min_gap = float(deep_get(cfg, "command_area.secondary_target_min_gap", 2.0))
            for _ in range(count):
                x = y = 0.0
                for _attempt in range(100):
                    angle = float(rng.uniform(0.0, 2.0 * math.pi))
                    radius = float(rng.uniform(rmin, rmax))
                    x = center_x + radius * math.cos(angle)
                    y = center_y + radius * math.sin(angle)
                    if all((x - ox) ** 2 + (y - oy) ** 2 >= min_gap ** 2 for ox, oy in occupied):
                        break
                occupied.append((x, y))
                units.append(
                    {
                        "team": Team.FRIENDLY,
                        "type": secondary_type,
                        "x": x,
                        "y": y,
                        "hp_scale": target_hp / base_hp,
                        "speed_scale": 1.0,
                        "damage_scale": 1.0,
                    }
                )

    _assign_dynamic_values(cfg, units, rng)

    return {
        "name": name,
        "mission_type": int(preset.get("mission_type", 0)),
        "units": units,
    }
