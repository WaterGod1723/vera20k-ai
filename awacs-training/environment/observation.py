"""观察空间：把战场状态投影为固定槽位的张量（含 mask 与合法动作掩码）。"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from .action import build_action_mask, derive_status
from .config import deep_get
from .units import AreaState, Category, Status, Team, Unit, threat_score


def value_feature_enabled(cfg: Dict) -> bool:
    """观察中是否显式包含单位价值特征。

    value.dynamic=true 时强制开启（否则模型无法按每局动态价值决策）；
    value.observe=true 可在静态价值下单独开启。默认关闭以兼容旧权重维度。
    """
    return bool(deep_get(cfg, "value.observe", False)) or bool(deep_get(cfg, "value.dynamic", False))


def coordination_feature_enabled(cfg: Dict) -> bool:
    """是否启用目标协调/距离观察特征（observation.coordination=true，观察 schema v2）。"""
    return bool(deep_get(cfg, "observation.coordination", False))


def observation_dims(cfg: Dict) -> Dict[str, int]:
    # 只有机动单位进入类型 one-hot；固定建筑（如中心保护对象）由位置/建筑标记/全局血量表达。
    # value.observe/value.dynamic 开启时，每个单位额外追加 1 维归一化价值（value / value.scale）。
    # observation.coordination 开启时：己方追加当前目标槽位归一化（1 维）；
    # 敌方追加重叠目标数（1 维）+ 到最近己方机动单位的归一化距离（1 维）。
    raw_types = deep_get(cfg, "unit_types", {}) or {}
    n_types = sum(
        1
        for item in raw_types.values()
        if str(item.get("category", "MOBILE")).upper() == "MOBILE"
    )
    value_dim = 1 if value_feature_enabled(cfg) else 0
    coord = coordination_feature_enabled(cfg)
    return {
        "max_friendly": int(deep_get(cfg, "action.max_friendly_slots", 12)),
        "max_enemy": int(deep_get(cfg, "action.max_enemy_slots", 12)),
        "n_types": n_types,
        "friendly_dim": 12 + n_types + value_dim + (1 if coord else 0),
        "enemy_dim": 9 + n_types + value_dim + (2 if coord else 0),
        "global_dim": 8,
    }


def _type_onehot(type_names: List[str], unit_type: str) -> List[float]:
    vec = [0.0] * len(type_names)
    if unit_type in type_names:
        vec[type_names.index(unit_type)] = 1.0
    return vec


def select_slots(field):
    cfg = field.cfg
    dims = observation_dims(cfg)
    F, E = dims["max_friendly"], dims["max_enemy"]
    specs = field.specs

    friendly = [
        u
        for u in field.units.values()
        if u.alive and u.team is Team.FRIENDLY and u.category is Category.MOBILE
    ]
    friendly.sort(key=lambda u: u.id)
    if len(friendly) > F:
        raise ValueError(
            "己方单位数 %d 超过 max_friendly_slots=%d，请调整场景或槽位配置" % (len(friendly), F)
        )

    enemy_all = [u for u in field.units.values() if u.alive and u.team is Team.ENEMY and u.targetable]
    enemy_all.sort(key=lambda u: (-(threat_score(u, specs)), u.id))
    enemy_selected = enemy_all[:E]
    enemy_selected.sort(key=lambda u: u.id)

    friendly_slots: List[Optional[Unit]] = list(friendly) + [None] * (F - len(friendly))
    enemy_slots: List[Optional[Unit]] = list(enemy_selected) + [None] * (E - len(enemy_selected))
    return friendly_slots, enemy_slots


def build_observation(field) -> Dict:
    cfg = field.cfg
    dims = observation_dims(cfg)
    F, E = dims["max_friendly"], dims["max_enemy"]
    specs = field.specs
    type_names = sorted(name for name, spec in specs.items() if spec.category is Category.MOBILE)
    ps = float(deep_get(cfg, "simulation.pos_scale", 30.0))
    ss = float(deep_get(cfg, "simulation.speed_scale", 3.0))
    rs = float(deep_get(cfg, "simulation.range_scale", 10.0))
    ds = float(deep_get(cfg, "simulation.damage_scale", 30.0))
    ts = float(deep_get(cfg, "simulation.threat_scale", 5.0))
    use_value = value_feature_enabled(cfg)
    use_coord = coordination_feature_enabled(cfg)
    vs = max(1e-6, float(deep_get(cfg, "value.scale", 50.0)))
    switch_cd = max(1e-6, float(deep_get(cfg, "decision.switch_cooldown", 1.0)))
    max_time = max(1e-6, float(deep_get(cfg, "simulation.max_time", 120.0)))

    friendly_slots, enemy_slots = select_slots(field)
    enemy_slot_pos = {u.id: i for i, u in enumerate(enemy_slots) if u is not None}
    friendly_mobile = [u for u in friendly_slots if u is not None]
    warn_norm = max(1e-6, float(getattr(field, "warning_radius", 1.0)))

    f_feat = np.zeros((F, dims["friendly_dim"]), dtype=np.float32)
    f_mask = np.zeros(F, dtype=bool)
    for i, unit in enumerate(friendly_slots):
        if unit is None:
            continue
        f_mask[i] = True
        status = derive_status(field, unit)
        base = [
            unit.x / ps,
            unit.y / ps,
            unit.hp / unit.max_hp,
            unit.speed / ss,
            unit.attack_range / rs,
            unit.damage / ds,
            unit.attack_cd_remaining / unit.attack_cooldown,
            1.0 if unit.area_state is AreaState.INSIDE else 0.0,
            1.0 if unit.current_target_id is not None else 0.0,
            min(1.0, (field.t - unit.last_switch_time) / switch_cd)
            if unit.last_switch_time is not None
            else 1.0,
            1.0 if status is Status.MOVING else 0.0,
            1.0 if status is Status.ATTACKING else 0.0,
        ]
        feat = base + _type_onehot(type_names, unit.type)
        if use_value:
            feat.append(float(unit.value) / vs)
        if use_coord:
            pos = enemy_slot_pos.get(unit.current_target_id)
            feat.append(float(pos + 1) / float(E + 1) if pos is not None else 0.0)
        f_feat[i] = np.array(feat, dtype=np.float32)

    e_feat = np.zeros((E, dims["enemy_dim"]), dtype=np.float32)
    e_mask = np.zeros(E, dtype=bool)
    for j, unit in enumerate(enemy_slots):
        if unit is None:
            continue
        e_mask[j] = True
        base = [
            unit.x / ps,
            unit.y / ps,
            unit.hp / unit.max_hp,
            unit.speed / ss,
            unit.attack_range / rs,
            unit.damage / ds,
            threat_score(unit, specs) / ts,
            1.0 if unit.category is Category.STRUCTURE else 0.0,
            1.0 if unit.area_state is AreaState.INSIDE else 0.0,
        ]
        feat = base + _type_onehot(type_names, unit.type)
        if use_value:
            feat.append(float(unit.value) / vs)
        if use_coord:
            focus = sum(1 for fu in friendly_mobile if fu.current_target_id == unit.id)
            feat.append(min(1.0, focus / 4.0))
            nearest = 1.0
            if friendly_mobile:
                nearest = min(
                    1.0,
                    min(
                        math.hypot(fu.x - unit.x, fu.y - unit.y) for fu in friendly_mobile
                    )
                    / warn_norm,
                )
            feat.append(float(nearest))
        e_feat[j] = np.array(feat, dtype=np.float32)

    n_friendly_alive = sum(1 for u in friendly_slots if u is not None)
    n_enemy_all = sum(
        1 for u in field.units.values() if u.alive and u.team is Team.ENEMY and u.targetable
    )
    high_threat_threshold = float(deep_get(cfg, "decision.high_threat_event_threshold", 4.0))
    high_threat_present = 1.0 if any(
        u.alive and u.team is Team.ENEMY and threat_score(u, specs) >= high_threat_threshold
        for u in field.units.values()
    ) else 0.0

    g_feat = np.array(
        [
            field.t / max_time,
            field.warning_radius / ps,
            field.defend_radius / ps,
            (field.protected_target.hp / field.protected_target.max_hp)
            if field.protected_target is not None and field.protected_target.max_hp > 0
            else 1.0,
            n_friendly_alive / float(F),
            min(1.0, n_enemy_all / float(E)),
            high_threat_present,
            0.0 if str(deep_get(cfg, "command_area.target_zone", "inside")).lower() == "all" else 1.0,
        ],
        dtype=np.float32,
    )

    action_mask = build_action_mask(field, friendly_slots, enemy_slots, field.t, cfg)

    return {
        "friendly": f_feat,
        "friendly_mask": f_mask,
        "enemy": e_feat,
        "enemy_mask": e_mask,
        "global": g_feat,
        "action_mask": action_mask,
        "friendly_ids": np.array([u.id if u is not None else 0 for u in friendly_slots], dtype=np.int64),
        "enemy_ids": np.array([u.id if u is not None else 0 for u in enemy_slots], dtype=np.int64),
        "schema_version": int(deep_get(cfg, "meta.observation_schema_version", 1)),
    }
