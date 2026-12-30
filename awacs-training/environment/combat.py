"""战斗规则：距离判定、攻击资格、开火收集与伤害结算。"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from .units import DeadCause, Unit


def distance(a: Unit, b: Unit) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def can_attack(attacker: Unit, target: Unit) -> bool:
    """攻击资格：存活、敌对、可被选择、目标域在攻击者能力范围内。"""
    if not attacker.alive or not target.alive:
        return False
    if attacker.team is target.team:
        return False
    if not target.targetable:
        return False
    return target.domain in attacker.attackable_domains


def in_range(attacker: Unit, target: Unit) -> bool:
    return distance(attacker, target) <= attacker.attack_range + 1e-9


def collect_shots(units: Dict[int, Unit], moved_ids=None) -> List[Tuple[Unit, Unit, float]]:
    """收集本 tick 可开火单位（冷却为 0 且目标在射程内），并重置其冷却。

    非 `fire_on_move` 单位本 tick 移动过则不能开火（需要停稳射击）。
    """
    moved_ids = moved_ids or set()
    shots: List[Tuple[Unit, Unit, float]] = []
    for uid in sorted(units):
        attacker = units[uid]
        if not attacker.alive or attacker.current_target_id is None:
            continue
        if uid in moved_ids and not attacker.fire_on_move:
            continue
        if attacker.attack_cd_remaining > 1e-9:
            continue
        target = units.get(attacker.current_target_id)
        if target is None or not can_attack(attacker, target):
            continue
        if not in_range(attacker, target):
            continue
        shots.append((attacker, target, attacker.damage))
        attacker.attack_cd_remaining = attacker.attack_cooldown
    return shots


def apply_shots(units: Dict[int, Unit], shots: List[Tuple[Unit, Unit, float]], t: float) -> List[Dict]:
    """同时结算伤害：所有伤害基于开火前快照，同一目标按攻击者 id 顺序结算。

    溢出伤害不计入 damage_dealt；最后一击者记为击杀者；同 tick 允许互杀。
    """
    by_target: Dict[int, List[Tuple[Unit, float]]] = {}
    for attacker, target, dmg in shots:
        by_target.setdefault(target.id, []).append((attacker, dmg))

    death_events: List[Dict] = []
    for target_id in sorted(by_target):
        target = units[target_id]
        # 同一 tick 内所有命中均有效，即使目标在结算前 hp 已归零
        for attacker, dmg in sorted(by_target[target_id], key=lambda item: item[0].id):
            if dmg <= 0:
                continue
            before = target.hp
            after = max(0.0, before - dmg)
            dealt = before - after
            target.hp = after
            attacker.damage_dealt += dealt
            if before > 0 and after <= 0:
                attacker.kills += 1
                target.death_time = t
                target.dead_cause = DeadCause.DAMAGE
                target.killed_by_id = attacker.id
                death_events.append({"target": target, "killed_by": attacker})
    return death_events
