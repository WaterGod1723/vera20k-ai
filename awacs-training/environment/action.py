"""动作空间：目标分配命令的合法性判定、掩码构建与解码。"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .config import deep_get
from .units import Category, Status, Team, Unit, UnitTypeSpec, threat_score


def target_in_zone(field, target: Unit, cfg: Optional[Dict] = None) -> bool:
    """目标位置是否落在可分配范围内（半径在 Battlefield 初始化时缓存：inside/buffer/all）。"""
    dx = target.x - field.center[0]
    dy = target.y - field.center[1]
    return dx * dx + dy * dy <= field.target_radius * field.target_radius + 1e-9


def target_legal(field, attacker: Unit, target: Optional[Unit], t: float, cfg: Dict, check_switch: bool = True) -> Tuple[bool, str]:
    """检查 attacker 能否把 target 作为当前攻击目标。返回 (是否合法, 原因)。"""
    if not attacker.alive:
        return False, "attacker_dead"
    if attacker.category is not Category.MOBILE:
        return False, "attacker_not_mobile"
    if target is None:
        return True, "ok"
    if not target.alive:
        return False, "target_dead"
    if target.team is attacker.team:
        return False, "target_not_enemy"
    if not target.targetable:
        return False, "target_not_targetable"
    if target.domain not in attacker.attackable_domains:
        return False, "target_domain_not_attackable"
    if not target_in_zone(field, target, cfg):
        return False, "target_outside_area"

    if check_switch and attacker.assigned_target_id is not None and attacker.assigned_target_id != target.id:
        cooldown = float(deep_get(cfg, "decision.switch_cooldown", 0.0))
        last = attacker.last_switch_time
        if cooldown > 0 and last is not None and (t - last) < cooldown - 1e-9:
            # 例外：当前目标已不合法，或新目标威胁显著更高
            current = field.units.get(attacker.assigned_target_id)
            current_ok = False
            if current is not None:
                current_ok, _ = target_legal(field, attacker, current, t, cfg, check_switch=False)
            if current_ok:
                upgrade = float(deep_get(cfg, "decision.upgrade_threshold", 1.5))
                specs = field.specs
                new_threat = threat_score(target, specs)
                cur_threat = threat_score(current, specs) if current is not None else 0.0
                if new_threat >= cur_threat * upgrade:
                    return True, "ok"
                return False, "switch_cooldown"
    return True, "ok"


def build_action_mask(field, friendly_slots: Sequence[Optional[Unit]], enemy_slots: Sequence[Optional[Unit]], t: float, cfg: Dict):
    """构建 (F, E+1) 的合法动作掩码，列 0 表示"不分配目标"。"""
    import numpy as np

    rows = len(friendly_slots)
    cols = len(enemy_slots) + 1
    mask = np.zeros((rows, cols), dtype=bool)
    for i, attacker in enumerate(friendly_slots):
        if attacker is None:
            continue
        mask[i, 0] = True
        for j, target in enumerate(enemy_slots, start=1):
            if target is None:
                continue
            ok, _ = target_legal(field, attacker, target, t, cfg)
            mask[i, j] = ok
    return mask


def decode_action(action: Sequence[int], friendly_slots: Sequence[Optional[Unit]], enemy_slots: Sequence[Optional[Unit]]):
    """将每个己方槽位的目标索引（0=不分配，j+1=第 j 个敌方槽位）解码为命令列表。"""
    commands: List[Tuple[int, Optional[int]]] = []
    for i, attacker in enumerate(friendly_slots):
        if attacker is None:
            continue
        idx = int(action[i]) if i < len(action) else 0
        if idx <= 0 or idx > len(enemy_slots):
            commands.append((attacker.id, None))
            continue
        target = enemy_slots[idx - 1]
        commands.append((attacker.id, target.id if target is not None else None))
    return commands


def scripted_commands_for_team(field, team: Team) -> List[Tuple[int, Optional[int]]]:
    """脚本策略：每个存活进攻单位攻击最近的合法敌方单位；无目标则为空。"""
    commands: List[Tuple[int, Optional[int]]] = []
    opponents = [u for u in field.units.values() if u.alive and u.team is not team]
    for uid in sorted(field.units):
        unit = field.units[uid]
        if not unit.alive or unit.team is not team or not unit.is_attacker:
            continue
        best = None
        best_dist = float("inf")
        for enemy in opponents:
            if not enemy.targetable:
                continue
            if enemy.domain not in unit.attackable_domains:
                continue
            if not target_in_zone(field, enemy, field.cfg):
                continue
            d = unit.distance_to(enemy.x, enemy.y)
            if d < best_dist - 1e-12 or (abs(d - best_dist) <= 1e-12 and (best is None or enemy.id < best.id)):
                best_dist = d
                best = enemy
        commands.append((unit.id, best.id if best is not None else None))
    return commands


def scripted_enemy_commands(field) -> List[Tuple[int, Optional[int]]]:
    """脚本敌人策略：每个敌方进攻单位攻击最近的合法己方单位；无目标则自动推进。"""
    return scripted_commands_for_team(field, Team.ENEMY)


def derive_status(field, unit: Unit) -> Status:
    if not unit.alive:
        return Status.DEAD
    if unit.current_target_id is None:
        if unit.team is Team.ENEMY and field.enemy_advance:
            return Status.MOVING
        return Status.IDLE
    target = field.units.get(unit.current_target_id)
    if target is None or not target.alive:
        return Status.IDLE
    if unit.distance_to(target.x, target.y) > unit.attack_range + 1e-9:
        return Status.MOVING if unit.speed > 0 else Status.IDLE
    return Status.ATTACKING
