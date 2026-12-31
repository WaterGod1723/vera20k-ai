"""动作空间：目标分配/方向移动命令的合法性判定、掩码构建与解码。"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from .config import deep_get
from .units import Category, Status, Team, Unit, UnitTypeSpec, threat_score


def move_directions(cfg: Dict) -> List[Tuple[float, float]]:
    """配置中的移动方向单位向量列表；为空表示不启用方向动作。角度为度，0=+x，逆时针为正。"""
    raw = deep_get(cfg, "action.move_directions_deg", []) or []
    out = []
    for deg in raw:
        rad = math.radians(float(deg))
        out.append((math.cos(rad), math.sin(rad)))
    return out


def n_direction_actions(cfg: Dict) -> int:
    return len(move_directions(cfg))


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
    """构建 (F, E+1+D) 的合法动作掩码：列 0=不分配，1..E=攻击目标，E+1..E+D=移动方向。"""
    import numpy as np

    rows = len(friendly_slots)
    n_dir = n_direction_actions(cfg)
    cols = len(enemy_slots) + 1 + n_dir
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
        if n_dir:
            mask[i, len(enemy_slots) + 1 :] = True
    return mask


def decode_action_commands(action: Sequence[int], friendly_slots: Sequence[Optional[Unit]], enemy_slots: Sequence[Optional[Unit]], n_directions: int = 0):
    """把策略动作解码为 (目标命令, 方向命令)。

    动作列：0=不分配/清除，1..E=攻击目标，E+1..E+D=移动方向（清除攻击目标）。
    """
    target_commands: List[Tuple[int, Optional[int]]] = []
    direction_commands: List[Tuple[int, Optional[int]]] = []
    n_targets = len(enemy_slots)
    for i, attacker in enumerate(friendly_slots):
        if attacker is None:
            continue
        idx = int(action[i]) if i < len(action) else 0
        if 0 < idx <= n_targets:
            target = enemy_slots[idx - 1]
            target_commands.append((attacker.id, target.id if target is not None else None))
            direction_commands.append((attacker.id, None))
        elif n_directions > 0 and n_targets < idx <= n_targets + n_directions:
            target_commands.append((attacker.id, None))
            direction_commands.append((attacker.id, idx - n_targets - 1))
        else:
            target_commands.append((attacker.id, None))
            direction_commands.append((attacker.id, None))
    return target_commands, direction_commands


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
        candidates = [
            enemy
            for enemy in opponents
            if enemy.targetable
            and enemy.domain in unit.attackable_domains
            and target_in_zone(field, enemy, field.cfg)
        ]
        # 脚本攻击方优先攻击机动防守单位，全部机动单位被消灭后才攻击中心保护对象
        mobile = [enemy for enemy in candidates if enemy.category is Category.MOBILE]
        if mobile:
            candidates = mobile
        best = None
        best_dist = float("inf")
        for enemy in candidates:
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
    if unit.move_direction is not None and unit.speed > 0:
        return Status.MOVING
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
