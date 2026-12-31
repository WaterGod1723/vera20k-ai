"""简化直线移动模型：所有单位基于 tick 开始时的位置快照同时移动。

行为约定：
- 有目标且在射程外：向目标直线前进，停在射程边缘；
- 有目标且已在射程内：默认停稳射击；`fire_on_move` 己方单位若在防御圈外则边打边退回防御圈，
  `fire_on_move` 敌方单位若在防御圈外则边打边向中心推进（攻击方不会进入射程后就地站桩）；
- 无目标：敌方按 `enemy_advance` 向中心推进；己方按 `friendly_return_to_defend` 回防御圈待命。
- 方向命令（`unit.move_direction`）：优先于上述所有行为，沿指定方向单位向量直线前进；若前方
  `direction_block_distance` 内、横向偏差不超过 `direction_block_half_width` 存在任意存活单位
  （敌我均算，不含自身），则本 tick 停止前进。
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Set, Tuple

from .units import Category, Team, Unit


def _step_toward(unit: Unit, tx: float, ty: float, stop_distance: float, dt: float) -> Tuple[float, float]:
    dx, dy = tx - unit.x, ty - unit.y
    dist = math.hypot(dx, dy)
    if dist <= 1e-9:
        return unit.x, unit.y
    max_step = unit.speed * dt
    allowed = max(0.0, dist - stop_distance)
    step = min(max_step, allowed)
    if step <= 1e-9:
        return unit.x, unit.y
    return unit.x + dx / dist * step, unit.y + dy / dist * step


def _direction_blocked(
    unit: Unit,
    units: Dict[int, Unit],
    dirx: float,
    diry: float,
    block_distance: float,
    block_half_width: float,
) -> bool:
    """前方走廊内是否存在任意存活单位（敌我均算，不含自身）。"""
    for other in units.values():
        if other.id == unit.id or not other.alive:
            continue
        dx, dy = other.x - unit.x, other.y - unit.y
        forward = dx * dirx + dy * diry
        lateral = abs(-dx * diry + dy * dirx)
        if forward >= -1e-9 and forward <= block_distance + 1e-9 and lateral <= block_half_width + 1e-9:
            return True
    return False


def step_movement(
    units: Dict[int, Unit],
    dt: float,
    enemy_advance: bool,
    center: Tuple[float, float],
    bounds: Tuple[float, float, float, float],
    defend_radius: Optional[float] = None,
    friendly_return_to_defend: bool = False,
    directions: Tuple[Tuple[float, float], ...] = (),
    direction_block_distance: float = 0.0,
    direction_block_half_width: float = 0.0,
) -> Set[int]:
    """更新所有存活单位位置与 move_target_* 字段，返回本 tick 实际移动过的单位 id 集合。"""
    min_x, max_x, min_y, max_y = bounds
    updates = {}
    for uid in sorted(units):
        unit = units[uid]
        if not unit.alive or unit.category is not Category.MOBILE or unit.speed <= 0:
            unit.move_target_x = None
            unit.move_target_y = None
            continue

        dist_center = math.hypot(unit.x - center[0], unit.y - center[1])
        outside_defend = defend_radius is not None and dist_center > defend_radius + 1e-9

        # 方向命令优先级最高：沿指定方向直线前进，前方走廊有单位则停止前进
        if unit.move_direction is not None and 0 <= unit.move_direction < len(directions):
            dirx, diry = directions[unit.move_direction]
            blocked = direction_block_distance > 0.0 and _direction_blocked(
                unit, units, dirx, diry, direction_block_distance, direction_block_half_width
            )
            if blocked:
                unit.move_target_x = None
                unit.move_target_y = None
                continue
            step = unit.speed * dt
            nx, ny = unit.x + dirx * step, unit.y + diry * step
            unit.move_target_x = nx
            unit.move_target_y = ny
            updates[uid] = (nx, ny)
            continue

        target = units.get(unit.current_target_id) if unit.current_target_id is not None else None
        if target is not None and target.alive:
            dist = math.hypot(target.x - unit.x, target.y - unit.y)
            if dist <= unit.attack_range + 1e-9:
                if unit.fire_on_move and unit.team is Team.FRIENDLY and outside_defend:
                    # 边打边退回防御圈
                    nx, ny = _step_toward(unit, center[0], center[1], defend_radius, dt)
                    unit.move_target_x = center[0]
                    unit.move_target_y = center[1]
                    updates[uid] = (nx, ny)
                elif unit.fire_on_move and unit.team is Team.ENEMY and outside_defend:
                    # 攻击方边打边向中心推进，直到进入防御圈触发突破
                    nx, ny = _step_toward(unit, center[0], center[1], 0.0, dt)
                    unit.move_target_x = center[0]
                    unit.move_target_y = center[1]
                    updates[uid] = (nx, ny)
                else:
                    unit.move_target_x = None
                    unit.move_target_y = None
                continue
            nx, ny = _step_toward(unit, target.x, target.y, unit.attack_range, dt)
            unit.move_target_x = target.x
            unit.move_target_y = target.y
            updates[uid] = (nx, ny)
        elif unit.team is Team.ENEMY and enemy_advance:
            nx, ny = _step_toward(unit, center[0], center[1], 0.0, dt)
            unit.move_target_x = center[0]
            unit.move_target_y = center[1]
            updates[uid] = (nx, ny)
        elif unit.team is Team.FRIENDLY and friendly_return_to_defend and outside_defend:
            # 无目标时回防到防御圈内待命
            nx, ny = _step_toward(unit, center[0], center[1], defend_radius, dt)
            unit.move_target_x = center[0]
            unit.move_target_y = center[1]
            updates[uid] = (nx, ny)
        else:
            unit.move_target_x = None
            unit.move_target_y = None

    moved: Set[int] = set()
    for uid, (nx, ny) in updates.items():
        unit = units[uid]
        old_x, old_y = unit.x, unit.y
        unit.x = min(max(nx, min_x), max_x)
        unit.y = min(max(ny, min_y), max_y)
        if abs(unit.x - old_x) > 1e-12 or abs(unit.y - old_y) > 1e-12:
            moved.add(uid)
    return moved
