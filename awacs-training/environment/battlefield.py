"""战场：单位容器、命令应用、时间推进与事件产生。"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .action import derive_status, move_directions, target_legal
from .combat import apply_shots, can_attack, collect_shots
from .config import deep_get, resolve_warning_radius
from .movement import step_movement
from .units import (
    AreaState,
    Category,
    Domain,
    Status,
    Team,
    Unit,
    UnitTypeSpec,
    parse_unit_types,
    threat_score,
)


class Battlefield:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.specs: Dict[str, UnitTypeSpec] = parse_unit_types(cfg)
        self.units: Dict[int, Unit] = {}
        self.t = 0.0
        self.enemy_advance = bool(deep_get(cfg, "simulation.enemy_advance", True))
        self.center = (
            float(deep_get(cfg, "command_area.center_x", 0.0)),
            float(deep_get(cfg, "command_area.center_y", 0.0)),
        )
        self.radius = float(deep_get(cfg, "command_area.radius", 20.0))
        self.defend_radius = float(deep_get(cfg, "command_area.defend_radius", 5.0))
        self.protected_target_type = str(deep_get(cfg, "command_area.protected_target_type", "") or "")
        self.defend_target_hp = float(deep_get(cfg, "command_area.defend_target_hp", 100.0))
        self.breakthrough_ends_episode = bool(deep_get(cfg, "command_area.breakthrough_ends_episode", False))
        self.attacker_wins_on_defender_wipe = bool(
            deep_get(cfg, "command_area.attacker_wins_on_defender_wipe", False)
        )
        self.timeout_defender_win = bool(deep_get(cfg, "command_area.timeout_defender_win", True))
        if self.protected_target_type:
            if self.protected_target_type not in self.specs:
                raise ValueError(
                    "command_area.protected_target_type 未在 unit_types 中定义: %s" % self.protected_target_type
                )
            if self.defend_target_hp <= 0:
                raise ValueError("command_area.defend_target_hp 必须大于 0")
        # 预警圈：敌人进入即被发现/可分配目标，必须始终大于防御圈
        self.warning_radius = resolve_warning_radius(cfg)
        zone = str(deep_get(cfg, "command_area.target_zone", "inside")).lower()
        if zone == "all":
            self.target_radius = float("inf")
        elif zone == "buffer":
            self.target_radius = self.warning_radius + float(deep_get(cfg, "command_area.target_buffer", 8.0))
        elif zone == "inside":
            self.target_radius = self.warning_radius
        else:
            raise ValueError("未知 command_area.target_zone: %s" % zone)
        self.high_threat_threshold = float(
            deep_get(cfg, "decision.high_threat_event_threshold", 4.0)
        )
        self.bounds = (
            float(deep_get(cfg, "battlefield.min_x", -30.0)),
            float(deep_get(cfg, "battlefield.max_x", 30.0)),
            float(deep_get(cfg, "battlefield.min_y", -30.0)),
            float(deep_get(cfg, "battlefield.max_y", 30.0)),
        )
        self._next_id = {
            Team.FRIENDLY: int(deep_get(cfg, "id_ranges.friendly_start", 1)),
            Team.ENEMY: int(deep_get(cfg, "id_ranges.enemy_start", 100001)),
        }
        self.move_directions = tuple(move_directions(cfg))
        self.direction_block_distance = float(deep_get(cfg, "action.direction_block_distance", 3.0))
        self.direction_block_half_width = float(deep_get(cfg, "action.direction_block_half_width", 1.0))

    # ---------- 单位管理 ----------
    def create_unit(
        self,
        team: Team,
        type_name: str,
        x: float,
        y: float,
        hp_scale: float = 1.0,
        speed_scale: float = 1.0,
        damage_scale: float = 1.0,
        targetable: bool = True,
        value: Optional[float] = None,
    ) -> Unit:
        if type_name not in self.specs:
            raise ValueError("未知单位类型: %s" % type_name)
        spec = self.specs[type_name]
        if team not in spec.allowed_teams:
            raise ValueError("单位类型 %s 不允许生成在阵营 %s" % (type_name, team.value))
        uid = self._next_id[team]
        self._next_id[team] += 1
        max_hp = spec.max_hp * hp_scale
        unit = Unit(
            id=uid,
            team=team,
            type=type_name,
            domain=spec.domain,
            category=spec.category,
            targetable=targetable,
            radius=spec.radius,
            x=float(x),
            y=float(y),
            speed=spec.speed * speed_scale if spec.category is Category.MOBILE else 0.0,
            max_hp=max_hp,
            hp=max_hp,
            attack_range=spec.attack_range,
            damage=spec.damage * damage_scale,
            attack_cooldown=spec.attack_cooldown,
            attackable_domains=spec.attackable_domains,
            fire_on_move=spec.fire_on_move,
            spawn_time=self.t,
            value=float(spec.value if value is None else value),
        )
        unit.area_state = AreaState.INSIDE if self.area_contains(unit.x, unit.y) else AreaState.OUTSIDE
        if unit.area_state is AreaState.INSIDE:
            unit.inside_area_since = self.t
        self.units[uid] = unit
        return unit

    @property
    def protected_target(self) -> Optional[Unit]:
        """中心保护对象（按配置类型查找，死亡后仍返回原单位）。"""
        if not self.protected_target_type:
            return None
        for unit in self.units.values():
            if unit.type == self.protected_target_type:
                return unit
        return None

    def alive_units(self, team: Optional[Team] = None) -> List[Unit]:
        return [
            self.units[uid]
            for uid in sorted(self.units)
            if self.units[uid].alive and (team is None or self.units[uid].team is team)
        ]

    def area_contains(self, x: float, y: float) -> bool:
        return ((x - self.center[0]) ** 2 + (y - self.center[1]) ** 2) ** 0.5 <= self.warning_radius + 1e-9

    def in_defend_zone(self, unit: Unit) -> bool:
        return unit.distance_to(self.center[0], self.center[1]) <= self.defend_radius + 1e-9

    def derive_status(self, unit: Unit) -> Status:
        return derive_status(self, unit)

    # ---------- 命令 ----------
    def apply_commands(self, commands: Sequence[Tuple[int, Optional[int]]]) -> List[Dict]:
        events: List[Dict] = []
        for attacker_id, target_id in commands:
            attacker = self.units.get(attacker_id)
            if attacker is None or not attacker.alive:
                events.append(
                    {"type": "command_rejected", "attacker_id": attacker_id, "target_id": target_id, "reason": "attacker_missing"}
                )
                continue
            target = self.units.get(target_id) if target_id is not None else None
            if target_id is not None and target is None:
                events.append(
                    {"type": "command_rejected", "attacker_id": attacker_id, "target_id": target_id, "reason": "target_missing"}
                )
                continue
            ok, reason = target_legal(self, attacker, target, self.t, self.cfg)
            if not ok:
                events.append(
                    {"type": "command_rejected", "attacker_id": attacker_id, "target_id": target_id, "reason": reason}
                )
                continue
            prev = attacker.assigned_target_id
            switched = prev is not None and target_id is not None and prev != target_id
            cleared = prev is not None and target_id is None
            changed = prev != target_id
            if switched:
                attacker.target_switch_count += 1
            if changed:
                attacker.last_switch_time = self.t
            attacker.assigned_target_id = target_id
            attacker.current_target_id = target_id
            attacker.assigned_at = self.t
            attacker.move_direction = None
            events.append(
                {
                    "type": "command_accepted",
                    "attacker_id": attacker_id,
                    "target_id": target_id,
                    "switched": switched,
                    "cleared": cleared,
                }
            )
        return events

    def apply_direction_commands(self, commands: Sequence[Tuple[int, Optional[int]]]) -> List[Dict]:
        """应用方向移动命令：direction=None 清除方向；设置方向会清除攻击目标（命令互斥）。"""
        events: List[Dict] = []
        for attacker_id, direction in commands:
            attacker = self.units.get(attacker_id)
            if attacker is None or not attacker.alive:
                events.append({"type": "command_rejected", "attacker_id": attacker_id, "reason": "attacker_missing"})
                continue
            if attacker.category is not Category.MOBILE:
                events.append({"type": "command_rejected", "attacker_id": attacker_id, "reason": "attacker_not_mobile"})
                continue
            if direction is not None and not (0 <= direction < len(self.move_directions)):
                events.append({"type": "command_rejected", "attacker_id": attacker_id, "reason": "invalid_direction"})
                continue
            if direction is not None and attacker.current_target_id is not None:
                attacker.assigned_target_id = None
                attacker.current_target_id = None
                attacker.last_switch_time = self.t
            attacker.move_direction = direction
            events.append(
                {"type": "direction_accepted", "attacker_id": attacker_id, "direction": direction}
            )
        return events

    # ---------- 时间推进 ----------
    def tick(self, dt: float) -> List[Dict]:
        events: List[Dict] = []
        self.t += dt
        units = self.units

        # 1) 冷却推进
        for uid in sorted(units):
            unit = units[uid]
            if unit.alive:
                unit.attack_cd_remaining = max(0.0, unit.attack_cd_remaining - dt)

        # 2) 目标有效性检查
        for uid in sorted(units):
            unit = units[uid]
            if not unit.alive or unit.current_target_id is None:
                continue
            target = units.get(unit.current_target_id)
            invalid = target is None or not can_attack(unit, target)
            if not invalid:
                tx, ty = target.x, target.y
                cx, cy = self.center
                if (tx - cx) * (tx - cx) + (ty - cy) * (ty - cy) > self.target_radius * self.target_radius:
                    invalid = True
            if invalid:
                unit.assigned_target_id = None
                unit.current_target_id = None
                events.append({"type": "target_lost", "unit_id": unit.id, "team": unit.team.value})

        # 3) 移动（同时返回本 tick 实际移动过的单位）
        moved = step_movement(
            units,
            dt,
            self.enemy_advance,
            self.center,
            self.bounds,
            defend_radius=self.defend_radius,
            friendly_return_to_defend=bool(deep_get(self.cfg, "simulation.friendly_return_to_defend", False)),
            directions=self.move_directions,
            direction_block_distance=self.direction_block_distance,
            direction_block_half_width=self.direction_block_half_width,
        )

        # 4) 开火与伤害（非移动射击单位本 tick 移动过则不开火，须停稳后射击）
        shots = collect_shots(units, moved_ids=moved)
        hp_before = {uid: unit.hp for uid, unit in units.items() if unit.alive}
        deaths = apply_shots(units, shots, self.t)
        # 有效伤害事件：用于奖励塑形（溢出伤害不计，死单位仍保留死亡事件）
        for uid in sorted(hp_before):
            unit = units[uid]
            dealt = hp_before[uid] - unit.hp
            if dealt > 1e-9:
                events.append(
                    {
                        "type": "damage",
                        "target_id": uid,
                        "team": unit.team.value,
                        "damage": dealt,
                    }
                )
        for item in deaths:
            target: Unit = item["target"]
            events.append(
                {
                    "type": "unit_died",
                    "unit_id": target.id,
                    "team": target.team.value,
                    "unit_type": target.type,
                    "category": target.category.value,
                    "value": target.value,
                    "threat": threat_score(target, self.specs),
                    "killed_by_id": target.killed_by_id,
                }
            )

        # 5) 清理死亡单位目标引用
        for item in deaths:
            target = item["target"]
            target.assigned_target_id = None
            target.current_target_id = None
            target.move_direction = None

        # 6) 区域归属与事件
        high_threat_threshold = self.high_threat_threshold
        for uid in sorted(units):
            unit = units[uid]
            if not unit.alive:
                continue
            inside = self.area_contains(unit.x, unit.y)
            prev = unit.area_state
            if inside:
                if prev is not AreaState.INSIDE:
                    unit.area_state = AreaState.INSIDE
                    unit.inside_area_since = self.t
                    if unit.team is Team.ENEMY:
                        events.append({"type": "enemy_entered", "unit_id": unit.id})
                        if threat_score(unit, self.specs) >= high_threat_threshold:
                            events.append({"type": "enemy_high_threat", "unit_id": unit.id})
                else:
                    unit.area_state = AreaState.INSIDE
            else:
                if prev is AreaState.INSIDE:
                    unit.area_state = AreaState.LEFT
                    unit.inside_area_since = None
                    if unit.team is Team.ENEMY:
                        events.append({"type": "enemy_left", "unit_id": unit.id})
                elif prev is AreaState.OUTSIDE:
                    unit.area_state = AreaState.OUTSIDE
                else:
                    unit.area_state = AreaState.LEFT
            if unit.team is Team.ENEMY and self.in_defend_zone(unit):
                events.append({"type": "enemy_breakthrough", "unit_id": unit.id})
        # 奖励塑形所需区域统计：存活敌方在预警圈内数量、存活己方机动单位在防御圈外数量
        enemy_inside = 0
        enemy_outside = 0
        friendly_outside_defend = 0
        for uid in sorted(units):
            unit = units[uid]
            if not unit.alive:
                continue
            if unit.team is Team.ENEMY and unit.area_state is AreaState.INSIDE:
                enemy_inside += 1
            elif unit.team is Team.ENEMY:
                enemy_outside += 1
            elif (
                unit.team is Team.FRIENDLY
                and unit.category is Category.MOBILE
                and not self.in_defend_zone(unit)
            ):
                friendly_outside_defend += 1
        if enemy_inside:
            events.append({"type": "enemy_in_warning", "count": enemy_inside, "dt": dt})
        if enemy_outside:
            events.append({"type": "enemy_outside_warning", "count": enemy_outside, "dt": dt})
        if friendly_outside_defend:
            events.append({"type": "defender_outside_defend", "count": friendly_outside_defend, "dt": dt})
        return events

    def snapshot_units(self) -> List[Dict]:
        from .units import snapshot

        return [snapshot(self.units[uid], self.specs) for uid in sorted(self.units)]
