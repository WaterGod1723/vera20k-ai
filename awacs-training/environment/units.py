"""单位数据结构与枚举（对应 docs/模拟单位数据结构.md）。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, Optional, Tuple

from .config import deep_get


class Team(str, Enum):
    FRIENDLY = "FRIENDLY"
    ENEMY = "ENEMY"

    @property
    def opposing(self) -> "Team":
        return Team.ENEMY if self is Team.FRIENDLY else Team.FRIENDLY


class Domain(str, Enum):
    GROUND = "GROUND"
    AIR = "AIR"
    # 预留扩展点（第一版不启用）
    SEA = "SEA"
    SUBMARINE = "SUBMARINE"
    MISSILE = "MISSILE"


class Category(str, Enum):
    MOBILE = "MOBILE"
    STRUCTURE = "STRUCTURE"


class AreaState(str, Enum):
    OUTSIDE = "OUTSIDE"
    INSIDE = "INSIDE"
    LEFT = "LEFT"


class Status(str, Enum):
    IDLE = "IDLE"
    MOVING = "MOVING"
    ATTACKING = "ATTACKING"
    DEAD = "DEAD"


class DeadCause(str, Enum):
    DAMAGE = "DAMAGE"
    EXPIRED = "EXPIRED"


@dataclass(frozen=True)
class UnitTypeSpec:
    name: str
    domain: Domain
    category: Category
    allowed_teams: FrozenSet[Team]
    max_hp: float
    speed: float
    attack_range: float
    damage: float
    attack_cooldown: float
    attackable_domains: FrozenSet[Domain]
    threat: float
    value: float = 0.0
    radius: float = 0.0
    fire_on_move: bool = False
    behavior: Optional[str] = None


def parse_unit_types(cfg: Dict) -> Dict[str, UnitTypeSpec]:
    specs: Dict[str, UnitTypeSpec] = {}
    raw = deep_get(cfg, "unit_types", {}) or {}
    for name, item in raw.items():
        spec = UnitTypeSpec(
            name=name,
            domain=Domain(item["domain"]),
            category=Category(item.get("category", "MOBILE")),
            allowed_teams=frozenset(Team(t) for t in item.get("allowed_teams", ["FRIENDLY", "ENEMY"])),
            max_hp=float(item["max_hp"]),
            speed=float(item.get("speed", 0.0)),
            attack_range=float(item.get("attack_range", 0.0)),
            damage=float(item.get("damage", 0.0)),
            attack_cooldown=float(item.get("attack_cooldown", 1.0)),
            attackable_domains=frozenset(Domain(d) for d in item.get("attackable_domains", [])),
            threat=float(item.get("threat", 0.0)),
            value=float(item.get("value", item.get("threat", 0.0))),
            radius=float(item.get("radius", 0.0)),
            fire_on_move=bool(item.get("fire_on_move", False)),
            behavior=item.get("behavior"),
        )
        if spec.category is Category.STRUCTURE and spec.speed != 0.0:
            raise ValueError("建筑模板 %s 的 speed 必须为 0" % name)
        if spec.max_hp <= 0 or spec.attack_cooldown <= 0 or spec.speed < 0:
            raise ValueError("单位模板 %s 的数值不合法" % name)
        specs[name] = spec
    return specs


@dataclass
class Unit:
    """一个战场实体（机动单位或固定建筑）。"""

    id: int
    team: Team
    type: str
    domain: Domain
    category: Category
    targetable: bool
    radius: float
    x: float
    y: float
    speed: float
    max_hp: float
    hp: float
    attack_range: float
    damage: float
    attack_cooldown: float
    attackable_domains: FrozenSet[Domain]
    attack_cd_remaining: float = 0.0
    move_target_x: Optional[float] = None
    move_target_y: Optional[float] = None
    assigned_target_id: Optional[int] = None
    assigned_at: Optional[float] = None
    current_target_id: Optional[int] = None
    move_direction: Optional[int] = None
    target_switch_count: int = 0
    last_switch_time: Optional[float] = None
    area_state: AreaState = AreaState.OUTSIDE
    inside_area_since: Optional[float] = None
    spawn_time: float = 0.0
    death_time: Optional[float] = None
    fire_on_move: bool = False
    damage_dealt: float = 0.0
    kills: int = 0
    dead_cause: Optional[DeadCause] = None
    killed_by_id: Optional[int] = None
    # 本局实际价值（静态模式=类型 value；动态价值模式=类型 value × 本局倍率）
    value: float = 0.0

    @property
    def alive(self) -> bool:
        return self.hp > 0.0

    @property
    def is_attacker(self) -> bool:
        return self.category is Category.MOBILE and len(self.attackable_domains) > 0

    def distance_to(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)


def threat_score(unit: Unit, specs: Dict[str, UnitTypeSpec]) -> float:
    """威胁分数 = 模板威胁 × (0.5 + 0.5 × 血量比)。"""
    base = specs[unit.type].threat
    ratio = unit.hp / unit.max_hp if unit.max_hp > 0 else 0.0
    return base * (0.5 + 0.5 * ratio)


def snapshot(unit: Unit, specs: Dict[str, UnitTypeSpec]) -> Dict:
    """序列化一个单位快照（status 为派生，这里给出当前可判定的值由 battlefield 覆盖）。"""
    return {
        "id": unit.id,
        "team": unit.team.value,
        "type": unit.type,
        "value": unit.value,
        "domain": unit.domain.value,
        "category": unit.category.value,
        "targetable": unit.targetable,
        "radius": unit.radius,
        "x": round(unit.x, 3),
        "y": round(unit.y, 3),
        "speed": unit.speed,
        "max_hp": unit.max_hp,
        "hp": round(unit.hp, 3),
        "attack_range": unit.attack_range,
        "damage": unit.damage,
        "attack_cooldown": unit.attack_cooldown,
        "attack_cd_remaining": round(unit.attack_cd_remaining, 3),
        "attackable_domains": sorted(d.value for d in unit.attackable_domains),
        "assigned_target_id": unit.assigned_target_id,
        "assigned_at": unit.assigned_at,
        "current_target_id": unit.current_target_id,
        "move_direction": unit.move_direction,
        "target_switch_count": unit.target_switch_count,
        "last_switch_time": unit.last_switch_time,
        "area_state": unit.area_state.value,
        "inside_area_since": unit.inside_area_since,
        "spawn_time": unit.spawn_time,
        "death_time": unit.death_time,
        "damage_dealt": round(unit.damage_dealt, 3),
        "kills": unit.kills,
        "dead_cause": unit.dead_cause.value if unit.dead_cause else None,
        "killed_by_id": unit.killed_by_id,
    }
