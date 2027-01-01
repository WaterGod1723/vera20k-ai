"""PyTorch 向量化战场模拟器：以 (B, N) 张量同时推进多个独立战场。

设计约束：
- 规则与 CPU 模拟器（Battlefield / BattlefieldEnv）保持一致：周期决策（默认 2s）、
  脚本敌人、目标分配校验、切换冷却、同时结算伤害、区域事件与胜负判定。
- 单位槽位固定：0..F-1 为己方槽位（id 升序），F..F+E-1 为敌方槽位（id 升序），
  padding 用 exists/alive mask 表示；不同战场可有不同单位数量。
- 第一版只支持 MOBILE 单位（建筑/海军/导弹未启用）。
- 逐 step 内推进固定 tick 数（decision_interval / dt）；到达周期性/战略性决策时刻返回，
  事件触发决策在向量化后端默认关闭（配置 trigger_events 为空时与 CPU 完全对齐）。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .action import move_directions
from .config import deep_get, resolve_warning_radius
from .observation import coordination_feature_enabled, observation_dims, select_slots, value_feature_enabled
from .scenario import generate_scenario
from .units import Category, Domain, Team, parse_unit_types

# 终止原因编码，与 env.py 的 terminal_reason 对应
TERM_NONE = -1
TERM_WIN = 0
TERM_LOSE = 1
TERM_BREAKTHROUGH = 2
TERM_TIMEOUT = 3
TERM_NAMES = {TERM_WIN: "win", TERM_LOSE: "lose", TERM_BREAKTHROUGH: "breakthrough", TERM_TIMEOUT: "timeout"}

# float32 下与 float64 CPU 模拟器在射程边界上的数值容差：
# 移动停止判定用更小的 MOVE_EPS（位置误差 ~1e-5），开火/状态判定用更大的 FIRE_EPS 覆盖浮点噪声，
# 两者分离可避免"停在射程外一点却永远打不到目标"。
MOVE_EPS = 1e-5
FIRE_EPS = 2e-4


class TorchBattlefieldEnv:
    def __init__(
        self,
        cfg: Dict,
        num_envs: int,
        device: str = "cpu",
        scenario_name: Optional[str] = None,
        seed: int = 42,
        dtype: str = "float32",
    ):
        self.cfg = cfg
        self.B = int(num_envs)
        self.device = torch.device(device)
        self.dtype = torch.float64 if str(dtype).lower() in ("float64", "double") else torch.float32
        if self.dtype == torch.float64:
            self.move_eps, self.fire_eps, self.cd_zero_eps, self.switch_eps, self.timeout_eps = 1e-9, 1e-8, 1e-9, 1e-9, 1e-9
        else:
            self.move_eps, self.fire_eps, self.cd_zero_eps, self.switch_eps, self.timeout_eps = MOVE_EPS, FIRE_EPS, 1e-4, 1e-4, 1e-3
        self.scenario_name = scenario_name
        self.dims = observation_dims(cfg)
        self.F = int(self.dims["max_friendly"])
        self.E = int(self.dims["max_enemy"])
        self.N = self.F + self.E

        self.specs = parse_unit_types(cfg)
        self.type_names = sorted(self.specs.keys())
        self.type_to_idx = {name: i for i, name in enumerate(self.type_names)}
        # 观察 one-hot 只编码机动单位类型；固定建筑不占类型维度（保持旧权重输入维度不变）
        self.obs_type_names = [n for n in self.type_names if self.specs[n].category is Category.MOBILE]
        self.T = len(self.obs_type_names)
        self.type_to_obs_idx = torch.tensor(
            [self.obs_type_names.index(n) if n in self.obs_type_names else -1 for n in self.type_names],
            dtype=torch.long,
            device=self.device,
        )

        # 固定物理/决策参数
        self.dt = float(deep_get(cfg, "simulation.dt", 0.1))
        self.max_time = float(deep_get(cfg, "simulation.max_time", 120.0))
        self.decision_interval = float(deep_get(cfg, "decision.decision_interval", 2.0))
        self.switch_cooldown = float(deep_get(cfg, "decision.switch_cooldown", 3.0))
        self.upgrade_threshold = float(deep_get(cfg, "decision.upgrade_threshold", 1.5))
        self.high_threat_threshold = float(deep_get(cfg, "decision.high_threat_event_threshold", 4.0))
        self.enemy_advance = bool(deep_get(cfg, "simulation.enemy_advance", True))
        self.friendly_return_to_defend = bool(deep_get(cfg, "simulation.friendly_return_to_defend", False))
        team = str(deep_get(cfg, "training.controlled_team", "FRIENDLY")).upper()
        self.controlled_enemy = team == "ENEMY"
        # 对手由策略控制：攻击方训练恒为策略对手；防守方训练需显式 training.opponent_policy=true
        self.policy_opponent = self.controlled_enemy or (
            team == "FRIENDLY" and bool(deep_get(cfg, "training.opponent_policy", False))
        )
        if self.policy_opponent and self.F != self.E:
            raise ValueError("策略对手模式要求 action.max_friendly_slots == action.max_enemy_slots")
        self.center_x = float(deep_get(cfg, "command_area.center_x", 0.0))
        self.center_y = float(deep_get(cfg, "command_area.center_y", 0.0))
        self.radius = float(deep_get(cfg, "command_area.radius", 20.0))
        self.defend_radius = float(deep_get(cfg, "command_area.defend_radius", 5.0))
        self.warning_radius = resolve_warning_radius(cfg)
        self.protected_target_type = str(deep_get(cfg, "command_area.protected_target_type", "") or "")
        if self.protected_target_type and self.protected_target_type not in self.specs:
            raise ValueError(
                "command_area.protected_target_type 未在 unit_types 中定义: %s" % self.protected_target_type
            )
        self.has_protected = bool(self.protected_target_type)
        self.secondary_target_type = str(deep_get(cfg, "command_area.secondary_target_type", "") or "")
        if self.secondary_target_type and self.secondary_target_type not in self.specs:
            raise ValueError(
                "command_area.secondary_target_type 未在 unit_types 中定义: %s" % self.secondary_target_type
            )
        self.has_secondary = bool(self.secondary_target_type)
        self.breakthrough_ends = bool(deep_get(cfg, "command_area.breakthrough_ends_episode", False))
        self.attacker_wins_on_defender_wipe = bool(
            deep_get(cfg, "command_area.attacker_wins_on_defender_wipe", False)
        )
        self.timeout_defender_win = bool(deep_get(cfg, "command_area.timeout_defender_win", True))
        self.min_x = float(deep_get(cfg, "battlefield.min_x", -30.0))
        self.max_x = float(deep_get(cfg, "battlefield.max_x", 30.0))
        self.min_y = float(deep_get(cfg, "battlefield.min_y", -30.0))
        self.max_y = float(deep_get(cfg, "battlefield.max_y", 30.0))
        zone = str(deep_get(cfg, "command_area.target_zone", "inside")).lower()
        if zone == "all":
            self.target_radius = float("inf")
        elif zone == "buffer":
            self.target_radius = self.warning_radius + float(deep_get(cfg, "command_area.target_buffer", 8.0))
        else:
            self.target_radius = self.warning_radius

        self.ps = float(deep_get(cfg, "simulation.pos_scale", 30.0))
        self.ss = float(deep_get(cfg, "simulation.speed_scale", 3.0))
        self.rs = float(deep_get(cfg, "simulation.range_scale", 10.0))
        self.ds = float(deep_get(cfg, "simulation.damage_scale", 30.0))
        self.ts = float(deep_get(cfg, "simulation.threat_scale", 5.0))

        # 模板张量
        self.tpl_threat = torch.tensor([self.specs[n].threat for n in self.type_names], dtype=self.dtype, device=self.device)
        # 单位价值（击毁奖励/己方损失代价使用）；未配置 value 时回退为 threat。
        # 静态模式下每单位价值=类型价值；动态价值模式下由 scenario 逐单位采样并写入 self.value。
        self.tpl_value = torch.tensor([self.specs[n].value for n in self.type_names], dtype=self.dtype, device=self.device)
        self.use_value_obs = value_feature_enabled(cfg)
        self.use_coord_obs = coordination_feature_enabled(cfg)
        self.vs = max(1e-6, float(deep_get(cfg, "value.scale", 50.0)))
        self.tpl_att_ground = torch.tensor(
            [Domain.GROUND in self.specs[n].attackable_domains for n in self.type_names], dtype=torch.bool, device=self.device
        )
        self.tpl_att_air = torch.tensor(
            [Domain.AIR in self.specs[n].attackable_domains for n in self.type_names], dtype=torch.bool, device=self.device
        )
        self.tpl_fire_on_move = torch.tensor(
            [bool(self.specs[n].fire_on_move) for n in self.type_names], dtype=torch.bool, device=self.device
        )

        # 设备侧常量
        self.slot_ids = torch.arange(self.N, device=self.device)
        self.enemy_slot = self.slot_ids >= self.F  # (N,) bool
        self.friendly_slot = ~self.enemy_slot
        self.env_ids = torch.arange(self.B, device=self.device)
        self.ticks_per_step = int(round(self.decision_interval / self.dt))

        # 场景种子管理
        self._seed_rng = np.random.default_rng(int(seed))
        self._next_seed = int(seed) + 1
        self.seeds = torch.zeros(self.B, dtype=torch.int64, device=self.device)
        self.scenario_names: List[str] = ["?"] * self.B

        # 战场状态张量（全部 device 侧）
        z = lambda *shape: torch.zeros(self.B, *shape, dtype=self.dtype, device=self.device)
        self.exists = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        self.type_idx = torch.zeros(self.B, self.N, dtype=torch.long, device=self.device)
        self.value = z(self.N)  # 每单位本局实际价值（静态=类型 value，动态=每局采样）
        self.x = z(self.N)
        self.y = z(self.N)
        self.hp = z(self.N)
        self.max_hp = torch.ones(self.B, self.N, dtype=self.dtype, device=self.device)
        self.speed = z(self.N)
        self.attack_range = z(self.N)
        self.damage = z(self.N)
        self.attack_cooldown = torch.ones(self.B, self.N, dtype=self.dtype, device=self.device)
        self.cd_remaining = z(self.N)
        self.att_ground = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        self.att_air = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        self.domain_air = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        self.targetable = torch.ones(self.B, self.N, dtype=torch.bool, device=self.device)
        self.fire_on_move = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        self.is_mobile = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        self.is_structure = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        self.is_protected = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        self.is_secondary = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        self.assigned = torch.full((self.B, self.N), -1, dtype=torch.long, device=self.device)
        self.current = torch.full((self.B, self.N), -1, dtype=torch.long, device=self.device)
        self.dir_index = torch.full((self.B, self.N), -1, dtype=torch.long, device=self.device)
        self.move_dirs = tuple(move_directions(cfg))
        self.n_dir = len(self.move_dirs)
        self.direction_block_distance = float(deep_get(cfg, "action.direction_block_distance", 3.0))
        self.direction_block_half_width = float(deep_get(cfg, "action.direction_block_half_width", 1.0))
        self.dir_eps = 1e-9 if self.dtype == torch.float64 else 1e-5
        if self.n_dir:
            self.dir_x = torch.tensor([v[0] for v in self.move_dirs], dtype=self.dtype, device=self.device)
            self.dir_y = torch.tensor([v[1] for v in self.move_dirs], dtype=self.dtype, device=self.device)
        else:
            self.dir_x = torch.zeros(0, dtype=self.dtype, device=self.device)
            self.dir_y = torch.zeros(0, dtype=self.dtype, device=self.device)
        self._eye_mask = torch.eye(self.N, dtype=torch.bool, device=self.device).unsqueeze(0)
        self.switch_count = z(self.N)
        self.last_switch_time = torch.full((self.B, self.N), -1.0, dtype=self.dtype, device=self.device)
        self.area_state = torch.zeros(self.B, self.N, dtype=torch.long, device=self.device)  # 0 OUT,1 IN,2 LEFT
        self.inside_since = torch.full((self.B, self.N), -1.0, dtype=self.dtype, device=self.device)
        self.kills = z(self.N)
        self.damage_dealt = z(self.N)
        self.t = torch.zeros(self.B, dtype=self.dtype, device=self.device)
        self.terminal_reason = torch.full((self.B,), TERM_NONE, dtype=torch.long, device=self.device)
        self.init_friendly = torch.zeros(self.B, dtype=torch.long, device=self.device)
        self.init_enemy = torch.zeros(self.B, dtype=torch.long, device=self.device)
        # 回合累计损失价值（评估“小代价换高价值”用，回合重置时清零）
        self.ep_friendly_value_lost = torch.zeros(self.B, dtype=self.dtype, device=self.device)
        self.ep_enemy_value_lost = torch.zeros(self.B, dtype=self.dtype, device=self.device)
        self.ep_friendly_mobile_value_lost = torch.zeros(self.B, dtype=self.dtype, device=self.device)
        self.ep_enemy_mobile_value_lost = torch.zeros(self.B, dtype=self.dtype, device=self.device)

        # 观察槽位映射（用于动作解码）
        self.f_map = torch.zeros(self.B, self.F, dtype=torch.long, device=self.device)
        self.e_map = torch.zeros(self.B, self.E, dtype=torch.long, device=self.device)
        self._persp = {}
        self._last_opp_obs = None
        # 回放轨迹录制（默认关闭，仅对局回放时启用）
        self.trace_enabled = False
        self.trace_frames = []
        self.trace_meta = None
        self._trace_break_prev = False

    # ------------------------------------------------------------------ 属性
    @property
    def alive(self) -> torch.Tensor:
        return (self.hp > 0) & self.exists

    def _dist_center(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((x - self.center_x) ** 2 + (y - self.center_y) ** 2 + 1e-12)

    def _zone_ok(self, units_alive: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if math.isinf(self.target_radius):
            return torch.ones_like(units_alive, dtype=torch.bool)
        d = self._dist_center(x, y)
        return d <= self.target_radius + 1e-9

    def _threat(self, hp: torch.Tensor, max_hp: torch.Tensor, type_idx: torch.Tensor) -> torch.Tensor:
        base = self.tpl_threat[type_idx]
        ratio = hp / max_hp.clamp(min=1e-9)
        return base * (0.5 + 0.5 * ratio)

    # ------------------------------------------------------------------ 重置
    def _reset_envs(self, env_idx: torch.Tensor, seed_list: Sequence[int]) -> None:
        K = int(env_idx.numel())
        if K == 0:
            return
        exists = np.zeros((K, self.N), dtype=bool)
        type_idx = np.zeros((K, self.N), dtype=np.int64)
        npf = np.float64 if self.dtype == torch.float64 else np.float32
        value = np.zeros((K, self.N), npf)
        x = np.zeros((K, self.N), npf)
        y = np.zeros((K, self.N), npf)
        hp = np.zeros((K, self.N), npf)
        max_hp = np.ones((K, self.N), npf)
        speed = np.zeros((K, self.N), npf)
        attack_range = np.zeros((K, self.N), npf)
        damage = np.zeros((K, self.N), npf)
        attack_cooldown = np.ones((K, self.N), npf)
        att_ground = np.zeros((K, self.N), bool)
        att_air = np.zeros((K, self.N), bool)
        domain_air = np.zeros((K, self.N), bool)
        area_state = np.zeros((K, self.N), np.int64)
        inside_since = np.full((K, self.N), -1.0, npf)
        fire_on_move = np.zeros((K, self.N), bool)
        is_mobile = np.zeros((K, self.N), bool)
        is_structure = np.zeros((K, self.N), bool)
        is_protected = np.zeros((K, self.N), bool)
        is_secondary = np.zeros((K, self.N), bool)
        init_f = np.zeros(K, dtype=np.int64)
        init_e = np.zeros(K, dtype=np.int64)

        for r in range(K):
            env_i = int(env_idx[r].item())
            seed = int(seed_list[r])
            scenario = generate_scenario(self.cfg, seed, self.scenario_name)
            self.scenario_names[env_i] = scenario["name"]
            friendly = [u for u in scenario["units"] if u["team"] is Team.FRIENDLY]
            enemy = [u for u in scenario["units"] if u["team"] is Team.ENEMY]
            init_f[r] = sum(1 for u in friendly if self.specs[u["type"]].category is Category.MOBILE)
            init_e[r] = len(enemy)
            if len(friendly) > self.F:
                raise ValueError("己方单位数 %d 超过 max_friendly_slots=%d" % (len(friendly), self.F))
            if len(enemy) > self.E:
                raise ValueError("敌方单位数 %d 超过 max_enemy_slots=%d" % (len(enemy), self.E))

            for j, item in enumerate(friendly):
                slot = j
                self._fill_unit_row(
                    r, slot, item, exists, type_idx, x, y, hp, max_hp, speed, attack_range, damage,
                    attack_cooldown, att_ground, att_air, domain_air, area_state, inside_since, fire_on_move,
                    is_mobile, is_structure, is_protected, is_secondary, value,
                )
            for j, item in enumerate(enemy):
                slot = self.F + j
                self._fill_unit_row(
                    r, slot, item, exists, type_idx, x, y, hp, max_hp, speed, attack_range, damage,
                    attack_cooldown, att_ground, att_air, domain_air, area_state, inside_since, fire_on_move,
                    is_mobile, is_structure, is_protected, is_secondary, value,
                )

        dev = self.device
        to = lambda a, dtype: torch.as_tensor(a, dtype=dtype, device=dev)
        idx = env_idx.to(dev)
        self.exists[idx] = to(exists, torch.bool)
        self.type_idx[idx] = to(type_idx, torch.long)
        self.value[idx] = to(value, self.dtype)
        self.x[idx] = to(x, self.dtype)
        self.y[idx] = to(y, self.dtype)
        self.hp[idx] = to(hp, self.dtype)
        self.max_hp[idx] = to(max_hp, self.dtype)
        self.speed[idx] = to(speed, self.dtype)
        self.attack_range[idx] = to(attack_range, self.dtype)
        self.damage[idx] = to(damage, self.dtype)
        self.attack_cooldown[idx] = to(attack_cooldown, self.dtype)
        self.cd_remaining[idx] = 0.0
        self.att_ground[idx] = to(att_ground, torch.bool)
        self.att_air[idx] = to(att_air, torch.bool)
        self.domain_air[idx] = to(domain_air, torch.bool)
        self.fire_on_move[idx] = to(fire_on_move, torch.bool)
        self.is_mobile[idx] = to(is_mobile, torch.bool)
        self.is_structure[idx] = to(is_structure, torch.bool)
        self.is_protected[idx] = to(is_protected, torch.bool)
        self.is_secondary[idx] = to(is_secondary, torch.bool)
        self.targetable[idx] = True
        self.assigned[idx] = -1
        self.current[idx] = -1
        self.dir_index[idx] = -1
        self.switch_count[idx] = 0.0
        self.last_switch_time[idx] = -1.0
        self.area_state[idx] = to(area_state, torch.long)
        self.inside_since[idx] = to(inside_since, self.dtype)
        self.kills[idx] = 0.0
        self.damage_dealt[idx] = 0.0
        self.t[idx] = 0.0
        self.terminal_reason[idx] = TERM_NONE
        self.seeds[idx] = torch.as_tensor(seed_list, dtype=torch.int64, device=dev)
        self.init_friendly[idx] = torch.as_tensor(init_f, dtype=torch.long, device=dev)
        self.init_enemy[idx] = torch.as_tensor(init_e, dtype=torch.long, device=dev)
        self.ep_friendly_value_lost[idx] = 0.0
        self.ep_enemy_value_lost[idx] = 0.0
        self.ep_friendly_mobile_value_lost[idx] = 0.0
        self.ep_enemy_mobile_value_lost[idx] = 0.0

    def _fill_unit_row(self, r, slot, item, exists, type_idx, x, y, hp, max_hp, speed, attack_range, damage,
                       attack_cooldown, att_ground, att_air, domain_air, area_state, inside_since, fire_on_move,
                       is_mobile, is_structure, is_protected, is_secondary, value):
        spec = self.specs[item["type"]]
        ti = self.type_to_idx[item["type"]]
        exists[r, slot] = True
        type_idx[r, slot] = ti
        value[r, slot] = float(item.get("value", spec.value))
        x[r, slot] = item["x"]
        y[r, slot] = item["y"]
        mhp = spec.max_hp * float(item.get("hp_scale", 1.0))
        max_hp[r, slot] = mhp
        hp[r, slot] = mhp
        speed[r, slot] = spec.speed * float(item.get("speed_scale", 1.0)) if spec.category.value == "MOBILE" else 0.0
        attack_range[r, slot] = spec.attack_range
        damage[r, slot] = spec.damage * float(item.get("damage_scale", 1.0))
        attack_cooldown[r, slot] = spec.attack_cooldown
        att_ground[r, slot] = Domain.GROUND in spec.attackable_domains
        att_air[r, slot] = Domain.AIR in spec.attackable_domains
        domain_air[r, slot] = spec.domain is Domain.AIR
        fire_on_move[r, slot] = bool(spec.fire_on_move)
        is_mobile[r, slot] = spec.category is Category.MOBILE
        is_structure[r, slot] = spec.category is Category.STRUCTURE
        is_protected[r, slot] = item["type"] == self.protected_target_type
        is_secondary[r, slot] = item["type"] == self.secondary_target_type
        inside = self._inside_np(item["x"], item["y"])
        area_state[r, slot] = 1 if inside else 0
        inside_since[r, slot] = 0.0 if inside else -1.0

    def _inside_np(self, x: float, y: float) -> bool:
        return ((x - self.center_x) ** 2 + (y - self.center_y) ** 2) ** 0.5 <= self.warning_radius + 1e-9

    # ------------------------------------------------------------------ 回放录制
    def enable_trace(self, enabled: bool = True) -> None:
        """开启/关闭逐 tick 轨迹录制；用于回放时在 reset 之后、step 之前开启。"""
        self.trace_enabled = bool(enabled)
        self.trace_frames = []
        self._trace_break_prev = False
        self.trace_meta = self._build_trace_meta() if enabled else None

    def _build_trace_meta(self) -> List[Dict]:
        units = []
        for slot in range(self.N):
            if not bool(self.exists[0, slot]):
                units.append({"slot": slot, "exists": False})
                continue
            ti = int(self.type_idx[0, slot])
            tname = self.type_names[ti]
            units.append(
                {
                    "slot": slot,
                    "exists": True,
                    "id": slot,
                    "team": "ENEMY" if slot >= self.F else "FRIENDLY",
                    "type": tname,
                    "max_hp": float(self.max_hp[0, slot]),
                    "category": self.specs[tname].category.value,
                    "protected": bool(self.is_protected[0, slot]),
                    "secondary_protected": bool(self.is_secondary[0, slot]),
                }
            )
        return units

    def _record_trace_tick(self, prev_alive: torch.Tensor, tick_break: torch.Tensor) -> None:
        rows = []
        events = []
        alive_now = self.alive[0]
        for slot in range(self.N):
            if not bool(self.exists[0, slot]):
                rows.append(None)
                continue
            if bool(alive_now[slot]):
                target = int(self.current[0, slot])
                if target >= 0 and not bool(alive_now[target]):
                    target = -1
                direction = int(self.dir_index[0, slot])
                rows.append(
                    [
                        round(float(self.x[0, slot]), 3),
                        round(float(self.y[0, slot]), 3),
                        round(float(self.hp[0, slot]), 2),
                        target if target >= 0 else None,
                        direction if direction >= 0 else None,
                    ]
                )
            else:
                rows.append([None, None, 0.0, None, None])
            if bool(prev_alive[slot]) and not bool(alive_now[slot]):
                meta = self.trace_meta[slot]
                if meta.get("protected"):
                    events.append("保护对象被摧毁")
                elif meta.get("secondary_protected"):
                    events.append("次级保护目标被摧毁")
                else:
                    side = "敌方" if meta["team"] == "ENEMY" else "己方"
                    events.append("%s %s 阵亡" % (side, meta["type"]))
        break_now = bool(tick_break[0])
        if break_now and not self._trace_break_prev:
            events.append("敌方进入防御圈")
        self._trace_break_prev = break_now
        self.trace_frames.append(
            {"t": round(float(self.t[0]), 3), "u": rows, "ev": events}
        )

    def reset(self, seeds: Optional[Sequence[int]] = None) -> Dict[str, torch.Tensor]:
        if seeds is None:
            seeds = [int(self._seed_rng.integers(0, 2**31 - 1)) for _ in range(self.B)]
        self._reset_envs(self.env_ids, seeds)
        # CPU 环境在 reset 时让敌方脚本立即选一次目标；脚本对手关闭，由对手策略在 step 时给出
        if not self.policy_opponent:
            self._script_enemy(torch.ones(self.B, dtype=torch.bool, device=self.device))
        obs = self._observe()
        self._last_obs = obs
        return obs

    # ------------------------------------------------------------------ 观察
    def _observe(self):
        """构建策略视角观察；当策略控制敌方（attacker 模式）时同时构建己方（防守方）视角供对手策略使用。"""
        obs_f, persp_f = self._observe_perspective(False)
        self._persp = {False: persp_f}
        # 兼容既有字段：f_map 为己方槽位映射，e_map 为敌方槽位映射
        self.f_map = persp_f["own_map"]
        self.e_map = persp_f["opp_map"]
        if self.controlled_enemy:
            obs_e, persp_e = self._observe_perspective(True)
            self._persp[True] = persp_e
            self._last_opp_obs = obs_f
            return obs_e
        if self.policy_opponent:
            # 防守方训练：策略控制己方，对手策略控制敌方
            obs_e, persp_e = self._observe_perspective(True)
            self._persp[True] = persp_e
            self._last_opp_obs = obs_e
        else:
            self._last_opp_obs = None
        return obs_f

    @property
    def opp_obs(self):
        """对手（未被策略控制的一方）视角的观察；仅策略对手模式有值。"""
        return self._last_opp_obs

    def _observe_perspective(self, team_enemy: bool):
        """按某个阵营的视角构建观察：该阵营单位作为 own 使用完整特征，对手单位使用简版特征。"""
        dev = self.device
        B, F, E, N, T = self.B, self.F, self.E, self.N, self.T
        alive = self.alive  # (B,N)
        threat = self._threat(self.hp, self.max_hp, self.type_idx)  # (B,N)
        own_team = self.enemy_slot if team_enemy else self.friendly_slot
        opp_team = self.friendly_slot if team_enemy else self.enemy_slot
        own_cap = E if team_enemy else F
        opp_cap = F if team_enemy else E
        # own 槽位只包含机动单位（固定建筑如中心保护对象不可操控，不作为己方行动槽）
        own_alive = alive & own_team.unsqueeze(0) & self.is_mobile
        opp_alive = alive & opp_team.unsqueeze(0)

        # ---- own 槽位：按 unit slot 升序压缩 ----
        own_cnt = own_alive.sum(dim=1)
        own_rank = own_alive.long().cumsum(dim=1) - 1
        own_dest = torch.where(own_alive, own_rank, torch.full_like(own_rank, own_cap))
        own_map_ext = torch.zeros(B, own_cap + 1, dtype=torch.long, device=dev)
        own_map_ext.scatter_(1, own_dest, self.slot_ids.unsqueeze(0).expand(B, N))
        own_map = own_map_ext[:, :own_cap]
        own_mask = torch.arange(own_cap, device=dev).unsqueeze(0) < own_cnt.unsqueeze(1)

        # ---- opp 槽位：存活且 targetable，按 (威胁降序, slot 升序) 取前 opp_cap，再按 slot 升序 ----
        opp_sel = opp_alive & self.targetable
        key = torch.where(opp_sel, -threat, torch.full_like(threat, float("inf")))
        order = torch.sort(key, dim=1, stable=True).indices
        opp_cnt = opp_sel.sum(dim=1).clamp(max=opp_cap)
        cand = order[:, :opp_cap]
        valid_pos = torch.arange(opp_cap, device=dev).unsqueeze(0) < opp_cnt.unsqueeze(1)
        padded = torch.where(valid_pos, cand, torch.full_like(cand, N))
        sorted_ids = torch.sort(padded, dim=1).values
        opp_map = sorted_ids.clamp(max=N - 1)
        opp_mask = sorted_ids < N

        x = self.x
        y = self.y
        hp_ratio = self.hp / self.max_hp.clamp(min=1e-9)
        inside = self._dist_center(x, y) <= self.warning_radius + 1e-9
        has_target = self.current >= 0
        tgt_clamped = self.current.clamp(min=0)
        tx = torch.gather(x, 1, tgt_clamped)
        ty = torch.gather(y, 1, tgt_clamped)
        dist_tgt = torch.sqrt((x - tx) ** 2 + (y - ty) ** 2 + 1e-12)
        moving = has_target & (dist_tgt > self.attack_range + self.fire_eps) & (self.speed > 0)
        attacking = has_target & (dist_tgt <= self.attack_range + self.fire_eps)
        enemy_adv = self.enemy_slot.unsqueeze(0) & (~has_target) & (self.speed > 0) & self.enemy_advance
        moving = moving | enemy_adv
        moving = moving | ((self.dir_index >= 0) & (self.speed > 0))

        switch_cd = max(1e-9, self.switch_cooldown)
        sw_ratio = torch.where(
            self.last_switch_time <= 0.0,
            torch.ones_like(self.last_switch_time),
            ((self.t.unsqueeze(1) - self.last_switch_time) / switch_cd).clamp(0.0, 1.0),
        )

        Df = self.dims["friendly_dim"]
        De = self.dims["enemy_dim"]
        base_f = torch.stack(
            [
                x / self.ps,
                y / self.ps,
                hp_ratio,
                self.speed / self.ss,
                self.attack_range / self.rs,
                self.damage / self.ds,
                self.cd_remaining / self.attack_cooldown.clamp(min=1e-9),
                inside.float(),
                has_target.float(),
                sw_ratio,
                moving.float(),
                attacking.float(),
            ],
            dim=-1,
        )
        obs_idx = self.type_to_obs_idx[self.type_idx]
        onehot = torch.nn.functional.one_hot(obs_idx.clamp(min=0), num_classes=T).float()
        onehot = onehot * (obs_idx >= 0).unsqueeze(-1).float()
        value_norm = (self.value / self.vs).unsqueeze(-1)
        if self.use_value_obs:
            f_raw = torch.cat([base_f, onehot, value_norm], dim=-1)
        else:
            f_raw = torch.cat([base_f, onehot], dim=-1)

        is_structure = self.is_structure.to(self.dtype)
        base_e = torch.stack(
            [
                x / self.ps,
                y / self.ps,
                hp_ratio,
                self.speed / self.ss,
                self.attack_range / self.rs,
                self.damage / self.ds,
                threat / self.ts,
                is_structure,
                inside.float(),
            ],
            dim=-1,
        )
        e_raw = torch.cat([base_e, onehot, value_norm], dim=-1) if self.use_value_obs else torch.cat([base_e, onehot], dim=-1)

        own_gather = torch.gather(f_raw, 1, own_map.unsqueeze(-1).expand(B, own_cap, f_raw.shape[-1]))
        own_feat = torch.where(own_mask.unsqueeze(-1), own_gather, torch.zeros_like(own_gather))
        opp_gather = torch.gather(e_raw, 1, opp_map.unsqueeze(-1).expand(B, opp_cap, e_raw.shape[-1]))
        opp_feat = torch.where(opp_mask.unsqueeze(-1), opp_gather, torch.zeros_like(opp_gather))
        if self.use_coord_obs:
            # 己方：当前目标在对方观察槽位中的归一化位置（0=无目标）
            cur_own = torch.gather(self.current, 1, own_map)
            pos_src = ((torch.arange(opp_cap, device=dev, dtype=self.dtype) + 1.0) / float(opp_cap + 1)).unsqueeze(0).expand(B, opp_cap)
            slot_tgt_pos = torch.zeros(B, N, dtype=self.dtype, device=dev)
            slot_tgt_pos.scatter_(1, opp_map, pos_src * opp_mask.to(self.dtype))
            target_slot = torch.gather(slot_tgt_pos, 1, cur_own.clamp(min=0))
            has_tgt_own = own_mask & (cur_own >= 0)
            target_slot = torch.where(has_tgt_own, target_slot, torch.zeros_like(target_slot))
            own_feat = torch.cat([own_feat, target_slot.unsqueeze(-1)], dim=-1)
            # 敌方：被多少己方单位同时瞄准（0~1，4 个封顶）
            own_tgt_valid = has_tgt_own.to(self.dtype)
            occ = torch.zeros(B, N, dtype=self.dtype, device=dev)
            occ.scatter_add_(1, cur_own.clamp(min=0), own_tgt_valid)
            occ_opp = torch.gather(occ, 1, opp_map)
            occ_feat = torch.clamp(occ_opp / 4.0, max=1.0)
            # 敌方：到最近己方机动单位的归一化距离（1=预警圈外或己方全灭）
            ox = torch.gather(self.x, 1, own_map)
            oy = torch.gather(self.y, 1, own_map)
            ex = torch.gather(self.x, 1, opp_map)
            ey = torch.gather(self.y, 1, opp_map)
            dist2 = (ex.unsqueeze(2) - ox.unsqueeze(1)) ** 2 + (ey.unsqueeze(2) - oy.unsqueeze(1)) ** 2
            far = torch.full_like(dist2, 1e9)
            dist2 = torch.where(own_mask.unsqueeze(1), dist2, far)
            nearest = torch.sqrt(dist2.min(dim=2).values.clamp(min=0.0))
            nearest_feat = torch.clamp(nearest / max(1e-6, self.warning_radius), max=1.0)
            opp_feat = torch.cat([opp_feat, occ_feat.unsqueeze(-1), nearest_feat.unsqueeze(-1)], dim=-1)
            opp_feat = torch.where(opp_mask.unsqueeze(-1), opp_feat, torch.zeros_like(opp_feat))

        n_own_alive = own_cnt.float()
        n_opp_all = (opp_alive & self.targetable).sum(dim=1).float()
        high_present = (
            (opp_alive & (threat >= self.high_threat_threshold)).any(dim=1).float()
        )
        zone_flag = 0.0 if math.isinf(self.target_radius) else 1.0
        has_prot = self.is_protected.any(dim=1)
        prot_ratio = (
            (self.hp / self.max_hp.clamp(min=1e-9)) * self.is_protected.to(self.dtype)
        ).sum(dim=1)
        prot_hp_feat = torch.where(has_prot, prot_ratio, torch.ones_like(self.t))
        g_feat = torch.stack(
            [
                self.t / self.max_time,
                torch.full_like(self.t, self.warning_radius / self.ps),
                torch.full_like(self.t, self.defend_radius / self.ps),
                prot_hp_feat,
                n_own_alive / float(own_cap),
                (n_opp_all / float(opp_cap)).clamp(max=1.0),
                high_present,
                torch.full_like(self.t, zone_flag),
            ],
            dim=-1,
        )

        action_mask = self._build_action_mask(own_map, own_mask, opp_map, opp_mask, alive, threat)
        obs = {
            "friendly": own_feat,
            "friendly_mask": own_mask,
            "enemy": opp_feat,
            "enemy_mask": opp_mask,
            "global": g_feat,
            "action_mask": action_mask,
        }
        persp = {"own_map": own_map, "own_mask": own_mask, "opp_map": opp_map, "opp_mask": opp_mask}
        return obs, persp

    def _build_action_mask(self, own_map, own_mask, opp_map, opp_mask, alive, threat):
        """(B, own_cap, opp_cap+1) 合法动作掩码，与 CPU 的 build_action_mask / target_legal 对齐。"""
        dev = self.device
        B, N = self.B, self.N
        own_cap = own_map.shape[1]
        opp_cap = opp_map.shape[1]

        # attacker 单位槽（无效行为 0，后续被 own_mask 屏蔽）
        uf = own_map
        attacker_alive = torch.gather(alive, 1, uf) & own_mask
        asg = torch.gather(self.assigned, 1, uf)
        cur = torch.gather(self.current, 1, uf)
        last_sw = torch.gather(self.last_switch_time, 1, uf)
        sw_ratio_ok = (self.t.unsqueeze(1) - last_sw) >= self.switch_cooldown - self.switch_eps
        cooldown_active = (asg >= 0) & (~sw_ratio_ok) & (last_sw > 0.0)

        att_ground = torch.gather(self.att_ground, 1, uf)
        att_air = torch.gather(self.att_air, 1, uf)

        # 目标单位槽（无效列为 0，用列 mask 屏蔽）
        ue = opp_map
        tgt_alive = torch.gather(alive, 1, ue) & opp_mask
        tgt_targetable = torch.gather(self.targetable, 1, ue)
        tgt_air = torch.gather(self.domain_air, 1, ue)
        tgt_x = torch.gather(self.x, 1, ue)
        tgt_y = torch.gather(self.y, 1, ue)
        tgt_zone = self._zone_ok(tgt_alive, tgt_x, tgt_y)
        domain_ok = torch.where(tgt_air.unsqueeze(1), att_air.unsqueeze(2), att_ground.unsqueeze(2))
        base = attacker_alive.unsqueeze(2) & tgt_alive.unsqueeze(1) & tgt_targetable.unsqueeze(1) & tgt_zone.unsqueeze(1) & domain_ok

        same_as_assigned = asg.unsqueeze(2) == ue.unsqueeze(1)
        cur_clamped = cur.clamp(min=0)
        cur_alive = torch.gather(alive, 1, cur_clamped) & (cur >= 0)
        cur_targetable = torch.gather(self.targetable, 1, cur_clamped)
        cur_air = torch.gather(self.domain_air, 1, cur_clamped)
        cur_x = torch.gather(self.x, 1, cur_clamped)
        cur_y = torch.gather(self.y, 1, cur_clamped)
        cur_zone = self._zone_ok(cur_alive, cur_x, cur_y)
        cur_domain_ok = torch.where(cur_air, att_air, att_ground)
        cur_valid = cur_alive & cur_targetable & cur_zone & cur_domain_ok

        tgt_threat = torch.gather(threat, 1, ue)
        cur_threat = torch.gather(threat, 1, cur_clamped)
        upgrade_ok = tgt_threat.unsqueeze(1) >= cur_threat.unsqueeze(2) * self.upgrade_threshold - 1e-9

        switch_blocked = cooldown_active.unsqueeze(2) & (~same_as_assigned) & (~(upgrade_ok | (~cur_valid.unsqueeze(2))))

        legal_pairs = base & (~switch_blocked)
        mask = torch.zeros(B, own_cap, opp_cap + 1 + self.n_dir, dtype=torch.bool, device=dev)
        mask[:, :, 0] = attacker_alive
        mask[:, :, 1 : opp_cap + 1] = legal_pairs
        if self.n_dir:
            mask[:, :, opp_cap + 1 :] = attacker_alive.unsqueeze(-1)
        return mask

    # ------------------------------------------------------------------ 命令应用
    def _apply_assignments(self, unit_positions_slot: torch.Tensor, target_slots: torch.Tensor, is_friendly: bool, active: torch.Tensor):
        """把 (B,K) 槽位 → 目标 unit slot（-1 清空）写入分配字段，返回 (switched, cleared, changed) 掩码。"""
        # unit_positions_slot: (B,K) unit slot index
        # 有效性由调用方保证（目标已合法）；这里负责更新与切换统计
        t_exp = self.t.unsqueeze(1).expand_as(target_slots)
        prev = torch.gather(self.assigned, 1, unit_positions_slot)
        switched = (prev >= 0) & (target_slots >= 0) & (prev != target_slots)
        cleared = (prev >= 0) & (target_slots < 0)
        changed = prev != target_slots
        self.assigned.scatter_(1, unit_positions_slot, target_slots)
        self.current.scatter_(1, unit_positions_slot, target_slots)
        if is_friendly:
            pass
        sc_old = torch.gather(self.switch_count, 1, unit_positions_slot)
        sc_new = sc_old + switched.float()
        self.switch_count.scatter_(1, unit_positions_slot, sc_new)
        lst_old = torch.gather(self.last_switch_time, 1, unit_positions_slot)
        self.last_switch_time.scatter_(1, unit_positions_slot, torch.where(changed, t_exp, lst_old))
        return switched, cleared, changed

    def _script_enemy(self, active: torch.Tensor):
        """脚本敌人：每个敌方进攻单位攻击最近的合法己方单位（与 CPU 脚本策略一致）。"""
        B, F, E, N = self.B, self.F, self.E, self.N
        alive = self.alive
        enemy_attacker = alive & self.enemy_slot & active.unsqueeze(1)
        # 可攻击的敌方单位（有 attackable_domains）
        enemy_attacker = enemy_attacker & (self.att_ground | self.att_air)
        # 候选 friendly：alive & targetable & zone
        friendly_alive = alive & self.friendly_slot
        zone_ok = self._zone_ok(friendly_alive, self.x, self.y) & self.targetable
        cand = friendly_alive & zone_ok  # (B,N) 仅 friendly 槽位有效

        # 距离矩阵 (B, E, N) 对敌方攻击者 vs 友好单位
        ex = self.x[:, self.F : self.F + E].unsqueeze(-1)  # (B,E,1)
        ey = self.y[:, self.F : self.F + E].unsqueeze(-1)
        fx = self.x.unsqueeze(1)  # (B,1,N)
        fy = self.y.unsqueeze(1)
        dist = torch.sqrt((ex - fx) ** 2 + (ey - fy) ** 2 + 1e-12)
        # 每个敌人对不同目标的域/区域合法性
        e_att_ground = self.att_ground[:, self.F : self.F + E].unsqueeze(-1)
        e_att_air = self.att_air[:, self.F : self.F + E].unsqueeze(-1)
        tgt_air = self.domain_air.unsqueeze(1)
        domain_ok = torch.where(tgt_air, e_att_air, e_att_ground)
        valid = cand.unsqueeze(1) & domain_ok & (torch.arange(N, device=self.device).unsqueeze(0).unsqueeze(0) < F)
        # 与 CPU 脚本一致：优先攻击机动防守单位，全部机动单位被消灭后才攻击中心保护对象
        mobile_valid = valid & self.is_mobile.unsqueeze(1)
        valid = torch.where(mobile_valid.any(dim=2, keepdim=True), mobile_valid, valid)
        # 任何候选？
        cost = torch.where(valid, dist, torch.full_like(dist, 1e9))
        min_cost, idx = cost.min(dim=2)  # (B,E)
        has_cand = min_cost < 1e8
        target_slot = torch.where(has_cand, idx, torch.full_like(idx, -1))  # (B,E) unit slot (friendly slots)

        # 检查切换冷却（与 target_legal 一致）：非法则保留旧目标
        unit_slots = self.slot_ids[self.F : self.F + E].unsqueeze(0).expand(B, E)  # (B,E)
        prev = torch.gather(self.assigned, 1, unit_slots)
        last_sw = torch.gather(self.last_switch_time, 1, unit_slots)
        cd_active = (prev >= 0) & (last_sw >= 0.0) & ((self.t.unsqueeze(1) - last_sw) < self.switch_cooldown - self.switch_eps)
        # 例外：当前目标已不合法，或新目标威胁 >= 当前威胁*upgrade
        cur_valid = self._target_ok_at_units(prev, alive)
        threat = self._threat(self.hp, self.max_hp, self.type_idx)
        cur_safe = prev.clamp(min=0)
        new_threat = torch.gather(threat, 1, target_slot.clamp(min=0))
        cur_threat = torch.gather(threat, 1, cur_safe)
        upgrade_ok = new_threat >= cur_threat * self.upgrade_threshold - 1e-9
        can_switch = (~cd_active) | (~cur_valid) | upgrade_ok
        apply_mask = enemy_attacker[:, self.F : self.F + E] & has_cand & can_switch | (
            enemy_attacker[:, self.F : self.F + E] & (~has_cand) & (prev != -1)
        ) | (enemy_attacker[:, self.F : self.F + E] & has_cand & (~can_switch) & (prev == target_slot))
        # 简化：只有目标为空或可切换或目标不变才更新
        final_target = torch.where(apply_mask, target_slot, prev)
        # 只对存活的敌方攻击者应用
        mask_active = enemy_attacker[:, self.F : self.F + E]
        # 用 where 保留无效行
        final_target = torch.where(mask_active, final_target, prev)
        # 逐行应用（B*E 行，唯一 index）
        rows = self.env_ids.unsqueeze(1).expand(B, E)[mask_active]
        slots = unit_slots[mask_active]
        tgt = final_target[mask_active]
        if rows.numel() == 0:
            return
        prev_sel = prev[mask_active]
        switched = (prev_sel >= 0) & (tgt >= 0) & (prev_sel != tgt)
        changed = prev_sel != tgt
        self.assigned[rows, slots] = tgt
        self.current[rows, slots] = tgt
        self.switch_count[rows, slots] = self.switch_count[rows, slots] + switched.float()
        self.last_switch_time[rows, slots] = torch.where(
            changed, self.t[rows], self.last_switch_time[rows, slots]
        )

    def _target_ok_at_units(self, target_unit_slots: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        """检查目标 unit slot 是否可达（alive + targetable + zone + domain 由调用方另行判断）。"""
        ts = target_unit_slots.clamp(min=0)
        ok = torch.gather(alive, 1, ts) & (target_unit_slots >= 0)
        ok = ok & torch.gather(self.targetable, 1, ts)
        ok = ok & self._zone_ok(ok, torch.gather(self.x, 1, ts), torch.gather(self.y, 1, ts))
        return ok

    def _apply_actions(self, actions, own_map, own_mask, opp_map, action_mask, r_switch_pen, r_inv, r_inv_switch, r_direction=0.0):
        """解码一方动作并写入分配字段，返回该方命令类奖励（切换/非法/方向命令惩罚）。"""
        dev = self.device
        B = self.B
        actions = actions.to(dev).long()
        own_cap = own_map.shape[1]
        opp_cap = opp_map.shape[1]
        n_actions = opp_cap + 1 + self.n_dir
        a_idx = actions.clamp(min=0, max=n_actions - 1)
        row_valid = own_mask
        chosen_legal = torch.gather(action_mask, 2, a_idx.unsqueeze(-1)).squeeze(-1)
        rejected = row_valid & (~chosen_legal)
        is_dir = a_idx > opp_cap
        opp_cols = (a_idx - 1).clamp(min=0, max=max(0, opp_cap - 1))
        target_unit_slot = torch.gather(opp_map, 1, opp_cols)
        target_unit_slot = torch.where(
            (a_idx == 0) | is_dir, torch.full_like(target_unit_slot, -1), target_unit_slot
        )
        accept = row_valid & chosen_legal
        unit_slots = own_map
        prev = torch.gather(self.assigned, 1, unit_slots)
        tgt = torch.where(accept, target_unit_slot, prev)
        switched = accept & (prev >= 0) & (tgt >= 0) & (prev != tgt)
        changed = prev != tgt
        prev_dir = torch.gather(self.dir_index, 1, unit_slots)
        dir_idx = (a_idx - opp_cap - 1).clamp(min=0, max=max(0, self.n_dir - 1))
        dir_cmd = torch.where(is_dir, dir_idx, torch.full_like(dir_idx, -1))
        dir_new = torch.where(accept, dir_cmd, prev_dir)
        rows = self.env_ids.unsqueeze(1).expand(B, own_cap)[row_valid]
        cols = unit_slots[row_valid]
        tgt_v = tgt[row_valid]
        changed_flat = (changed & row_valid)[row_valid]
        dir_v = dir_new[row_valid]
        if rows.numel() > 0:
            self.assigned[rows, cols] = tgt_v
            self.current[rows, cols] = tgt_v
            self.dir_index[rows, cols] = dir_v
            self.switch_count[rows, cols] = self.switch_count[rows, cols] + (switched & row_valid)[row_valid].float()
            lst_old = self.last_switch_time[rows, cols]
            self.last_switch_time[rows, cols] = torch.where(changed_flat, self.t[rows], lst_old)
        invalid_sw = rejected & (a_idx > 0) & (~is_dir)
        penalty = r_switch_pen * switched.float().sum(dim=1)
        penalty = penalty + r_inv * rejected.float().sum(dim=1)
        penalty = penalty + (r_inv_switch - r_inv) * invalid_sw.float().sum(dim=1)
        if r_direction != 0.0:
            penalty = penalty + r_direction * (accept & is_dir).float().sum(dim=1)
        return penalty

    def step(self, actions: torch.Tensor, opponent_actions: Optional[torch.Tensor] = None):
        """actions: (B, own_cap) long，0=不分配，1..opp_cap=当前观察的对手槽位。

        默认（FRIENDLY）由策略控制己方、脚本控制敌方；attacker 模式（ENEMY）由策略控制敌方；
        策略对手模式（training.opponent_policy=true 或 attacker 模式）由 opponent_actions 控制另一方。
        """
        dev = self.device
        actions = actions.to(dev).long()
        B, F, E, N = self.B, self.F, self.E, self.N
        alive = self.alive
        obs = self._last_obs

        rw = deep_get(self.cfg, "reward", {}) or {}
        r_switch_pen = float(rw.get("switch_penalty", -0.5))
        r_inv = float(rw.get("invalid_command", -1.0))
        r_inv_switch = float(rw.get("invalid_switch", -1.0))
        r_time = float(rw.get("time_penalty_per_second", -0.02))
        r_enemy_kill = float(rw.get("enemy_kill", 10.0))
        r_ht_bonus = float(rw.get("high_threat_kill_bonus", 5.0))
        r_friendly_loss = float(rw.get("friendly_loss", -10.0))
        r_break = float(rw.get("breakthrough", -20.0))
        r_defend_fail = float(rw.get("defend_fail", -30.0))
        r_win = float(rw.get("win_bonus", 20.0))
        r_lose = float(rw.get("lose_penalty", -20.0))
        r_damage = float(rw.get("damage_dealt", 0.0))
        r_damage_value = float(rw.get("damage_value_weight", 0.0))
        r_overkill = float(rw.get("overkill_penalty", 0.0))
        r_direction = float(rw.get("direction_command", 0.0))
        r_enemy_expelled = float(rw.get("enemy_expelled", 0.0))
        r_defender_outside = float(rw.get("defender_outside_defend", 0.0))
        r_attacker_in_warning = float(rw.get("attacker_in_warning", 0.0))
        r_attacker_outside = float(rw.get("attacker_outside_warning", 0.0))
        r_protect_loss = float(rw.get("protected_target_lost", 0.0))
        # 价值型奖励：击毁敌方单位价值奖励/己方单位损失代价；时间项按阵营分别计算
        r_enemy_value = float(rw.get("enemy_value", 0.0))
        r_own_loss_cost = float(rw.get("own_loss_cost", 0.0))
        r_defender_time = float(rw.get("defender_time_bonus", 0.0))
        r_attacker_time = float(rw.get("attacker_time_penalty", 0.0))
        use_norm = bool(rw.get("normalize", True))
        norm_scale = max(1e-6, float(rw.get("normalize_scale", 30.0)))

        # ---------- 1) 解码 + 校验命令 ----------
        if self.policy_opponent:
            self_persp = self._persp[True] if self.controlled_enemy else self._persp[False]
            opp_persp = self._persp[False] if self.controlled_enemy else self._persp[True]
            if opponent_actions is None:
                raise ValueError("策略对手模式必须传入 opponent_actions")
            reward = self._apply_actions(
                actions, self_persp["own_map"], self_persp["own_mask"], self_persp["opp_map"], obs["action_mask"],
                r_switch_pen, r_inv, r_inv_switch, r_direction,
            )
            self._apply_actions(
                opponent_actions, opp_persp["own_map"], opp_persp["own_mask"], opp_persp["opp_map"],
                self._last_opp_obs["action_mask"], r_switch_pen, r_inv, r_inv_switch,
            )
        else:
            pf = self._persp[False]
            reward = self._apply_actions(
                actions, pf["own_map"], pf["own_mask"], pf["opp_map"], obs["action_mask"],
                r_switch_pen, r_inv, r_inv_switch, r_direction,
            )

        # ---------- 2) 推进 ticks 直到下一个周期决策或全部终止 ----------
        active = torch.ones(self.B, dtype=torch.bool, device=dev)  # 本 step 内尚未终止
        done_now = torch.zeros(self.B, dtype=torch.bool, device=dev)
        reason_final = torch.full((self.B,), TERM_NONE, dtype=torch.long, device=dev)
        breakthrough_happened = torch.zeros(self.B, dtype=torch.bool, device=dev)

        # 固定推进 ticks_per_step 个 tick（不逐 tick 检查 active.any()，避免 GPU 每个 tick 同步一次）
        for _tick in range(self.ticks_per_step):
            trace_active = self.trace_enabled and bool(active[0])
            prev_alive0 = self.alive[0].clone() if trace_active else None
            tick_reward, tick_break, tick_done, tick_reason = self._tick(
                active, r_enemy_kill, r_ht_bonus, r_friendly_loss, r_break, r_time, r_damage,
                r_enemy_expelled, r_defender_outside, r_attacker_in_warning, r_protect_loss,
                r_attacker_outside, r_enemy_value, r_own_loss_cost, r_defender_time, r_attacker_time,
                r_damage_value, r_overkill,
            )
            reward = reward + tick_reward
            breakthrough_happened |= tick_break
            done_now |= tick_done
            reason_final = torch.where(tick_done, tick_reason, reason_final)
            active = active & (~tick_done)
            if trace_active:
                self._record_trace_tick(prev_alive0, tick_break)

        # ---------- 3) 回合终止：终局奖励 + 自动重置 ----------
        # 新规则：保护对象被毁=防守失败(lose)，全歼敌方=防守胜利(win)，超时按配置判防守胜利。
        r_lose_term = r_defend_fail if self.has_protected else r_lose
        timeout_term = (-r_win if self.controlled_enemy else r_win) if self.timeout_defender_win else 0.0
        term_bonus = torch.zeros(self.B, dtype=self.dtype, device=dev)
        if self.controlled_enemy:
            # 攻击方视角：防守方胜利=攻击方失败，保护对象被毁/（旧规则突破）=攻击方胜利
            term_bonus = torch.where(done_now & (reason_final == TERM_WIN), torch.full_like(term_bonus, -r_win), term_bonus)
            term_bonus = torch.where(done_now & (reason_final == TERM_LOSE), torch.full_like(term_bonus, -r_lose_term), term_bonus)
            term_bonus = torch.where(done_now & (reason_final == TERM_BREAKTHROUGH), torch.full_like(term_bonus, -r_defend_fail), term_bonus)
            if timeout_term != 0.0:
                term_bonus = torch.where(done_now & (reason_final == TERM_TIMEOUT), torch.full_like(term_bonus, timeout_term), term_bonus)
        else:
            term_bonus = torch.where(done_now & (reason_final == TERM_WIN), torch.full_like(term_bonus, r_win), term_bonus)
            term_bonus = torch.where(done_now & (reason_final == TERM_LOSE), torch.full_like(term_bonus, r_lose_term), term_bonus)
            term_bonus = torch.where(done_now & (reason_final == TERM_BREAKTHROUGH), torch.full_like(term_bonus, r_defend_fail), term_bonus)
            if timeout_term != 0.0:
                term_bonus = torch.where(done_now & (reason_final == TERM_TIMEOUT), torch.full_like(term_bonus, timeout_term), term_bonus)
        reward = reward + term_bonus

        # 回合结束前的战场快照（重置前记录，供评估统计）
        time_snapshot = self.t.clone()
        alive_snapshot = self.alive
        friendly_alive = (alive_snapshot & self.friendly_slot.unsqueeze(0) & self.is_mobile).sum(dim=1)
        enemy_alive = (alive_snapshot & self.enemy_slot.unsqueeze(0)).sum(dim=1)
        enemy_killed = (self.init_enemy - enemy_alive).clamp(min=0)
        friendly_lost = (self.init_friendly - friendly_alive).clamp(min=0)
        has_prot_now = self.is_protected.any(dim=1)
        prot_hp_snapshot = torch.where(
            has_prot_now,
            ((self.hp / self.max_hp.clamp(min=1e-9)) * self.is_protected.to(self.dtype)).sum(dim=1),
            torch.ones_like(self.t),
        )
        friendly_val_lost_snapshot = self.ep_friendly_value_lost.clone()
        enemy_val_lost_snapshot = self.ep_enemy_value_lost.clone()
        friendly_mobile_val_lost_snapshot = self.ep_friendly_mobile_value_lost.clone()
        enemy_mobile_val_lost_snapshot = self.ep_enemy_mobile_value_lost.clone()
        init_friendly_snapshot = self.init_friendly.clone()
        init_enemy_snapshot = self.init_enemy.clone()

        # 未终止的环境：脚本对手在 step 末尾（t = 决策时刻）重新选目标
        if not self.policy_opponent:
            self._script_enemy(active)
        # 已终止环境：记录结果后重置（与 CPU VecEnv 自动 reset 一致）
        done_envs = torch.nonzero(done_now, as_tuple=False).flatten()
        if done_envs.numel() > 0:
            new_seeds = [int(self._seed_rng.integers(0, 2**31 - 1)) for _ in range(int(done_envs.numel()))]
            self._reset_envs(done_envs, new_seeds)
            if not self.policy_opponent:
                self._script_enemy(torch.zeros(self.B, dtype=torch.bool, device=dev).scatter_(0, done_envs, True))

        if use_norm:
            reward = reward / norm_scale

        obs = self._observe()
        self._last_obs = obs
        if self.controlled_enemy:
            won = done_now & (reason_final == TERM_LOSE)
            if self.breakthrough_ends:
                won = won | (done_now & (reason_final == TERM_BREAKTHROUGH))
        else:
            won = done_now & (reason_final == TERM_WIN)
            if self.timeout_defender_win:
                won = won | (done_now & (reason_final == TERM_TIMEOUT))
        info = {
            "done_reason": torch.where(done_now, reason_final, torch.full_like(reason_final, TERM_NONE)),
            "won": won,
            "done_envs": done_envs,
            "breakthrough": breakthrough_happened,
            "time": time_snapshot,
            "friendly_alive": friendly_alive,
            "enemy_alive": enemy_alive,
            "init_friendly": init_friendly_snapshot,
            "init_enemy": init_enemy_snapshot,
            "enemy_killed": enemy_killed,
            "friendly_lost": friendly_lost,
            "protected_hp": prot_hp_snapshot,
            # 回合结束时双方累计损失价值（friendly=防守方，enemy=攻击方）
            "friendly_value_lost": friendly_val_lost_snapshot,
            "enemy_value_lost": enemy_val_lost_snapshot,
            "friendly_mobile_value_lost": friendly_mobile_val_lost_snapshot,
            "enemy_mobile_value_lost": enemy_mobile_val_lost_snapshot,
        }
        return obs, reward, done_now, info

    # ------------------------------------------------------------------ 单 tick
    def _tick(
        self, active: torch.Tensor, r_enemy_kill, r_ht_bonus, r_friendly_loss, r_break, r_time, r_damage=0.0,
        r_enemy_expelled=0.0, r_defender_outside=0.0, r_attacker_in_warning=0.0, r_protect_loss=0.0,
        r_attacker_outside=0.0, r_enemy_value=0.0, r_own_loss_cost=0.0, r_defender_time=0.0, r_attacker_time=0.0,
        r_damage_value=0.0, r_overkill=0.0,
    ):
        dev = self.device
        B, F, E, N = self.B, self.F, self.E, self.N
        act = active
        act2 = act.unsqueeze(1)  # (B,1)
        alive = self.alive
        enemy_slot = self.enemy_slot.unsqueeze(0)

        # 1) 时间推进
        self.t = self.t + self.dt * act.float()

        # 2) 冷却推进（float32 误差内归零）
        cd_new = (self.cd_remaining - self.dt).clamp(min=0.0)
        cd_new = torch.where(cd_new < self.cd_zero_eps, torch.zeros_like(cd_new), cd_new)
        self.cd_remaining = torch.where(alive & act2, cd_new, self.cd_remaining)

        # 3) 目标有效性检查
        thr = self._threat(self.hp, self.max_hp, self.type_idx)
        cur = self.current
        cur_clamped = cur.clamp(min=0)
        tgt_alive = torch.gather(alive, 1, cur_clamped)
        tgt_targetable = torch.gather(self.targetable, 1, cur_clamped)
        tgt_air = torch.gather(self.domain_air, 1, cur_clamped)
        att_ok = torch.where(tgt_air, self.att_air, self.att_ground)
        tgt_zone = self._zone_ok(tgt_alive, torch.gather(self.x, 1, cur_clamped), torch.gather(self.y, 1, cur_clamped))
        # 敌方/己方阵营：current 指向的单位必须在另一阵营（friendly slot 只能指向 enemy slot，反之）
        same_team = self.enemy_slot.unsqueeze(0) == enemy_slot  # (B,N) => 当前单位与目标是否同阵营需按目标槽判断
        # 由于槽位固定：己方单位 slot<F 只能打 enemy slot（>=F），敌方反之
        cur_is_enemy_slot = cur_clamped >= F
        # 己方攻击者（slot<F）只能打敌方槽位（>=F），敌方反之
        cur_team_ok = (cur_is_enemy_slot != enemy_slot) | (cur < 0)
        valid_cur = (cur < 0) | (tgt_alive & tgt_targetable & att_ok & tgt_zone & cur_team_ok)
        clear_mask = alive & act2 & (cur >= 0) & (~valid_cur)
        self.assigned = torch.where(clear_mask, torch.full_like(self.assigned, -1), self.assigned)
        self.current = torch.where(clear_mask, torch.full_like(self.current, -1), self.current)

        # 4) 移动阶段
        has_target = self.current >= 0
        cur2 = self.current.clamp(min=0)
        tx = torch.gather(self.x, 1, cur2)
        ty = torch.gather(self.y, 1, cur2)
        dx = tx - self.x
        dy = ty - self.y
        dist_t = torch.sqrt(dx * dx + dy * dy + 1e-12)
        can_move = alive & act2 & (self.speed > 0)
        # 4a) 追击目标
        want_t = has_target & (dist_t > self.attack_range + self.move_eps)
        step_t = torch.minimum(self.speed * self.dt, (dist_t - self.attack_range).clamp(min=0.0))
        dir_x = dx / dist_t
        dir_y = dy / dist_t
        # 4b) 敌方无目标自动推进
        cdx = self.center_x - self.x
        cdy = self.center_y - self.y
        dist_c = torch.sqrt(cdx * cdx + cdy * cdy + 1e-12)
        is_enemy_unit = enemy_slot.expand(B, N)
        want_adv = (~has_target) & is_enemy_unit & self.enemy_advance & (self.speed > 0)
        step_a = torch.minimum(self.speed * self.dt, dist_c)
        dirx_a = cdx / dist_c
        diry_a = cdy / dist_c

        move_t = can_move & want_t
        move_a = can_move & want_adv

        # 4c) 飞/边打边撤：fire_on_move 且在射程内、位于防御圈外 → 向中心退到防御圈
        friendly_w = (~enemy_slot).expand(B, N)
        in_range_t = has_target & (~want_t)
        outside_def = dist_c > self.defend_radius + 1e-9
        want_fallback = can_move & friendly_w & outside_def & (
            (in_range_t & self.fire_on_move)
            | ((~has_target) & self.friendly_return_to_defend)
        )
        stop_radius = torch.full_like(dist_c, self.defend_radius)
        step_fb = torch.minimum(self.speed * self.dt, (dist_c - stop_radius).clamp(min=0.0))
        dirx_fb = cdx / dist_c
        diry_fb = cdy / dist_c
        move_fb = can_move & want_fallback

        # 4d) 攻击方边打边进：fire_on_move 的敌方单位在射程内且位于防御圈外 → 向中心推进
        enemy_w = enemy_slot.expand(B, N)
        want_push = can_move & enemy_w & outside_def & in_range_t & self.fire_on_move
        step_push = torch.minimum(self.speed * self.dt, dist_c)
        move_push = can_move & want_push

        # 4e) 显式方向命令：优先于其他移动；前方走廊内存在任意存活单位（敌我均算）则停止前进
        dir_active = (self.dir_index >= 0) & can_move
        if self.n_dir > 0:
            di = self.dir_index.clamp(min=0, max=self.n_dir - 1)
            ux = torch.gather(self.dir_x.unsqueeze(0).expand(B, -1), 1, di)
            uy = torch.gather(self.dir_y.unsqueeze(0).expand(B, -1), 1, di)
            ox = self.x.unsqueeze(1) - self.x.unsqueeze(2)  # [i,j] = x_j - x_i
            oy = self.y.unsqueeze(1) - self.y.unsqueeze(2)
            ux2 = ux.unsqueeze(2)
            uy2 = uy.unsqueeze(2)
            forward = ox * ux2 + oy * uy2
            lateral = torch.abs(-ox * uy2 + oy * ux2)
            other_alive = alive.unsqueeze(1) & (~self._eye_mask)
            in_corridor = other_alive & (forward >= -self.dir_eps) & (
                forward <= self.direction_block_distance + self.dir_eps
            ) & (lateral <= self.direction_block_half_width + self.dir_eps)
            blocked = (in_corridor & (self.direction_block_distance > 0.0)).any(dim=2)
            move_dir = dir_active & (~blocked)
            dir_nx = self.x + ux * self.speed * self.dt
            dir_ny = self.y + uy * self.speed * self.dt
        else:
            ux = uy = None
            blocked = torch.zeros_like(dir_active)
            move_dir = torch.zeros_like(dir_active)
            dir_nx = self.x
            dir_ny = self.y

        nx = torch.where(
            move_t,
            self.x + dir_x * step_t,
            torch.where(
                move_a,
                self.x + dirx_a * step_a,
                torch.where(
                    move_fb,
                    self.x + dirx_fb * step_fb,
                    torch.where(move_push, self.x + dirx_a * step_push, self.x),
                ),
            ),
        )
        ny = torch.where(
            move_t,
            self.y + dir_y * step_t,
            torch.where(
                move_a,
                self.y + diry_a * step_a,
                torch.where(
                    move_fb,
                    self.y + diry_fb * step_fb,
                    torch.where(move_push, self.y + diry_a * step_push, self.y),
                ),
            ),
        )
        nx = torch.where(move_dir, dir_nx, nx)
        ny = torch.where(move_dir, dir_ny, ny)
        nx = nx.clamp(min=self.min_x, max=self.max_x)
        ny = ny.clamp(min=self.min_y, max=self.max_y)
        dir_changed = torch.abs(nx - self.x) > 1e-12
        dir_changed = dir_changed | (torch.abs(ny - self.y) > 1e-12)
        moved = (
            ((move_t | move_a | move_fb | move_push) & (~dir_active))
            | (move_dir & dir_changed)
        ) & act2
        self.x = torch.where(moved, nx, self.x)
        self.y = torch.where(moved, ny, self.y)

        # 5) 开火（移动后重新计算距离）
        cur3 = self.current.clamp(min=0)
        tx2 = torch.gather(self.x, 1, cur3)
        ty2 = torch.gather(self.y, 1, cur3)
        dist_fire = torch.sqrt((self.x - tx2) ** 2 + (self.y - ty2) ** 2 + 1e-12)
        fire = (
            alive & act2 & (self.current >= 0) & (self.cd_remaining <= self.cd_zero_eps)
            & (dist_fire <= self.attack_range + self.fire_eps)
            & (self.fire_on_move | (~moved))
        )
        # 同时结算伤害（按 attacker slot 顺序：己方槽在前=id 升序，敌方在后）
        A = torch.zeros(B, N, N, dtype=self.dtype, device=dev)
        fire_dmg = torch.where(fire, self.damage, torch.zeros_like(self.damage))
        A.scatter_(2, cur3.unsqueeze(-1), fire_dmg.unsqueeze(-1))
        # 只保留 active 环境本 tick 的伤害
        A = torch.where(act2.unsqueeze(-1), A, torch.zeros_like(A))
        hp_before = self.hp
        cum = A.cumsum(dim=1)
        excl = cum - A
        room = (hp_before.unsqueeze(1) - excl).clamp(min=0.0)
        dealt = torch.minimum(A, room)  # (B,N_att,N_tgt)
        total = dealt.sum(dim=1)  # (B,N)
        hp_after = (hp_before - total).clamp(min=0.0)
        # 死亡与击杀归属
        died = (hp_before > 0) & (hp_after <= 0) & act2
        dealt_pos = dealt > 1e-9
        # 每个目标的最后一击者（最大 attacker index）
        has_hit = dealt_pos.any(dim=1)  # (B,N)
        killer_idx = (dealt_pos.float() * torch.arange(1, N + 1, device=dev, dtype=self.dtype).unsqueeze(0).unsqueeze(-1)).max(dim=1).values.long() - 1
        killer_idx = killer_idx.clamp(min=0)
        kills_add = torch.zeros(B, N, dtype=self.dtype, device=dev)
        kill_cols = died & has_hit
        kills_add.scatter_add_(1, killer_idx, kill_cols.to(self.dtype))
        self.kills = self.kills + kills_add
        dmg_dealt_add = dealt.sum(dim=2)
        self.damage_dealt = self.damage_dealt + dmg_dealt_add
        self.hp = torch.where(act2, hp_after, self.hp)
        self.cd_remaining = torch.where(fire, self.attack_cooldown, self.cd_remaining)
        # 死亡清理
        self.assigned = torch.where(died, torch.full_like(self.assigned, -1), self.assigned)
        self.current = torch.where(died, torch.full_like(self.current, -1), self.current)
        self.dir_index = torch.where(died, torch.full_like(self.dir_index, -1), self.dir_index)

        # 死亡奖励：threat 采用 hp=0 后的值（与 CPU 一致）
        thr_after = self._threat(self.hp, self.max_hp, self.type_idx)
        enemy_w = enemy_slot.expand(B, N)
        died_enemy = died & enemy_w
        died_friendly = died & (~enemy_w)
        # 回合累计损失价值：敌方（攻击方）损失 / 己方（防守方，含保护目标）损失，另记纯机动单位
        died_val = self.value * died.to(self.dtype)
        mobile_f = self.is_mobile.to(self.dtype)
        self.ep_friendly_value_lost = self.ep_friendly_value_lost + (died_val * died_friendly.to(self.dtype)).sum(dim=1)
        self.ep_enemy_value_lost = self.ep_enemy_value_lost + (died_val * died_enemy.to(self.dtype)).sum(dim=1)
        self.ep_friendly_mobile_value_lost = self.ep_friendly_mobile_value_lost + (
            died_val * died_friendly.to(self.dtype) * mobile_f
        ).sum(dim=1)
        self.ep_enemy_mobile_value_lost = self.ep_enemy_mobile_value_lost + (
            died_val * died_enemy.to(self.dtype) * mobile_f
        ).sum(dim=1)
        if self.controlled_enemy:
            # 攻击方视角：击毁防守方得正分，己方（敌方单位）损失得负分
            high_kill = died_friendly & (thr_after >= self.high_threat_threshold)
            tick_reward = (-r_friendly_loss) * died_friendly.float().sum(dim=1)
            tick_reward = tick_reward + r_ht_bonus * high_kill.float().sum(dim=1)
            tick_reward = tick_reward + (-r_enemy_kill) * died_enemy.float().sum(dim=1)
        else:
            high_kill = died_enemy & (thr_after >= self.high_threat_threshold)
            tick_reward = r_enemy_kill * died_enemy.float().sum(dim=1)
            tick_reward = tick_reward + r_ht_bonus * high_kill.float().sum(dim=1)
            tick_reward = tick_reward + r_friendly_loss * died_friendly.float().sum(dim=1)
        if r_enemy_value != 0.0 or r_own_loss_cost != 0.0:
            # 价值型奖励（按视角）：击毁敌方单位得敌方价值分，己方单位损失扣己方价值代价
            friendly_w = ~enemy_w
            if self.controlled_enemy:
                foe_val = (died_val * (died & friendly_w).to(self.dtype)).sum(dim=1)
                own_val = (died_val * died_enemy.to(self.dtype)).sum(dim=1)
            else:
                foe_val = (died_val * died_enemy.to(self.dtype)).sum(dim=1)
                own_val = (died_val * (died & friendly_w).to(self.dtype)).sum(dim=1)
            tick_reward = tick_reward + r_enemy_value * foe_val - r_own_loss_cost * own_val
        if r_damage != 0.0:
            # 行动方造成的有效伤害（dealt 已按目标剩余血量截断，溢出伤害不计）
            if self.controlled_enemy:
                own_dealt = dealt[:, self.enemy_slot, :].sum(dim=(1, 2))
            else:
                own_dealt = dealt[:, self.friendly_slot, :].sum(dim=(1, 2))
            tick_reward = tick_reward + r_damage * own_dealt
        if r_damage_value != 0.0:
            # 价值加权伤害塑形：按目标 价值/最大HP 折算每点有效伤害，满血击毁累计等于目标价值
            tgt_val_per_hp = (self.value / self.max_hp.clamp(min=1e-9)).unsqueeze(1)
            own_rows = self.enemy_slot if self.controlled_enemy else self.friendly_slot
            own_dealt_value = (dealt[:, own_rows, :] * tgt_val_per_hp).sum(dim=(1, 2))
            tick_reward = tick_reward + r_damage_value * own_dealt_value
        if r_overkill != 0.0:
            # 同时结算中超出目标剩余血量的溢出伤害惩罚，鼓励避免过量集火
            a_total = A.sum(dim=1)  # (B, N) 目标槽位收到的总伤害
            overkill_pts = (a_total - hp_before).clamp(min=0.0)
            if self.controlled_enemy:
                own_overkill = (overkill_pts * (~enemy_w).to(self.dtype)).sum(dim=1)
            else:
                own_overkill = (overkill_pts * enemy_w.to(self.dtype)).sum(dim=1)
            tick_reward = tick_reward - r_overkill * own_overkill
        if r_protect_loss != 0.0 and self.has_secondary:
            died_secondary = (died & self.is_secondary & (~enemy_w)).float().sum(dim=1)
            if self.controlled_enemy:
                tick_reward = tick_reward + (-r_protect_loss) * died_secondary
            else:
                tick_reward = tick_reward + r_protect_loss * died_secondary
        tick_reward = tick_reward + r_time * self.dt * act.float()
        if r_defender_time != 0.0 or r_attacker_time != 0.0:
            # 防守方按防守时间获得奖励；攻击方按攻击时间被扣分
            if self.controlled_enemy:
                tick_reward = tick_reward - r_attacker_time * self.dt * act.float()
            else:
                tick_reward = tick_reward + r_defender_time * self.dt * act.float()

        # 6) 区域归属与事件
        alive2 = self.alive
        dist_c2 = self._dist_center(self.x, self.y)
        inside = dist_c2 <= self.warning_radius + 1e-9
        prev_state = self.area_state
        new_state = torch.where(
            inside,
            torch.ones_like(prev_state),
            torch.where(prev_state == 1, torch.full_like(prev_state, 2), prev_state),
        )
        self.area_state = torch.where(act2, new_state, self.area_state)
        became_in = inside & (prev_state != 1)
        left = (~inside) & (prev_state == 1)
        inside_since_new = torch.where(
            inside & became_in,
            self.t.unsqueeze(1).expand_as(self.inside_since),
            torch.where(left, torch.full_like(self.inside_since, -1.0), self.inside_since),
        )
        self.inside_since = torch.where(alive2 & act2, inside_since_new, self.inside_since)

        # 预警圈交互塑形：按行动方视角（controlled_enemy 表示控制攻击方）
        if r_enemy_expelled != 0.0 or r_attacker_in_warning != 0.0 or r_defender_outside != 0.0 or r_attacker_outside != 0.0:
            friendly_w = ~enemy_w
            enemy_inside = (alive2 & enemy_w & inside & act2).float().sum(dim=1)
            enemy_outside = (alive2 & enemy_w & (~inside) & act2).float().sum(dim=1)
            left_enemy = (alive2 & enemy_w & left & act2).float().sum(dim=1)
            outside_defend = (
                alive2 & friendly_w & self.is_mobile & act2
                & (dist_c2 > self.defend_radius + 1e-9)
            ).float().sum(dim=1)
            if self.controlled_enemy:
                tick_reward = tick_reward - r_enemy_expelled * left_enemy
                tick_reward = tick_reward + r_attacker_in_warning * enemy_inside * self.dt
                tick_reward = tick_reward - r_attacker_outside * enemy_outside * self.dt
                tick_reward = tick_reward - r_defender_outside * outside_defend * self.dt
            else:
                tick_reward = tick_reward + r_enemy_expelled * left_enemy
                tick_reward = tick_reward - r_attacker_in_warning * enemy_inside * self.dt
                tick_reward = tick_reward + r_attacker_outside * enemy_outside * self.dt
                tick_reward = tick_reward + r_defender_outside * outside_defend * self.dt

        # 突破（敌方进入防守区）：事件仅用于统计；新规则下不再判负，也不逐 tick 扣分
        in_defend = alive2 & enemy_w & act2 & (dist_c2 <= self.defend_radius + 1e-9)
        breakthrough = in_defend.any(dim=1)

        # 7) 终止判定（优先级 win > lose > (兼容旧规则) breakthrough > timeout）
        alive_enemy_any = (alive2 & enemy_w).any(dim=1)
        is_win = act & (~alive_enemy_any)
        if self.has_protected:
            protected_any = (alive2 & self.is_protected).any(dim=1)
            is_lose = act & (~protected_any) & (~is_win)
        else:
            alive_friendly_any = (alive2 & (~enemy_w)).any(dim=1)
            is_lose = act & (~alive_friendly_any) & (~is_win)
        if self.attacker_wins_on_defender_wipe:
            alive_mobile_friendly_any = (alive2 & (~enemy_w) & self.is_mobile).any(dim=1)
            is_lose = is_lose | (act & (~is_win) & (~alive_mobile_friendly_any))
        if self.breakthrough_ends:
            is_break = act & (~is_win) & (~is_lose) & breakthrough
        else:
            is_break = torch.zeros_like(is_win)
        is_timeout = act & (~is_win) & (~is_lose) & (~is_break) & (self.t >= self.max_time - self.timeout_eps)
        done = is_win | is_lose | is_break | is_timeout
        reason = torch.full((B,), TERM_NONE, dtype=torch.long, device=dev)
        reason = torch.where(is_win, torch.full_like(reason, TERM_WIN), reason)
        reason = torch.where(is_lose, torch.full_like(reason, TERM_LOSE), reason)
        reason = torch.where(is_break, torch.full_like(reason, TERM_BREAKTHROUGH), reason)
        reason = torch.where(is_timeout, torch.full_like(reason, TERM_TIMEOUT), reason)
        return tick_reward, breakthrough, done, reason

    # ------------------------------------------------------------------ 快照（用于正确性对照）
    def export_snapshot(self, env_i: int) -> Dict:
        """导出第 env_i 个环境的单位快照（按 unit slot 排序），便于与 CPU 模拟器逐一比对。"""
        out = {}
        for slot in range(self.N):
            if not bool(self.exists[env_i, slot]):
                continue
            team = Team.ENEMY if slot >= self.F else Team.FRIENDLY
            uid = (int(self.seeds[env_i]) * 0)  # placeholder, ids assigned by position below
            out[slot] = {
                "team": team.value,
                "type": self.type_names[int(self.type_idx[env_i, slot])],
                "x": float(self.x[env_i, slot]),
                "y": float(self.y[env_i, slot]),
                "hp": float(self.hp[env_i, slot]),
                "max_hp": float(self.max_hp[env_i, slot]),
                "speed": float(self.speed[env_i, slot]),
                "cd": float(self.cd_remaining[env_i, slot]),
                "attack_cd": float(self.attack_cooldown[env_i, slot]),
                "attack_range": float(self.attack_range[env_i, slot]),
                "damage": float(self.damage[env_i, slot]),
                "assigned": int(self.assigned[env_i, slot]),
                "current": int(self.current[env_i, slot]),
                "switch_count": float(self.switch_count[env_i, slot]),
                "last_switch_time": float(self.last_switch_time[env_i, slot]),
                "area_state": int(self.area_state[env_i, slot]),
                "kills": float(self.kills[env_i, slot]),
                "damage_dealt": float(self.damage_dealt[env_i, slot]),
                "alive": bool(self.alive[env_i, slot]),
            }
        return out
