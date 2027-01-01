"""Gymnasium 环境封装：AI 只在决策时刻给出攻击目标分配，模拟器自行推进。"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from ai.reward import RewardCalculator
from scheduler.decision_scheduler import DecisionScheduler

from .action import decode_action_commands, n_direction_actions, scripted_enemy_commands
from .battlefield import Battlefield
from .config import deep_get
from .observation import build_observation, observation_dims
from .scenario import generate_scenario
from .units import Team


class BattlefieldEnv(gym.Env):
    metadata = {"render.modes": ["human", "rgb_array"]}

    def __init__(self, cfg: Dict, scenario_name: Optional[str] = None):
        super().__init__()
        self.cfg = cfg
        self.scenario_name = scenario_name
        self.dims = observation_dims(cfg)
        self.n_directions = n_direction_actions(cfg)
        self.action_space = gym.spaces.MultiDiscrete(
            np.full(self.dims["max_friendly"], self.dims["max_enemy"] + 1 + self.n_directions, dtype=np.int64)
        )
        self._seed_rng = np.random.default_rng(int(deep_get(cfg, "meta.seed", 42)))
        self.reward_calc = RewardCalculator(cfg)
        self.field: Optional[Battlefield] = None
        self.dt = float(deep_get(cfg, "simulation.dt", 0.1))
        self.max_time = float(deep_get(cfg, "simulation.max_time", 120.0))
        self.decision_interval = float(deep_get(cfg, "decision.decision_interval", 2.0))
        self.scheduler: Optional[DecisionScheduler] = None
        self.obs: Optional[Dict] = None
        self.episode_seed: Optional[int] = None
        self.scenario_info: Dict = {}
        self.terminated = False
        self.terminal_reason = ""
        self.metrics: Dict = {}
        self.next_enemy_decision_time = 0.0

    # ---------- gymnasium API ----------
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        if seed is None:
            seed = int(self._seed_rng.integers(0, 2**31 - 1))
        self.episode_seed = int(seed)
        scenario = generate_scenario(self.cfg, seed, self.scenario_name)
        self.scenario_info = {"name": scenario["name"], "mission_type": scenario["mission_type"]}

        self.field = Battlefield(self.cfg)
        for item in scenario["units"]:
            self.field.create_unit(
                team=item["team"],
                type_name=item["type"],
                x=item["x"],
                y=item["y"],
                hp_scale=item.get("hp_scale", 1.0),
                speed_scale=item.get("speed_scale", 1.0),
                damage_scale=item.get("damage_scale", 1.0),
                value=item.get("value", None),
            )

        self.scheduler = DecisionScheduler(self.cfg)
        self.scheduler.mark_decided(0.0, "initial")
        self.next_enemy_decision_time = self.decision_interval

        # 开局敌方就位一次（选择攻击目标）
        self.field.apply_commands(scripted_enemy_commands(self.field))

        self.terminated = False
        self.terminal_reason = ""
        self.metrics = {
            "enemy_killed": 0,
            "friendly_lost": 0,
            "switches": 0,
            "invalid_commands": 0,
            "invalid_switches": 0,
            "episode_reward": 0.0,
            "decisions": 0,
        }
        self.obs = build_observation(self.field)
        info = {
            "scenario": self.scenario_info,
            "seed": self.episode_seed,
            "mission_type": self.scenario_info["mission_type"],
        }
        return self.obs, info

    def step(self, action):
        if self.terminated:
            raise RuntimeError("episode 已结束，请先 reset()")
        field = self.field
        obs_prev = self.obs
        t_start = field.t

        # 1) 解码 AI 命令（目标分配 / 方向移动）并应用
        friendly_ids = obs_prev["friendly_ids"]
        enemy_ids = obs_prev["enemy_ids"]
        friendly_slots = [field.units.get(int(fid)) for fid in friendly_ids]
        enemy_slots = [field.units.get(int(eid)) if int(eid) > 0 else None for eid in enemy_ids]
        target_commands, direction_commands = decode_action_commands(
            action, friendly_slots, enemy_slots, self.n_directions
        )
        cmd_events = field.apply_commands(target_commands)
        cmd_events.extend(field.apply_direction_commands(direction_commands))
        self._account_command_events(cmd_events)

        # 2) 推进模拟直到下一次决策或回合结束
        tick_events = []
        dt = self.dt
        decision_interval = self.decision_interval
        guard = 0
        while True:
            guard += 1
            if guard > 100000:
                raise RuntimeError("模拟推进未收敛：缺少决策触发条件")
            events = field.tick(dt)
            tick_events.extend(events)
            self._account_tick_events(events)
            self.terminal_reason = self._check_terminal()
            if self.terminal_reason:
                self.terminated = True
                break
            if field.t >= self.next_enemy_decision_time - 1e-9:
                field.apply_commands(scripted_enemy_commands(field))
                self.next_enemy_decision_time += decision_interval
            self.scheduler.notify(events)
            should, reason = self.scheduler.should_decide(field.t)
            if should:
                self.scheduler.mark_decided(field.t, reason)
                break

        elapsed = field.t - t_start
        reward = self.reward_calc.step_reward(cmd_events + tick_events, elapsed)
        if self.terminated:
            reward += self.reward_calc.terminal_reward(self.terminal_reason)
        reward = self.reward_calc.scale(reward)
        self.metrics["episode_reward"] += reward
        self.metrics["decisions"] += 1

        self.obs = build_observation(field)
        protected = field.protected_target
        info = {
            "scenario": self.scenario_info,
            "terminal_reason": self.terminal_reason,
            "metrics": dict(self.metrics),
            "time": field.t,
            "won": self.terminal_reason == "win"
            or (self.terminal_reason == "timeout" and field.timeout_defender_win),
            "protected_hp": (protected.hp / protected.max_hp)
            if protected is not None and protected.max_hp > 0
            else None,
        }
        return self.obs, reward, self.terminated, info

    # ---------- 内部 ----------
    def _check_terminal(self) -> str:
        field = self.field
        alive_enemies = [u for u in field.units.values() if u.alive and u.team is Team.ENEMY]
        if not alive_enemies:
            return "win"
        alive_mobile_friendlies = [
            u
            for u in field.units.values()
            if u.alive and u.team is Team.FRIENDLY and u.category.value == "MOBILE"
        ]
        protected = field.protected_target
        if protected is not None:
            if not protected.alive:
                return "lose"
            if field.attacker_wins_on_defender_wipe and not alive_mobile_friendlies:
                return "lose"
        else:
            if not alive_mobile_friendlies:
                return "lose"
        if field.breakthrough_ends_episode:
            for unit in alive_enemies:
                if field.in_defend_zone(unit):
                    return "breakthrough"
        if field.t >= self.max_time - 1e-9:
            return "timeout"
        return ""

    def _account_command_events(self, events):
        for event in events:
            if event.get("type") == "command_rejected":
                reason = event.get("reason")
                if reason == "switch_cooldown":
                    self.metrics["invalid_switches"] += 1
                else:
                    self.metrics["invalid_commands"] += 1
            elif event.get("type") == "command_accepted" and event.get("switched"):
                self.metrics["switches"] += 1

    def _account_tick_events(self, events):
        protected_type = self.field.protected_target_type
        for event in events:
            if event.get("type") == "unit_died":
                if event.get("team") == "ENEMY":
                    self.metrics["enemy_killed"] += 1
                elif event.get("team") == "FRIENDLY" and event.get("unit_type") != protected_type:
                    self.metrics["friendly_lost"] += 1
