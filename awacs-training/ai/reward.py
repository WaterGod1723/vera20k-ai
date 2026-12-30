"""可配置奖励函数（按背景文档 §8，对己方视角计算）。"""
from __future__ import annotations

from typing import Dict, Iterable

from environment.config import deep_get


class RewardCalculator:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        rw = deep_get(cfg, "reward", {}) or {}
        self.enemy_kill = float(rw.get("enemy_kill", 10.0))
        self.high_threat_bonus = float(rw.get("high_threat_kill_bonus", 5.0))
        self.high_threat_threshold = float(
            deep_get(cfg, "decision.high_threat_event_threshold", 4.0)
        )
        self.friendly_loss = float(rw.get("friendly_loss", -10.0))
        self.breakthrough = float(rw.get("breakthrough", -20.0))
        self.defend_fail = float(rw.get("defend_fail", -30.0))
        self.invalid_command = float(rw.get("invalid_command", -1.0))
        self.invalid_switch = float(rw.get("invalid_switch", -1.0))
        self.switch_penalty = float(rw.get("switch_penalty", -0.5))
        self.time_penalty_per_second = float(rw.get("time_penalty_per_second", -0.02))
        self.win_bonus = float(rw.get("win_bonus", 20.0))
        self.lose_penalty = float(rw.get("lose_penalty", -20.0))
        self.use_normalize = bool(rw.get("normalize", True))
        self.normalize_scale = max(1e-6, float(rw.get("normalize_scale", 30.0)))

    def step_reward(self, events: Iterable[Dict], elapsed: float) -> float:
        reward = 0.0
        reward += self.time_penalty_per_second * elapsed
        for event in events:
            etype = event.get("type")
            if etype == "unit_died":
                if event.get("team") == "ENEMY":
                    reward += self.enemy_kill
                    if float(event.get("threat", 0.0)) >= self.high_threat_threshold:
                        reward += self.high_threat_bonus
                elif event.get("team") == "FRIENDLY":
                    reward += self.friendly_loss
            elif etype == "enemy_breakthrough":
                reward += self.breakthrough
            elif etype == "command_rejected":
                if event.get("reason") == "switch_cooldown":
                    reward += self.invalid_switch
                else:
                    reward += self.invalid_command
            elif etype == "command_accepted" and event.get("switched"):
                reward += self.switch_penalty
        return reward

    def terminal_reward(self, terminal: str) -> float:
        if terminal == "win":
            return self.win_bonus
        if terminal == "lose":
            return self.lose_penalty
        if terminal == "breakthrough":
            return self.defend_fail
        return 0.0

    def scale(self, value: float) -> float:
        return value / self.normalize_scale if self.use_normalize else value
