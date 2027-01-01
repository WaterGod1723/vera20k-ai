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
        # 价值型奖励：击毁敌方单位价值奖励、己方单位损失代价、防守方防守时间奖励
        self.enemy_value = float(rw.get("enemy_value", 0.0))
        self.own_loss_cost = float(rw.get("own_loss_cost", 0.0))
        self.defender_time_bonus = float(rw.get("defender_time_bonus", 0.0))
        self.unit_values = {}
        for uname, item in (deep_get(cfg, "unit_types", {}) or {}).items():
            if isinstance(item, dict):
                self.unit_values[uname] = float(item.get("value", item.get("threat", 0.0)))
        self.win_bonus = float(rw.get("win_bonus", 20.0))
        self.lose_penalty = float(rw.get("lose_penalty", -20.0))
        # 伤害塑形：按造成的有效伤害点数奖励，鼓励持续射击而不是只等击杀
        self.damage_dealt = float(rw.get("damage_dealt", 0.0))
        self.damage_value_weight = float(rw.get("damage_value_weight", 0.0))
        self.overkill_penalty = float(rw.get("overkill_penalty", 0.0))
        # 方向移动命令成本（负数表示惩罚），避免频繁放弃目标改为方向移动
        self.direction_command = float(rw.get("direction_command", 0.0))
        # 预警圈交互塑形（默认 0 保持旧行为）
        self.enemy_expelled = float(rw.get("enemy_expelled", 0.0))
        self.defender_outside_defend = float(rw.get("defender_outside_defend", 0.0))
        self.attacker_in_warning = float(rw.get("attacker_in_warning", 0.0))
        # 攻击方单位滞留在预警圈外的惩罚幅度（防守方视角对称为正奖励）
        self.attacker_outside_warning = float(rw.get("attacker_outside_warning", 0.0))
        self.protected_target_lost = float(rw.get("protected_target_lost", 0.0))
        self.secondary_target_type = str(
            deep_get(cfg, "command_area.secondary_target_type", "") or ""
        )
        self.has_protected_target = bool(deep_get(cfg, "command_area.protected_target_type", "") or "")
        self.timeout_defender_win = bool(deep_get(cfg, "command_area.timeout_defender_win", True))
        self.use_normalize = bool(rw.get("normalize", True))
        self.normalize_scale = max(1e-6, float(rw.get("normalize_scale", 30.0)))

    def step_reward(self, events: Iterable[Dict], elapsed: float) -> float:
        reward = 0.0
        reward += self.time_penalty_per_second * elapsed
        reward += self.defender_time_bonus * elapsed
        for event in events:
            etype = event.get("type")
            if etype == "damage":
                # 己方视角：对敌方造成有效伤害给塑形奖励
                if event.get("team") == "ENEMY":
                    reward += self.damage_dealt * float(event.get("damage", 0.0))
            elif etype == "direction_accepted":
                # 方向动作与目标分配互斥，设置为方向时计一次命令成本
                if event.get("direction") is not None:
                    reward += self.direction_command
            elif etype == "enemy_left":
                # 防守方把存活敌方赶出预警圈（敌方从圈内移到圈外）
                reward += self.enemy_expelled
            elif etype == "enemy_in_warning":
                # 攻击方滞留在预警圈内：防守方视角为负塑形
                reward -= self.attacker_in_warning * float(event.get("count", 0)) * float(event.get("dt", 0.0))
            elif etype == "enemy_outside_warning":
                # 攻击方滞留在预警圈外（畏战/贴边）：防守方视角对称为正奖励
                reward += self.attacker_outside_warning * float(event.get("count", 0)) * float(event.get("dt", 0.0))
            elif etype == "defender_outside_defend":
                # 防守方移动到预警圈方向（离开防御圈）：按单位/时间惩罚
                reward += self.defender_outside_defend * float(event.get("count", 0)) * float(event.get("dt", 0.0))
            elif etype == "unit_died":
                unit_type = event.get("unit_type")
                # 优先使用单位本局实际价值（动态价值模式）；旧事件无 value 时回退类型价值
                unit_value = float(event["value"]) if event.get("value") is not None else self.unit_values.get(unit_type, 0.0)
                if event.get("team") == "ENEMY":
                    reward += self.enemy_kill
                    if float(event.get("threat", 0.0)) >= self.high_threat_threshold:
                        reward += self.high_threat_bonus
                    reward += self.enemy_value * unit_value
                elif event.get("team") == "FRIENDLY":
                    reward += self.friendly_loss
                    reward -= self.own_loss_cost * unit_value
                    if self.secondary_target_type and event.get("unit_type") == self.secondary_target_type:
                        # 次级被保护目标被击毁：防守方额外惩罚（攻击方奖励在 torch 视角中对称发放）
                        reward += self.protected_target_lost
            elif etype == "enemy_breakthrough":
                # 突破防御圈不再直接判负，也不再逐 tick 扣分；事件仅用于回放/统计
                continue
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
            # 有中心保护对象时，保护对象被击毁即防守失败；无保护对象沿用旧的全灭判负
            return self.defend_fail if self.has_protected_target else self.lose_penalty
        if terminal == "breakthrough":
            return self.defend_fail
        if terminal == "timeout" and self.timeout_defender_win:
            return self.win_bonus
        return 0.0

    def scale(self, value: float) -> float:
        return value / self.normalize_scale if self.use_normalize else value
