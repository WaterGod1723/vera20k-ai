"""决策时机管理：周期决策、事件触发决策、战略决策与事件合并。"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

from environment.config import deep_get


class DecisionScheduler:
    """决定"何时该问 AI 要一次新的命令"，不负责命令内容与模拟推进。"""

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.decision_interval = float(deep_get(cfg, "decision.decision_interval", 2.0))
        self.strategic_interval = float(deep_get(cfg, "decision.strategic_interval", 10.0))
        self.event_cooldown = float(deep_get(cfg, "decision.event_cooldown", 0.5))
        self.trigger_events = set(deep_get(cfg, "decision.trigger_events", []))
        self.last_decision_time = 0.0
        self.last_strategic_time = 0.0
        self.last_event_decision_time = float("-inf")
        self.pending_events = 0

    def _trigger_name(self, event: Dict) -> str:
        etype = event.get("type")
        if etype == "unit_died" and event.get("team") == "FRIENDLY":
            return "friendly_died"
        return etype

    def notify(self, events: Iterable[Dict]) -> None:
        for event in events:
            if self._trigger_name(event) in self.trigger_events:
                self.pending_events += 1

    def should_decide(self, t: float) -> Tuple[bool, str]:
        if t - self.last_strategic_time >= self.strategic_interval - 1e-9:
            return True, "strategic"
        if t - self.last_decision_time >= self.decision_interval - 1e-9:
            return True, "periodic"
        if self.pending_events > 0 and (t - self.last_event_decision_time) >= self.event_cooldown - 1e-9:
            return True, "event"
        return False, ""

    def mark_decided(self, t: float, reason: str) -> None:
        self.last_decision_time = t
        if reason in ("strategic", "initial"):
            self.last_strategic_time = t
        if reason in ("event", "initial"):
            self.last_event_decision_time = t
        self.pending_events = 0
