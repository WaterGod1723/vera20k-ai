"""红警 20K 接入适配器接口（第一版仅定义接口与模拟实现，不虚构 SDK API）。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List


class GameAdapter(ABC):
    """统一游戏接入接口：游戏状态 -> AI 观察 / AI 命令 -> 游戏命令。"""

    @abstractmethod
    def get_observation(self) -> Dict:
        raise NotImplementedError

    @abstractmethod
    def get_events(self) -> List[Dict]:
        raise NotImplementedError

    @abstractmethod
    def apply_commands(self, commands: List[Dict]) -> List[Dict]:
        raise NotImplementedError


class SimGameAdapter(GameAdapter):
    """模拟实现：直接对接训练环境（BattlefieldEnv），用于验证接口形态与端到端联调。"""

    def __init__(self, env):
        self.env = env
        self._last_obs = None
        self._last_info = None

    def reset(self, seed=None):
        self._last_obs, self._last_info = self.env.reset(seed=seed)
        return self._last_obs

    def get_observation(self) -> Dict:
        if self._last_obs is None:
            self.reset()
        return self._last_obs

    def get_events(self) -> List[Dict]:
        reason = (self._last_info or {}).get("terminal_reason", "")
        return [{"type": "terminal", "reason": reason}] if reason else []

    def apply_commands(self, commands: List[Dict]) -> List[Dict]:
        """commands: [{"attacker_id": int, "target_id": int|None}]，按当前观察槽位映射执行一步。"""
        obs = self.get_observation()
        friendly_ids = list(obs["friendly_ids"])
        enemy_ids = list(obs["enemy_ids"])
        action = [0] * len(friendly_ids)
        for cmd in commands:
            aid = cmd.get("attacker_id")
            tid = cmd.get("target_id")
            if aid not in friendly_ids:
                continue
            row = friendly_ids.index(aid)
            if tid is None:
                action[row] = 0
            elif tid in enemy_ids:
                action[row] = enemy_ids.index(tid) + 1
        obs, reward, done, info = self.env.step(action)
        self._last_obs, self._last_info = obs, info
        return [{"reward": float(reward), "done": bool(done), "info": info}]


class Vera20kAdapter(GameAdapter):
    """真实红警 20K 接入占位实现。

    待研究红警 20K 项目源码后再实现（TypeScript SDK / Wasm 模块 / 单位命令接口）；
    在此之前不臆造任何真实 API。
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Vera20kAdapter 需要先研究 VERA20K 源码确认 TypeScript SDK 与单位命令接口后再实现"
        )

    def get_observation(self) -> Dict:  # pragma: no cover
        raise NotImplementedError

    def get_events(self) -> List[Dict]:  # pragma: no cover
        raise NotImplementedError

    def apply_commands(self, commands: List[Dict]) -> List[Dict]:  # pragma: no cover
        raise NotImplementedError
