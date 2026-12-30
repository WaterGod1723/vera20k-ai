"""策略评估：固定场景 + 固定种子，统计背景文档 §11 要求的指标。"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from environment.env import BattlefieldEnv


class RandomPolicy:
    """随机基线：在每个合法动作中均匀采样。"""

    def act(self, obs_batch: Dict, deterministic: bool = False) -> Dict:
        mask = obs_batch["action_mask"][0]
        F = mask.shape[0]
        actions = np.zeros(F, dtype=np.int64)
        for i in range(F):
            legal = np.flatnonzero(mask[i])
            if legal.size == 0:
                continue
            actions[i] = int(np.random.choice(legal))
        return {"actions": actions[None, :]}


class RulePolicy:
    """规则基线（最近合法目标），与脚本敌人规则对称，用于衡量初始攻防优势。"""

    def act(self, obs_batch: Dict, deterministic: bool = False) -> Dict:
        mask = obs_batch["action_mask"][0]
        friendly = obs_batch["friendly"][0]
        enemy = obs_batch["enemy"][0]
        F = mask.shape[0]
        actions = np.zeros(F, dtype=np.int64)
        for i in range(F):
            legal = np.flatnonzero(mask[i, 1:])
            if legal.size == 0:
                continue
            fx, fy = friendly[i, 0], friendly[i, 1]
            dists = (enemy[legal, 0] - fx) ** 2 + (enemy[legal, 1] - fy) ** 2
            best = int(legal[int(np.argmin(dists))])
            actions[i] = best + 1
        return {"actions": actions[None, :]}


def run_episode(policy, env: BattlefieldEnv, seed: int, deterministic: bool = True) -> Dict:
    obs, info = env.reset(seed=seed)
    decisions = 0
    decision_times_ms: List[float] = []
    while True:
        batch = {k: np.expand_dims(obs[k], axis=0) for k in ["friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"]}
        t0 = time.perf_counter()
        out = policy.act(batch, deterministic=deterministic)
        decision_times_ms.append((time.perf_counter() - t0) * 1000.0)
        decisions += 1
        obs, reward, done, info = env.step(out["actions"][0])
        if done:
            break
    metrics = info["metrics"]
    return {
        "seed": seed,
        "scenario": info["scenario"]["name"],
        "terminal_reason": info["terminal_reason"],
        "won": bool(info["won"]),
        "time": float(info["time"]),
        "enemies_killed": int(metrics["enemy_killed"]),
        "friendly_lost": int(metrics["friendly_lost"]),
        "switches": int(metrics["switches"]),
        "invalid_commands": int(metrics["invalid_commands"]),
        "invalid_switches": int(metrics["invalid_switches"]),
        "decisions": decisions,
        "avg_decision_ms": float(np.mean(decision_times_ms)) if decision_times_ms else 0.0,
        "reward": float(metrics["episode_reward"]),
    }


def summarize(episodes: List[Dict]) -> Dict:
    if not episodes:
        return {}
    n = len(episodes)
    reasons: Dict[str, int] = {}
    for ep in episodes:
        reasons[ep["terminal_reason"]] = reasons.get(ep["terminal_reason"], 0) + 1
    return {
        "episodes": n,
        "win_rate": sum(1 for ep in episodes if ep["won"]) / n,
        "avg_enemies_killed": float(np.mean([ep["enemies_killed"] for ep in episodes])),
        "avg_friendly_lost": float(np.mean([ep["friendly_lost"] for ep in episodes])),
        "avg_decision_time": float(np.mean([ep["time"] for ep in episodes])),
        "avg_switches": float(np.mean([ep["switches"] for ep in episodes])),
        "avg_invalid_commands": float(np.mean([ep["invalid_commands"] for ep in episodes])),
        "avg_invalid_switches": float(np.mean([ep["invalid_switches"] for ep in episodes])),
        "avg_decision_ms": float(np.mean([ep["avg_decision_ms"] for ep in episodes])),
        "terminal_reasons": reasons,
    }


def evaluate_policy(cfg: Dict, policy, episodes_per_scenario: int = 5, seed_base: int = 1000, scenarios: Optional[List[str]] = None) -> Dict:
    if scenarios is None:
        names = list(cfg["scenario"]["names"])
    else:
        names = scenarios
    report: Dict = {"overall": None, "scenarios": {}, "episodes": []}
    all_eps: List[Dict] = []
    for name in names:
        env = BattlefieldEnv(cfg, scenario_name=name)
        eps = []
        for k in range(episodes_per_scenario):
            ep = run_episode(policy, env, seed_base + k, deterministic=True)
            eps.append(ep)
            all_eps.append(ep)
        report["scenarios"][name] = summarize(eps)
    report["overall"] = summarize(all_eps)
    report["episodes"] = all_eps
    return report


def format_report(report: Dict) -> str:
    lines = []
    header = "%-20s %6s %6s %6s %6s %5s %5s %6s" % (
        "scenario", "eps", "win", "ekill", "flost", "time", "sw", "dec_ms",
    )
    lines.append(header)
    for name, s in report["scenarios"].items():
        lines.append(
            "%-20s %6d %6.2f %6.2f %6.2f %5.1f %5.1f %6.2f"
            % (
                name,
                s["episodes"],
                s["win_rate"],
                s["avg_enemies_killed"],
                s["avg_friendly_lost"],
                s["avg_decision_time"],
                s["avg_switches"],
                s["avg_decision_ms"],
            )
        )
    o = report["overall"]
    lines.append(
        "%-20s %6d %6.2f %6.2f %6.2f %5.1f %5.1f %6.2f"
        % (
            "OVERALL",
            o["episodes"],
            o["win_rate"],
            o["avg_enemies_killed"],
            o["avg_friendly_lost"],
            o["avg_decision_time"],
            o["avg_switches"],
            o["avg_decision_ms"],
        )
    )
    return "\n".join(lines)
