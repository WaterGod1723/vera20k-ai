"""攻击方评估：攻击策略（控制敌方）对阵冻结的防守策略，按固定种子统计突破/击杀。

用法：
  python3 evaluation/evaluate_attacker.py --config configs/attacker_real_500k.yaml \
      --model runs/warning_attacker_500k/model.pt --episodes 50 --out runs/warning_attacker_500k/eval.json
  # 脚本攻击方（旧脚本目标分配 + 新移动规则）基线：
  python3 evaluation/evaluate_attacker.py --config configs/attacker_real_500k.yaml \
      --scripted-attacker --policy runs/warning_real_3m/model.pt --episodes 50
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from ai.policy import Policy  # noqa: E402
from environment.config import deep_get, load_config  # noqa: E402
from environment.torch_vec_env import (  # noqa: E402
    TERM_BREAKTHROUGH,
    TERM_LOSE,
    TERM_TIMEOUT,
    TERM_WIN,
    TorchBattlefieldEnv,
)


def _force_cpu(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["training"]["device"] = "cpu"
    cfg["training"]["torch"]["device"] = "cpu"
    return cfg


def evaluate_scenario(cfg, scenario, episodes, seed_base, attacker_policy, defender_policy, scripted_attacker):
    B = int(episodes)
    cfg = _force_cpu(cfg)
    if scripted_attacker:
        cfg["training"]["controlled_team"] = "FRIENDLY"
    else:
        cfg["training"]["controlled_team"] = "ENEMY"
    env = TorchBattlefieldEnv(cfg, B, device="cpu", scenario_name=scenario, seed=seed_base)
    obs = env.reset(seeds=[seed_base + k for k in range(B)])
    decision_interval = float(deep_get(cfg, "decision.decision_interval", 2.0))
    max_time = float(deep_get(cfg, "simulation.max_time", 120.0))
    max_steps = int(math.ceil(max_time / decision_interval)) + 2
    pending = set(range(B))
    results = [None] * B
    for _ in range(max_steps):
        if not pending:
            break
        if scripted_attacker:
            act = defender_policy.act_tensors(obs, deterministic=True)["actions"]
            obs, _, done, info = env.step(act)
        else:
            act = attacker_policy.act_tensors(obs, deterministic=True)["actions"]
            opp_act = defender_policy.act_tensors(env.opp_obs, deterministic=True)["actions"]
            obs, _, done, info = env.step(act, opponent_actions=opp_act)
        done_envs = info["done_envs"].tolist()
        for i in done_envs:
            if i not in pending:
                continue
            pending.remove(i)
            results[i] = {
                "reason": int(info["done_reason"][i]),
                "time": float(info["time"][i]),
                "attacker_kills": int(info["friendly_lost"][i]),
                "attacker_lost": int(info["enemy_killed"][i]),
            }
    for i in pending:
        results[i] = {"reason": TERM_TIMEOUT, "time": max_time, "attacker_kills": 0, "attacker_lost": 0}
    return results



def summarize(records):
    n = len(records)
    if n == 0:
        return {}
    return {
        "episodes": n,
        "attacker_win_rate": sum(1 for r in records if r["reason"] in (TERM_BREAKTHROUGH, TERM_LOSE)) / n,
        "breakthrough_rate": sum(1 for r in records if r["reason"] == TERM_BREAKTHROUGH) / n,
        "defender_wipe_rate": sum(1 for r in records if r["reason"] == TERM_LOSE) / n,
        "defender_win_rate": sum(1 for r in records if r["reason"] == TERM_WIN) / n,
        "timeout_rate": sum(1 for r in records if r["reason"] == TERM_TIMEOUT) / n,
        "avg_time": sum(r["time"] for r in records) / n,
        "avg_attacker_kills": sum(r["attacker_kills"] for r in records) / n,
        "avg_attacker_lost": sum(r["attacker_lost"] for r in records) / n,
    }


def format_report(report):
    lines = []
    header = "%-22s %4s %8s %8s %8s %8s %8s %7s %7s" % (
        "scenario", "eps", "att_win", "breakthr", "wipe", "def_win", "timeout", "kills", "lost"
    )
    lines.append(header)
    for name, s in report["scenarios"].items():
        lines.append(
            "%-22s %4d %8.2f %8.2f %8.2f %8.2f %8.2f %7.2f %7.2f"
            % (
                name,
                s["episodes"],
                s["attacker_win_rate"],
                s["breakthrough_rate"],
                s["defender_wipe_rate"],
                s["defender_win_rate"],
                s["timeout_rate"],
                s["avg_attacker_kills"],
                s["avg_attacker_lost"],
            )
        )
    o = report["overall"]
    lines.append(
        "%-22s %4d %8.3f %8.3f %8.3f %8.3f %8.3f %7.2f %7.2f"
        % (
            "OVERALL",
            o["episodes"],
            o["attacker_win_rate"],
            o["breakthrough_rate"],
            o["defender_wipe_rate"],
            o["defender_win_rate"],
            o["timeout_rate"],
            o["avg_attacker_kills"],
            o["avg_attacker_lost"],
        )
    )
    lines.append("OVERALL avg_time=%.1fs" % o["avg_time"])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="评估攻击方策略（对阵冻结防守策略）")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/attacker_real_500k.yaml"))
    ap.add_argument("--model", default=None, help="攻击方权重")
    ap.add_argument("--opponent", default=None, help="防守方权重，默认取配置 training.opponent_model")
    ap.add_argument("--episodes", type=int, default=50, help="每个场景的回合数")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scripted-attacker", action="store_true", help="评估脚本攻击方基线（不加载 --model）")
    ap.add_argument("--policy", default=None, help="--scripted-attacker 模式下的防守方权重")
    args = ap.parse_args()

    cfg = _force_cpu(load_config(args.config))
    scenarios = args.scenarios or list(deep_get(cfg, "scenario.names", []))

    if args.scripted_attacker:
        policy_path = args.policy or args.opponent or deep_get(cfg, "training.opponent_model", None)
        if not policy_path:
            raise SystemExit("--scripted-attacker 需要 --policy/--opponent 或配置 training.opponent_model")
        defender = Policy(cfg)
        defender.load(policy_path)
        attacker = None
        label = "scripted_attacker"
    else:
        if not args.model:
            raise SystemExit("需要 --model（攻击方权重）；脚本基线请加 --scripted-attacker")
        attacker = Policy(cfg)
        attacker.load(args.model)
        opp_path = args.opponent or deep_get(cfg, "training.opponent_model", None)
        if not opp_path:
            raise SystemExit("需要 --opponent 或配置 training.opponent_model")
        defender = Policy(cfg)
        defender.load(opp_path)
        label = "attacker:%s vs defender:%s" % (args.model, opp_path)

    report = {"policy": label, "scenarios": {}, "overall": {}}
    all_records = []
    for scenario in scenarios:
        records = evaluate_scenario(cfg, scenario, args.episodes, args.seed_base, attacker, defender, args.scripted_attacker)
        all_records.extend(records)
        report["scenarios"][scenario] = summarize(records)
    report["overall"] = summarize(all_records)
    print(format_report(report))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print("report saved:", args.out)


if __name__ == "__main__":
    main()
