"""策略对抗评估：指定阵营策略对阵冻结对手策略（或脚本攻击方），按固定种子统计突破/击杀。

用法：
  # 攻击策略（控制敌方）对阵冻结防守策略
  python3 evaluation/evaluate_attacker.py --config configs/attacker_real_500k.yaml \
      --model runs/warning_attacker_500k/model.pt --episodes 50 --out runs/warning_attacker_500k/eval.json
  # 防守策略（控制己方）对阵冻结攻击策略
  python3 evaluation/evaluate_attacker.py --config configs/defender_real_500k.yaml \
      --policy-team FRIENDLY --model runs/warning_defender_500k/model.pt \
      --opponent runs/warning_attacker_500k/model.pt --episodes 50
  # 脚本攻击方基线（防守策略对阵脚本敌方）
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

import numpy as np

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


def evaluate_scenario(cfg, scenario, episodes, seed_base, policy, opponent, scripted_attacker, policy_team="ENEMY"):
    """policy 控制 policy_team 阵营；scripted_attacker 时 policy 为防守方、敌方脚本控制。"""
    B = int(episodes)
    cfg = _force_cpu(cfg)
    cfg["training"]["controlled_team"] = "FRIENDLY" if scripted_attacker else policy_team
    cfg["training"]["opponent_policy"] = (not scripted_attacker) and policy_team == "FRIENDLY"
    env = TorchBattlefieldEnv(cfg, B, device="cpu", scenario_name=scenario, seed=seed_base)
    obs = env.reset(seeds=[seed_base + k for k in range(B)])
    decision_interval = float(deep_get(cfg, "decision.decision_interval", 2.0))
    max_time = float(deep_get(cfg, "simulation.max_time", 120.0))
    max_steps = int(math.ceil(max_time / decision_interval)) + 2
    pending = set(range(B))
    results = [None] * B
    ever_breakthrough = np.zeros(B, dtype=bool)
    last_prot_hp = np.ones(B, dtype=np.float64)
    last_friendly_alive = np.zeros(B, dtype=np.int64)
    outside_sum = np.zeros(B, dtype=np.float64)
    outside_alive_sum = np.zeros(B, dtype=np.float64)
    outside_step_count = np.zeros(B, dtype=np.float64)
    end_outside = np.zeros(B, dtype=np.int64)
    ret_acc = np.zeros(B, dtype=np.float64)
    outside_possible = hasattr(env, "warning_radius") and hasattr(env, "x")
    policy_hidden = policy.init_hidden(B)
    opp_hidden = None if scripted_attacker else opponent.init_hidden(B)
    for _ in range(max_steps):
        if not pending:
            break
        if outside_possible:
            with torch.no_grad():
                alive_att = env.alive & env.enemy_slot.unsqueeze(0)
                dist_c = torch.sqrt(env.x * env.x + env.y * env.y)
                out_att = alive_att & (dist_c > float(env.warning_radius))
                alive_cnt = alive_att.sum(dim=1).cpu().numpy()
                out_cnt = out_att.sum(dim=1).cpu().numpy()
            for i in pending:
                outside_sum[i] += float(out_cnt[i])
                outside_alive_sum[i] += float(alive_cnt[i])
                outside_step_count[i] += 1.0
                end_outside[i] = int(out_cnt[i])
        if scripted_attacker:
            out = policy.act_tensors(obs, deterministic=True, hidden=policy_hidden)
            act = out["actions"]
            if policy_hidden is not None:
                policy_hidden = out["hidden"]
            obs, step_reward, done, info = env.step(act)
        else:
            out = policy.act_tensors(obs, deterministic=True, hidden=policy_hidden)
            act = out["actions"]
            if policy_hidden is not None:
                policy_hidden = out["hidden"]
            opp_out = opponent.act_tensors(env.opp_obs, deterministic=True, hidden=opp_hidden)
            opp_act = opp_out["actions"]
            if opp_hidden is not None:
                opp_hidden = opp_out["hidden"]
            obs, step_reward, done, info = env.step(act, opponent_actions=opp_act)
        step_reward_np = step_reward.detach().cpu().numpy()
        for i in pending:
            ret_acc[i] += float(step_reward_np[i])
        done_envs = info.get("done_envs")
        if done_envs is not None and done_envs.numel() > 0:
            if policy_hidden is not None:
                policy_hidden = policy_hidden.clone()
                policy_hidden[done_envs] = 0.0
            if opp_hidden is not None:
                opp_hidden = opp_hidden.clone()
                opp_hidden[done_envs] = 0.0
        if "breakthrough" in info:
            ever_breakthrough |= info["breakthrough"].cpu().numpy().astype(bool)
        if "protected_hp" in info:
            last_prot_hp = info["protected_hp"].cpu().numpy().astype(np.float64)
        if "friendly_alive" in info:
            last_friendly_alive = info["friendly_alive"].cpu().numpy().astype(np.int64)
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
                "breakthrough": bool(ever_breakthrough[i]),
                "protected_hp": float(info["protected_hp"][i]),
                "defender_alive": int(info["friendly_alive"][i]),
                "avg_attacker_outside": float(outside_sum[i] / max(1.0, outside_step_count[i])),
                "attacker_outside_ratio": float(outside_sum[i] / max(1.0, outside_alive_sum[i])),
                "end_attacker_outside": int(end_outside[i]),
                "policy_return": float(ret_acc[i]),
                # 价值交换：attacker_cost=攻击方自身损失价值，defender_cost=防守方损失价值（含保护目标）
                "attacker_cost": float(info["enemy_value_lost"][i]),
                "defender_cost": float(info["friendly_value_lost"][i]),
                "attacker_mobile_cost": float(info["enemy_mobile_value_lost"][i]),
                "defender_mobile_cost": float(info["friendly_mobile_value_lost"][i]),
                "init_friendly": int(info["init_friendly"][i]),
                "init_enemy": int(info["init_enemy"][i]),
            }
    for i in pending:
        results[i] = {
            "reason": TERM_TIMEOUT,
            "time": max_time,
            "attacker_kills": 0,
            "attacker_lost": 0,
            "breakthrough": bool(ever_breakthrough[i]),
            "protected_hp": float(last_prot_hp[i]),
            "defender_alive": int(last_friendly_alive[i]),
            "avg_attacker_outside": float(outside_sum[i] / max(1.0, outside_step_count[i])),
            "attacker_outside_ratio": float(outside_sum[i] / max(1.0, outside_alive_sum[i])),
            "end_attacker_outside": int(end_outside[i]),
            "policy_return": float(ret_acc[i]),
            "attacker_cost": 0.0,
            "defender_cost": 0.0,
            "attacker_mobile_cost": 0.0,
            "defender_mobile_cost": 0.0,
            "init_friendly": 0,
            "init_enemy": 0,
        }
    return results



def summarize(records):
    n = len(records)
    if n == 0:
        return {}
    att_cost = sum(r.get("attacker_cost", 0.0) for r in records) / n
    def_cost = sum(r.get("defender_cost", 0.0) for r in records) / n
    att_mobile_cost = sum(r.get("attacker_mobile_cost", 0.0) for r in records) / n
    def_mobile_cost = sum(r.get("defender_mobile_cost", 0.0) for r in records) / n
    return {
        "episodes": n,
        # 攻击方胜利 = 击毁中心保护对象（TERM_LOSE，防守方判负）
        "attacker_win_rate": sum(1 for r in records if r["reason"] == TERM_LOSE) / n,
        "breakthrough_rate": sum(1 for r in records if r.get("breakthrough", False)) / n,
        # 防守方胜利 = 全歼攻击方，或超时（新规则超时算防守方胜利）
        "defender_win_rate": sum(1 for r in records if r["reason"] in (TERM_WIN, TERM_TIMEOUT)) / n,
        "attacker_wipe_rate": sum(1 for r in records if r["reason"] == TERM_WIN) / n,
        # 攻击方胜利中，通过全歼防守方机动单位达成（中心保护对象仍存活）的比例
        "defender_wipe_win_rate": sum(
            1
            for r in records
            if r["reason"] == TERM_LOSE
            and r.get("defender_alive", 1) == 0
            and r.get("protected_hp", 0.0) > 0.0
        ) / n,
        "timeout_rate": sum(1 for r in records if r["reason"] == TERM_TIMEOUT) / n,
        "avg_protected_hp": sum(r.get("protected_hp", 0.0) for r in records) / n,
        "avg_time": sum(r["time"] for r in records) / n,
        "avg_attacker_kills": sum(r["attacker_kills"] for r in records) / n,
        "avg_attacker_lost": sum(r["attacker_lost"] for r in records) / n,
        # 攻击方畏战/贴边诊断：平均每步在预警圈外的存活攻击方单位数及占存活比例
        "avg_attacker_outside": sum(r.get("avg_attacker_outside", 0.0) for r in records) / n,
        "attacker_outside_ratio": sum(r.get("attacker_outside_ratio", 0.0) for r in records) / n,
        # 被评估策略按训练奖励（价值型/时间型等）获得的平均回报
        "avg_policy_return": sum(r.get("policy_return", 0.0) for r in records) / n,
        # 价值交换：cost_ratio=攻击方代价/防守方损失（越低越倾向于“小代价换高价值”）；
        # value_exchange_ratio 为其倒数（每 1 点己方代价换回多少敌方价值）
        "avg_attacker_cost": att_cost,
        "avg_defender_cost": def_cost,
        "avg_value_gain": def_cost - att_cost,
        "cost_ratio": (att_cost / def_cost) if def_cost > 1e-9 else 0.0,
        "value_exchange_ratio": (def_cost / att_cost) if att_cost > 1e-9 else 0.0,
        "avg_attacker_mobile_cost": att_mobile_cost,
        "avg_defender_mobile_cost": def_mobile_cost,
        "mobile_cost_ratio": (att_mobile_cost / def_mobile_cost) if def_mobile_cost > 1e-9 else 0.0,
        "mobile_value_exchange_ratio": (def_mobile_cost / att_mobile_cost) if att_mobile_cost > 1e-9 else 0.0,
        # 防守方视角：防守方损失/攻击方损失（越低越有利于防守方，价值交换更划算）
        "defender_cost_ratio": (def_cost / att_cost) if att_cost > 1e-9 else 0.0,
        "defender_value_exchange_ratio": (att_cost / def_cost) if def_cost > 1e-9 else 0.0,
        "defender_mobile_cost_ratio": (def_mobile_cost / att_mobile_cost) if att_mobile_cost > 1e-9 else 0.0,
    }


def format_report(report):
    lines = []
    header = "%-22s %4s %7s %7s %7s %7s %7s %7s %7s %7s" % (
        "scenario", "eps", "att_win", "def_win", "att_wipe", "timeout", "breakthr", "prot_hp", "kills", "lost"
    )
    lines.append(header)
    for name, s in report["scenarios"].items():
        lines.append(
            "%-22s %4d %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f"
            % (
                name,
                s["episodes"],
                s["attacker_win_rate"],
                s["defender_win_rate"],
                s["attacker_wipe_rate"],
                s["timeout_rate"],
                s["breakthrough_rate"],
                s["avg_protected_hp"],
                s["avg_attacker_kills"],
                s["avg_attacker_lost"],
            )
        )
    o = report["overall"]
    lines.append(
        "%-22s %4d %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f %7.2f %7.2f"
        % (
            "OVERALL",
            o["episodes"],
            o["attacker_win_rate"],
            o["defender_win_rate"],
            o["attacker_wipe_rate"],
            o["timeout_rate"],
            o["breakthrough_rate"],
            o["avg_protected_hp"],
            o["avg_attacker_kills"],
            o["avg_attacker_lost"],
        )
    )
    lines.append("OVERALL avg_time=%.1fs" % o["avg_time"])
    lines.append("OVERALL defender_wipe_win_rate=%.3f" % o.get("defender_wipe_win_rate", 0.0))
    lines.append(
        "OVERALL attacker_cost=%.2f defender_cost=%.2f value_gain=%+.2f cost_ratio=%.3f value_exchange_ratio=%.3f"
        % (
            o.get("avg_attacker_cost", 0.0),
            o.get("avg_defender_cost", 0.0),
            o.get("avg_value_gain", 0.0),
            o.get("cost_ratio", 0.0),
            o.get("value_exchange_ratio", 0.0),
        )
    )
    lines.append(
        "OVERALL mobile: attacker_cost=%.2f defender_cost=%.2f mobile_cost_ratio=%.3f mobile_value_exchange_ratio=%.3f"
        % (
            o.get("avg_attacker_mobile_cost", 0.0),
            o.get("avg_defender_mobile_cost", 0.0),
            o.get("mobile_cost_ratio", 0.0),
            o.get("mobile_value_exchange_ratio", 0.0),
        )
    )
    lines.append(
        "OVERALL defender view: defender_cost_ratio=%.3f defender_value_exchange_ratio=%.3f defender_mobile_cost_ratio=%.3f"
        % (
            o.get("defender_cost_ratio", 0.0),
            o.get("defender_value_exchange_ratio", 0.0),
            o.get("defender_mobile_cost_ratio", 0.0),
        )
    )
    lines.append(
        "OVERALL avg_attacker_outside=%.2f attacker_outside_ratio=%.3f avg_policy_return=%.3f"
        % (
            o.get("avg_attacker_outside", 0.0),
            o.get("attacker_outside_ratio", 0.0),
            o.get("avg_policy_return", 0.0),
        )
    )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="评估交战双方策略（攻击方/防守方任一方为策略）")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/attacker_real_500k.yaml"))
    ap.add_argument("--model", default=None, help="被评估策略权重")
    ap.add_argument("--policy-team", choices=["ENEMY", "FRIENDLY"], default="ENEMY", help="--model 控制的阵营：ENEMY=攻击方，FRIENDLY=防守方")
    ap.add_argument("--opponent", default=None, help="对手策略权重，默认取配置 training.opponent_model")
    ap.add_argument("--episodes", type=int, default=50, help="每个场景的回合数")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scripted-attacker", action="store_true", help="敌方脚本控制，--model 为防守方权重")
    ap.add_argument("--policy", default=None, help="--scripted-attacker 模式下的防守方权重")
    args = ap.parse_args()

    cfg = _force_cpu(load_config(args.config))
    scenarios = args.scenarios or list(deep_get(cfg, "scenario.names", []))

    if args.scripted_attacker:
        policy_path = args.policy or args.model or args.opponent or deep_get(cfg, "training.opponent_model", None)
        if not policy_path:
            raise SystemExit("--scripted-attacker 需要 --policy/--model/--opponent 或配置 training.opponent_model")
        policy = Policy(cfg, team="FRIENDLY")
        policy.load(policy_path)
        opponent = None
        policy_team = "FRIENDLY"
        label = "defender:%s vs scripted_attacker" % policy_path
    else:
        if not args.model:
            raise SystemExit("需要 --model（策略权重）；脚本对手基线请加 --scripted-attacker")
        policy_team = args.policy_team
        policy = Policy(cfg, team=policy_team)
        policy.load(args.model)
        opp_path = args.opponent or deep_get(cfg, "training.opponent_model", None)
        if not opp_path:
            raise SystemExit("需要 --opponent 或配置 training.opponent_model")
        opponent = Policy(cfg, team=("FRIENDLY" if policy_team == "ENEMY" else "ENEMY"))
        opponent.load(opp_path)
        label = "%s:%s vs %s:%s" % (
            "attacker" if policy_team == "ENEMY" else "defender",
            args.model,
            "defender" if policy_team == "ENEMY" else "attacker",
            opp_path,
        )

    report = {"policy": label, "scenarios": {}, "overall": {}}
    all_records = []
    for scenario in scenarios:
        records = evaluate_scenario(
            cfg, scenario, args.episodes, args.seed_base, policy, opponent, args.scripted_attacker, policy_team
        )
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
