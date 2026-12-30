"""评估入口：python evaluate.py --model runs/default/model.pt --episodes 5"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai.policy import Policy  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402
from evaluation.benchmark import RandomPolicy, evaluate_policy, format_report  # noqa: E402
from evaluation.visualize import visualize_episode  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="评估 AWACS 策略")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs/default.yaml"))
    parser.add_argument("--model", default=None, help="策略权重路径；不传则评估随机基线")
    parser.add_argument("--episodes", type=int, default=3, help="每个场景的评估回合数")
    parser.add_argument("--seed-base", type=int, default=1000)
    parser.add_argument("--out", default=None, help="评估报告 JSON 路径")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--visualize", default=None, help="把一回合战场快照保存为 PNG 的路径")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model:
        policy = Policy(cfg)
        policy.load(args.model)
        label = "policy:%s" % args.model
    else:
        policy = RandomPolicy()
        label = "random_baseline"

    report = evaluate_policy(
        cfg,
        policy,
        episodes_per_scenario=args.episodes,
        seed_base=args.seed_base,
        scenarios=args.scenarios,
    )
    report["policy"] = label
    print(format_report(report))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print("report saved:", args.out)

    if args.visualize:
        env = BattlefieldEnv(cfg, scenario_name="mixed_aa_vs_air")
        path = visualize_episode(cfg, policy, env, seed=args.seed_base, out_path=args.visualize)
        print("visualization saved:", path)


if __name__ == "__main__":
    main()
