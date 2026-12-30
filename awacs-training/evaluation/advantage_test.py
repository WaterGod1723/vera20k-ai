"""初始攻防优势对照实验：镜像场景 + 目标范围开关（inside / buffer / all）。"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from environment.config import load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402
from evaluation.benchmark import RulePolicy, run_episode, summarize  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="初始攻防优势对照实验")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs/default.yaml"))
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed-base", type=int, default=3000)
    parser.add_argument("--scenarios", nargs="*", default=["mirror_tank", "mirror_mixed", "tank_vs_tank"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    results = []
    print("%-20s %-8s %6s %6s %6s %6s %6s" % ("scenario", "zone", "eps", "win", "ekill", "flost", "time"))
    for scenario in args.scenarios:
        for zone in ["inside", "buffer", "all"]:
            cfg = copy.deepcopy(base_cfg)
            cfg["command_area"]["target_zone"] = zone
            env = BattlefieldEnv(cfg, scenario_name=scenario)
            eps = [run_episode(RulePolicy(), env, seed=args.seed_base + k) for k in range(args.episodes)]
            s = summarize(eps)
            row = {
                "scenario": scenario,
                "zone": zone,
                "win_rate": s["win_rate"],
                "avg_enemies_killed": s["avg_enemies_killed"],
                "avg_friendly_lost": s["avg_friendly_lost"],
                "avg_time": s["avg_decision_time"],
                "terminal_reasons": s["terminal_reasons"],
                "episodes": eps,
            }
            results.append(row)
            print(
                "%-20s %-8s %6d %6.2f %6.2f %6.2f %6.1f  %s"
                % (
                    scenario,
                    zone,
                    s["episodes"],
                    s["win_rate"],
                    s["avg_enemies_killed"],
                    s["avg_friendly_lost"],
                    s["avg_decision_time"],
                    s["terminal_reasons"],
                )
            )
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"episodes_per_cell": args.episodes, "results": results}, fh, ensure_ascii=False, indent=2)
        print("saved:", args.out)


if __name__ == "__main__":
    main()
