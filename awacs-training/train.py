"""训练入口：python train.py --config configs/default.yaml"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai.torch_trainer import TorchPPOTrainer  # noqa: E402
from ai.trainer import PPOTrainer  # noqa: E402
from environment.config import config_hash, load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="训练 AWACS 攻击目标分配策略（PPO）")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs/default.yaml"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--policy", choices=["transformer", "mlp"], default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"], default=None)
    parser.add_argument("--backend", choices=["cpu", "torch"], default=None, help="模拟器后端")
    parser.add_argument("--init-model", default=None, help="从已有权重继续训练（只加载网络参数，不恢复优化器/步数）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["training"]["total_timesteps"] = args.steps
    if args.policy is not None:
        cfg["training"]["policy"] = args.policy
    if args.out is not None:
        cfg["training"]["out_dir"] = args.out
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.device is not None:
        cfg["training"]["device"] = args.device
        cfg["training"]["torch"]["device"] = args.device
    if args.backend is not None:
        cfg["training"]["sim_backend"] = args.backend
    if args.init_model is not None:
        cfg["training"]["init_model"] = args.init_model

    out_dir = cfg["training"]["out_dir"]
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(ROOT, out_dir)
        cfg["training"]["out_dir"] = out_dir
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(out_dir, "config.yaml"))

    print(
        "config=%s hash=%s policy=%s steps=%s out=%s"
        % (args.config, config_hash(cfg), cfg["training"]["policy"], cfg["training"]["total_timesteps"], out_dir),
        flush=True,
    )
    backend = str(cfg["training"].get("sim_backend", "cpu")).lower()
    if backend == "torch":
        print("[backend=torch] device=%s dtype=%s num_envs=%s" % (
            cfg["training"]["torch"].get("device", "cpu"),
            cfg["training"]["torch"].get("dtype", "float32"),
            cfg["training"]["num_envs"],
        ), flush=True)
        trainer = TorchPPOTrainer(cfg, out_dir)
    else:
        trainer = PPOTrainer(cfg, out_dir)
    summary = trainer.train()
    print("done:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
