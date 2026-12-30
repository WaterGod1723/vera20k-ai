"""向量化后端性能基准：不同并行环境数 × 设备（cpu/mps/cuda）。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from environment.config import load_config  # noqa: E402
from environment.torch_vec_env import TorchBattlefieldEnv  # noqa: E402
from ai.policy import Policy  # noqa: E402
from ai.torch_trainer import TorchPPOTrainer  # noqa: E402


def mem_mb(device: str):
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "driver_allocated_memory"):
        return round(torch.mps.driver_allocated_memory() / 1024 / 1024, 1)
    if device == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
    return None


def bench_one(device: str, num_envs: int, rollout_steps: int = 16, minibatch: int = 512, epochs: int = 4, log_interval: int = 1):
    cfg = load_config(os.path.join(ROOT, "configs/default.yaml"))
    cfg["training"]["sim_backend"] = "torch"
    cfg["training"]["torch"]["device"] = device
    cfg["training"]["torch"]["dtype"] = "float32"
    cfg["training"]["num_envs"] = num_envs
    cfg["training"]["rollout_steps"] = rollout_steps
    cfg["training"]["minibatch_size"] = minibatch
    cfg["training"]["update_epochs"] = epochs
    cfg["training"]["total_timesteps"] = num_envs * rollout_steps  # 单次迭代

    # 1) 纯模拟器吞吐（不跑策略）
    env = TorchBattlefieldEnv(cfg, num_envs, device=device, seed=123)
    env.reset()
    zero_actions = torch.zeros(num_envs, env.F, dtype=torch.long, device=env.device)
    for _ in range(2):
        env.step(zero_actions)
    if device != "cpu" and hasattr(torch, device):
        sync = getattr(torch, device).synchronize
        sync()
    t0 = time.perf_counter()
    n_sim_steps = 10
    for _ in range(n_sim_steps):
        env.step(zero_actions)
    if device != "cpu":
        sync()
    sim_sec = time.perf_counter() - t0
    sim_steps_per_sec = num_envs * n_sim_steps / sim_sec

    # 2) 策略推理 + 环境 step（不含 PPO 更新）
    policy = Policy(cfg)
    obs = env.reset()
    for _ in range(2):
        out = policy.act_tensors(obs, deterministic=True)
        obs, r, d, info = env.step(out["actions"])
    if device != "cpu":
        sync()
    cpu_t0 = time.process_time()
    wall_t0 = time.perf_counter()
    n_roll = 8
    for _ in range(n_roll):
        out = policy.act_tensors(obs, deterministic=True)
        obs, r, d, info = env.step(out["actions"])
    if device != "cpu":
        sync()
    roll_sec = time.perf_counter() - wall_t0
    roll_cpu = time.process_time() - cpu_t0
    rollout_samples_per_sec = num_envs * n_roll / roll_sec
    cpu_util = min(100.0, 100.0 * roll_cpu / max(1e-9, roll_sec))

    # 3) 完整 PPO 单次迭代（rollout + GAE + update）
    trainer = TorchPPOTrainer(cfg, out_dir=os.path.join(ROOT, "runs", "perf_tmp"))
    cpu_t0 = time.process_time()
    wall_t0 = time.perf_counter()
    rollout = trainer._collect_rollout()
    t_collect = time.perf_counter() - wall_t0
    gae = trainer._compute_gae_torch(rollout)
    losses = trainer._update(rollout, gae)
    if device != "cpu":
        sync()
    iter_sec = time.perf_counter() - wall_t0
    iter_cpu = time.process_time() - cpu_t0
    samples = num_envs * rollout_steps
    result = {
        "device": device,
        "num_envs": num_envs,
        "rollout_steps": rollout_steps,
        "sim_steps_per_sec": round(sim_steps_per_sec, 1),
        "sim_ticks_per_sec": round(sim_steps_per_sec * env.ticks_per_step, 1),
        "rollout_samples_per_sec": round(rollout_samples_per_sec, 1),
        "ppo_samples_per_sec": round(samples / iter_sec, 1),
        "ppo_iter_sec": round(iter_sec, 3),
        "collect_sec": round(t_collect, 3),
        "ppo_updates_per_sec": round(1.0 / iter_sec, 3),
        "cpu_util_pct_during_rollout": round(cpu_util, 1),
        "cpu_util_pct_during_iter": round(min(100.0, 100.0 * iter_cpu / max(1e-9, iter_sec)), 1),
        "gpu_mem_mb": mem_mb(device),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(ROOT, "runs/perf_vectorized.json"))
    parser.add_argument("--devices", nargs="*", default=None)
    parser.add_argument("--envs", nargs="*", type=int, default=[64, 128, 256, 512, 1024])
    parser.add_argument("--rollout-steps", type=int, default=16)
    args = parser.parse_args()
    devices = args.devices
    if devices is None:
        devices = ["cpu"]
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            devices.append("mps")
        if torch.cuda.is_available():
            devices.append("cuda")
    results = []
    for device in devices:
        for n in args.envs:
            try:
                r = bench_one(device, n, rollout_steps=args.rollout_steps)
            except Exception as exc:  # pragma: no cover
                r = {"device": device, "num_envs": n, "error": repr(exc)}
            results.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("saved:", args.out)


if __name__ == "__main__":
    main()
