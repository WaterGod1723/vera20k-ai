"""优化前性能基准：拆解 CPU 模拟器 / 策略推理 / PPO 更新的耗时。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ai.policy import Policy  # noqa: E402
from ai.trainer import VecEnv  # noqa: E402
from environment.config import load_config  # noqa: E402


def bench(num_envs: int, steps: int, update_epochs: int = 4, minibatch: int = 512):
    cfg = load_config(os.path.join(ROOT, "configs/default.yaml"))
    cfg["training"]["num_envs"] = num_envs
    pol = Policy(cfg)
    vec = VecEnv(cfg, num_envs)

    obs = vec.reset(seeds=[1000 + i for i in range(num_envs)])
    # 预热
    for _ in range(3):
        out = pol.act(obs)
        obs, r, d, _ = vec.step(out["actions"])

    t_policy = t_env = 0.0
    rollout_obs = {k: [] for k in ["friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"]}
    actions = np.zeros((steps, num_envs, pol.F), dtype=np.int64)
    rewards = np.zeros((steps, num_envs), dtype=np.float32)
    dones = np.zeros((steps, num_envs), dtype=np.float32)
    logps = np.zeros((steps, num_envs), dtype=np.float32)
    values = np.zeros((steps, num_envs), dtype=np.float32)

    t0 = time.perf_counter()
    for s in range(steps):
        for k in rollout_obs:
            rollout_obs[k].append(obs[k])
        t1 = time.perf_counter()
        out = pol.act(obs)
        t2 = time.perf_counter()
        obs, r, d, _ = vec.step(out["actions"])
        t3 = time.perf_counter()
        t_policy += t2 - t1
        t_env += t3 - t2
        actions[s] = out["actions"]
        rewards[s] = r
        dones[s] = d.astype(np.float32)
        logps[s] = out["logp"]
        values[s] = out["value"]
    total = time.perf_counter() - t0

    # 简化 PPO 更新计时（只做前向+反向）
    T, N, F = actions.shape
    N_total = T * N
    buf = {k: np.stack(v, axis=0).reshape((N_total,) + np.stack(v, axis=0).shape[2:]) for k, v in rollout_obs.items()}
    act_t = torch.as_tensor(actions.reshape(N_total, F), dtype=torch.int64)
    adv = torch.randn(N_total)
    ret = torch.randn(N_total)
    opt = torch.optim.Adam(pol.net.parameters(), lr=3e-4)
    t4 = time.perf_counter()
    for _ in range(update_epochs):
        perm = np.random.permutation(N_total)
        for st in range(0, N_total, minibatch):
            mb = perm[st:st + minibatch]
            batch = {k: v[mb] for k, v in buf.items()}
            logp, ent, val = pol.evaluate_actions(batch, act_t[mb])
            loss = -(logp * adv[mb]).mean() + 0.5 * ((val - ret[mb]) ** 2).mean() - 0.01 * ent.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    t_update = time.perf_counter() - t4

    samples = steps * num_envs
    return {
        "num_envs": num_envs,
        "rollout_steps": steps,
        "samples": samples,
        "policy_infer_sec": round(t_policy, 3),
        "env_step_sec": round(t_env, 3),
        "rollout_total_sec": round(total, 3),
        "ppo_update_sec": round(t_update, 3),
        "env_steps_per_sec": round(samples / total, 1),
        "samples_per_sec_with_update": round(samples / (total + t_update), 1),
        "policy_infer_ms_per_step": round(1000 * t_policy / steps, 2),
        "env_step_ms_per_step": round(1000 * t_env / steps, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(ROOT, "runs/perf_baseline.json"))
    args = parser.parse_args()
    results = []
    for n in [8, 32, 64]:
        r = bench(n, 64)
        results.append(r)
        print(json.dumps(r, ensure_ascii=False))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("saved:", args.out)


if __name__ == "__main__":
    main()
