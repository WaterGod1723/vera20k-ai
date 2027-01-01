"""PPO 训练器（自定义实现，支持多攻击者 × 多目标的带掩码动作空间）。"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from environment.config import config_hash, deep_get
from environment.env import BattlefieldEnv

from .policy import Policy

OBS_KEYS = ["friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"]


class VecEnv:
    """极简同步向量化环境：自动 reset，返回堆叠后的观察数组。"""

    def __init__(self, cfg: Dict, n_envs: int, scenario_name: Optional[str] = None):
        self.cfg = cfg
        self.envs = [BattlefieldEnv(cfg, scenario_name) for _ in range(n_envs)]
        self.n_envs = n_envs

    def reset(self, seeds: Optional[List[int]] = None) -> Dict[str, np.ndarray]:
        obs = []
        for i, env in enumerate(self.envs):
            seed = None if seeds is None else int(seeds[i])
            o, _ = env.reset(seed=seed)
            obs.append(o)
        return Policy.stack_obs(obs)

    def step(self, actions: np.ndarray):
        obs_list, rewards, dones, infos = [], np.zeros(self.n_envs, dtype=np.float32), np.zeros(self.n_envs, dtype=bool), []
        for i, env in enumerate(self.envs):
            o, r, done, info = env.step(actions[i])
            rewards[i] = r
            if done:
                dones[i] = True
                o, _ = env.reset()
            obs_list.append(o)
            infos.append(info)
        return Policy.stack_obs(obs_list), rewards, dones, infos


class PPOTrainer:
    def __init__(self, cfg: Dict, out_dir: Optional[str] = None):
        self.cfg = cfg
        self.out_dir = out_dir or str(deep_get(cfg, "training.out_dir", "runs/default"))
        os.makedirs(self.out_dir, exist_ok=True)
        seed = int(deep_get(cfg, "training.seed", 42))
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.policy = Policy(cfg)
        if self.policy.use_rnn:
            raise ValueError("CPU 模拟器后端暂不支持 RNN 记忆策略，请使用 training.sim_backend: torch")
        self.optimizer = torch.optim.Adam(self.policy.net.parameters(), lr=self._lr(), eps=1e-5)

        self.num_envs = int(deep_get(cfg, "training.num_envs", 8))
        self.rollout_steps = int(deep_get(cfg, "training.rollout_steps", 256))
        self.gamma = float(deep_get(cfg, "training.gamma", 0.99))
        self.gae_lambda = float(deep_get(cfg, "training.gae_lambda", 0.95))
        self.clip_coef = float(deep_get(cfg, "training.clip_coef", 0.2))
        self.ent_coef = float(deep_get(cfg, "training.ent_coef", 0.01))
        self.vf_coef = float(deep_get(cfg, "training.vf_coef", 0.5))
        self.max_grad_norm = float(deep_get(cfg, "training.max_grad_norm", 0.5))
        self.update_epochs = int(deep_get(cfg, "training.update_epochs", 4))
        self.minibatch_size = int(deep_get(cfg, "training.minibatch_size", 256))
        self.lr_anneal = bool(deep_get(cfg, "training.lr_anneal", True))
        self.total_timesteps = int(deep_get(cfg, "training.total_timesteps", 100000))
        self.win_history: List[float] = []

    def _lr(self) -> float:
        return float(deep_get(self.cfg, "training.lr", 0.0003))

    def _anneal_lr(self, progress: float):
        if not self.lr_anneal:
            return
        lr_now = self._lr() * (1.0 - 0.9 * min(1.0, max(0.0, progress)))
        for group in self.optimizer.param_groups:
            group["lr"] = lr_now

    def _collect_rollout(self, vec: VecEnv):
        T, N, F = self.rollout_steps, self.num_envs, self.policy.F
        buf_obs = {k: [] for k in OBS_KEYS}
        actions = np.zeros((T, N, F), dtype=np.int64)
        logps = np.zeros((T, N), dtype=np.float32)
        values = np.zeros((T, N), dtype=np.float32)
        rewards = np.zeros((T, N), dtype=np.float32)
        dones = np.zeros((T, N), dtype=np.float32)

        obs = vec.reset()
        ep_returns = np.zeros(N, dtype=np.float32)
        ep_lengths = np.zeros(N, dtype=np.int64)
        finished_returns: List[float] = []
        wins = 0
        finished = 0

        for step in range(T):
            for k in OBS_KEYS:
                buf_obs[k].append(obs[k])
            out = self.policy.act(obs)
            actions[step] = out["actions"]
            logps[step] = out["logp"]
            values[step] = out["value"]

            next_obs, reward, done, infos = vec.step(out["actions"])
            rewards[step] = reward
            dones[step] = done.astype(np.float32)
            ep_returns += reward
            ep_lengths += 1
            for i, done_i in enumerate(done):
                if done_i:
                    finished_returns.append(float(ep_returns[i]))
                    finished += 1
                    if infos[i].get("won"):
                        wins += 1
                    ep_returns[i] = 0.0
                    ep_lengths[i] = 0
            obs = next_obs

        with torch.no_grad():
            t = self.policy.tensors(obs)
            _, last_value, _ = self.policy.net(**t)
            last_value = last_value.cpu().numpy()

        buf_obs = {k: np.stack(v, axis=0) for k, v in buf_obs.items()}
        return {
            "obs": buf_obs,
            "actions": actions,
            "logp": logps,
            "values": values,
            "rewards": rewards,
            "dones": dones,
            "last_value": last_value,
            "returns": finished_returns,
            "wins": wins,
            "episodes": finished,
        }

    def _compute_gae(self, rollout):
        rewards = rollout["rewards"]
        values = rollout["values"]
        dones = rollout["dones"]
        T, N = rewards.shape
        advantages = np.zeros_like(rewards)
        last_gae = np.zeros(N, dtype=np.float32)
        next_value = rollout["last_value"]
        for t in reversed(range(T)):
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
            next_value = values[t]
        returns = advantages + values
        return advantages, returns

    def _update(self, rollout, advantages, returns) -> Dict[str, float]:
        T, N, F = rollout["actions"].shape
        N_total = T * N
        obs_flat = {k: v.reshape((N_total,) + v.shape[2:]) for k, v in rollout["obs"].items()}
        actions_flat = rollout["actions"].reshape(N_total, F)
        old_logp_flat = rollout["logp"].reshape(N_total)
        adv_flat = advantages.reshape(N_total)
        ret_flat = returns.reshape(N_total)

        dev = self.policy.device
        adv_t = torch.as_tensor(adv_flat, dtype=torch.float32, device=dev)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        losses = {"policy": 0.0, "value": 0.0, "entropy": 0.0}
        n_updates = 0
        indices = np.arange(N_total)
        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, N_total, self.minibatch_size):
                mb = indices[start : start + self.minibatch_size]
                batch = {k: v[mb] for k, v in obs_flat.items()}
                act = torch.as_tensor(actions_flat[mb], dtype=torch.int64, device=dev)
                old_logp = torch.as_tensor(old_logp_flat[mb], dtype=torch.float32, device=dev)
                logp, entropy, value = self.policy.evaluate_actions(batch, act)
                ratio = torch.exp(logp - old_logp)
                adv_mb = adv_t[mb]
                pg1 = ratio * adv_mb
                pg2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * adv_mb
                policy_loss = -torch.min(pg1, pg2).mean()
                value_loss = 0.5 * (value - torch.as_tensor(ret_flat[mb], dtype=torch.float32, device=dev)).pow(2).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy_loss
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.net.parameters(), self.max_grad_norm)
                self.optimizer.step()
                losses["policy"] += float(policy_loss.item())
                losses["value"] += float(value_loss.item())
                losses["entropy"] += float(entropy_loss.item())
                n_updates += 1
        for key in losses:
            losses[key] /= max(1, n_updates)
        return losses

    def train(self) -> Dict:
        vec = VecEnv(self.cfg, self.num_envs)
        steps_per_iter = self.num_envs * self.rollout_steps
        n_iters = max(1, self.total_timesteps // steps_per_iter)
        log_interval = int(deep_get(self.cfg, "training.log_interval", 5))
        save_interval = int(deep_get(self.cfg, "training.save_interval", 25))
        metrics_path = os.path.join(self.out_dir, "metrics.jsonl")
        t0 = time.time()
        total_steps = 0
        summary = {"iterations": n_iters, "steps_per_iter": steps_per_iter}

        for it in range(1, n_iters + 1):
            self._anneal_lr((it - 1) / max(1, n_iters))
            rollout = self._collect_rollout(vec)
            advantages, returns = self._compute_gae(rollout)
            losses = self._update(rollout, advantages, returns)
            total_steps += steps_per_iter

            mean_ret = float(np.mean(rollout["returns"])) if rollout["returns"] else float("nan")
            win_rate = rollout["wins"] / rollout["episodes"] if rollout["episodes"] else float("nan")
            record = {
                "iter": it,
                "timesteps": total_steps,
                "mean_return": mean_ret,
                "win_rate": win_rate,
                "episodes": rollout["episodes"],
                "policy_loss": losses["policy"],
                "value_loss": losses["value"],
                "entropy": losses["entropy"],
                "elapsed_sec": round(time.time() - t0, 2),
            }
            with open(metrics_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

            if it % log_interval == 0 or it == 1 or it == n_iters:
                print(
                    "[iter %3d/%d] steps=%6d return=%7.3f win=%.2f episodes=%2d "
                    "pi=%.4f vf=%.4f ent=%.3f (%.1fs)"
                    % (
                        it,
                        n_iters,
                        total_steps,
                        mean_ret,
                        win_rate if rollout["episodes"] else -1.0,
                        rollout["episodes"],
                        losses["policy"],
                        losses["value"],
                        losses["entropy"],
                        time.time() - t0,
                    ),
                    flush=True,
                )

            if it % save_interval == 0 or it == n_iters:
                self.policy.save(os.path.join(self.out_dir, "model.pt"))
                self.policy.save(os.path.join(self.out_dir, "checkpoint_%04d.pt" % it))

        summary.update({"total_timesteps": total_steps, "elapsed_sec": round(time.time() - t0, 2), "config_hash": config_hash(self.cfg)})
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        return summary
