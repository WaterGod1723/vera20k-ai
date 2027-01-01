"""GPU/张量后端 PPO 训练器：向量化战场 + 设备侧 rollout buffer + 批量 GAE/更新。"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import time
from typing import Dict, List, Optional

import torch

from environment.config import config_hash, deep_get
from environment.torch_vec_env import TorchBattlefieldEnv

from .policy import Policy

OBS_KEYS = ["friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"]


class TorchPPOTrainer:
    def __init__(self, cfg: Dict, out_dir: Optional[str] = None):
        self.cfg = copy.deepcopy(cfg)
        self.out_dir = out_dir or str(deep_get(cfg, "training.out_dir", "runs/default"))
        os.makedirs(self.out_dir, exist_ok=True)
        torch_device = str(deep_get(cfg, "training.torch.device", "cpu"))
        # 让策略网络与向量化环境处于同一设备
        self.cfg["training"]["device"] = torch_device
        dtype_name = str(deep_get(cfg, "training.torch.dtype", "float32"))
        seed = int(deep_get(cfg, "training.seed", 42))
        torch.manual_seed(seed)
        if torch_device == "cuda":
            torch.cuda.manual_seed_all(seed)

        self.num_envs = int(deep_get(cfg, "training.num_envs", 16))
        self.rollout_steps = int(deep_get(cfg, "training.rollout_steps", 256))
        self.gamma = float(deep_get(cfg, "training.gamma", 0.99))
        self.gae_lambda = float(deep_get(cfg, "training.gae_lambda", 0.95))
        self.clip_coef = float(deep_get(cfg, "training.clip_coef", 0.2))
        self.ent_coef = float(deep_get(cfg, "training.ent_coef", 0.01))
        self.vf_coef = float(deep_get(cfg, "training.vf_coef", 0.5))
        self.max_grad_norm = float(deep_get(cfg, "training.max_grad_norm", 0.5))
        self.update_epochs = int(deep_get(cfg, "training.update_epochs", 4))
        self.minibatch_size = int(deep_get(cfg, "training.minibatch_size", 512))
        self.lr_anneal = bool(deep_get(cfg, "training.lr_anneal", True))
        self.total_timesteps = int(deep_get(cfg, "training.total_timesteps", 100000))

        self.env = TorchBattlefieldEnv(
            self.cfg,
            self.num_envs,
            device=torch_device,
            seed=seed,
            dtype=dtype_name,
        )
        self.device = self.env.device
        self.controlled_enemy = bool(getattr(self.env, "controlled_enemy", False))
        self_team = "ENEMY" if self.controlled_enemy else "FRIENDLY"
        opp_team = "FRIENDLY" if self.controlled_enemy else "ENEMY"
        self.policy = Policy(self.cfg, team=self_team)
        init_model = deep_get(self.cfg, "training.init_model", None)
        if init_model:
            payload = self.policy.load(str(init_model))
            print("[torch_trainer] loaded init model: %s (steps=%s)" % (init_model, payload.get("timesteps")), flush=True)
        print("[torch_trainer] policy_team=%s use_rnn=%s directions=%s" % (self_team, self.policy.use_rnn, True), flush=True)
        # 策略对手模式：策略控制 training.controlled_team，另一方由冻结对手策略控制
        self.opponent_policy = None
        self.opponent_policies: List[Policy] = []
        self.opponent_allow_directions_list: List[bool] = []
        if getattr(self.env, "policy_opponent", False):
            opponent_model = deep_get(self.cfg, "training.opponent_model", None)
            opponent_models_cfg = deep_get(self.cfg, "training.opponent_models", None)
            if isinstance(opponent_models_cfg, (list, tuple)) and len(opponent_models_cfg) > 0:
                opponent_paths = [str(p) for p in opponent_models_cfg]
            elif opponent_model:
                opponent_paths = [str(opponent_model)]
            else:
                raise ValueError("策略对手模式必须配置 training.opponent_model 或 training.opponent_models")
            self.opponent_deterministic = bool(deep_get(self.cfg, "training.opponent_deterministic", True))
            opp_dirs_cfg = deep_get(self.cfg, "training.opponent_directions", None)
            for path in opponent_paths:
                policy = Policy(self.cfg, team=opp_team)
                policy.load(path)
                for param in policy.net.parameters():
                    param.requires_grad_(False)
                policy.net.eval()
                allow_dirs = (
                    bool(opp_dirs_cfg) if opp_dirs_cfg is not None else bool(policy.direction_head_loaded)
                )
                self.opponent_policies.append(policy)
                self.opponent_allow_directions_list.append(allow_dirs)
            self.opponent_policy = self.opponent_policies[0]
            self.opponent_allow_directions = self.opponent_allow_directions_list[0]
            print(
                "[torch_trainer] controlled_team=%s opponent_pool=%d models=%s deterministic=%s"
                % (
                    "ENEMY" if self.controlled_enemy else "FRIENDLY",
                    len(self.opponent_policies),
                    opponent_paths,
                    self.opponent_deterministic,
                ),
                flush=True,
            )
        self.optimizer = torch.optim.Adam(self.policy.net.parameters(), lr=self._lr(), eps=1e-5)

        self.use_compile = bool(deep_get(cfg, "training.torch.compile", False))
        if self.use_compile and hasattr(torch, "compile"):
            try:
                self.policy.net = torch.compile(self.policy.net)
                print("[torch_trainer] torch.compile enabled", flush=True)
            except Exception as exc:  # pragma: no cover - 取决于硬件/版本
                print("[torch_trainer] torch.compile unavailable: %s" % exc, flush=True)
                self.use_compile = False

    def _lr(self) -> float:
        return float(deep_get(self.cfg, "training.lr", 0.0003))

    def _anneal_lr(self, progress: float):
        if not self.lr_anneal:
            return
        lr_now = self._lr() * (1.0 - 0.9 * min(1.0, max(0.0, progress)))
        for group in self.optimizer.param_groups:
            group["lr"] = lr_now

    def _autocast(self):
        if bool(deep_get(self.cfg, "training.torch.amp", False)) and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # ---------- rollout ----------
    def _collect_rollout(self):
        T, B, F = self.rollout_steps, self.num_envs, self.policy.F
        dev = self.device
        obs = self.env.reset()
        buf_obs: Dict[str, List[torch.Tensor]] = {k: [] for k in OBS_KEYS}
        actions = torch.zeros(T, B, F, dtype=torch.long, device=dev)
        logps = torch.zeros(T, B, dtype=torch.float32, device=dev)
        values = torch.zeros(T, B, dtype=torch.float32, device=dev)
        rewards = torch.zeros(T, B, dtype=torch.float32, device=dev)
        dones = torch.zeros(T, B, dtype=torch.float32, device=dev)
        finished_returns: List[float] = []
        wins = 0
        finished = 0
        # 统计本 rollout 内结束回合的兵力对比，确认训练覆盖攻方少于/等于/多于守方
        force_counts = {"attacker_less": 0, "attacker_equal": 0, "attacker_more": 0}
        ep_returns = torch.zeros(B, dtype=torch.float32, device=dev)
        hidden = self.policy.init_hidden(B)
        opp_count = len(self.opponent_policies)
        opp_hidden = (
            self.opponent_policies[0].init_hidden(B) if opp_count == 1 else None
        )
        opp_idx = (
            torch.randint(0, opp_count, (B,), device=dev) if opp_count > 1 else None
        )
        opp_hiddens = (
            [p.init_hidden(B) for p in self.opponent_policies] if opp_count > 1 else None
        )

        for step in range(T):
            for k in OBS_KEYS:
                buf_obs[k].append(obs[k].clone())
            out = self.policy.act_tensors(obs, allow_directions=True, hidden=hidden)
            act = out["actions"]
            if hidden is not None:
                hidden = out["hidden"]
            actions[step] = act
            logps[step] = out["logp"]
            values[step] = out["value"]
            if opp_count == 1:
                p0 = self.opponent_policies[0]
                opp_out = p0.act_tensors(
                    self.env.opp_obs,
                    deterministic=self.opponent_deterministic,
                    allow_directions=self.opponent_allow_directions_list[0],
                    hidden=opp_hidden,
                )
                if opp_hidden is not None:
                    opp_hidden = opp_out["hidden"]
                opp_actions = opp_out["actions"]
            elif opp_count > 1:
                opp_actions = torch.zeros(B, F, dtype=torch.long, device=dev)
                for k, opp in enumerate(self.opponent_policies):
                    mask = opp_idx == k
                    if not bool(mask.any()):
                        continue
                    sub_obs = {key: val[mask] for key, val in self.env.opp_obs.items()}
                    sub_hidden = opp_hiddens[k][mask] if opp_hiddens[k] is not None else None
                    sub_out = opp.act_tensors(
                        sub_obs,
                        deterministic=self.opponent_deterministic,
                        allow_directions=self.opponent_allow_directions_list[k],
                        hidden=sub_hidden,
                    )
                    opp_actions[mask] = sub_out["actions"]
                    if sub_out["hidden"] is not None:
                        new_h = opp_hiddens[k].clone()
                        new_h[mask] = sub_out["hidden"]
                        opp_hiddens[k] = new_h
            else:
                opp_actions = None
            if opp_actions is not None:
                obs, reward, done, info = self.env.step(act, opponent_actions=opp_actions)
            else:
                obs, reward, done, info = self.env.step(act)
            rewards[step] = reward
            dones[step] = done.float()
            if hidden is not None:
                hidden = hidden * (1.0 - done.float()).unsqueeze(-1)
            if opp_count == 1 and opp_hidden is not None:
                opp_hidden = opp_hidden * (1.0 - done.float()).unsqueeze(-1)
            ep_returns = ep_returns + reward
            if done.any():
                done_idx = torch.nonzero(done, as_tuple=False).flatten()
                if opp_count > 1:
                    for k in range(opp_count):
                        if opp_hiddens[k] is not None:
                            opp_hiddens[k][done_idx] = 0.0
                    opp_idx[done_idx] = torch.randint(0, opp_count, (int(done_idx.numel()),), device=dev)
                for i in done_idx.tolist():
                    finished_returns.append(float(ep_returns[i].item()))
                    finished += 1
                    if bool(info["won"][i]):
                        wins += 1
                    if "init_enemy" in info and "init_friendly" in info:
                        n_att = int(info["init_enemy"][i])
                        n_def = int(info["init_friendly"][i])
                        if n_att < n_def:
                            force_counts["attacker_less"] += 1
                        elif n_att == n_def:
                            force_counts["attacker_equal"] += 1
                        else:
                            force_counts["attacker_more"] += 1
                ep_returns = torch.where(done, torch.zeros_like(ep_returns), ep_returns)

        with torch.no_grad():
            out = self.policy.act_tensors(
                obs, deterministic=True, allow_directions=True, hidden=hidden
            )
            last_value = out["value"].float()

        buf_obs_t = {k: torch.stack(v, dim=0) for k, v in buf_obs.items()}
        return {
            "obs": buf_obs_t,
            "actions": actions,
            "logp": logps,
            "values": values,
            "rewards": rewards,
            "dones": dones,
            "last_value": last_value,
            "returns": finished_returns,
            "wins": wins,
            "episodes": finished,
            "force_counts": force_counts,
        }

    def _compute_gae_torch(self, rollout) -> Dict[str, torch.Tensor]:
        """批量 GAE：对时间维反序循环，对 B 个环境完全向量化。"""
        T = rollout["rewards"].shape[0]
        rewards = rollout["rewards"]
        values = rollout["values"]
        dones = rollout["dones"]
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros_like(rewards[0])
        next_value = rollout["last_value"]
        for t in range(T - 1, -1, -1):
            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value * non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * non_terminal * last_gae
            advantages[t] = last_gae
            next_value = values[t]
        returns = advantages + values
        return {"advantages": advantages, "returns": returns}

    # ---------- update ----------
    def _update(self, rollout, gae) -> Dict[str, float]:
        if self.policy.use_rnn:
            return self._update_recurrent(rollout, gae)
        T, B, F = rollout["actions"].shape
        N_total = T * B
        dev = self.device
        obs_flat = {k: v.reshape((N_total,) + tuple(v.shape[2:])) for k, v in rollout["obs"].items()}
        actions_flat = rollout["actions"].reshape(N_total, F)
        old_logp_flat = rollout["logp"].reshape(N_total)
        advantages = gae["advantages"].reshape(N_total)
        returns = gae["returns"].reshape(N_total)
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        losses = {"policy": 0.0, "value": 0.0, "entropy": 0.0}
        n_updates = 0
        for _ in range(self.update_epochs):
            perm = torch.randperm(N_total, device=dev)
            for start in range(0, N_total, self.minibatch_size):
                mb = perm[start : start + self.minibatch_size]
                batch = {k: v[mb] for k, v in obs_flat.items()}
                act = actions_flat[mb]
                with self._autocast():
                    logp, entropy, value = self.policy.evaluate_actions(batch, act, allow_directions=True)
                    logp = logp.float()
                    entropy = entropy.float()
                    value = value.float()
                    ratio = torch.exp(logp - old_logp_flat[mb])
                    adv_mb = adv_norm[mb]
                    pg1 = ratio * adv_mb
                    pg2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * adv_mb
                    policy_loss = -torch.min(pg1, pg2).mean()
                    value_loss = 0.5 * (value - returns[mb]).pow(2).mean()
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

    def _update_recurrent(self, rollout, gae) -> Dict[str, float]:
        """RNN 策略更新：按环境整条 rollout 序列做截断 BPTT，minibatch 以“序列条数”计。"""
        T, B, F = rollout["actions"].shape
        dev = self.device
        advantages = gae["advantages"]
        returns = gae["returns"]
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        seq_batch = max(1, min(B, self.minibatch_size // max(1, T)))
        losses = {"policy": 0.0, "value": 0.0, "entropy": 0.0}
        n_updates = 0
        for _ in range(self.update_epochs):
            perm = torch.randperm(B, device=dev)
            for start in range(0, B, seq_batch):
                mb = perm[start : start + seq_batch]
                batch = {k: v[:, mb] for k, v in rollout["obs"].items()}
                act = rollout["actions"][:, mb]
                old_logp = rollout["logp"][:, mb]
                dones = rollout["dones"][:, mb]
                adv_mb = adv_norm[:, mb]
                ret_mb = returns[:, mb]
                with self._autocast():
                    logp, entropy, value = self.policy.evaluate_sequence(
                        batch, act, dones, allow_directions=True
                    )
                    logp = logp.float()
                    entropy = entropy.float()
                    value = value.float()
                    ratio = torch.exp(logp - old_logp)
                    pg1 = ratio * adv_mb
                    pg2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * adv_mb
                    policy_loss = -torch.min(pg1, pg2).mean()
                    value_loss = 0.5 * (value - ret_mb).pow(2).mean()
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
            rollout = self._collect_rollout()
            gae = self._compute_gae_torch(rollout)
            losses = self._update(rollout, gae)
            total_steps += steps_per_iter
            elapsed = time.time() - t0
            mean_ret = (
                sum(rollout["returns"]) / len(rollout["returns"])
                if rollout["returns"]
                else float("nan")
            )
            win_rate = rollout["wins"] / rollout["episodes"] if rollout["episodes"] else float("nan")
            record = {
                "iter": it,
                "timesteps": total_steps,
                "mean_return": mean_ret,
                "win_rate": win_rate,
                "episodes": rollout["episodes"],
                "force_attacker_less": rollout["force_counts"]["attacker_less"],
                "force_attacker_equal": rollout["force_counts"]["attacker_equal"],
                "force_attacker_more": rollout["force_counts"]["attacker_more"],
                "policy_loss": losses["policy"],
                "value_loss": losses["value"],
                "entropy": losses["entropy"],
                "elapsed_sec": round(elapsed, 2),
                "samples_per_sec": round(total_steps / max(1e-9, elapsed), 1),
            }
            with open(metrics_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            if it % log_interval == 0 or it == 1 or it == n_iters:
                print(
                    "[torch iter %3d/%d] steps=%6d return=%7.3f win=%.2f eps=%2d force[</=/>]=%d/%d/%d pi=%.4f vf=%.4f ent=%.3f %.0f samples/s (%.1fs)"
                    % (
                        it,
                        n_iters,
                        total_steps,
                        mean_ret,
                        win_rate if rollout["episodes"] else -1.0,
                        rollout["episodes"],
                        rollout["force_counts"]["attacker_less"],
                        rollout["force_counts"]["attacker_equal"],
                        rollout["force_counts"]["attacker_more"],
                        losses["policy"],
                        losses["value"],
                        losses["entropy"],
                        record["samples_per_sec"],
                        elapsed,
                    ),
                    flush=True,
                )
            if it % save_interval == 0 or it == n_iters:
                self.policy.save(os.path.join(self.out_dir, "model.pt"))

        summary.update(
            {
                "total_timesteps": total_steps,
                "elapsed_sec": round(time.time() - t0, 2),
                "samples_per_sec": round(total_steps / max(1e-9, time.time() - t0), 1),
                "config_hash": config_hash(self.cfg),
            }
        )
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        return summary
