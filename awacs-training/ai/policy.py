"""策略网络：实体集合 Transformer（主）+ 展平 MLP（基线），均带合法动作掩码。"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from environment.action import n_direction_actions
from environment.config import deep_get
from environment.observation import observation_dims, value_feature_enabled

NEG_INF = -1e9


class EntityTransformerPolicyNet(nn.Module):
    def __init__(self, cfg: Dict, team: Optional[str] = None):
        super().__init__()
        dims = observation_dims(cfg)
        self.F = dims["max_friendly"]
        self.E = dims["max_enemy"]
        self.n_dir = n_direction_actions(cfg)
        d = int(deep_get(cfg, "model.transformer.d_model", 96))
        heads = int(deep_get(cfg, "model.transformer.n_heads", 4))
        layers = int(deep_get(cfg, "model.transformer.n_layers", 2))
        ff = int(deep_get(cfg, "model.transformer.ff_dim", 192))
        dropout = float(deep_get(cfg, "model.transformer.dropout", 0.0))
        self.d = d
        # RNN 记忆模块：可选，配置 model.transformer.rnn.enabled/team 控制哪一方启用。
        # 网络始终创建 GRUCell（旧权重缺省时忽略未启用），加载含 memory.* 的权重时自动启用。
        rnn_cfg = deep_get(cfg, "model.transformer.rnn", {}) or {}
        if isinstance(rnn_cfg, dict):
            rnn_enabled = bool(rnn_cfg.get("enabled", False))
            rnn_team = str(rnn_cfg.get("team", "FRIENDLY")).upper()
        else:
            rnn_enabled = bool(rnn_cfg)
            rnn_team = "FRIENDLY"
        if team is None:
            team = deep_get(cfg, "training.controlled_team", "FRIENDLY")
        self.use_rnn = bool(rnn_enabled and str(team).upper() == rnn_team)
        self.use_value_obs = value_feature_enabled(cfg)

        self.f_proj = nn.Sequential(nn.Linear(dims["friendly_dim"], d), nn.GELU(), nn.Linear(d, d))
        self.e_proj = nn.Sequential(nn.Linear(dims["enemy_dim"], d), nn.GELU(), nn.Linear(d, d))
        self.g_proj = nn.Sequential(nn.Linear(dims["global_dim"], d), nn.GELU(), nn.Linear(d, d))
        self.token_type = nn.Embedding(3, d)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=heads,
            dim_feedforward=ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.q_head = nn.Linear(d, d)
        self.k_head = nn.Linear(d, d)
        self.noop_head = nn.Parameter(torch.zeros(d))
        # 方向动作头：仅在配置启用方向动作时创建（旧权重无此参数，加载时允许缺失并按 0 初始化）
        self.direction_head = nn.Linear(d, self.n_dir) if self.n_dir > 0 else None
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # RNN 记忆放在最后创建，避免改变旧（非 RNN）策略其他参数的初始化随机序列
        self.memory = nn.GRUCell(d, d)
        self.mem_proj = nn.Linear(d, d)
        self._init_params()

    def _init_params(self):
        nn.init.normal_(self.token_type.weight, std=0.02)

    def forward(self, f, f_mask, e, e_mask, g, action_mask, hidden=None):
        B = f.shape[0]
        F, E = self.F, self.E
        hf = self.f_proj(f) + self.token_type.weight[0]
        he = self.e_proj(e) + self.token_type.weight[1]
        hg = self.g_proj(g).unsqueeze(1) + self.token_type.weight[2]
        tokens = torch.cat([hf, he, hg], dim=1)
        token_mask = torch.cat(
            [f_mask, e_mask, torch.ones(B, 1, dtype=torch.bool, device=f.device)], dim=1
        )
        out = self.encoder(tokens, src_key_padding_mask=~token_mask)
        hf_out = out[:, :F]
        he_out = out[:, F : F + E]

        pooled = (out * token_mask.unsqueeze(-1).float()).sum(dim=1) / token_mask.sum(
            dim=1, keepdim=True
        ).clamp(min=1)
        hidden_out = None
        if self.use_rnn:
            if hidden is None:
                hidden = f.new_zeros((B, self.d))
            hidden_out = self.memory(pooled, hidden)
            mem = self.mem_proj(hidden_out)
            hf_out = hf_out + mem.unsqueeze(1)
            he_out = he_out + mem.unsqueeze(1)
            pooled = pooled + mem

        q = self.q_head(hf_out)
        k = self.k_head(he_out)
        scale = math.sqrt(self.d)
        attack_logits = torch.einsum("bfd,bed->bfe", q, k) / scale
        noop_logits = torch.einsum("bfd,d->bf", q, self.noop_head) / scale
        parts = [noop_logits.unsqueeze(-1), attack_logits]
        if self.direction_head is not None:
            parts.append(self.direction_head(q))
        logits = torch.cat(parts, dim=-1)
        logits = logits.masked_fill(~action_mask, NEG_INF)
        value = self.value_head(pooled).squeeze(-1)
        return logits, value, hidden_out


class MLPPolicyNet(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        dims = observation_dims(cfg)
        self.F = dims["max_friendly"]
        self.E = dims["max_enemy"]
        self.n_dir = n_direction_actions(cfg)
        hidden = int(deep_get(cfg, "model.mlp.hidden", 128))
        self.n_actions = self.E + 1 + self.n_dir
        in_dim = self.F * dims["friendly_dim"] + self.E * dims["enemy_dim"] + dims["global_dim"]
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.actor = nn.Linear(hidden, self.F * self.n_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, f, f_mask, e, e_mask, g, action_mask):
        B = f.shape[0]
        f_masked = f * f_mask.unsqueeze(-1).float()
        e_masked = e * e_mask.unsqueeze(-1).float()
        x = torch.cat([f_masked.reshape(B, -1), e_masked.reshape(B, -1), g], dim=-1)
        h = self.body(x)
        logits = self.actor(h).reshape(B, self.F, self.n_actions)
        logits = logits.masked_fill(~action_mask, NEG_INF)
        value = self.critic(h).squeeze(-1)
        return logits, value


def resolve_device(cfg: Dict) -> torch.device:
    raw = str(deep_get(cfg, "training.device", "cpu")).lower()
    if raw == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if raw == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 cuda，但当前 PyTorch 不可用 CUDA")
    if raw == "mps":
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
            raise RuntimeError("配置要求 mps，但当前 PyTorch 不可用 MPS")
        return torch.device("mps")
    if raw not in ("cpu", "cuda", "mps"):
        raise ValueError("未知 device: %s" % raw)
    return torch.device(raw)


def build_policy_net(cfg: Dict, kind: Optional[str] = None, team: Optional[str] = None) -> nn.Module:
    kind = kind or str(deep_get(cfg, "training.policy", "transformer"))
    if kind == "transformer":
        return EntityTransformerPolicyNet(cfg, team=team)
    if kind == "mlp":
        return MLPPolicyNet(cfg)
    raise ValueError("未知策略类型: %s" % kind)


class Policy:
    """把策略网络包装成采样/评估接口，负责 obs dict -> torch 张量。"""

    def __init__(self, cfg: Dict, kind: Optional[str] = None, team: Optional[str] = None):
        self.cfg = cfg
        self.kind = kind or str(deep_get(cfg, "training.policy", "transformer"))
        self.team = str(team if team is not None else deep_get(cfg, "training.controlled_team", "FRIENDLY")).upper()
        self.device = resolve_device(cfg)
        self.net = build_policy_net(cfg, self.kind, team=self.team).to(self.device)
        self.amp = bool(deep_get(cfg, "training.torch.amp", False))
        self.dims = observation_dims(cfg)
        self.F = self.dims["max_friendly"]
        self.E = self.dims["max_enemy"]
        self.n_dir = n_direction_actions(cfg)
        self.use_rnn = bool(getattr(self.net, "use_rnn", False))
        self.use_value_obs = value_feature_enabled(cfg)
        # 权重是否包含方向动作头：旧权重加载后为 False，自动屏蔽方向动作以保持旧行为
        self.direction_head_loaded = True

    def init_hidden(self, batch_size: int):
        """RNN 记忆初始隐藏状态；非 RNN 策略返回 None。"""
        if not self.use_rnn:
            return None
        return torch.zeros(batch_size, self.net.d, dtype=torch.float32, device=self.device)

    def _as_hidden(self, hidden, batch_size: int):
        if not self.use_rnn:
            return None
        if hidden is None:
            return self.init_hidden(batch_size)
        if not isinstance(hidden, torch.Tensor):
            hidden = torch.as_tensor(hidden, dtype=torch.float32, device=self.device)
        hidden = hidden.to(device=self.device, dtype=torch.float32)
        if hidden.dim() != 2 or hidden.shape[0] != batch_size or hidden.shape[1] != self.net.d:
            return self.init_hidden(batch_size)
        return hidden

    @staticmethod
    def stack_obs(obs_list):
        """把一批 env 观察 dict 堆成 numpy 数组字典。"""
        keys = ["friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"]
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    def tensors(self, batch: Dict):
        dev = self.device

        def _to(value, dtype):
            if isinstance(value, torch.Tensor):
                return value.to(device=dev, dtype=dtype)
            return torch.as_tensor(value, dtype=dtype, device=dev)

        return {
            "f": _to(batch["friendly"], torch.float32),
            "f_mask": _to(batch["friendly_mask"], torch.bool),
            "e": _to(batch["enemy"], torch.float32),
            "e_mask": _to(batch["enemy_mask"], torch.bool),
            "g": _to(batch["global"], torch.float32),
            "action_mask": _to(batch["action_mask"], torch.bool),
        }

    def _inputs(self, batch: Dict, allow_directions: Optional[bool] = None) -> Dict:
        t = self.tensors(batch)
        if allow_directions is None:
            allow_directions = self.direction_head_loaded
        if not allow_directions and self.n_dir > 0:
            t["action_mask"] = t["action_mask"].clone()
            t["action_mask"][..., -self.n_dir :] = False
        return t

    def _autocast_ctx(self):
        import contextlib

        if self.amp and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def act_tensors(
        self,
        batch: Dict,
        deterministic: bool = False,
        allow_directions: Optional[bool] = None,
        hidden=None,
    ) -> Dict:
        """张量输入/张量输出（GPU 向量化后端用，避免 numpy 往返）。"""
        self.net.eval()
        t = self._inputs(batch, allow_directions)
        B = t["f"].shape[0]
        h_in = self._as_hidden(hidden, B)
        with self._autocast_ctx():
            logits, value, h_out = self.net(**t, hidden=h_in)
        logits = logits.float()
        value = value.float()
        B, F, A = logits.shape
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        if deterministic:
            actions = logits.argmax(dim=-1)
        else:
            flat = probs.reshape(-1, A)
            actions = torch.multinomial(flat, num_samples=1).reshape(B, F)
        row_valid = t["f_mask"].float()
        chosen_logp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        logp = (chosen_logp * row_valid).sum(dim=-1)
        entropy = (-(probs * log_probs).masked_fill(probs <= 1e-12, 0.0).sum(dim=-1) * row_valid).sum(dim=-1)
        return {"actions": actions, "logp": logp, "entropy": entropy, "value": value, "hidden": h_out}

    @torch.no_grad()
    def act(
        self,
        batch: Dict,
        deterministic: bool = False,
        allow_directions: Optional[bool] = None,
        hidden=None,
    ) -> Dict:
        out = self.act_tensors(
            batch, deterministic=deterministic, allow_directions=allow_directions, hidden=hidden
        )
        return {
            "actions": out["actions"].cpu().numpy().astype(np.int64),
            "logp": out["logp"].cpu().numpy(),
            "entropy": out["entropy"].cpu().numpy(),
            "value": out["value"].cpu().numpy(),
            "hidden": None if out["hidden"] is None else out["hidden"].cpu().numpy(),
        }

    def evaluate_actions(self, batch: Dict, actions: torch.Tensor, allow_directions: Optional[bool] = None):
        actions = actions.to(self.device)
        t = self._inputs(batch, allow_directions)
        B = t["f"].shape[0]
        with self._autocast_ctx():
            logits, value, _ = self.net(**t, hidden=None)
        logits = logits.float()
        value = value.float()
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        row_valid = t["f_mask"].float()
        chosen_logp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        logp = (chosen_logp * row_valid).sum(dim=-1)
        entropy = (-(probs * log_probs).masked_fill(probs <= 1e-12, 0.0).sum(dim=-1) * row_valid).sum(dim=-1)
        return logp, entropy, value

    def evaluate_sequence(
        self,
        batch: Dict,
        actions: torch.Tensor,
        dones: torch.Tensor,
        allow_directions: Optional[bool] = None,
    ):
        """按时间维展开 RNN 记忆并带梯度计算 logp/entropy/value（截断 BPTT）。

        batch 各键形状 [T, G, ...]，actions [T, G, F]，dones [T, G]（True 表示该步后回合结束，
        下一步前将隐藏状态清零）。返回 [T, G] 的三个张量。
        """
        actions = actions.to(self.device)
        dones = dones.to(self.device)
        t = self._inputs(batch, allow_directions)
        T, G = actions.shape[0], actions.shape[1]
        h = self.init_hidden(G)
        logps = []
        entropies = []
        values = []
        for step in range(T):
            t_step = {k: v[step] for k, v in t.items()}
            with self._autocast_ctx():
                logits, value, h_new = self.net(**t_step, hidden=h)
            logits = logits.float()
            value = value.float()
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            row_valid = t_step["f_mask"].float()
            act = actions[step]
            chosen_logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
            logp = (chosen_logp * row_valid).sum(dim=-1)
            entropy = (-(probs * log_probs).masked_fill(probs <= 1e-12, 0.0).sum(dim=-1) * row_valid).sum(dim=-1)
            logps.append(logp)
            entropies.append(entropy)
            values.append(value)
            keep = (1.0 - dones[step].float()).unsqueeze(-1)
            h = h_new * keep
        return torch.stack(logps, dim=0), torch.stack(entropies, dim=0), torch.stack(values, dim=0)

    def save(self, path: str):
        state = self.net.state_dict()
        if not self.use_rnn:
            state = {
                k: v for k, v in state.items()
                if not (k.startswith("memory.") or k.startswith("mem_proj."))
            }
        payload = {
            "policy_kind": self.kind,
            "rnn": bool(self.use_rnn),
            "observe_value": bool(self.use_value_obs),
            "observation_schema_version": int(
                deep_get(self.cfg, "meta.observation_schema_version", 1)
            ),
            "state_dict": {k: v.detach().cpu() for k, v in state.items()},
        }
        torch.save(payload, path)

    def load(self, path: str):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload["state_dict"]
        # 旧（无价值观察特征）检查点热启动到启用 value.observe/value.dynamic 的新模型：
        # 单元特征输入维度多 1，在 f_proj/e_proj 第一层权重末尾补零列（初始不改变旧策略输出），
        # 新增的价值特征权重在训练中再学习。
        expected = self.net.state_dict()
        padded_inputs = {}
        for key in ("f_proj.0.weight", "e_proj.0.weight"):
            if key in state and key in expected and tuple(state[key].shape) != tuple(expected[key].shape):
                old_w, new_shape = state[key], tuple(expected[key].shape)
                pad_cols = new_shape[1] - old_w.shape[1] if old_w.dim() == 2 else -1
                if old_w.dim() == 2 and old_w.shape[0] == new_shape[0] and pad_cols > 0:
                    pad = torch.zeros((new_shape[0], pad_cols), dtype=old_w.dtype)
                    state[key] = torch.cat([old_w, pad], dim=1)
                    padded_inputs[key] = pad_cols
                else:
                    raise RuntimeError(
                        "权重输入维度与当前观察不匹配: %s checkpoint=%s model=%s"
                        % (key, tuple(old_w.shape), new_shape)
                    )
        if padded_inputs:
            detail = ", ".join("%s+%d" % (k, n) for k, n in padded_inputs.items())
            print("[policy] 检查点观察特征维度少于当前配置，已在输入层末尾补零列(%s): %s" % (detail, path), flush=True)
        state_has_rnn = any(k.startswith("memory.") or k.startswith("mem_proj.") for k in state)
        if isinstance(self.net, EntityTransformerPolicyNet) and state_has_rnn:
            # 含记忆权重的检查点：无论规则配置是否声明 RNN，都按 RNN 策略运行
            self.net.use_rnn = True
        self.use_rnn = bool(getattr(self.net, "use_rnn", False))
        # 兼容不含方向动作头/记忆模块的旧权重（新增参数保持初始化值）
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        allowed_missing = set()
        dir_keys = {"direction_head.weight", "direction_head.bias"}
        memory_keys = {k for k in self.net.state_dict() if k.startswith("memory.") or k.startswith("mem_proj.")}
        if isinstance(self.net, EntityTransformerPolicyNet):
            if self.net.direction_head is not None:
                allowed_missing |= dir_keys
            if not state_has_rnn:
                allowed_missing |= memory_keys
        missing_set = set(missing)
        if unexpected or (missing_set - allowed_missing):
            raise RuntimeError(
                "权重与当前动作空间不匹配: missing=%s unexpected=%s" % (sorted(missing), sorted(unexpected))
            )
        missing_dir = missing_set & dir_keys if isinstance(self.net, EntityTransformerPolicyNet) else set()
        if missing_dir:
            print("[policy] 旧权重缺少方向动作头，已按初始化值补充: %s" % path, flush=True)
        missing_mem = missing_set & memory_keys
        if missing_mem and self.use_rnn:
            print("[policy] 旧权重缺少 RNN 记忆模块，已按初始化值补充: %s" % path, flush=True)
        self.direction_head_loaded = not bool(missing_dir)
        self.net.to(self.device)
        return payload
