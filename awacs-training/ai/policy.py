"""策略网络：实体集合 Transformer（主）+ 展平 MLP（基线），均带合法动作掩码。"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from environment.action import n_direction_actions
from environment.config import deep_get
from environment.observation import observation_dims

NEG_INF = -1e9


class EntityTransformerPolicyNet(nn.Module):
    def __init__(self, cfg: Dict):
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
        self._init_params()

    def _init_params(self):
        nn.init.normal_(self.token_type.weight, std=0.02)

    def forward(self, f, f_mask, e, e_mask, g, action_mask):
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

        pooled = (out * token_mask.unsqueeze(-1).float()).sum(dim=1) / token_mask.sum(
            dim=1, keepdim=True
        ).clamp(min=1)
        value = self.value_head(pooled).squeeze(-1)
        return logits, value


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


def build_policy_net(cfg: Dict, kind: Optional[str] = None) -> nn.Module:
    kind = kind or str(deep_get(cfg, "training.policy", "transformer"))
    if kind == "transformer":
        return EntityTransformerPolicyNet(cfg)
    if kind == "mlp":
        return MLPPolicyNet(cfg)
    raise ValueError("未知策略类型: %s" % kind)


class Policy:
    """把策略网络包装成采样/评估接口，负责 obs dict -> torch 张量。"""

    def __init__(self, cfg: Dict, kind: Optional[str] = None):
        self.cfg = cfg
        self.kind = kind or str(deep_get(cfg, "training.policy", "transformer"))
        self.device = resolve_device(cfg)
        self.net = build_policy_net(cfg, self.kind).to(self.device)
        self.amp = bool(deep_get(cfg, "training.torch.amp", False))
        self.dims = observation_dims(cfg)
        self.F = self.dims["max_friendly"]
        self.E = self.dims["max_enemy"]
        self.n_dir = n_direction_actions(cfg)
        # 权重是否包含方向动作头：旧权重加载后为 False，自动屏蔽方向动作以保持旧行为
        self.direction_head_loaded = True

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
    def act_tensors(self, batch: Dict, deterministic: bool = False, allow_directions: Optional[bool] = None) -> Dict:
        """张量输入/张量输出（GPU 向量化后端用，避免 numpy 往返）。"""
        self.net.eval()
        t = self._inputs(batch, allow_directions)
        with self._autocast_ctx():
            logits, value = self.net(**t)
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
        return {"actions": actions, "logp": logp, "entropy": entropy, "value": value}

    @torch.no_grad()
    def act(self, batch: Dict, deterministic: bool = False, allow_directions: Optional[bool] = None) -> Dict:
        out = self.act_tensors(batch, deterministic=deterministic, allow_directions=allow_directions)
        return {
            "actions": out["actions"].cpu().numpy().astype(np.int64),
            "logp": out["logp"].cpu().numpy(),
            "entropy": out["entropy"].cpu().numpy(),
            "value": out["value"].cpu().numpy(),
        }

    def evaluate_actions(self, batch: Dict, actions: torch.Tensor, allow_directions: Optional[bool] = None):
        actions = actions.to(self.device)
        t = self._inputs(batch, allow_directions)
        with self._autocast_ctx():
            logits, value = self.net(**t)
        logits = logits.float()
        value = value.float()
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        row_valid = t["f_mask"].float()
        chosen_logp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        logp = (chosen_logp * row_valid).sum(dim=-1)
        entropy = (-(probs * log_probs).masked_fill(probs <= 1e-12, 0.0).sum(dim=-1) * row_valid).sum(dim=-1)
        return logp, entropy, value

    def save(self, path: str):
        payload = {
            "policy_kind": self.kind,
            "observation_schema_version": int(
                deep_get(self.cfg, "meta.observation_schema_version", 1)
            ),
            "state_dict": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
        }
        torch.save(payload, path)

    def load(self, path: str):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload["state_dict"]
        # 兼容不含方向动作头的旧权重（仅 transformer 支持；新增方向头保持初始化值）
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        allowed_missing = set()
        if isinstance(self.net, EntityTransformerPolicyNet) and self.net.direction_head is not None:
            allowed_missing = {"direction_head.weight", "direction_head.bias"}
        if unexpected or (set(missing) - allowed_missing):
            raise RuntimeError(
                "权重与当前动作空间不匹配: missing=%s unexpected=%s" % (sorted(missing), sorted(unexpected))
            )
        if set(missing) & allowed_missing:
            print("[policy] 旧权重缺少方向动作头，已按初始化值补充: %s" % path, flush=True)
        self.direction_head_loaded = not (set(missing) & allowed_missing)
        self.net.to(self.device)
        return payload
