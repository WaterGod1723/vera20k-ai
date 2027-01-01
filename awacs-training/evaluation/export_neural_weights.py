"""Export a trained policy checkpoint for the game's pure-Rust neural layers.

The game embeds a flat little-endian ``f32`` file whose field order matches
``Model::load`` in ``vera20k`` (``src/sim/vera_commander/neural_defense.rs``
and ``neural_attack.rs``). This script also writes a deterministic PyTorch
reference probe used by the Rust parity tests.

Usage (from ``awacs-training/``)::

    python evaluation/export_neural_weights.py \
        --config configs/attacker_shaped20_v15_cont1_league_reward_500k.yaml \
        --model runs/warning_attacker_shaped20_v15_cont1_league_reward_500k/model.pt \
        --out-weights ../.../neural_attack_weights.bin \
        --out-probe ../.../neural_attack_probe.bin

Add ``--expect-weights existing.bin`` to verify an already-embedded model
exports byte-for-byte identically (used to check the defender v13 asset).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.policy import EntityTransformerPolicyNet  # noqa: E402
from environment.action import n_direction_actions  # noqa: E402
from environment.observation import observation_dims  # noqa: E402


def _flat(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().float().reshape(-1).numpy().astype("<f4")


def model_arrays(state: Dict[str, torch.Tensor]) -> List[np.ndarray]:
    """Return every weight tensor in the exact order of the Rust loader."""
    parts: List[np.ndarray] = []

    def add(name: str) -> None:
        parts.append(_flat(state[name]))

    add("f_proj.0.weight")
    add("f_proj.0.bias")
    add("f_proj.2.weight")
    add("f_proj.2.bias")
    add("e_proj.0.weight")
    add("e_proj.0.bias")
    add("e_proj.2.weight")
    add("e_proj.2.bias")
    add("g_proj.0.weight")
    add("g_proj.0.bias")
    add("g_proj.2.weight")
    add("g_proj.2.bias")
    add("token_type.weight")

    layer_count = 1 + max(
        int(k.split(".")[2])
        for k in state
        if k.startswith("encoder.layers.") and k.split(".")[3] == "self_attn"
    )
    for layer in range(layer_count):
        p = f"encoder.layers.{layer}."
        for name in (
            "norm1.weight",
            "norm1.bias",
            "self_attn.in_proj_weight",
            "self_attn.in_proj_bias",
            "self_attn.out_proj.weight",
            "self_attn.out_proj.bias",
            "norm2.weight",
            "norm2.bias",
            "linear1.weight",
            "linear1.bias",
            "linear2.weight",
            "linear2.bias",
        ):
            add(p + name)

    for name in (
        "q_head.weight",
        "q_head.bias",
        "k_head.weight",
        "k_head.bias",
        "noop_head",
        "direction_head.weight",
        "direction_head.bias",
        "value_head.0.weight",
        "value_head.0.bias",
        "value_head.2.weight",
        "value_head.2.bias",
        "memory.weight_ih",
        "memory.weight_hh",
        "memory.bias_ih",
        "memory.bias_hh",
        "mem_proj.weight",
        "mem_proj.bias",
    ):
        add(name)
    return parts


def load_policy(cfg: Dict, model_path: str) -> EntityTransformerPolicyNet:
    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    net = EntityTransformerPolicyNet(cfg, team=str(cfg.get("training", {}).get("controlled_team", "FRIENDLY")))
    net.load_state_dict(state)
    net.eval()
    return net


def make_probe(cfg: Dict, net: EntityTransformerPolicyNet, seed: int = 20260102) -> bytes:
    dims = observation_dims(cfg)
    F = int(dims["max_friendly"])
    E = int(dims["max_enemy"])
    n_dir = n_direction_actions(cfg)
    n_act = E + 1 + n_dir
    rng = np.random.RandomState(seed)
    f = rng.normal(0.0, 0.5, (1, F, dims["friendly_dim"])).astype(np.float32)
    e = rng.normal(0.0, 0.5, (1, E, dims["enemy_dim"])).astype(np.float32)
    f_mask = np.zeros((1, F), dtype=bool)
    e_mask = np.zeros((1, E), dtype=bool)
    f_mask[0, :5] = True
    e_mask[0, :7] = True
    g = rng.uniform(-1.0, 1.0, (1, dims["global_dim"])).astype(np.float32)
    action_mask = np.zeros((1, F, n_act), dtype=bool)
    action_mask[0, :5, 0] = True
    action_mask[0, :5, 1 : 1 + E] = rng.rand(5, E) > 0.6
    action_mask[0, :5, 1 + E :] = True
    hidden = rng.normal(0.0, 0.3, (1, net.d)).astype(np.float32)

    with torch.no_grad():
        logits, value, hidden_out = net(
            torch.from_numpy(f),
            torch.from_numpy(f_mask),
            torch.from_numpy(e),
            torch.from_numpy(e_mask),
            torch.from_numpy(g),
            torch.from_numpy(action_mask),
            hidden=torch.from_numpy(hidden),
        )
    logits = logits.numpy()[0].astype(np.float32)
    hidden_out = hidden_out.numpy()[0].astype(np.float32)
    actions = logits.argmax(axis=-1).astype("<i4")
    value = value.numpy().astype(np.float32)[0:1]

    out = bytearray()
    for array in (f, e):
        out += array.astype("<f4").tobytes()
    out += f_mask.astype(np.uint8).tobytes()
    out += e_mask.astype(np.uint8).tobytes()
    out += g.astype("<f4").tobytes()
    out += action_mask.astype(np.uint8).tobytes()
    out += hidden.astype("<f4").tobytes()
    out += logits.astype("<f4").tobytes()
    out += hidden_out.astype("<f4").tobytes()
    out += actions.astype("<i4").tobytes()
    out += value.astype("<f4").tobytes()
    return bytes(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-weights", required=True)
    parser.add_argument("--out-probe")
    parser.add_argument("--expect-weights")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    net = load_policy(cfg, args.model)
    arrays = model_arrays(net.state_dict())
    blob = b"".join(a.tobytes() for a in arrays)
    flat = np.concatenate(arrays)
    print(f"weights: {flat.size} f32 ({len(blob)} bytes), {len(arrays)} tensors")
    Path(args.out_weights).write_bytes(blob)
    if args.out_probe:
        probe = make_probe(cfg, net)
        Path(args.out_probe).write_bytes(probe)
        print(f"probe: {len(probe)} bytes -> {args.out_probe}")
    if args.expect_weights:
        existing = Path(args.expect_weights).read_bytes()
        if existing == blob:
            print(f"verified: export matches {args.expect_weights}")
        else:
            print(f"MISMATCH: {args.expect_weights} differs ({len(existing)} vs {len(blob)} bytes)")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
