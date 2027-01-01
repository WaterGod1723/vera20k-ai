"""AWACS 模拟对局 Web 服务：在浏览器选择模型/场景/种子，实时模拟一局并可视化播放。

用法：
    python3 evaluation/replay_web.py --host 127.0.0.1 --port 8765

端点：
    GET /                         单页应用（模型/场景选择 + 对局播放）
    GET /api/options              可选攻击方/防守方模型、场景、默认选择
    GET /api/simulate             运行一局确定性模拟并返回逐 tick 快照与结果
        ?attacker=<run-dir>&defender=<run-dir>&scenario=<name>&seed=<int>
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai.policy import Policy  # noqa: E402
from environment.config import deep_get, load_config  # noqa: E402
from environment.torch_vec_env import (  # noqa: E402
    TERM_BREAKTHROUGH,
    TERM_LOSE,
    TERM_NAMES,
    TERM_TIMEOUT,
    TERM_WIN,
    TorchBattlefieldEnv,
)

DEFAULT_RULES_CONFIG = os.path.join(ROOT, "configs", "web_rules_20.yaml")
REASON_TEXT = {
    "lose": "攻击方击毁中心保护对象",
    "win": "防守方全歼攻击方",
    "timeout": "防守方守住超时",
    "breakthrough": "攻击方突破防御圈（旧规则）",
}


def discover_models(ROOT_DIR: str, runs_dir: str) -> Dict[str, List[Dict[str, str]]]:
    """扫描 runs 目录下带 model.pt/config.yaml 的 warning 系列权重，按训练角色分组。"""
    attackers: List[Dict[str, str]] = []
    defenders: List[Dict[str, str]] = []
    runs_path = runs_dir if os.path.isabs(runs_dir) else os.path.join(ROOT_DIR, runs_dir)
    if not os.path.isdir(runs_path):
        return {"attackers": attackers, "defenders": defenders}
    for name in sorted(os.listdir(runs_path)):
        if not name.startswith("warning"):
            continue
        d = os.path.join(runs_path, name)
        model_path = os.path.join(d, "model.pt")
        cfg_path = os.path.join(d, "config.yaml")
        if not (os.path.isfile(model_path) and os.path.isfile(cfg_path)):
            continue
        try:
            cfg = load_config(cfg_path)
        except Exception:
            continue
        if "warning_radius" not in (cfg.get("command_area") or {}):
            continue
        role = str(deep_get(cfg, "training.controlled_team", "FRIENDLY")).upper()
        item = {"id": name, "label": name, "model": os.path.relpath(model_path, ROOT_DIR)}
        if role == "ENEMY":
            attackers.append(item)
        else:
            defenders.append(item)
    return {"attackers": attackers, "defenders": defenders}


def _load_run_config(model_path: str) -> Optional[Dict]:
    """读取模型同目录的 config.yaml（旧/合成检查点可能没有，返回 None）。"""
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "config.yaml")
    if not os.path.isfile(cfg_path):
        return None
    try:
        return load_config(cfg_path)
    except Exception:
        return None


def _apply_run_value_config(cfg: Dict, run_cfgs: List[Optional[Dict]]) -> None:
    """把模型的动态价值/单位价值配置合并进 Web 统一规则。

    web_rules_20 保持统一战场与胜负规则，但检查点的观察维度取决于是否启用
    value.observe；动态价值还需要 value.dynamic 与 unit_types.*.value 来采样数值。
    新模型（v12+）必须按训练时的价值配置构建观察，否则权重维度不匹配或价值特征失真。
    旧模型缺少 value 段时保持静态价值（观察维度不变；若对面启用价值特征，旧权重由
    Policy.load 在输入层补零列，等价于价值盲）。
    """
    value_cfg = None
    value_source = None
    for run_cfg in run_cfgs:
        if isinstance(run_cfg, dict) and isinstance(run_cfg.get("value"), dict):
            value_cfg = run_cfg["value"]
            value_source = run_cfg
            break
    if value_cfg is None:
        return
    cfg["value"] = copy.deepcopy(value_cfg)
    for name, unit in (value_source.get("unit_types") or {}).items():
        if isinstance(unit, dict) and "value" in unit and name in (cfg.get("unit_types") or {}):
            cfg["unit_types"][name]["value"] = unit["value"]


def _policy_config(base_cfg: Dict, run_cfg: Optional[Dict]) -> Dict:
    """按检查点训练配置构建对应策略网络（架构/RNN/策略种类），规则仍用 Web 统一配置。"""
    cfg = copy.deepcopy(base_cfg)
    if not isinstance(run_cfg, dict):
        return cfg
    if "model" in run_cfg:
        cfg["model"] = copy.deepcopy(run_cfg["model"])
    policy_kind = deep_get(run_cfg, "training.policy", None)
    if policy_kind:
        cfg.setdefault("training", {})["policy"] = policy_kind
    return cfg


def record_match_replay(
    cfg: Dict,
    attacker_path: str,
    defender_path: str,
    scenario: str,
    seed: int,
    attacker_count: Optional[int] = None,
    defender_count: Optional[int] = None,
) -> Dict:
    """按给定规则配置运行一局攻击策略 vs 防守策略的确定性对局，返回逐 tick 帧与结果。

    attacker_count/defender_count 为空时使用场景默认编制；填写时覆盖双方机动单位数量。
    模型同目录 config.yaml 中的价值/网络架构配置会自动合并，以兼容不同代际检查点。
    """
    cfg = copy.deepcopy(cfg)
    scenario_cfg = cfg.setdefault("scenario", {})
    if defender_count is not None:
        scenario_cfg["friendly_count"] = int(defender_count)
    if attacker_count is not None:
        scenario_cfg["enemy_count"] = int(attacker_count)
    attacker_run_cfg = _load_run_config(attacker_path)
    defender_run_cfg = _load_run_config(defender_path)
    _apply_run_value_config(cfg, [attacker_run_cfg, defender_run_cfg])
    need_coord = any(
        bool(deep_get(rc, "observation.coordination", False))
        for rc in (attacker_run_cfg, defender_run_cfg)
        if isinstance(rc, dict)
    )
    if need_coord:
        cfg.setdefault("observation", {})["coordination"] = True
    attacker_cfg = _policy_config(cfg, attacker_run_cfg)
    defender_cfg = _policy_config(cfg, defender_run_cfg)
    cfg["training"]["device"] = "cpu"
    cfg["training"]["torch"]["device"] = "cpu"
    cfg["training"]["controlled_team"] = "ENEMY"
    env = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name=scenario, seed=int(seed))
    obs = env.reset(seeds=[int(seed)])
    attacker = Policy(attacker_cfg, team="ENEMY")
    attacker.load(attacker_path)
    defender = Policy(defender_cfg, team="FRIENDLY")
    defender.load(defender_path)
    env.enable_trace(True)

    decision_interval = float(deep_get(cfg, "decision.decision_interval", 2.0))
    max_time = float(deep_get(cfg, "simulation.max_time", 120.0))
    max_steps = int(math.ceil(max_time / decision_interval)) + 2
    result_info = None
    att_hidden = attacker.init_hidden(1)
    def_hidden = defender.init_hidden(1)
    for _ in range(max_steps):
        att_out = attacker.act_tensors(obs, deterministic=True, hidden=att_hidden)
        if att_hidden is not None:
            att_hidden = att_out["hidden"]
        def_out = defender.act_tensors(env.opp_obs, deterministic=True, hidden=def_hidden)
        if def_hidden is not None:
            def_hidden = def_out["hidden"]
        obs, _, done, info = env.step(att_out["actions"], opponent_actions=def_out["actions"])
        if bool(done[0]):
            result_info = {
                "reason": int(info["done_reason"][0]),
                "time": float(info["time"][0]),
                "attacker_lost": int(info["enemy_killed"][0]),
                "defender_lost": int(info["friendly_lost"][0]),
                "protected_hp": float(info["protected_hp"][0]),
                "defender_alive": int(info["friendly_alive"][0]),
                "attacker_won": bool(info["won"][0]),
            }
            break

    if result_info is None:
        prot_hp = 1.0
        prot_slots = [u["slot"] for u in env.trace_meta if u.get("exists") and u.get("protected")]
        if prot_slots and env.trace_frames:
            row = env.trace_frames[-1]["u"][prot_slots[0]]
            if row is not None:
                if row[0] is not None:
                    prot_hp = float(row[2]) / max(1e-9, float(env.trace_meta[prot_slots[0]]["max_hp"]))
                else:
                    prot_hp = 0.0
        result_info = {
            "reason": TERM_TIMEOUT,
            "time": float(env.t[0]),
            "attacker_lost": 0,
            "defender_lost": 0,
            "protected_hp": prot_hp,
            "defender_alive": 0,
            "attacker_won": False,
        }

    reason_name = TERM_NAMES.get(result_info["reason"], "unknown")
    reason_text = REASON_TEXT.get(reason_name, reason_name)
    if (
        result_info["reason"] == TERM_LOSE
        and result_info.get("defender_alive", -1) == 0
        and float(result_info.get("protected_hp", 0.0)) > 0.0
    ):
        reason_text = "攻击方全歼防守方"
    rules = {
        "protected_target_type": str(deep_get(cfg, "command_area.protected_target_type", "") or ""),
        "defend_target_hp": float(deep_get(cfg, "command_area.defend_target_hp", 100.0)),
        "breakthrough_ends_episode": bool(deep_get(cfg, "command_area.breakthrough_ends_episode", False)),
        "attacker_wins_on_defender_wipe": bool(
            deep_get(cfg, "command_area.attacker_wins_on_defender_wipe", False)
        ),
        "timeout_defender_win": bool(deep_get(cfg, "command_area.timeout_defender_win", True)),
    }
    radii = {
        "warning": float(deep_get(cfg, "command_area.warning_radius", deep_get(cfg, "command_area.radius", 20.0))),
        "defend": float(deep_get(cfg, "command_area.defend_radius", 5.0)),
        "bounds": [
            float(deep_get(cfg, "battlefield.min_x", -30.0)),
            float(deep_get(cfg, "battlefield.max_x", 30.0)),
            float(deep_get(cfg, "battlefield.min_y", -30.0)),
            float(deep_get(cfg, "battlefield.max_y", 30.0)),
        ],
    }
    return {
        "meta": {
            "scenario": scenario,
            "seed": int(seed),
            "units": env.trace_meta,
            "radii": radii,
            "rules": rules,
            "move_directions_deg": list(deep_get(cfg, "action.move_directions_deg", []) or []),
            "result": {
                "terminal_reason": reason_name,
                "reason_text": reason_text,
                "attacker_won": bool(result_info["attacker_won"]),
                "defender_alive": int(result_info.get("defender_alive", 0)),
                "defender_won": not bool(result_info["attacker_won"]),
                "time": round(float(result_info["time"]), 2),
                "attacker_lost": int(result_info["attacker_lost"]),
                "defender_lost": int(result_info["defender_lost"]),
                "protected_hp": round(float(result_info["protected_hp"]), 3),
            },
        },
        "frames": env.trace_frames,
    }


class App:
    def __init__(self, runs_dir: str, rules_config: str):
        self.root = ROOT
        self.cfg = load_config(rules_config)
        self.models = discover_models(self.root, runs_dir)
        self.scenarios = list(deep_get(self.cfg, "scenario.names", []) or [])
        self.attackers = {m["id"]: m for m in self.models["attackers"]}
        self.defenders = {m["id"]: m for m in self.models["defenders"]}

    def _max_mobile_units(self, side: str) -> int:
        """机动单位上限：扣掉中心保护对象与次级保护目标占用的槽位。"""
        slots = int(deep_get(self.cfg, "action.max_%s_slots" % side, 12))
        reserved = 1 if deep_get(self.cfg, "command_area.protected_target_type", None) else 0
        if deep_get(self.cfg, "command_area.secondary_target_type", None):
            count_range = deep_get(self.cfg, "command_area.secondary_target_count_range", [0, 0])
            reserved += max(0, int(count_range[1]))
        return max(1, slots - reserved)

    def _default(self, items: List[Dict[str, str]], preferred: str) -> Optional[str]:
        ids = [m["id"] for m in items]
        if not ids:
            return None
        if preferred in ids:
            return preferred
        return ids[-1]

    def options(self) -> Dict:
        default_scenario = "mirror_mixed" if "mirror_mixed" in self.scenarios else (self.scenarios[0] if self.scenarios else None)
        return {
            "attackers": self.models["attackers"],
            "defenders": self.models["defenders"],
            "scenarios": self.scenarios,
            "default_attacker": self._default(self.models["attackers"], "warning_attacker_shaped20_v15_cont1_league_reward_500k"),
            "default_defender": self._default(self.models["defenders"], "warning_defender_shaped20_v13_secondary15_500k"),
            "default_scenario": default_scenario,
            "default_seed": 1000,
            "max_units": {
                "attacker": self._max_mobile_units("enemy"),
                "defender": self._max_mobile_units("friendly"),
            },
            "rules": (
                "中心保护对象被毁或全歼防守方机动单位攻击方胜 / 全歼攻击方或超时防守方胜"
                if bool(deep_get(self.cfg, "command_area.attacker_wins_on_defender_wipe", False))
                else "中心保护对象被毁攻击方胜 / 全歼攻击方或超时防守方胜"
            ),
        }

    def simulate(
        self,
        attacker: str,
        defender: str,
        scenario: str,
        seed: int,
        attacker_count: Optional[int] = None,
        defender_count: Optional[int] = None,
    ) -> Dict:
        if attacker not in self.attackers:
            raise ValueError("未知攻击方模型: %s" % attacker)
        if defender not in self.defenders:
            raise ValueError("未知防守方模型: %s" % defender)
        if scenario not in self.scenarios:
            raise ValueError("未知场景: %s" % scenario)
        if not (0 <= seed < 2**31):
            raise ValueError("seed 超出范围")
        limits = {
            "攻击方数量": (attacker_count, self._max_mobile_units("enemy")),
            "防守方数量": (defender_count, self._max_mobile_units("friendly")),
        }
        validated = {}
        for label, (value, limit) in limits.items():
            if value is None or value == "":
                validated[label] = None
                continue
            if isinstance(value, bool):
                raise ValueError("%s必须是整数" % label)
            try:
                count = int(value)
            except (TypeError, ValueError):
                raise ValueError("%s必须是整数" % label)
            if count < 1 or count > limit:
                raise ValueError("%s必须在 1~%d 之间" % (label, limit))
            validated[label] = count
        payload = record_match_replay(
            self.cfg,
            os.path.join(self.root, self.attackers[attacker]["model"]),
            os.path.join(self.root, self.defenders[defender]["model"]),
            scenario,
            seed,
            attacker_count=validated["攻击方数量"],
            defender_count=validated["防守方数量"],
        )
        payload["meta"]["attacker"] = attacker
        payload["meta"]["defender"] = defender
        return payload


PAGE_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AWACS 模拟对局</title>
<style>
:root {
  color-scheme: dark;
  --bg: #0b0e14;
  --bg-glow: #131b2b;
  --panel: #12161f;
  --panel-2: #171c27;
  --panel-3: #0e121a;
  --border: #232a38;
  --border-strong: #333d52;
  --text: #e8edf5;
  --text-2: #b9c3d4;
  --muted: #8d98ab;
  --accent: #5b9bff;
  --accent-soft: rgba(91, 155, 255, 0.14);
  --friend: #5b9bff;
  --friend-fill: #2f6ad9;
  --enemy: #ff7b70;
  --enemy-fill: #cf3b34;
  --warn: #4ea3e8;
  --defend: #f0b248;
  --ok: #3fb950;
  --danger: #ff6b61;
  --radius: 14px;
  --radius-sm: 9px;
  --radius-xs: 7px;
  --shadow: 0 12px 32px rgba(0, 0, 0, 0.38);
  --gap: 10px;
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", "Noto Sans SC", sans-serif;
  --font-mono: "Cascadia Mono", "Consolas", "SFMono-Regular", ui-monospace, Menlo, monospace;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
html, body { height: 100%; }
body {
  margin: 0;
  font-family: var(--font-sans);
  font-size: 13px;
  color: var(--text);
  background: radial-gradient(1100px 640px at 20% -10%, var(--bg-glow) 0%, var(--bg) 62%) fixed;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  -webkit-font-smoothing: antialiased;
}
h1, h2 { margin: 0; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.sr-only {
  position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
  overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; border: 0;
}
.skip-link {
  position: absolute; left: 12px; top: -48px; z-index: 50;
  padding: 8px 12px; border-radius: 8px; background: var(--accent); color: #08111f;
  font-weight: 650; text-decoration: none; transition: top 0.15s;
}
.skip-link:focus { top: 10px; }

/* ---------- 顶栏 ---------- */
.topbar {
  flex: 0 0 auto;
  display: flex; align-items: center; gap: 14px;
  padding: 9px 16px;
  border-bottom: 1px solid var(--border);
  background: rgba(11, 14, 20, 0.86);
  backdrop-filter: blur(10px);
}
.brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
.brand-mark { display: inline-flex; color: #8db6ff; flex: 0 0 auto; filter: drop-shadow(0 0 8px rgba(91, 155, 255, 0.35)); }
.brand-text { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
h1 { font-size: 15px; font-weight: 700; letter-spacing: 0.3px; white-space: nowrap; }
.sub { color: var(--muted); font-size: 11px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 46vw; }
.topbar-result {
  margin-left: auto; display: flex; align-items: center; flex-wrap: wrap;
  justify-content: flex-end; gap: 6px 8px; min-width: 0;
}
.topbar-result:empty { display: none; }
.badge {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 10px; border-radius: 999px;
  font-size: 11.5px; font-weight: 650; letter-spacing: 0.2px;
  border: 1px solid var(--border); white-space: nowrap;
}
.badge.att { color: #ffb6ae; border-color: rgba(255, 123, 112, 0.45); background: rgba(207, 59, 52, 0.2); }
.badge.def { color: #aecbff; border-color: rgba(91, 155, 255, 0.45); background: rgba(47, 106, 217, 0.22); }
.result-reason { font-size: 12px; color: var(--text-2); overflow-wrap: anywhere; }

/* ---------- 布局 ---------- */
.layout {
  flex: 1 1 auto; min-height: 0;
  display: flex; gap: 12px; padding: 12px 14px 14px;
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
}
.stage {
  flex: 1 1 auto; min-width: 0; min-height: 0;
  display: flex; flex-direction: column; overflow: hidden; position: relative;
}
.canvas-wrap {
  flex: 1 1 auto; min-width: 0; min-height: 0;
  display: flex; align-items: center; justify-content: center;
  position: relative; overflow: hidden; padding: 4px;
  background:
    radial-gradient(circle at 50% 50%, rgba(47, 106, 217, 0.06), transparent 65%),
    var(--bg);
}
canvas {
  display: block; border-radius: 10px; background: #0b0e14;
  box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.04);
}
.stage.is-loading .canvas-wrap::after {
  content: "正在推演对局…";
  position: absolute; inset: 0; z-index: 4;
  display: flex; align-items: center; justify-content: center;
  background: rgba(11, 14, 20, 0.55); color: #c9dcff;
  font-size: 13px; font-weight: 600; letter-spacing: 0.5px;
  backdrop-filter: blur(2px); pointer-events: none;
}

/* ---------- 画布 HUD ---------- */
.hud {
  position: absolute; top: 12px; left: 12px; z-index: 2;
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  pointer-events: none; max-width: calc(100% - 24px);
}
.phase-chip {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 10px; border-radius: 999px;
  background: rgba(11, 14, 20, 0.8); border: 1px solid var(--border-strong);
  font-size: 11.5px; font-weight: 600; color: var(--text-2);
  backdrop-filter: blur(6px);
}
.phase-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); flex: 0 0 auto; }
.phase-chip.loading { color: #c9dcff; border-color: rgba(91, 155, 255, 0.45); }
.phase-chip.loading .phase-dot { background: var(--accent); animation: pulse 1s ease-in-out infinite; }
.phase-chip.playing { color: #a9e9b5; border-color: rgba(63, 185, 80, 0.45); }
.phase-chip.playing .phase-dot { background: var(--ok); animation: pulse 1s ease-in-out infinite; }
.phase-chip.paused { color: #ffe0a6; border-color: rgba(240, 178, 72, 0.45); }
.phase-chip.paused .phase-dot { background: var(--defend); }
.phase-chip.done { color: #cbd5e1; }
.phase-chip.done .phase-dot { background: #94a3b8; }
.hud-meta {
  font-size: 11px; color: var(--text-2); font-family: var(--font-mono);
  background: rgba(11, 14, 20, 0.72); padding: 3px 8px; border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.06); white-space: nowrap;
}
.hud-meta:empty { display: none; }
.event-banner {
  position: absolute; top: 12px; left: 50%; transform: translateX(-50%); z-index: 3;
  max-width: calc(100% - 360px);
  padding: 5px 12px; border-radius: 999px;
  background: rgba(240, 178, 72, 0.16); border: 1px solid rgba(240, 178, 72, 0.5);
  color: #ffe0a6; font-size: 12px; font-weight: 600; text-align: center;
  backdrop-filter: blur(6px); pointer-events: none;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.event-banner.danger { background: rgba(255, 107, 97, 0.2); border-color: rgba(255, 107, 97, 0.6); color: #ffc4be; }
.tooltip {
  position: absolute; z-index: 6; pointer-events: none;
  min-width: 132px; max-width: 230px;
  padding: 8px 10px; border-radius: 10px;
  background: rgba(13, 18, 28, 0.96); border: 1px solid var(--border-strong);
  box-shadow: 0 10px 26px rgba(0, 0, 0, 0.5);
  font-size: 12px; line-height: 1.5;
}
.tt-title { display: flex; align-items: center; gap: 6px; font-weight: 650; color: var(--text); }
.tt-dot { width: 8px; height: 8px; border-radius: 50%; flex: 0 0 auto; }
.tt-sub { color: var(--text-2); margin-top: 2px; font-variant-numeric: tabular-nums; }

/* ---------- 底部回放条 ---------- */
.stage-footer {
  flex: 0 0 auto;
  display: flex; flex-direction: column; gap: 10px;
  padding: 10px 12px 11px;
  border-top: 1px solid var(--border);
  background: linear-gradient(180deg, #10141d 0%, #0d1118 100%);
}
.result-strip {
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px;
  padding: 8px 10px; border-radius: 11px;
  background: rgba(255, 255, 255, 0.025);
  border: 1px solid var(--border);
  border-left: 3px solid var(--border-strong);
}
.result-strip.att-win { border-left-color: var(--enemy-fill); }
.result-strip.def-win { border-left-color: var(--friend-fill); }
.result-summary { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; min-width: 0; }
.metrics { display: flex; flex-wrap: wrap; gap: 6px; margin-left: auto; }
.metric {
  display: flex; flex-direction: column; gap: 1px;
  padding: 4px 10px; min-width: 72px;
  background: rgba(255, 255, 255, 0.03); border: 1px solid var(--border);
  border-radius: 9px;
}
.metric-label { font-size: 10.5px; color: var(--muted); white-space: nowrap; }
.metric-value {
  font-family: var(--font-mono); font-size: 13px; font-weight: 650;
  color: var(--text); font-variant-numeric: tabular-nums; white-space: nowrap;
}
.metric-value.att { color: #ff9c93; }
.metric-value.def { color: #8fb8ff; }
.metric-value.gold { color: #ffd58a; }

.playbar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.transport { display: flex; align-items: center; gap: 6px; flex: 0 0 auto; }
.timeline { flex: 1 1 180px; min-width: 140px; display: flex; flex-direction: column; gap: 5px; }
.time-row { display: flex; justify-content: space-between; gap: 10px; }
.stat { font-family: var(--font-mono); font-size: 11.5px; color: var(--text-2); font-variant-numeric: tabular-nums; white-space: nowrap; }
.stat.muted { color: var(--muted); }

/* ---------- 按钮与表单控件 ---------- */
.btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  min-height: 34px; padding: 7px 12px;
  font: 600 12.5px/1 var(--font-sans); color: var(--text);
  background: var(--panel-2); border: 1px solid var(--border);
  border-radius: var(--radius-sm); cursor: pointer; white-space: nowrap;
  transition: background 0.15s, border-color 0.15s, color 0.15s, transform 0.08s;
}
.btn:hover:not(:disabled) { background: #1d2433; border-color: var(--border-strong); }
.btn:active:not(:disabled) { transform: translateY(1px); }
.btn:disabled { opacity: 0.45; cursor: not-allowed; }
.btn.primary {
  background: linear-gradient(180deg, #3f83f5, #2f6ad9);
  border-color: #3b74d6; color: #fff;
}
.btn.primary:hover:not(:disabled) { background: linear-gradient(180deg, #4c8efb, #3573e6); border-color: #4c8efb; }
.btn.ghost { background: transparent; border-color: var(--border); }
.btn.ghost:hover:not(:disabled) { background: rgba(255, 255, 255, 0.06); }
.btn.icon { width: 34px; padding: 0; font-size: 13px; }
.btn.link {
  min-height: 0; padding: 4px 6px; background: none; border: 0;
  color: var(--accent); font-size: 11.5px; font-weight: 500;
}
.btn.link:hover:not(:disabled) { background: none; text-decoration: underline; }
.btn.run { width: 100%; min-height: 40px; padding: 10px 14px; font-size: 13.5px; border-radius: 10px; letter-spacing: 0.3px; }
.btn.play-btn { min-width: 92px; }
.spinner {
  display: none; width: 14px; height: 14px; flex: 0 0 auto;
  border: 2px solid rgba(255, 255, 255, 0.35); border-top-color: #fff;
  border-radius: 50%; animation: spin 0.8s linear infinite;
}
.btn.loading .spinner { display: inline-block; }

input[type=range] {
  -webkit-appearance: none; appearance: none;
  width: 100%; height: 4px; margin: 6px 0; border-radius: 999px;
  background: linear-gradient(to right, var(--accent) var(--pct, 0%), rgba(255, 255, 255, 0.13) var(--pct, 0%));
  cursor: pointer;
}
input[type=range]::-webkit-slider-thumb {
  -webkit-appearance: none; appearance: none;
  width: 15px; height: 15px; border-radius: 50%;
  background: #fff; border: 2px solid var(--accent);
  box-shadow: 0 1px 5px rgba(0, 0, 0, 0.55); cursor: grab;
}
input[type=range]::-moz-range-thumb {
  width: 13px; height: 13px; border-radius: 50%;
  background: #fff; border: 2px solid var(--accent);
  box-shadow: 0 1px 5px rgba(0, 0, 0, 0.55); cursor: grab;
}
input[type=range]:disabled { opacity: 0.45; cursor: default; }
input[type=range]:focus-visible { outline: 2px solid var(--accent); outline-offset: 4px; }

.speed-group {
  display: inline-flex; align-items: center; gap: 2px; padding: 2px;
  background: var(--panel-3); border: 1px solid var(--border); border-radius: var(--radius-sm);
  flex: 0 0 auto;
}
.speed-btn {
  min-height: 28px; padding: 4px 8px; border: 0; border-radius: var(--radius-xs);
  background: transparent; color: var(--muted);
  font: 600 11.5px var(--font-mono); cursor: pointer;
  transition: background 0.15s, color 0.15s;
}
.speed-btn:hover { color: var(--text); }
.speed-btn[aria-pressed="true"] {
  background: var(--accent-soft); color: #c5dbff;
  box-shadow: inset 0 0 0 1px rgba(91, 155, 255, 0.38);
}

/* ---------- 侧栏 ---------- */
.sidebar {
  width: 372px; flex: 0 0 372px; min-height: 0;
  display: flex; flex-direction: column; gap: 10px;
  overflow-y: auto; padding-right: 2px;
  scrollbar-width: thin; scrollbar-color: var(--border-strong) transparent;
}
body.sidebar-hidden .sidebar { display: none; }
.panel { flex: 0 0 auto; padding: 11px 12px; }
.panel-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
.panel-head h2 {
  display: flex; align-items: center; gap: 7px;
  font-size: 12.5px; font-weight: 650; letter-spacing: 0.5px; color: var(--text-2);
}
.panel-head h2::before {
  content: ""; width: 3px; height: 12px; border-radius: 2px;
  background: var(--accent); box-shadow: 0 0 8px rgba(91, 155, 255, 0.5);
}

.form-section { display: flex; flex-direction: column; gap: 7px; padding: 8px 0; }
.form-section + .form-section { border-top: 1px solid rgba(255, 255, 255, 0.055); }
.form-section:first-child { padding-top: 0; }
.section-label {
  font-size: 10.5px; font-weight: 650; letter-spacing: 0.9px;
  text-transform: uppercase; color: var(--muted);
}
.field { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.field-label { display: flex; align-items: center; gap: 6px; font-size: 11.5px; font-weight: 500; color: var(--text-2); }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; flex: 0 0 auto; }
.dot.friend { background: var(--friend-fill); box-shadow: 0 0 0 2px rgba(91, 155, 255, 0.24); }
.dot.enemy { background: var(--enemy-fill); box-shadow: 0 0 0 2px rgba(255, 123, 112, 0.22); }
.grid-2 { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 8px; }

select, input[type=number] {
  width: 100%; min-width: 0; height: 34px; padding: 0 10px;
  background-color: var(--panel-3); color: var(--text);
  border: 1px solid var(--border); border-radius: var(--radius-sm);
  font: 500 12.5px var(--font-sans);
  transition: border-color 0.15s, box-shadow 0.15s;
}
select {
  padding-right: 28px; cursor: pointer;
  -webkit-appearance: none; appearance: none;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath d='M2.5 4.5L6 8l3.5-3.5' fill='none' stroke='%238d98ab' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E");
  background-repeat: no-repeat; background-position: right 9px center; background-size: 12px;
}
select:hover, input[type=number]:hover { border-color: var(--border-strong); }
select:focus-visible, input[type=number]:focus-visible {
  outline: none; border-color: var(--accent);
  box-shadow: 0 0 0 3px rgba(91, 155, 255, 0.22);
}
input::placeholder { color: #606c80; }
input.invalid, input.invalid:hover {
  border-color: var(--danger); box-shadow: 0 0 0 3px rgba(255, 107, 97, 0.18);
}
.input-row { display: flex; gap: 6px; align-items: center; }
.input-row input { flex: 1 1 auto; }
.input-row .btn { width: 34px; height: 34px; flex: 0 0 34px; padding: 0; }
.field-hint { font-size: 10.5px; color: var(--muted); }

.status {
  display: flex; align-items: flex-start; gap: 7px;
  margin-top: 8px; padding: 7px 9px; border-radius: var(--radius-sm);
  font-size: 11.5px; line-height: 1.55; color: var(--text-2);
  background: rgba(255, 255, 255, 0.03); border: 1px solid transparent;
  overflow-wrap: anywhere;
}
.status:empty { display: none; }
.status::before {
  content: ""; width: 7px; height: 7px; border-radius: 50%;
  background: var(--muted); margin-top: 5px; flex: 0 0 auto;
}
.status.loading { color: #c9dcff; background: rgba(91, 155, 255, 0.1); border-color: rgba(91, 155, 255, 0.26); }
.status.loading::before { background: var(--accent); animation: pulse 1s ease-in-out infinite; }
.status.ok { color: #a9e9b5; background: rgba(63, 185, 80, 0.09); border-color: rgba(63, 185, 80, 0.24); }
.status.ok::before { background: var(--ok); }
.status.error { color: #ffb6ae; background: rgba(255, 107, 97, 0.1); border-color: rgba(255, 107, 97, 0.32); }
.status.error::before { background: var(--danger); }

details.help { margin-top: 8px; font-size: 11.5px; color: var(--muted); line-height: 1.6; }
details.help summary {
  display: flex; align-items: center; gap: 6px;
  padding: 4px 0; cursor: pointer; list-style: none;
  color: var(--text-2); font-weight: 500;
}
details.help summary::-webkit-details-marker { display: none; }
details.help summary::before { content: "▸"; color: var(--muted); transition: transform 0.15s; display: inline-block; }
details.help[open] summary::before { transform: rotate(90deg); }
details.help .help-body { padding-top: 6px; border-top: 1px dashed var(--border); }
details.help .help-body p { margin: 0 0 6px; }
details.help .help-body p:last-child { margin-bottom: 0; }
details.help kbd {
  display: inline-block; padding: 0 5px; border-radius: 4px;
  background: var(--panel-3); border: 1px solid var(--border-strong);
  font: 600 10.5px/1.5 var(--font-mono); color: var(--text-2);
}

/* ---------- 图例 ---------- */
.legend { display: flex; flex-wrap: wrap; gap: 6px 12px; font-size: 11.5px; color: var(--text-2); }
.legend-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; width: 100%; }
.legend-item { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.legend-caption { font-size: 10.5px; font-weight: 650; letter-spacing: 0.6px; color: var(--muted); flex: 0 0 100%; }
.swatch { display: inline-block; flex: 0 0 auto; }
.swatch.unit {
  display: inline-flex; align-items: center; justify-content: center;
  width: 17px; height: 17px; border-radius: 50%;
  color: #fff; font-size: 9px; font-weight: 700; line-height: 1;
}
.swatch.unit.friend { background: var(--friend-fill); box-shadow: 0 0 0 2px rgba(91, 155, 255, 0.26); }
.swatch.unit.enemy { background: var(--enemy-fill); box-shadow: 0 0 0 2px rgba(255, 123, 112, 0.24); }
.swatch.protect, .swatch.secondary { width: 10px; height: 10px; border-radius: 2px; transform: rotate(45deg); margin: 0 3px; }
.swatch.protect { background: var(--defend); }
.swatch.secondary { background: #a5732e; }
.line { display: inline-block; width: 18px; height: 0; border-top: 2px solid; }
.line.friend { border-color: #5b9bff; }
.line.enemy { border-color: #ff7b70; border-top-style: dashed; }
.line.warn { border-color: var(--warn); border-top-style: dashed; }
.line.defend { border-color: var(--defend); }
.swatch.arrow {
  width: 0; height: 0; margin: 0 3px;
  border-left: 4px solid transparent; border-right: 4px solid transparent;
  border-bottom: 8px solid #cbd5e1; transform: rotate(45deg);
}
.swatch.hpbar {
  width: 18px; height: 5px; border-radius: 3px;
  background: linear-gradient(90deg, #ff8a65 0 45%, rgba(255, 255, 255, 0.16) 45%);
}
.type-item {
  display: inline-flex; align-items: center; gap: 5px;
  font-family: var(--font-mono); font-size: 10.5px; color: var(--text-2);
}
.type-glyph {
  display: inline-flex; align-items: center; justify-content: center;
  width: 18px; height: 18px; border-radius: 50%; border: 2px solid;
  background: var(--panel-3); color: var(--text);
  font: 700 10px/1 var(--font-sans);
}

/* ---------- 事件日志 ---------- */
.log-card { flex: 1 1 auto; min-height: 170px; display: flex; flex-direction: column; overflow: hidden; }
.count-badge {
  padding: 1px 7px; border-radius: 999px;
  font: 600 10.5px var(--font-mono); color: var(--text-2);
  background: rgba(255, 255, 255, 0.06); border: 1px solid var(--border);
}
.log {
  position: relative; flex: 1 1 auto; min-height: 0; overflow-y: auto;
  display: flex; flex-direction: column; gap: 3px; padding-right: 2px;
  scrollbar-width: thin; scrollbar-color: var(--border-strong) transparent;
}
.log-empty { color: var(--muted); font-size: 11.5px; padding: 10px 4px; line-height: 1.6; }
.log-item {
  display: flex; align-items: baseline; gap: 8px; width: 100%;
  padding: 5px 7px; text-align: left;
  background: transparent; border: 1px solid transparent; border-radius: 8px;
  color: var(--text-2); font: 500 11.5px/1.5 var(--font-sans); cursor: pointer;
  transition: background 0.12s, border-color 0.12s, color 0.12s;
}
.log-item:hover { background: rgba(255, 255, 255, 0.045); color: var(--text); }
.log-item.active { background: rgba(91, 155, 255, 0.13); border-color: rgba(91, 155, 255, 0.34); color: var(--text); }
.log-time { flex: 0 0 auto; min-width: 52px; font-family: var(--font-mono); font-size: 10.5px; color: var(--muted); }
.log-events { min-width: 0; overflow-wrap: anywhere; }
.log-tag {
  display: inline-block; margin-right: 5px; padding: 0 6px; border-radius: 999px;
  font-size: 10px; font-weight: 650; line-height: 1.6; border: 1px solid; vertical-align: 1px;
}
.log-tag.loss { color: #ffb0a9; border-color: rgba(255, 123, 112, 0.42); background: rgba(207, 59, 52, 0.18); }
.log-tag.danger { color: #ffc7c1; border-color: rgba(255, 107, 97, 0.65); background: rgba(255, 107, 97, 0.24); }
.log-tag.alert { color: #ffe0a6; border-color: rgba(240, 178, 72, 0.5); background: rgba(240, 178, 72, 0.15); }
.log-tag.warn { color: #e7c491; border-color: rgba(165, 115, 46, 0.55); background: rgba(165, 115, 46, 0.2); }
.log-tag.info { color: #b9c9ff; border-color: rgba(91, 155, 255, 0.4); background: rgba(91, 155, 255, 0.14); }

@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
@keyframes spin { to { transform: rotate(360deg); } }

/* ---------- 响应式 ---------- */
@media (max-width: 1120px) {
  .sidebar { width: 336px; flex-basis: 336px; }
  .sub { display: none; }
  .event-banner { max-width: calc(100% - 320px); }
}
@media (max-width: 920px) {
  html, body { height: auto; }
  body { overflow: auto; min-height: 100%; }
  .topbar { flex-wrap: wrap; padding: 10px 12px; gap: 10px; }
  .topbar-result { margin-left: 0; width: 100%; order: 3; justify-content: flex-start; }
  #togglePanel { margin-left: auto; }
  .layout { flex-direction: column; padding: 10px; gap: 10px; }
  .stage { flex: none; height: min(78vh, 780px); min-height: 480px; }
  .sidebar { width: auto; flex: none; overflow: visible; padding-right: 0; }
  .log-card { flex: none; height: 230px; max-height: 250px; }
  .event-banner { top: 48px; max-width: calc(100% - 24px); }
  .metrics { margin-left: 0; }
}
@media (max-width: 600px) {
  .timeline { order: 3; flex: 1 1 100%; }
  .speed-group { margin-left: auto; }
  .hud-meta { display: none; }
  .metric { flex: 1 1 calc(33.333% - 6px); min-width: 0; padding: 4px 8px; }
  .stage-footer { padding: 8px 10px 10px; }
  .btn.play-btn { min-width: 84px; }
  .event-banner { top: 44px; font-size: 11.5px; }
}
@media (max-width: 380px) {
  .btn.play-btn { min-width: 0; }
  .transport { gap: 4px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
}
</style>
</head>
<body>
<a class="skip-link" href="#panelConfig">跳到对局配置</a>
<header class="topbar">
  <div class="brand">
    <span class="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 32 32" width="30" height="30" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
        <circle cx="16" cy="16" r="11" opacity=".5"/>
        <circle cx="16" cy="16" r="6" opacity=".8"/>
        <path d="M16 3v6M16 23v6M3 16h6M23 16h6" opacity=".5"/>
        <path d="M16 16l6.5-6.5" stroke="#7cc0ef"/>
        <circle cx="16" cy="16" r="2" fill="currentColor" stroke="none"/>
      </svg>
    </span>
    <div class="brand-text">
      <h1>AWACS 模拟对局</h1>
      <span class="sub">双方模型 / 场景 / 种子 / 数量 → 实时推演并回放预警指挥对战</span>
    </div>
  </div>
  <div class="topbar-result" id="result" aria-live="polite"></div>
  <button class="btn ghost" id="togglePanel" type="button" aria-controls="sidebar" aria-expanded="true" title="显示/隐藏控制面板">隐藏面板</button>
</header>
<main class="layout">
  <section class="stage card" aria-label="战场回放">
    <div class="canvas-wrap" id="canvasWrap">
      <canvas id="cv" role="img" aria-label="战场态势画布：显示双方单位、保护目标、目标连线与预警/防御圈"></canvas>
      <div class="hud">
        <span class="phase-chip" id="phase"><span class="phase-dot"></span><span id="phaseText">待模拟</span></span>
        <span class="hud-meta" id="hudMeta"></span>
      </div>
      <div class="event-banner" id="eventBanner" aria-live="polite" hidden></div>
      <div class="tooltip" id="tooltip" role="tooltip" hidden></div>
    </div>
    <div class="stage-footer">
      <div class="result-strip" id="resultStrip" hidden>
        <div class="result-summary">
          <span class="badge" id="winnerBadge"></span>
          <span class="result-reason" id="reasonText"></span>
        </div>
        <div class="metrics" id="metrics"></div>
      </div>
      <div class="playbar" role="group" aria-label="回放控制">
        <div class="transport">
          <button id="play" class="btn primary play-btn" type="button" disabled aria-pressed="false" title="播放 / 暂停（空格）">
            <span aria-hidden="true" id="playIco">▶</span><span id="playLbl">播放</span>
          </button>
          <button id="replay" class="btn ghost icon" type="button" disabled title="重播（R）" aria-label="重播">↺</button>
          <button id="prev" class="btn ghost icon" type="button" disabled title="上一步（←）" aria-label="上一步">◀</button>
          <button id="next" class="btn ghost icon" type="button" disabled title="下一步（→）" aria-label="下一步">▶</button>
        </div>
        <div class="timeline">
          <input type="range" id="slider" min="0" max="0" step="1" value="0" aria-label="回放进度" disabled>
          <div class="time-row">
            <span class="stat" id="time">t = 0.0 s</span>
            <span class="stat muted" id="frameStat">第 0 / 0 帧</span>
          </div>
        </div>
        <div class="speed-group" id="speedGroup" role="group" aria-label="播放倍速"></div>
      </div>
    </div>
  </section>

  <aside class="sidebar" id="sidebar" aria-label="控制与信息面板">
    <section class="card panel" id="panelConfig" aria-labelledby="cfgTitle">
      <div class="panel-head">
        <h2 id="cfgTitle">对局配置</h2>
        <button class="btn link" id="resetBtn" type="button" title="恢复默认参数">重置默认</button>
      </div>
      <form id="cfgForm" novalidate autocomplete="off">
        <div class="form-section">
          <div class="section-label">策略对阵</div>
          <label class="field" for="attacker">
            <span class="field-label"><span class="dot enemy" aria-hidden="true"></span>攻击方策略（敌方）</span>
            <select id="attacker"></select>
          </label>
          <label class="field" for="defender">
            <span class="field-label"><span class="dot friend" aria-hidden="true"></span>防守方策略（己方）</span>
            <select id="defender"></select>
          </label>
        </div>
        <div class="form-section">
          <div class="section-label">场景与种子</div>
          <label class="field" for="scenario">
            <span class="field-label">场景</span>
            <select id="scenario"></select>
          </label>
          <div class="field">
            <label class="field-label" for="seed">随机种子</label>
            <div class="input-row">
              <input id="seed" type="number" value="1000" min="0" max="2147483647" step="1" inputmode="numeric">
              <button class="btn ghost" id="seedBtn" type="button" title="随机生成种子" aria-label="随机生成种子">⚄</button>
            </div>
          </div>
        </div>
        <div class="form-section">
          <div class="section-label">兵力规模</div>
          <div class="grid-2">
            <label class="field" for="attackerCount">
              <span class="field-label">攻击方数量</span>
              <input id="attackerCount" type="number" placeholder="默认" min="1" max="20" step="1" inputmode="numeric" aria-describedby="attackerMax">
              <span class="field-hint" id="attackerMax">默认或 1–20</span>
            </label>
            <label class="field" for="defenderCount">
              <span class="field-label">防守方数量</span>
              <input id="defenderCount" type="number" placeholder="默认" min="1" max="20" step="1" inputmode="numeric" aria-describedby="defenderMax">
              <span class="field-hint" id="defenderMax">默认或 1–20</span>
            </label>
          </div>
        </div>
        <button id="runBtn" class="btn primary run" type="submit">
          <span class="spinner" aria-hidden="true"></span><span id="runLbl">开始模拟</span>
        </button>
      </form>
      <div class="status" id="status" role="status" aria-live="polite"></div>
      <details class="help">
        <summary>规则与参数说明</summary>
        <div class="help-body">
          <p>数量留空沿用场景默认；填写后覆盖双方机动单位数量（固定场景按原编制顺序截断/轮转，random 随机重抽兵种）。预警圈内随机生成 1~5 个次级保护目标，不影响胜负。</p>
          <p>规则：击毁中心保护对象或全歼防守方机动单位 → 攻击方胜；全歼攻击方或超时 → 防守方胜。</p>
          <p>快捷键（非输入状态）：<kbd>空格</kbd> 播放/暂停 · <kbd>←</kbd> <kbd>→</kbd> 单步 · <kbd>Home</kbd> <kbd>End</kbd> 首/末帧 · <kbd>R</kbd> 重播；鼠标悬停画布单位可查看详情。</p>
        </div>
      </details>
    </section>

    <section class="card panel log-card" aria-labelledby="logTitle">
      <div class="panel-head">
        <h2 id="logTitle">事件日志</h2>
        <span class="count-badge" id="logCount" title="事件条数">0</span>
      </div>
      <div class="log" id="log" aria-label="事件日志列表"></div>
    </section>
    <section class="card panel" aria-labelledby="legendTitle">
      <div class="panel-head"><h2 id="legendTitle">图例</h2></div>
      <div class="legend">
        <div class="legend-row">
          <span class="legend-item"><span class="swatch unit friend" aria-hidden="true">守</span>防守方（己方）</span>
          <span class="legend-item"><span class="swatch unit enemy" aria-hidden="true">攻</span>攻击方（敌方）</span>
        </div>
        <div class="legend-row">
          <span class="legend-caption">兵种描边（单位内单字标识）</span>
          <span class="type-item"><span class="type-glyph" style="border-color:#f2c94c">坦</span>tank</span>
          <span class="type-item"><span class="type-glyph" style="border-color:#56ccf2">防</span>anti_air</span>
          <span class="type-item"><span class="type-glyph" style="border-color:#6fcf97">步</span>infantry</span>
          <span class="type-item"><span class="type-glyph" style="border-color:#bb6bd9">炮</span>artillery</span>
          <span class="type-item"><span class="type-glyph" style="border-color:#f2994a">机</span>aircraft</span>
        </div>
        <span class="legend-item"><span class="swatch protect" aria-hidden="true"></span>中心保护对象</span>
        <span class="legend-item"><span class="swatch secondary" aria-hidden="true"></span>次级保护目标</span>
        <span class="legend-item"><span class="line friend" aria-hidden="true"></span>防守方目标线</span>
        <span class="legend-item"><span class="line enemy" aria-hidden="true"></span>攻击方目标线</span>
        <span class="legend-item"><span class="line warn" aria-hidden="true"></span>预警圈 W</span>
        <span class="legend-item"><span class="line defend" aria-hidden="true"></span>防御圈 D</span>
        <span class="legend-item"><span class="swatch arrow" aria-hidden="true"></span>移动方向</span>
        <span class="legend-item"><span class="swatch hpbar" aria-hidden="true"></span>耐久（受损时显示）</span>
      </div>
    </section>

  </aside>
</main>
<script>
const el = id => document.getElementById(id);
const cv = el('cv'), ctx = cv.getContext('2d');
const TAU = Math.PI * 2;
const FONT = '"Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif';
const prefersReduced = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

let W = 800, H = 800, pad = 40;
let P = null, frames = [], units = [], R = null, dirs = [];
let playing = false, idx = 0, speed = 4, timer = null, loading = false, hoverSlot = -1, lastActiveLog = null;
let DEFAULTS = null;
const speeds = [1, 2, 4, 8, 16];

const COL = {
  bg: '#0b0e14',
  grid: 'rgba(148,163,184,0.075)',
  gridMajor: 'rgba(148,163,184,0.16)',
  frame: 'rgba(148,163,184,0.24)',
  friend: '#2f6ad9',
  enemy: '#cf3b34',
  protect: '#f0b248',
  secondary: '#a5732e',
  warn: '#4ea3e8',
  defend: '#f0b248',
  friendLine: '91,155,255',
  enemyLine: '255,123,112',
};

const TYPE_BORDER = {
  tank: '#f2c94c',
  anti_air: '#56ccf2',
  infantry: '#6fcf97',
  artillery: '#bb6bd9',
  aircraft: '#f2994a',
};
const TYPE_BORDER_FALLBACK = ['#f2c94c', '#56ccf2', '#6fcf97', '#bb6bd9', '#f2994a'];
const TYPE_LABEL = { tank: '坦克', anti_air: '防空', infantry: '步兵', artillery: '火炮', aircraft: '战机' };
const TYPE_GLYPH = { tank: '坦', anti_air: '防', infantry: '步', artillery: '炮', aircraft: '机' };
function typeBorder(type) {
  if (TYPE_BORDER[type]) return TYPE_BORDER[type];
  let h = 0;
  for (const ch of String(type || '')) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return TYPE_BORDER_FALLBACK[h % TYPE_BORDER_FALLBACK.length];
}
function typeLabel(type) { return TYPE_LABEL[type] || String(type || '未知单位'); }
function typeGlyph(type) {
  if (TYPE_GLYPH[type]) return TYPE_GLYPH[type];
  return String(type || '?').slice(0, 1).toUpperCase();
}

/* ---------------- 画布尺寸与坐标 ---------------- */
function resizeCanvas() {
  const wrap = el('canvasWrap');
  if (!wrap) return;
  const rect = wrap.getBoundingClientRect();
  const availW = Math.max(260, Math.floor(rect.width - 8));
  const availH = Math.max(260, Math.floor(rect.height - 8));
  let aspect = 1;
  if (R && R.bounds) {
    const bw = Math.max(1e-6, R.bounds[1] - R.bounds[0]);
    const bh = Math.max(1e-6, R.bounds[3] - R.bounds[2]);
    aspect = bw / bh;
  }
  let w = availW, h = Math.floor(w / aspect);
  if (h > availH) { h = availH; w = Math.floor(h * aspect); }
  const dpr = window.devicePixelRatio || 1;
  cv.style.width = w + 'px';
  cv.style.height = h + 'px';
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  W = w; H = h; pad = Math.max(24, Math.round(Math.min(W, H) * 0.055));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (frames.length) drawFrame(idx);
}
window.addEventListener('resize', resizeCanvas);
if (window.ResizeObserver) new ResizeObserver(resizeCanvas).observe(el('canvasWrap'));
else resizeCanvas();

function sx(v, minX, maxX) { return pad + (v - minX) / (maxX - minX) * (W - 2 * pad); }
function sy(v, minY, maxY) { return H - pad - (v - minY) / (maxY - minY) * (H - 2 * pad); }

/* ---------------- 绘制辅助 ---------------- */
function rr(x, y, w, h, r) {
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
function drawHpBar(x, y, w, h, ratio, color) {
  const bx = x - w / 2;
  rr(bx, y, w, h, h / 2);
  ctx.fillStyle = 'rgba(11,14,20,0.78)'; ctx.fill();
  if (ratio > 0) {
    rr(bx, y, w * ratio, h, h / 2);
    ctx.fillStyle = color; ctx.fill();
  }
}
function drawProtected(x, y, m, row, k, fs, hovered) {
  const hs = (m.protected ? 10.5 : 8.5) * k;
  const s = hs * 0.8;
  ctx.save();
  ctx.translate(x, y); ctx.rotate(Math.PI / 4);
  rr(-s, -s, s * 2, s * 2, 2.5 * k);
  ctx.fillStyle = m.protected ? COL.protect : COL.secondary; ctx.fill();
  ctx.lineWidth = 2.2; ctx.strokeStyle = 'rgba(11,14,20,0.92)'; ctx.stroke();
  ctx.lineWidth = 1.1; ctx.strokeStyle = m.protected ? '#fff1cf' : '#e2b877'; ctx.stroke();
  ctx.restore();
  if (m.protected) {
    ctx.beginPath(); ctx.arc(x, y, 2.4 * k, 0, TAU); ctx.fillStyle = '#3a2404'; ctx.fill();
  }
  const ratio = Math.max(0, Math.min(1, row[2] / (m.max_hp || 120)));
  drawHpBar(x, y - hs - 8 * k, 26 * k, 4 * k, ratio, COL.protect);
  const label = m.protected ? '保护对象' : '次级目标';
  ctx.font = '600 ' + fs + 'px ' + FONT;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(11,14,20,0.88)';
  ctx.strokeText(label, x, y + hs + 12 * k);
  ctx.fillStyle = m.protected ? '#ffd58a' : '#dcb47c';
  ctx.fillText(label, x, y + hs + 12 * k);
  if (hovered) {
    ctx.beginPath(); ctx.arc(x, y, hs + 7 * k, 0, TAU);
    ctx.strokeStyle = 'rgba(255,255,255,0.92)'; ctx.lineWidth = 1.5; ctx.stroke();
  }
}
function drawMobile(x, y, m, row, k, fs, hovered) {
  const r = 8.5 * k;
  const fill = m.team === 'FRIENDLY' ? COL.friend : COL.enemy;
  ctx.beginPath(); ctx.arc(x, y, r, 0, TAU);
  ctx.fillStyle = fill; ctx.fill();
  ctx.lineWidth = 2.4; ctx.strokeStyle = typeBorder(m.type); ctx.stroke();
  ctx.fillStyle = '#ffffff';
  ctx.font = '700 ' + Math.max(9, Math.round(10 * k)) + 'px ' + FONT;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(typeGlyph(m.type), x, y + 0.5);
  const ratio = Math.max(0, Math.min(1, row[2] / (m.max_hp || 120)));
  if (ratio < 0.995 || hovered) {
    drawHpBar(x, y - r - 8 * k, 22 * k, 3.5 * k, ratio, ratio <= 0.3 ? '#ff8a65' : fill);
  }
  if (row[4] !== null && row[4] !== undefined && dirs.length) {
    const rad = Number(dirs[row[4]]) * Math.PI / 180;
    if (isFinite(rad)) {
      const ux = Math.cos(rad), uy = -Math.sin(rad);
      const x1 = x + ux * (r + 2 * k), y1 = y + uy * (r + 2 * k);
      const x2 = x + ux * (r + 11 * k), y2 = y + uy * (r + 11 * k);
      ctx.strokeStyle = 'rgba(232,237,245,0.88)'; ctx.lineWidth = 1.6; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      const ah = 3.6 * k;
      ctx.fillStyle = 'rgba(232,237,245,0.94)';
      ctx.beginPath();
      ctx.moveTo(x2 + ux * ah, y2 + uy * ah);
      ctx.lineTo(x2 - uy * ah * 0.8, y2 + ux * ah * 0.8);
      ctx.lineTo(x2 + uy * ah * 0.8, y2 - ux * ah * 0.8);
      ctx.closePath(); ctx.fill();
    }
  }
  if (hovered) {
    ctx.beginPath(); ctx.arc(x, y, r + 4 * k, 0, TAU);
    ctx.strokeStyle = 'rgba(255,255,255,0.94)'; ctx.lineWidth = 1.6; ctx.stroke();
  }
}

/* ---------------- 单帧绘制 ---------------- */
function drawFrame(i) {
  if (!P || !frames.length) return;
  i = Math.max(0, Math.min(frames.length - 1, i | 0));
  const f = frames[i];
  const [minX, maxX, minY, maxY] = R.bounds;
  const X = v => sx(v, minX, maxX), Y = v => sy(v, minY, maxY);
  const k = Math.max(0.85, Math.min(1.9, Math.min(W, H) / 760));
  const fs = Math.max(10, Math.round(11 * k));
  const cx = X(0), cy = Y(0);

  ctx.fillStyle = COL.bg; ctx.fillRect(0, 0, W, H);

  // 网格：10 单位主网格，中心轴略亮
  ctx.lineWidth = 1;
  for (let gx = Math.ceil(minX / 10) * 10; gx <= maxX; gx += 10) {
    ctx.strokeStyle = Math.abs(gx) < 1e-9 ? COL.gridMajor : COL.grid;
    ctx.beginPath(); ctx.moveTo(X(gx), Y(minY)); ctx.lineTo(X(gx), Y(maxY)); ctx.stroke();
  }
  for (let gy = Math.ceil(minY / 10) * 10; gy <= maxY; gy += 10) {
    ctx.strokeStyle = Math.abs(gy) < 1e-9 ? COL.gridMajor : COL.grid;
    ctx.beginPath(); ctx.moveTo(X(minX), Y(gy)); ctx.lineTo(X(maxX), Y(gy)); ctx.stroke();
  }
  // 战场边界
  ctx.strokeStyle = COL.frame; ctx.lineWidth = 1;
  ctx.strokeRect(X(minX) + 0.5, Y(maxY) + 0.5, X(maxX) - X(minX) - 1, Y(minY) - Y(maxY) - 1);

  // 预警圈与防御圈：淡填充 + 描边，标签置顶
  const wR = (W - 2 * pad) / (maxX - minX) * R.warning;
  const dR = (H - 2 * pad) / (maxY - minY) * R.defend;
  if (wR > 0) {
    ctx.beginPath(); ctx.arc(cx, cy, wR, 0, TAU);
    ctx.fillStyle = 'rgba(78,163,232,0.055)'; ctx.fill();
    ctx.setLineDash([7, 6]); ctx.strokeStyle = COL.warn; ctx.lineWidth = 1.6;
    ctx.stroke(); ctx.setLineDash([]);
  }
  if (dR > 0) {
    ctx.beginPath(); ctx.arc(cx, cy, dR, 0, TAU);
    ctx.fillStyle = 'rgba(240,178,72,0.085)'; ctx.fill();
    ctx.strokeStyle = COL.defend; ctx.lineWidth = 1.6; ctx.stroke();
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.font = '600 ' + fs + 'px ' + FONT;
  if (wR > 0 && wR < H) { ctx.fillStyle = 'rgba(124,192,239,0.92)'; ctx.fillText('预警圈', cx, cy - wR - 9); }
  if (dR > 0 && dR < H) { ctx.fillStyle = 'rgba(240,178,72,0.95)'; ctx.fillText('防御圈', cx, cy - dR - 9); }

  const pos = [];
  f.u.forEach((row, slot) => { if (row && row[0] !== null) pos[slot] = { x: row[0], y: row[1] }; });

  // 目标连线（带箭头；敌方虚线；悬停相关单位时高亮）
  ctx.lineCap = 'round';
  f.u.forEach((row, slot) => {
    if (!row || row[0] === null || row[3] === null || row[3] === undefined) return;
    const m = units[slot]; const tgt = pos[row[3]];
    if (!m || !m.exists || !tgt) return;
    const x1 = X(row[0]), y1 = Y(row[1]), x2 = X(tgt.x), y2 = Y(tgt.y);
    const dx = x2 - x1, dy = y2 - y1, dist = Math.hypot(dx, dy);
    if (dist < 14 * k) return;
    const friend = m.team === 'FRIENDLY';
    const hot = hoverSlot === slot || hoverSlot === row[3];
    const rgb = friend ? COL.friendLine : COL.enemyLine;
    ctx.strokeStyle = 'rgba(' + rgb + ',' + (hot ? 0.85 : (friend ? 0.30 : 0.24)) + ')';
    ctx.lineWidth = hot ? 1.6 : 1;
    if (!friend && !hot) ctx.setLineDash([4, 4]);
    const ux = dx / dist, uy = dy / dist;
    const ex = x2 - ux * 12 * k, ey = y2 - uy * 12 * k;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.setLineDash([]);
    const ah = 5 * k;
    ctx.fillStyle = 'rgba(' + rgb + ',' + (hot ? 0.95 : 0.55) + ')';
    ctx.beginPath();
    ctx.moveTo(ex + ux * ah, ey + uy * ah);
    ctx.lineTo(ex - uy * ah * 0.75, ey + ux * ah * 0.75);
    ctx.lineTo(ex + uy * ah * 0.75, ey - ux * ah * 0.75);
    ctx.closePath(); ctx.fill();
  });

  // 单位（悬停单位最后绘制，避免被遮挡）
  const drawList = [];
  f.u.forEach((row, slot) => {
    if (!row || row[0] === null) return;
    const m = units[slot];
    if (!m || !m.exists) return;
    drawList.push([slot, row, m]);
  });
  drawList.sort((a, b) => (a[0] === hoverSlot ? 1 : 0) - (b[0] === hoverSlot ? 1 : 0));
  drawList.forEach(([slot, row, m]) => {
    const x = X(row[0]), y = Y(row[1]), hovered = slot === hoverSlot;
    if (m.protected || m.secondary_protected) drawProtected(x, y, m, row, k, fs, hovered);
    else drawMobile(x, y, m, row, k, fs, hovered);
  });

  updatePlaybackUI(i, f);
}

/* ---------------- 播放状态与控件 ---------------- */
function renderPhase() {
  let label = '待模拟', cls = '';
  if (loading) { label = '模拟中'; cls = 'loading'; }
  else if (playing) { label = '播放中'; cls = 'playing'; }
  else if (frames.length) {
    if (idx >= frames.length - 1) { label = '已结束'; cls = 'done'; }
    else { label = '已暂停'; cls = 'paused'; }
  }
  el('phase').className = 'phase-chip' + (cls ? ' ' + cls : '');
  el('phaseText').textContent = label;

  const has = frames.length > 0;
  const playBtn = el('play');
  playBtn.disabled = !has || loading;
  el('replay').disabled = !has || loading;
  el('slider').disabled = !has;
  el('prev').disabled = !has || idx <= 0;
  el('next').disabled = !has || idx >= frames.length - 1;
  if (playing) {
    el('playIco').textContent = '⏸'; el('playLbl').textContent = '暂停';
    playBtn.setAttribute('aria-pressed', 'true');
  } else if (has && idx >= frames.length - 1) {
    el('playIco').textContent = '↺'; el('playLbl').textContent = '重播';
    playBtn.setAttribute('aria-pressed', 'false');
  } else {
    el('playIco').textContent = '▶'; el('playLbl').textContent = '播放';
    playBtn.setAttribute('aria-pressed', 'false');
  }
}
function updatePlaybackUI(i, f) {
  const slider = el('slider');
  if (+slider.value !== i) slider.value = i;
  const pct = frames.length > 1 ? (i / (frames.length - 1)) * 100 : 0;
  slider.style.setProperty('--pct', pct.toFixed(2) + '%');
  el('time').textContent = 't = ' + Number(f.t).toFixed(1) + ' s';
  el('frameStat').textContent = '第 ' + (i + 1) + ' / ' + frames.length + ' 帧';

  const banner = el('eventBanner');
  if (f.ev && f.ev.length) {
    banner.hidden = false;
    banner.textContent = f.ev.join(' · ');
    banner.classList.toggle('danger', f.ev.some(t => String(t).indexOf('保护对象被摧毁') >= 0));
  } else {
    banner.hidden = true; banner.textContent = '';
  }
  highlightLog(i);
  renderPhase();
}

function stopPlay() {
  playing = false;
  if (timer) { clearTimeout(timer); timer = null; }
  renderPhase();
}
function schedule() {
  if (!playing) return;
  timer = setTimeout(() => {
    timer = null;
    if (!playing) return;
    if (idx >= frames.length - 1) { stopPlay(); return; }
    idx += 1;
    drawFrame(idx);
    if (idx >= frames.length - 1) { stopPlay(); return; }
    schedule();
  }, Math.max(10, 100 / speed));
}
function startPlay() {
  if (!frames.length || loading || playing) return;
  if (idx >= frames.length - 1) { idx = 0; drawFrame(0); }
  playing = true;
  renderPhase();
  schedule();
}
function seek(i) {
  if (!frames.length) return;
  stopPlay();
  idx = Math.max(0, Math.min(frames.length - 1, i));
  drawFrame(idx);
}
function replay() {
  if (!frames.length || loading) return;
  stopPlay();
  idx = 0; drawFrame(0);
  startPlay();
}

el('play').onclick = () => { if (playing) stopPlay(); else startPlay(); };
el('replay').onclick = replay;
el('prev').onclick = () => seek(idx - 1);
el('next').onclick = () => seek(idx + 1);
el('slider').oninput = e => { stopPlay(); idx = Math.max(0, Math.min(frames.length - 1, +e.target.value || 0)); drawFrame(idx); };

// 倍速分段控件
(function buildSpeedGroup() {
  const group = el('speedGroup');
  speeds.forEach(s => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'speed-btn'; b.dataset.speed = String(s);
    b.textContent = s + '×'; b.title = s + ' 倍速';
    b.setAttribute('aria-pressed', String(s === speed));
    b.setAttribute('aria-label', s + ' 倍速');
    b.addEventListener('click', () => {
      speed = s;
      group.querySelectorAll('.speed-btn').forEach(n => n.setAttribute('aria-pressed', String(Number(n.dataset.speed) === speed)));
    });
    group.appendChild(b);
  });
})();

el('togglePanel').onclick = () => {
  const hidden = document.body.classList.toggle('sidebar-hidden');
  const btn = el('togglePanel');
  btn.textContent = hidden ? '显示面板' : '隐藏面板';
  btn.setAttribute('aria-expanded', String(!hidden));
  requestAnimationFrame(resizeCanvas);
};

window.addEventListener('keydown', e => {
  const t = e.target;
  const tag = (t && t.tagName) || '';
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || (t && t.isContentEditable)) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const onControl = tag === 'BUTTON' || tag === 'A' || tag === 'SUMMARY';
  if (e.code === 'Space') {
    if (onControl) return; // 保留按钮/链接的原生空格行为
    e.preventDefault(); el('play').click();
  } else if (e.code === 'ArrowLeft') {
    e.preventDefault(); el('prev').click();
  } else if (e.code === 'ArrowRight') {
    e.preventDefault(); el('next').click();
  } else if (e.code === 'Home') {
    e.preventDefault(); seek(0);
  } else if (e.code === 'End') {
    e.preventDefault(); seek(frames.length - 1);
  } else if (e.key === 'r' || e.key === 'R') {
    if (frames.length) { e.preventDefault(); replay(); }
  }
});

/* ---------------- 画布悬停提示 ---------------- */
function showTooltip(e, slot) {
  if (!frames.length) return;
  const f = frames[idx];
  const row = f && f.u[slot]; const m = units[slot];
  if (!row || !m) return;
  const tip = el('tooltip');
  tip.textContent = '';
  const title = document.createElement('div'); title.className = 'tt-title';
  const dot = document.createElement('span'); dot.className = 'tt-dot';
  let name, color, sub;
  const teamLabel = m.team === 'FRIENDLY' ? '防守方 · 己方' : '攻击方 · 敌方';
  const maxHp = Number(m.max_hp) || 120;
  const ratio = Math.round(Math.max(0, Math.min(1, row[2] / maxHp)) * 100);
  if (m.protected) {
    name = '中心保护对象'; color = '#f0b248';
    sub = teamLabel + ' · 当前 HP ' + Math.round(row[2]) + ' / ' + Math.round(maxHp) + '（' + ratio + '%）';
  } else if (m.secondary_protected) {
    name = '次级保护目标'; color = '#a5732e';
    sub = teamLabel + ' · 当前 HP ' + Math.round(row[2]) + ' / ' + Math.round(maxHp) + '（' + ratio + '%）';
  } else {
    name = typeLabel(m.type) + '（' + m.type + '）';
    color = m.team === 'FRIENDLY' ? '#2f6ad9' : '#cf3b34';
    sub = teamLabel + ' · HP ' + Math.round(row[2]) + ' / ' + Math.round(maxHp) + '（' + ratio + '%）';
  }
  dot.style.background = color;
  title.appendChild(dot);
  title.appendChild(document.createTextNode(name));
  const subEl = document.createElement('div'); subEl.className = 'tt-sub'; subEl.textContent = sub;
  tip.appendChild(title); tip.appendChild(subEl);
  tip.hidden = false;

  const wrapRect = el('canvasWrap').getBoundingClientRect();
  const x = e.clientX - wrapRect.left + 14;
  const y = e.clientY - wrapRect.top + 14;
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  const maxX = wrapRect.width - tw - 8, maxY = wrapRect.height - th - 8;
  tip.style.left = Math.max(8, Math.min(maxX, x)) + 'px';
  tip.style.top = Math.max(8, Math.min(maxY, y)) + 'px';
}
function hideTooltip() { const tip = el('tooltip'); tip.hidden = true; }

cv.addEventListener('mousemove', e => {
  if (!P || !frames.length) return;
  const rect = cv.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const mx = (e.clientX - rect.left) * (W / rect.width);
  const my = (e.clientY - rect.top) * (H / rect.height);
  const f = frames[idx]; const [minX, maxX, minY, maxY] = R.bounds;
  let best = -1, bestD = Infinity;
  f.u.forEach((row, slot) => {
    if (!row || row[0] === null) return;
    const m = units[slot];
    if (!m || !m.exists) return;
    const dx = sx(row[0], minX, maxX) - mx, dy = sy(row[1], minY, maxY) - my;
    const d = Math.hypot(dx, dy);
    const th = (m.protected || m.secondary_protected ? 15 : 16) * Math.max(0.85, Math.min(1.9, Math.min(W, H) / 760));
    if (d <= th && d < bestD) { best = slot; bestD = d; }
  });
  if (best !== hoverSlot) { hoverSlot = best; drawFrame(idx); }
  if (best >= 0) showTooltip(e, best); else hideTooltip();
});
cv.addEventListener('mouseleave', () => {
  if (hoverSlot !== -1) { hoverSlot = -1; if (frames.length) drawFrame(idx); }
  hideTooltip();
});

/* ---------------- 结果与日志 ---------------- */
function showResult(meta) {
  const r = meta.result;
  let attRemain = 0, defRemain = 0;
  const last = frames[frames.length - 1];
  if (last && last.u) {
    last.u.forEach((row, slot) => {
      if (!row || row[0] === null) return;
      const m = units[slot];
      if (!m || !m.exists || m.protected || m.secondary_protected) return;
      if (m.team === 'ENEMY') attRemain += 1; else defRemain += 1;
    });
  }
  const won = !!r.attacker_won;
  const winText = won ? '攻击方胜利' : '防守方胜利';
  const badgeCls = 'badge ' + (won ? 'att' : 'def');
  const reason = r.reason_text || r.terminal_reason || '';

  const top = el('result'); top.textContent = '';
  const b1 = document.createElement('span'); b1.className = badgeCls; b1.textContent = winText;
  const b2 = document.createElement('span'); b2.className = 'result-reason'; b2.textContent = reason;
  top.appendChild(b1); top.appendChild(b2);

  const strip = el('resultStrip'); strip.hidden = false;
  strip.classList.toggle('att-win', won);
  strip.classList.toggle('def-win', !won);
  const wb = el('winnerBadge'); wb.className = badgeCls; wb.textContent = winText;
  el('reasonText').textContent = reason;

  const metrics = el('metrics'); metrics.textContent = '';
  const hp = Math.round(Math.max(0, Math.min(1, Number(r.protected_hp) || 0)) * 100);
  const items = [
    ['用时', Number(r.time).toFixed(1) + ' s', ''],
    ['保护对象', hp + '%', 'gold'],
    ['攻击方剩余', String(attRemain), 'att'],
    ['防守方剩余', String(defRemain), 'def'],
    ['攻击方战损', String(r.attacker_lost), 'att'],
    ['防守方战损', String(r.defender_lost), 'def'],
  ];
  items.forEach(([label, value, tone]) => {
    const d = document.createElement('div'); d.className = 'metric';
    const l = document.createElement('span'); l.className = 'metric-label'; l.textContent = label;
    const v = document.createElement('span'); v.className = 'metric-value' + (tone ? ' ' + tone : ''); v.textContent = value;
    d.appendChild(l); d.appendChild(v); metrics.appendChild(d);
  });
}

const TAG_LABEL = { danger: '关键', warn: '警告', alert: '突防', loss: '损失', info: '事件' };
function classifyEvent(text) {
  if (text.indexOf('保护对象被摧毁') >= 0) return 'danger';
  if (text.indexOf('次级保护目标') >= 0) return 'warn';
  if (text.indexOf('进入防御圈') >= 0) return 'alert';
  if (text.indexOf('阵亡') >= 0) return 'loss';
  return 'info';
}
function buildLog() {
  const box = el('log'); box.textContent = '';
  let count = 0;
  frames.forEach((f, i) => {
    if (!f.ev || !f.ev.length) return;
    f.ev.forEach(text => {
      const kind = classifyEvent(String(text));
      const item = document.createElement('button');
      item.type = 'button'; item.className = 'log-item'; item.dataset.frame = String(i);
      item.title = '点击跳转到该时刻';
      const time = document.createElement('span'); time.className = 'log-time';
      time.textContent = 't=' + Number(f.t).toFixed(1) + 's';
      const body = document.createElement('span'); body.className = 'log-events';
      const tag = document.createElement('span'); tag.className = 'log-tag ' + kind;
      tag.textContent = TAG_LABEL[kind] || '事件';
      const txt = document.createElement('span'); txt.textContent = String(text);
      body.appendChild(tag); body.appendChild(txt);
      item.appendChild(time); item.appendChild(body);
      item.addEventListener('click', () => seek(i));
      box.appendChild(item);
      count += 1;
    });
  });
  if (!count) {
    const empty = document.createElement('div'); empty.className = 'log-empty';
    empty.textContent = '本局没有触发事件（无阵亡、无突防）。';
    box.appendChild(empty);
  }
  el('logCount').textContent = String(count);
  lastActiveLog = null;
  highlightLog(idx);
}
function highlightLog(i) {
  const box = el('log');
  let active = null;
  box.querySelectorAll('.log-item').forEach(node => {
    const on = Number(node.dataset.frame) === i;
    node.classList.toggle('active', on);
    if (on) active = node;
  });
  if (active !== lastActiveLog) {
    lastActiveLog = active;
    if (active) {
      const top = active.offsetTop;
      const bottom = top + active.offsetHeight;
      const viewTop = box.scrollTop;
      const viewBottom = viewTop + box.clientHeight;
      if (top < viewTop + 4) box.scrollTo({ top: Math.max(0, top - 6), behavior: prefersReduced ? 'auto' : 'smooth' });
      else if (bottom > viewBottom - 4) box.scrollTo({ top: bottom - box.clientHeight + 6, behavior: prefersReduced ? 'auto' : 'smooth' });
    }
  }
}

/* ---------------- 配置、校验与请求 ---------------- */
function setStatus(kind, text) {
  const s = el('status');
  s.className = 'status' + (kind ? ' ' + kind : '');
  s.textContent = text || '';
}
function fillSelect(sel, items, def) {
  sel.textContent = '';
  items.forEach(m => {
    const o = document.createElement('option');
    o.value = m.id; o.textContent = m.label || m.id;
    sel.appendChild(o);
  });
  if (def) sel.value = def;
}
async function loadOptions() {
  const res = await fetch('/api/options');
  if (!res.ok) throw new Error('HTTP ' + res.status);
  const data = await res.json();
  fillSelect(el('attacker'), data.attackers || [], data.default_attacker);
  fillSelect(el('defender'), data.defenders || [], data.default_defender);
  fillSelect(el('scenario'), (data.scenarios || []).map(s => ({ id: s, label: s })), data.default_scenario);
  const maxAtk = (data.max_units && data.max_units.attacker) || 20;
  const maxDef = (data.max_units && data.max_units.defender) || 20;
  el('attackerCount').max = maxAtk; el('defenderCount').max = maxDef;
  el('attackerMax').textContent = '默认或 1–' + maxAtk;
  el('defenderMax').textContent = '默认或 1–' + maxDef;
  el('seed').value = data.default_seed || 1000;
  DEFAULTS = {
    attacker: el('attacker').value, defender: el('defender').value, scenario: el('scenario').value,
    seed: el('seed').value, attackerCount: '', defenderCount: '',
  };
}
function resetForm() {
  if (!DEFAULTS) return;
  el('attacker').value = DEFAULTS.attacker;
  el('defender').value = DEFAULTS.defender;
  el('scenario').value = DEFAULTS.scenario;
  el('seed').value = DEFAULTS.seed;
  el('attackerCount').value = DEFAULTS.attackerCount;
  el('defenderCount').value = DEFAULTS.defenderCount;
  ['seed', 'attackerCount', 'defenderCount'].forEach(id => el(id).classList.remove('invalid'));
  setStatus('', '已恢复默认参数，点击“开始模拟”重新推演。');
  el('seed').focus();
}
function readCount(input, label, max) {
  if (input.validity && input.validity.badInput) return { ok: false, msg: label + '必须是整数' };
  const raw = input.value.trim();
  if (raw === '') return { ok: true, value: null };
  if (!/^\d+$/.test(raw)) return { ok: false, msg: label + '必须是整数' };
  const n = parseInt(raw, 10);
  if (n < 1 || n > max) return { ok: false, msg: label + '必须在 1–' + max + ' 之间' };
  return { ok: true, value: n };
}
function validateForm() {
  ['seed', 'attackerCount', 'defenderCount'].forEach(id => el(id).classList.remove('invalid'));
  if (el('seed').validity && el('seed').validity.badInput) {
    el('seed').classList.add('invalid'); el('seed').focus();
    return { ok: false, msg: '随机种子必须是 0–2147483647 的整数' };
  }
  const seedRaw = el('seed').value.trim();
  if (!/^\d+$/.test(seedRaw) || Number(seedRaw) >= 2147483648) {
    el('seed').classList.add('invalid'); el('seed').focus();
    return { ok: false, msg: '随机种子必须是 0–2147483647 的整数' };
  }
  const ac = readCount(el('attackerCount'), '攻击方数量', Number(el('attackerCount').max) || 20);
  if (!ac.ok) { el('attackerCount').classList.add('invalid'); el('attackerCount').focus(); return ac; }
  const dc = readCount(el('defenderCount'), '防守方数量', Number(el('defenderCount').max) || 20);
  if (!dc.ok) { el('defenderCount').classList.add('invalid'); el('defenderCount').focus(); return dc; }
  return { ok: true, seed: seedRaw, ac: ac.value, dc: dc.value };
}

async function simulate() {
  if (loading) return;
  const v = validateForm();
  if (!v.ok) { setStatus('error', v.msg); return; }
  if (!el('attacker').value || !el('defender').value || !el('scenario').value) {
    setStatus('error', '缺少可用模型或场景，请检查 runs 目录与规则配置。');
    return;
  }
  const params = new URLSearchParams({
    attacker: el('attacker').value, defender: el('defender').value,
    scenario: el('scenario').value, seed: v.seed,
  });
  if (v.dc !== null) params.set('defender_count', String(v.dc));
  if (v.ac !== null) params.set('attacker_count', String(v.ac));

  loading = true;
  el('runBtn').disabled = true; el('runBtn').classList.add('loading'); el('runLbl').textContent = '模拟中…';
  el('resetBtn').disabled = true;
  document.querySelector('.stage').classList.add('is-loading');
  setStatus('loading', '正在运行对局模拟，请稍候…');
  stopPlay();
  try {
    const res = await fetch('/api/simulate?' + params.toString());
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) throw new Error((data && data.error) || ('HTTP ' + res.status));
    if (!data || !data.meta || !Array.isArray(data.frames) || !data.frames.length) throw new Error('模拟未产生帧');
    P = data; frames = data.frames; units = data.meta.units || [];
    R = data.meta.radii; dirs = data.meta.move_directions_deg || [];
    hoverSlot = -1; hideTooltip();
    idx = 0; el('slider').max = Math.max(0, frames.length - 1); el('slider').value = 0;
    showResult(data.meta);
    buildLog();
    el('hudMeta').textContent = '场景 ' + data.meta.scenario + ' · 种子 ' + data.meta.seed;
    resizeCanvas();
    drawFrame(0);
    setStatus('ok', '模拟完成 · 共 ' + frames.length + ' 帧 · seed=' + data.meta.seed +
      ' · 用时 ' + Number(data.meta.result.time).toFixed(1) + ' s');
  } catch (err) {
    setStatus('error', '模拟失败：' + (err && err.message ? err.message : String(err)));
    if (!frames.length) {
      el('hudMeta').textContent = '';
      el('result').textContent = '';
      el('resultStrip').hidden = true;
    }
  } finally {
    loading = false;
    el('runBtn').disabled = false; el('runBtn').classList.remove('loading'); el('runLbl').textContent = '开始模拟';
    el('resetBtn').disabled = false;
    document.querySelector('.stage').classList.remove('is-loading');
    renderPhase();
  }
}

el('cfgForm').addEventListener('submit', e => { e.preventDefault(); simulate(); });
el('resetBtn').addEventListener('click', resetForm);
el('seedBtn').addEventListener('click', () => {
  el('seed').value = String(Math.floor(Math.random() * 1000000));
  el('seed').classList.remove('invalid');
  el('seed').focus();
});
['seed', 'attackerCount', 'defenderCount'].forEach(id => {
  el(id).addEventListener('input', () => el(id).classList.remove('invalid'));
});

renderPhase();
loadOptions().then(simulate).catch(err => {
  setStatus('error', '初始化失败：' + (err && err.message ? err.message : String(err)));
  renderPhase();
});
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "AWACSReplay/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[replay_web] " + (fmt % args) + "\n")

    def _send(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        parsed = urlparse(self.path)
        app: App = self.server.app
        try:
            if parsed.path in ("/", "/index.html"):
                self._send(200, PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/options":
                self._json(200, app.options())
                return
            if parsed.path == "/api/simulate":
                qs = parse_qs(parsed.query)
                attacker = (qs.get("attacker") or [""])[0]
                defender = (qs.get("defender") or [""])[0]
                scenario = (qs.get("scenario") or [""])[0]
                try:
                    seed = int((qs.get("seed") or ["1000"])[0])
                except ValueError:
                    raise ValueError("seed 必须是整数")
                counts = {}
                for key, label in (("attacker_count", "攻击方数量"), ("defender_count", "防守方数量")):
                    raw = (qs.get(key) or [""])[0].strip()
                    if raw == "":
                        counts[key] = None
                        continue
                    try:
                        counts[key] = int(raw)
                    except ValueError:
                        raise ValueError("%s必须是整数" % label)
                self._json(
                    200,
                    app.simulate(
                        attacker,
                        defender,
                        scenario,
                        seed,
                        attacker_count=counts["attacker_count"],
                        defender_count=counts["defender_count"],
                    ),
                )
                return
            if parsed.path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
                return
            self._json(404, {"error": "not found"})
        except Exception as exc:  # 参数错误或模拟异常都以 JSON 返回
            self._json(400, {"error": str(exc)})


def build_server(host: str, port: int, runs_dir: str, rules_config: str):
    app = App(runs_dir, rules_config)
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.app = app
    return httpd


def main():
    ap = argparse.ArgumentParser(description="AWACS 模拟对局 Web 服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--rules-config", default=DEFAULT_RULES_CONFIG)
    args = ap.parse_args()
    rules_config = args.rules_config if os.path.isabs(args.rules_config) else os.path.join(ROOT, args.rules_config)
    httpd = build_server(args.host, args.port, args.runs_dir, rules_config)
    print("AWACS 模拟对局服务: http://%s:%d/" % (args.host, args.port), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
