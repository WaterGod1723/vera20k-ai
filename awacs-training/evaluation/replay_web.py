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
    """
    cfg = copy.deepcopy(cfg)
    scenario_cfg = cfg.setdefault("scenario", {})
    if defender_count is not None:
        scenario_cfg["friendly_count"] = int(defender_count)
    if attacker_count is not None:
        scenario_cfg["enemy_count"] = int(attacker_count)
    cfg["training"]["device"] = "cpu"
    cfg["training"]["torch"]["device"] = "cpu"
    cfg["training"]["controlled_team"] = "ENEMY"
    env = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name=scenario, seed=int(seed))
    obs = env.reset(seeds=[int(seed)])
    attacker = Policy(cfg)
    attacker.load(attacker_path)
    defender = Policy(cfg)
    defender.load(defender_path)
    env.enable_trace(True)

    decision_interval = float(deep_get(cfg, "decision.decision_interval", 2.0))
    max_time = float(deep_get(cfg, "simulation.max_time", 120.0))
    max_steps = int(math.ceil(max_time / decision_interval)) + 2
    result_info = None
    for _ in range(max_steps):
        att_out = attacker.act_tensors(obs, deterministic=True)
        def_out = defender.act_tensors(env.opp_obs, deterministic=True)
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
            "default_attacker": self._default(self.models["attackers"], "warning_attacker_shaped20_v7_fixed_500k"),
            "default_defender": self._default(self.models["defenders"], "warning_defender_shaped20_v7_1m"),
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
  --background: #0f1115; --foreground: #e6e9ef; --muted: #8b93a1;
  --card: #171a21; --border: #2a2f3a; --primary: #4c8bf5; --enemy: #e5534b;
  --warn: #5aa9e6; --defend: #e0a03a; --ok: #3fb950;
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
}
* { box-sizing: border-box; }
body { margin: 0; font-family: var(--font-sans); color: var(--foreground); background: var(--background); }
.wrap { display: flex; flex-direction: column; gap: 12px; padding: 14px; max-width: 980px; margin: 0 auto; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
h1 { font-size: 17px; margin: 0 0 4px; font-weight: 600; }
.sub { color: var(--muted); font-size: 12px; }
.controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end; margin-top: 10px; }
.field { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }
select, input[type=number] { background: #0d0f14; color: var(--foreground); border: 1px solid var(--border); border-radius: 8px; padding: 6px 8px; font-size: 13px; min-width: 150px; }
input[type=number] { min-width: 92px; width: 92px; }
button { background: var(--primary); color: #fff; border: 0; padding: 7px 14px; border-radius: 8px; font-size: 13px; cursor: pointer; }
button.ghost { background: transparent; border: 1px solid var(--border); color: var(--foreground); }
button:disabled { opacity: 0.55; cursor: default; }
button:hover:not(:disabled) { filter: brightness(1.1); }
.result { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 13px; }
.badge { padding: 4px 10px; border-radius: 999px; font-size: 12px; border: 1px solid var(--border); }
.badge.att { color: #ff9a8f; border-color: #6d2a25; background: rgba(229,83,75,0.12); }
.badge.def { color: #8fe3a1; border-color: #265c33; background: rgba(63,185,80,0.10); }
canvas { width: 100%; height: auto; display: block; border-radius: 10px; background: #0d0f14; border: 1px solid var(--border); margin-top: 10px; }
.row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 10px; }
input[type=range] { flex: 1; min-width: 160px; accent-color: var(--primary); }
.stat { font-variant-numeric: tabular-nums; font-size: 13px; }
.log { font-size: 12px; color: var(--muted); max-height: 120px; overflow-y: auto; line-height: 1.6; margin-top: 8px; }
.log .item { cursor: pointer; }
.log .item:hover { color: var(--foreground); }
.legend { display: flex; gap: 14px; font-size: 12px; color: var(--muted); flex-wrap: wrap; margin-top: 8px; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: -1px; }
.sq { display: inline-block; width: 10px; height: 10px; margin-right: 4px; vertical-align: -1px; }
.line { display: inline-block; width: 14px; height: 2px; margin-right: 4px; vertical-align: 3px; }
.status { font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>AWACS 模拟对局</h1>
    <div class="sub">选择双方策略模型、场景、双方数量与种子，直接模拟一局并播放；数量留空沿用场景默认，填写 1~20 会覆盖双方机动单位数量（固定场景按原编制顺序截断/轮转，random 随机重抽兵种）；预警圈内还会随机生成 1~5 个次级保护目标，不影响胜负。规则：击毁中心保护对象或全歼防守方机动单位攻击方胜，全歼攻击方或超时防守方胜。</div>
    <div class="controls">
      <label class="field">攻击方策略<select id="attacker"></select></label>
      <label class="field">防守方策略<select id="defender"></select></label>
      <label class="field">场景<select id="scenario"></select></label>
      <label class="field">防守方数量<input id="defenderCount" type="number" placeholder="默认" min="1" max="20" step="1"></label>
      <label class="field">攻击方数量<input id="attackerCount" type="number" placeholder="默认" min="1" max="20" step="1"></label>
      <label class="field">种子<input id="seed" type="number" value="1000" min="0" step="1"></label>
      <button id="runBtn">开始模拟</button>
      <span class="status" id="status"></span>
    </div>
    <div class="result" id="result"></div>
    <div style="margin-top:10px"><canvas id="cv" width="820" height="820"></canvas></div>
    <div class="row">
      <button id="play">▶ 播放</button>
      <button class="ghost" id="prev">◀</button>
      <button class="ghost" id="next">▶</button>
      <input type="range" id="slider" min="0" max="0" step="1" value="0">
      <span class="stat" id="time">t=0.0s</span>
      <span class="stat" id="speed">4×</span>
      <button class="ghost" id="speedBtn">切换倍速</button>
    </div>
    <div class="log" id="log"></div>
  </div>
  <div class="card">
    <div class="legend">
      <span><span class="dot" style="background:var(--primary)"></span>己方单位</span>
      <span><span class="dot" style="background:var(--enemy)"></span>敌方单位</span>
      <span>兵种描边：
        <span class="dot" style="background:transparent;border:2px solid #f2c94c"></span>tank
        <span class="dot" style="background:transparent;border:2px solid #56ccf2"></span>anti_air
        <span class="dot" style="background:transparent;border:2px solid #6fcf97"></span>infantry
        <span class="dot" style="background:transparent;border:2px solid #bb6bd9"></span>artillery
        <span class="dot" style="background:transparent;border:2px solid #f2994a"></span>aircraft
      </span>
      <span><span class="sq" style="background:var(--defend)"></span>中心保护对象</span>
      <span><span class="sq" style="background:#c98a2e"></span>次级保护目标（不影响胜负）</span>
      <span><span class="line" style="background:var(--primary)"></span>己方目标线</span>
      <span><span class="line" style="background:var(--enemy)"></span>敌方目标线</span>
      <span><span class="line" style="background:var(--warn)"></span>预警圈 W</span>
      <span><span class="line" style="background:var(--defend)"></span>防御圈 D</span>
    </div>
  </div>
</div>
<script>
const el = id => document.getElementById(id);
const cv = el('cv'), ctx = cv.getContext('2d');
const W = cv.width, H = cv.height, pad = 44;
let P = null, frames = [], units = [], R = null, dirs = [];
let playing = false, idx = 0, speed = 4, timer = null;
const speeds = [1, 2, 4, 8, 16];
const TYPE_BORDER = {
  tank: '#f2c94c',
  anti_air: '#56ccf2',
  infantry: '#6fcf97',
  artillery: '#bb6bd9',
  aircraft: '#f2994a',
};
const TYPE_BORDER_FALLBACK = ['#f2c94c', '#56ccf2', '#6fcf97', '#bb6bd9', '#f2994a'];
function typeBorder(type) {
  if (TYPE_BORDER[type]) return TYPE_BORDER[type];
  let h = 0;
  for (const ch of String(type || '')) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return TYPE_BORDER_FALLBACK[h % TYPE_BORDER_FALLBACK.length];
}

function sx(v, minX, maxX) { return pad + (v - minX) / (maxX - minX) * (W - 2 * pad); }
function sy(v, minY, maxY) { return H - pad - (v - minY) / (maxY - minY) * (H - 2 * pad); }

function drawFrame(i) {
  if (!P || !frames.length) return;
  const f = frames[i];
  const [minX, maxX, minY, maxY] = R.bounds;
  const X = v => sx(v, minX, maxX), Y = v => sy(v, minY, maxY);
  ctx.fillStyle = '#0d0f14'; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = 'rgba(255,255,255,0.05)'; ctx.lineWidth = 1;
  for (let g = -30; g <= 30; g += 10) {
    ctx.beginPath(); ctx.moveTo(X(g), Y(minY)); ctx.lineTo(X(g), Y(maxY)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(X(minX), Y(g)); ctx.lineTo(X(maxX), Y(g)); ctx.stroke();
  }
  const cx = X(0), cy = Y(0);
  const wR = (W - 2 * pad) / (maxX - minX) * R.warning;
  const dR = (H - 2 * pad) / (maxY - minY) * R.defend;
  ctx.setLineDash([6, 5]); ctx.strokeStyle = '#5aa9e6'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(cx, cy, wR, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]); ctx.strokeStyle = '#e0a03a'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(cx, cy, dR, 0, Math.PI * 2); ctx.stroke();

  const pos = {};
  f.u.forEach((row, slot) => { if (row && row[0] !== null) pos[slot] = {x: row[0], y: row[1]}; });
  // 目标线
  f.u.forEach((row, slot) => {
    if (!row || row[0] === null || row[3] === null) return;
    const m = units[slot]; const tgt = pos[row[3]]; if (!m || !tgt) return;
    ctx.strokeStyle = m.team === 'FRIENDLY' ? 'rgba(76,139,245,0.35)' : 'rgba(229,83,75,0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(X(row[0]), Y(row[1])); ctx.lineTo(X(tgt.x), Y(tgt.y)); ctx.stroke();
  });
  // 单位
  f.u.forEach((row, slot) => {
    if (!row || row[0] === null) return;
    const m = units[slot]; if (!m || !m.exists) return;
    const x = X(row[0]), y = Y(row[1]);
    if (m.protected || m.secondary_protected) {
      const c = m.protected ? '#e0a03a' : '#c98a2e';
      ctx.fillStyle = c; ctx.fillRect(x - 10, y - 10, 20, 20);
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2; ctx.strokeRect(x - 10, y - 10, 20, 20);
      ctx.fillStyle = c; ctx.font = '11px sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(m.protected ? '保护对象' : '次级目标', x, y + 26);
    } else {
      const col = m.team === 'FRIENDLY' ? '#4c8bf5' : '#e5534b';
      ctx.beginPath(); ctx.arc(x, y, 9, 0, Math.PI * 2);
      ctx.fillStyle = col; ctx.fill();
      ctx.strokeStyle = typeBorder(m.type); ctx.lineWidth = 2.5; ctx.stroke();
      ctx.fillStyle = '#e6e9ef'; ctx.font = '11px sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(m.type, x, y + 24);
    }
    // 血条
    const hpRatio = Math.max(0, Math.min(1, row[2] / (m.max_hp || 120)));
    ctx.fillStyle = 'rgba(255,255,255,0.15)'; ctx.fillRect(x - 12, y - 17, 24, 4);
    ctx.fillStyle = m.protected ? '#e0a03a' : (m.secondary_protected ? '#c98a2e' : (m.team === 'FRIENDLY' ? '#4c8bf5' : '#e5534b'));
    ctx.fillRect(x - 12, y - 17, 24 * hpRatio, 4);
    // 方向箭头
    if (row[4] !== null && dirs.length) {
      const deg = Number(dirs[row[4]]) * Math.PI / 180;
      ctx.strokeStyle = 'rgba(255,255,255,0.55)'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + Math.cos(deg) * 16, y - Math.sin(deg) * 16); ctx.stroke();
    }
  });
  if (f.ev && f.ev.length) {
    ctx.fillStyle = '#e0a03a'; ctx.font = '13px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText(f.ev.join(' · '), pad, pad - 16);
  }
  el('slider').value = i;
  el('time').textContent = 't=' + f.t.toFixed(1) + 's  (' + (i + 1) + '/' + frames.length + ')';
}

function stopPlay() {
  playing = false; el('play').textContent = '▶ 播放';
  if (timer) { clearTimeout(timer); timer = null; }
}
function schedule() {
  if (!playing) return;
  timer = setTimeout(() => {
    if (!playing) return;
    idx = idx + 1;
    if (idx >= frames.length) { idx = frames.length - 1; drawFrame(idx); stopPlay(); return; }
    drawFrame(idx); schedule();
  }, 100 / speed);
}
el('play').onclick = () => {
  if (!frames.length) return;
  if (playing) { stopPlay(); return; }
  if (idx >= frames.length - 1) idx = 0;
  playing = true; el('play').textContent = '⏸ 暂停'; schedule();
};
el('slider').oninput = e => { stopPlay(); idx = +e.target.value; drawFrame(idx); };
el('prev').onclick = () => { stopPlay(); idx = Math.max(0, idx - 1); drawFrame(idx); };
el('next').onclick = () => { stopPlay(); idx = Math.min(frames.length - 1, idx + 1); drawFrame(idx); };
el('speedBtn').onclick = () => {
  speed = speeds[(speeds.indexOf(speed) + 1) % speeds.length];
  el('speed').textContent = speed + '×';
};

function showResult(meta) {
  const r = meta.result;
  const badge = r.attacker_won ? '<span class="badge att">攻击方胜利</span>' : '<span class="badge def">防守方胜利</span>';
  el('result').innerHTML =
    badge + '<span class="badge">' + (r.reason_text || r.terminal_reason) + '</span>' +
    '<span class="stat">用时 ' + r.time.toFixed(1) + 's · 攻击方损失 ' + r.attacker_lost +
    ' · 防守方损失 ' + r.defender_lost + ' · 保护对象剩余 ' + Math.round(r.protected_hp * 100) + '%</span>';
}

function buildLog() {
  const box = el('log'); box.innerHTML = '';
  frames.forEach((f, i) => {
    if (!f.ev || !f.ev.length) return;
    const div = document.createElement('div');
    div.className = 'item';
    div.textContent = 't=' + f.t.toFixed(1) + 's  ' + f.ev.join(' / ');
    div.onclick = () => { stopPlay(); idx = i; drawFrame(i); };
    box.appendChild(div);
  });
}

async function loadOptions() {
  const res = await fetch('/api/options');
  const data = await res.json();
  const fill = (sel, items, def) => {
    sel.innerHTML = '';
    items.forEach(m => {
      const o = document.createElement('option'); o.value = m.id; o.textContent = m.label || m.id; sel.appendChild(o);
    });
    if (def) sel.value = def;
  };
  fill(el('attacker'), data.attackers, data.default_attacker);
  fill(el('defender'), data.defenders, data.default_defender);
  fill(el('scenario'), data.scenarios.map(s => ({id: s, label: s})), data.default_scenario);
  if (data.max_units) {
    el('attackerCount').max = data.max_units.attacker;
    el('defenderCount').max = data.max_units.defender;
  }
  el('seed').value = data.default_seed || 1000;
}

async function simulate() {
  const params = new URLSearchParams({
    attacker: el('attacker').value, defender: el('defender').value,
    scenario: el('scenario').value, seed: el('seed').value,
  });
  const dc = el('defenderCount').value.trim();
  const ac = el('attackerCount').value.trim();
  if (dc !== '') params.set('defender_count', dc);
  if (ac !== '') params.set('attacker_count', ac);
  el('runBtn').disabled = true;
  el('status').textContent = '模拟中…';
  stopPlay();
  try {
    const res = await fetch('/api/simulate?' + params.toString());
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    P = data; frames = data.frames; units = data.meta.units; R = data.meta.radii; dirs = data.meta.move_directions_deg || [];
    if (!frames.length) throw new Error('模拟未产生帧');
    idx = 0; el('slider').max = frames.length - 1; el('log').innerHTML = '';
    showResult(data.meta);
    buildLog();
    drawFrame(0);
    el('status').textContent = '模拟完成：' + data.meta.attacker + ' vs ' + data.meta.defender +
      ' · ' + data.meta.scenario + ' · seed=' + data.meta.seed;
  } catch (err) {
    el('status').textContent = '失败：' + err.message;
  } finally {
    el('runBtn').disabled = false;
  }
}
el('runBtn').onclick = simulate;

loadOptions().then(simulate).catch(err => { el('status').textContent = '初始化失败：' + err.message; });
</script>
</body>
</html>
"""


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
