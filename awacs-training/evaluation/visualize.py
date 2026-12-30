"""简单二维可视化：蓝方=己方，红方=敌方，显示血量、攻击目标连线、指挥区域与决策信息。"""
from __future__ import annotations

import os
import tempfile
from typing import Dict, List, Optional

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "awacs-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from environment.config import deep_get
from environment.units import Category, Team, threat_score


def plot_field(field, out_path: str, title: str = "", footer: str = ""):
    cfg = field.cfg
    fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
    min_x = float(deep_get(cfg, "battlefield.min_x", -30.0))
    max_x = float(deep_get(cfg, "battlefield.max_x", 30.0))
    min_y = float(deep_get(cfg, "battlefield.min_y", -30.0))
    max_y = float(deep_get(cfg, "battlefield.max_y", 30.0))
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal")
    ax.set_facecolor("#fafafa")
    ax.grid(True, linestyle=":", alpha=0.4)

    cx, cy = field.center
    ax.add_patch(Circle((cx, cy), field.warning_radius, fill=False, linestyle="--", edgecolor="#2c6fbb", label="warning zone"))
    ax.add_patch(Circle((cx, cy), field.radius, fill=False, linestyle=":", edgecolor="#7aa7d9", label="command area"))
    ax.add_patch(Circle((cx, cy), field.defend_radius, fill=False, linestyle="-", edgecolor="#e08a00", alpha=0.8, label="defend zone"))
    ax.plot([cx], [cy], marker="*", color="#e08a00", markersize=12)

    units = list(field.units.values())
    for unit in units:
        if not unit.alive:
            continue
        color = "#2c6fbb" if unit.team is Team.FRIENDLY else "#d64545"
        marker = "s" if unit.category is Category.STRUCTURE else "o"
        ax.plot([unit.x], [unit.y], marker=marker, color=color, markersize=8 + 2 * (unit.max_hp / 100.0))
        ax.text(unit.x + 0.6, unit.y + 0.6, "%s\n%.0f/%.0f" % (unit.type, unit.hp, unit.max_hp), fontsize=7, color=color)

    for unit in units:
        if not unit.alive or unit.team is not Team.FRIENDLY:
            continue
        target = field.units.get(unit.current_target_id) if unit.current_target_id is not None else None
        if target is not None and target.alive:
            ax.plot([unit.x, target.x], [unit.y, target.y], color="#2c6fbb", alpha=0.45, linewidth=1.0)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title or ("t=%.1fs" % field.t))
    if footer:
        ax.text(0.01, 0.01, footer, transform=ax.transAxes, fontsize=7, va="bottom", color="#444444")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def visualize_episode(cfg, policy, env, seed: int, out_path: str, deterministic: bool = True) -> str:
    import time

    obs, _ = env.reset(seed=seed)
    decision_times: List[float] = []
    decision_commands: List[str] = []
    while True:
        batch = {k: obs[k][None, ...] for k in ["friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"]}
        t0 = time.perf_counter()
        out = policy.act(batch, deterministic=deterministic)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        decision_times.append(dt_ms)
        action = out["actions"][0]
        pre_friendly_ids = obs["friendly_ids"].copy()
        pre_enemy_ids = obs["enemy_ids"].copy()
        obs, reward, done, info = env.step(action)
        lines = []
        for i, fid in enumerate(pre_friendly_ids):
            if fid <= 0:
                continue
            idx = int(action[i])
            tid = int(pre_enemy_ids[idx - 1]) if idx > 0 else None
            if tid:
                lines.append("%d->%s" % (fid, tid))
        decision_commands.append("t=%.0fs %s" % (env.field.t, ",".join(lines) if lines else "-"))
        if done:
            break
    avg_ms = sum(decision_times) / max(1, len(decision_times))
    footer = "scenario=%s seed=%d reason=%s decisions=%d avg_ms=%.2f\nlast commands: %s" % (
        env.scenario_info.get("name", "?"),
        seed,
        info.get("terminal_reason", "?"),
        len(decision_times),
        avg_ms,
        decision_commands[-1] if decision_commands else "-",
    )
    return plot_field(env.field, out_path, title="AWACS battlefield snapshot", footer=footer)
