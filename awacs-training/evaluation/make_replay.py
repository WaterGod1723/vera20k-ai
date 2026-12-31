"""生成一场对局的回放数据与独立 HTML 可视化。

用法：
  python3 evaluation/make_replay.py --config configs/warning_real_500k.yaml \
      --model runs/warning_real_2m/model.pt --scenario mirror_mixed --seed 1000 \
      --out runs/replay_mirror_mixed_1000.html
  python3 evaluation/make_replay.py --config configs/default.yaml --scenario tank_vs_tank \
      --seed 7 --out runs/replay_tank_vs_tank_7.html     # 不传 --model 即随机策略基线

输出为单文件 HTML（回放数据内联），可用浏览器直接打开；同时 `record_episode`
可被其它脚本调用，返回结构化回放数据。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai.policy import Policy  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402

KEYS = ["friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"]


def record_episode(cfg, policy, scenario, seed):
    env = BattlefieldEnv(cfg, scenario_name=scenario)
    obs, info = env.reset(seed=seed)
    field = env.field
    ids = sorted(field.units)
    meta = [{"id": uid, "team": field.units[uid].team.value, "type": field.units[uid].type,
             "max_hp": round(field.units[uid].max_hp, 1)} for uid in ids]

    frames = []
    decisions = []

    def snapshot(evs=None):
        rows = []
        for uid in ids:
            u = field.units[uid]
            rows.append([
                round(u.x, 3) if u.alive else None,
                round(u.y, 3) if u.alive else None,
                round(u.hp, 2) if u.alive else 0.0,
                u.current_target_id if u.alive else None,
                round(u.attack_cd_remaining, 2),
            ])
        frames.append({"t": round(field.t, 2), "u": rows, "ev": evs or []})

    snapshot()
    orig_tick = field.tick

    def tick(dt):
        ev = orig_tick(dt)
        names = []
        for e in ev:
            et = e.get("type")
            if et == "unit_died":
                names.append("%s 阵亡" % ("敌" if e.get("team") == "ENEMY" else "己"))
            elif et == "enemy_breakthrough":
                names.append("敌方突破")
        snapshot(names)
        return ev

    field.tick = tick
    orig_apply = field.apply_commands

    def apply_commands(cmds):
        ev = orig_apply(cmds)
        if cmds:
            decisions.append({"t": round(field.t, 2), "cmds": [[a, t] for a, t in cmds],
                              "ok": [e.get("attacker_id") for e in ev if e.get("type") == "command_accepted"]})
        return ev

    field.apply_commands = apply_commands

    done = False
    last_info = {}
    while not done:
        action = policy.act({k: obs[k][None] for k in KEYS}, deterministic=True)["actions"][0]
        obs, reward, done, last_info = env.step(action)
    result = {
        "scenario": scenario,
        "seed": seed,
        "terminal_reason": last_info.get("terminal_reason"),
        "won": bool(last_info.get("won", False)),
        "time": round(field.t, 2),
        "decisions": env.metrics.get("decisions"),
        "enemy_killed": env.metrics.get("enemy_killed"),
        "friendly_lost": env.metrics.get("friendly_lost"),
    }
    radii = {
        "warning": float(field.warning_radius),
        "defend": float(field.defend_radius),
        "bounds": [float(cfg["battlefield"]["min_x"]), float(cfg["battlefield"]["max_x"]),
                   float(cfg["battlefield"]["min_y"]), float(cfg["battlefield"]["max_y"])],
    }
    return {
        "meta": {"scenario": scenario, "seed": seed, "result": result, "radii": radii,
                 "units": meta, "frames": frames},
        "decisions": decisions,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AWACS 对局回放</title>
<style>
:root {
  --background: #0f1115; --foreground: #e6e9ef; --muted: #8b93a1;
  --card: #171a21; --border: #2a2f3a; --primary: #4c8bf5; --enemy: #e5534b;
  --warn: #5aa9e6; --defend: #e0a03a; --ok: #3fb950; --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
}
* { box-sizing: border-box; }
body { margin: 0; font-family: var(--font-sans); color: var(--foreground); }
.wrap { display: flex; flex-direction: column; gap: 12px; padding: 8px; max-width: 900px; margin: 0 auto; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
h1 { font-size: 16px; margin: 0 0 4px; font-weight: 600; }
.sub { color: var(--muted); font-size: 12px; }
canvas { width: 100%; height: auto; display: block; border-radius: 10px; background: #0d0f14; border: 1px solid var(--border); }
.row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 10px; }
button { background: var(--primary); color: #fff; border: 0; padding: 6px 12px; border-radius: 8px; font-size: 13px; cursor: pointer; }
button.ghost { background: transparent; border: 1px solid var(--border); color: var(--foreground); }
button:hover { filter: brightness(1.1); }
input[type=range] { flex: 1; min-width: 160px; accent-color: var(--primary); }
.stat { font-variant-numeric: tabular-nums; font-size: 13px; }
.log { font-size: 12px; color: var(--muted); height: 44px; overflow-y: auto; line-height: 1.5; }
.legend { display: flex; gap: 14px; font-size: 12px; color: var(--muted); flex-wrap: wrap; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: -1px; }
.legend .line { display: inline-block; width: 14px; height: 2px; margin-right: 4px; vertical-align: 3px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1 id="title"></h1>
    <div class="sub" id="subtitle"></div>
    <div style="margin-top:10px"><canvas id="cv" width="820" height="820"></canvas></div>
    <div class="row">
      <button id="play">▶ 播放</button>
      <button class="ghost" id="prev">◀</button>
      <button class="ghost" id="next">▶</button>
      <input type="range" id="slider" min="0" max="0" step="1" value="0">
      <span class="stat" id="time">t=0.0s</span>
      <span class="stat" id="speed">1×</span>
      <button class="ghost" id="speedBtn">切换倍速</button>
    </div>
    <div class="log" id="log"></div>
  </div>
  <div class="card">
    <div class="legend">
      <span><span class="dot" style="background:var(--primary)"></span>己方单位</span>
      <span><span class="dot" style="background:var(--enemy)"></span>敌方单位</span>
      <span><span class="line" style="background:var(--primary)"></span>己方目标线</span>
      <span><span class="line" style="background:var(--enemy)"></span>敌方目标线</span>
      <span><span class="line" style="background:var(--warn)"></span>预警圈 W</span>
      <span><span class="line" style="background:var(--defend)"></span>防御圈 D</span>
    </div>
    <div class="sub" style="margin-top:8px">圆形=机动单位；单位颜色区分阵营，标注 编号/类型/血量。血条随受伤缩短；点「播放」或拖动时间轴查看。</div>
  </div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('data').textContent);
const P = DATA, frames = P.frames, units = P.units, R = P.radii;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const W = cv.width, H = cv.height, pad = 44;
const [minX, maxX, minY, maxY] = R.bounds;
const sx = v => pad + (v - minX) / (maxX - minX) * (W - 2 * pad);
const sy = v => H - pad - (v - minY) / (maxY - minY) * (H - 2 * pad);
const ux = r => (W - 2 * pad) / (maxX - minX) * r;
const uy = r => (H - 2 * pad) / (maxY - minY) * r;

document.getElementById('title').textContent = 'AWACS 对局回放 · ' + P.scenario;
const res = P.result;
document.getElementById('subtitle').textContent =
  'seed=' + P.seed + ' · 结果：' + ({win:'防守方胜利', lose:'保护对象被毁', breakthrough:'被突破', timeout:'超时（防守方胜）'}[res.terminal_reason] || res.terminal_reason) +
  ' · 用时 ' + res.time.toFixed(1) + 's · 决策 ' + res.decisions + ' 次 · 击杀 ' + res.enemy_killed + ' · 己方损失 ' + res.friendly_lost;

function drawFrame(i) {
  const f = frames[i];
  ctx.fillStyle = '#0d0f14'; ctx.fillRect(0, 0, W, H);
  // 网格
  ctx.strokeStyle = 'rgba(255,255,255,0.05)'; ctx.lineWidth = 1;
  for (let g = -30; g <= 30; g += 10) {
    ctx.beginPath(); ctx.moveTo(sx(g), sy(minY)); ctx.lineTo(sx(g), sy(maxY)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(sx(minX), sy(g)); ctx.lineTo(sx(maxX), sy(g)); ctx.stroke();
  }
  // 圈
  const cx = sx(0), cy = sy(0);
  const wR = ux(R.warning), dR = uy(R.defend);
  ctx.setLineDash([6, 5]); ctx.strokeStyle = '#5aa9e6'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(cx, cy, wR, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]); ctx.strokeStyle = '#e0a03a'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(cx, cy, dR, 0, Math.PI * 2); ctx.stroke();
  // 目标线
  const pos = {};
  f.u.forEach((row, k) => { const m = units[k]; if (row[0] !== null) pos[m.id] = {x: row[0], y: row[1]}; });
  f.u.forEach((row, k) => {
    const m = units[k];
    if (row[0] === null || row[3] === null || !pos[row[3]]) return;
    const p = pos[row[3]];
    ctx.strokeStyle = m.team === 'FRIENDLY' ? 'rgba(76,139,245,0.35)' : 'rgba(229,83,75,0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(sx(row[0]), sy(row[1])); ctx.lineTo(sx(p.x), sy(p.y)); ctx.stroke();
  });
  // 单位
  f.u.forEach((row, k) => {
    const m = units[k];
    if (row[0] === null) return;
    const x = sx(row[0]), y = sy(row[1]);
    const col = m.team === 'FRIENDLY' ? '#4c8bf5' : '#e5534b';
    ctx.beginPath(); ctx.arc(x, y, 9, 0, Math.PI * 2);
    ctx.fillStyle = col; ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2; ctx.stroke();
    // 血条
    const hpRatio = Math.max(0, Math.min(1, row[2] / (m.max_hp || 120)));
    ctx.fillStyle = 'rgba(255,255,255,0.15)'; ctx.fillRect(x - 12, y - 17, 24, 4);
    ctx.fillStyle = col; ctx.fillRect(x - 12, y - 17, 24 * hpRatio, 4);
    // 标签
    ctx.fillStyle = '#e6e9ef'; ctx.font = '11px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('#' + m.id % 100000 + ' ' + m.type, x, y + 24);
  });
  // 事件
  if (f.ev && f.ev.length) {
    ctx.fillStyle = '#e0a03a'; ctx.font = '13px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText(f.ev.join(' · '), pad, pad - 16);
  }
  document.getElementById('slider').value = i;
  document.getElementById('time').textContent = 't=' + f.t.toFixed(1) + 's  (' + (i + 1) + '/' + frames.length + ')';
  const logEl = document.getElementById('log');
  if (f.ev && f.ev.length) {
    const line = 't=' + f.t.toFixed(1) + 's ' + f.ev.join(' / ');
    if (!logEl.textContent.endsWith(line)) logEl.textContent += (logEl.textContent ? '\\n' : '') + line;
    logEl.scrollTop = logEl.scrollHeight;
  }
}
let playing = false, idx = 0, speed = 1;
const speeds = [1, 2, 4];
const timer = () => { if (playing) { idx = (idx + 1) % frames.length; drawFrame(idx); setTimeout(timer, 100 / speed); } };
document.getElementById('play').onclick = () => {
  playing = !playing;
  document.getElementById('play').textContent = playing ? '⏸ 暂停' : '▶ 播放';
  if (playing) timer();
};
document.getElementById('slider').max = frames.length - 1;
document.getElementById('slider').oninput = e => { idx = +e.target.value; drawFrame(idx); };
document.getElementById('prev').onclick = () => { idx = Math.max(0, idx - 1); drawFrame(idx); };
document.getElementById('next').onclick = () => { idx = Math.min(frames.length - 1, idx + 1); drawFrame(idx); };
document.getElementById('speedBtn').onclick = () => {
  speed = speeds[(speeds.indexOf(speed) + 1) % speeds.length];
  document.getElementById('speed').textContent = speed + '×';
};
drawFrame(0);
</script>
</body>
</html>
"""


def render_replay_html(data) -> str:
    """把 record_episode 的结果渲染成单文件 HTML 文本。"""
    payload = {}
    payload.update(data["meta"])
    payload["decisions_log"] = data["decisions"]
    return HTML_TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="生成 AWACS 对局回放 HTML")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/warning_real_500k.yaml"))
    ap.add_argument("--model", default=os.path.join(ROOT, "runs/warning_real_2m/model.pt"),
                    help="策略权重路径；传空字符串则用随机策略基线")
    ap.add_argument("--scenario", default="mirror_mixed")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/replay_mirror_mixed_1000.html"))
    args = ap.parse_args()
    config_path = args.config if os.path.isabs(args.config) else os.path.join(ROOT, args.config)
    cfg = load_config(config_path)
    if args.model:
        model_path = args.model if os.path.isabs(args.model) else os.path.join(ROOT, args.model)
        policy = Policy(cfg)
        policy.load(model_path)
    else:
        from evaluation.benchmark import RandomPolicy
        policy = RandomPolicy()
    data = record_episode(cfg, policy, args.scenario, args.seed)
    html = render_replay_html(data)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(json.dumps(data["meta"]["result"], ensure_ascii=False))
    print("saved:", out_path)


if __name__ == "__main__":
    main()
