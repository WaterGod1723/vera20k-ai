# AWACS 预警指挥 AI 训练模拟环境

轻量级、与红警 20K 解耦的二维战场模拟器：AI 只输出「哪个己方单位攻击哪个敌方单位」的目标分配命令，移动、射程、冷却、伤害、死亡全部由模拟器执行。策略用 PPO 训练（自定义实现，支持多攻击者 × 多目标 + 合法动作掩码）。

## 快速开始

```bash
cd awacs-training
pip install -r requirements.txt      # numpy / torch / gymnasium / matplotlib（PyYAML 可选）

# 单元测试
python3 -m unittest discover -s tests -v

# 训练（默认 Transformer 策略；可选 --device cuda / mps / auto）
python3 train.py --config configs/default.yaml --steps 150000 --out runs/transformer_150k
python3 train.py --steps 150000 --device cuda --out runs/transformer_cuda

# 评估（训练后的策略 vs 随机基线）
python3 evaluate.py --model runs/transformer_150k/model.pt --episodes 5 --out runs/transformer_150k/eval.json \
    --visualize runs/transformer_150k/battlefield.png
python3 evaluate.py --episodes 5            # 不传 --model 即随机基线

# Web 对局回放（单文件 HTML，可播放/拖时间轴；--model 传空字符串用随机策略）
python3 evaluation/make_replay.py --config configs/warning_real_500k.yaml \
    --model runs/warning_real_2m/model.pt --scenario mirror_mixed --seed 1000 \
    --out runs/replay_mirror_mixed_1000.html
```

训练产物在 `--out` 目录：`model.pt`、`metrics.jsonl`（每次迭代的 return/胜率/损失）、`summary.json`、`config.yaml` 快照。从已有权重继续训练用 `--init-model runs/xxx/model.pt`（只加载网络参数，优化器状态与步数不恢复，学习率按本次步数重新退火）。

### 攻击方策略训练与评估

`training.controlled_team: ENEMY` 时策略控制敌方（攻击方），敌方同样通过「单位→目标」动作分配目标；`training.opponent_model` 指定的权重作为冻结的防守方对手，每步由环境提供己方视角观察。观察按行动方视角生成（own 槽位用完整特征、对手槽位用简版特征），奖励也按行动方视角取反，脚本攻击方用 `--scripted-attacker` 评估。

```bash
# 训练攻击方（默认从 configs/attacker_real_500k.yaml 的 init_model 热启动，对手为 warning_real_3m 防守权重）
python3 train.py --config configs/attacker_real_500k.yaml --out runs/warning_attacker_500k

# 评估攻击方：胜率 = 击毁中心保护对象；同时统计防守胜率/超时/突破事件/保护对象剩余血量/击杀损失
python3 evaluation/evaluate_attacker.py --config configs/attacker_real_500k.yaml \
    --model runs/warning_attacker_500k/model.pt --episodes 50 --out runs/warning_attacker_500k/eval.json

# 脚本攻击方基线（旧的目标分配规则 + 新的边打边进移动规则）
python3 evaluation/evaluate_attacker.py --config configs/attacker_real_500k.yaml \
    --scripted-attacker --policy runs/warning_real_3m/model.pt --episodes 50
```

移动规则：`fire_on_move: true` 的己方单位在射程内且防御圈外时边打边退回防御圈；`fire_on_move: true` 的敌方单位在射程内且防御圈外时边打边向中心推进，不再进入射程后就地站桩。

### 防守方对抗训练与评估

防守方默认由脚本控制敌方；配置 `training.opponent_policy: true` 时改由 `training.opponent_model` 指定的冻结攻击策略控制敌方（与攻击方训练相同的双边视角机制）。训练配置 `configs/defender_real_500k.yaml` 从 3M 防守权重热启动，对阵 `runs/warning_attacker_500k/model.pt`。

```bash
# 训练防守方
python3 train.py --config configs/defender_real_500k.yaml --out runs/warning_defender_500k

# 评估防守方对阵冻结攻击策略：att_win/def_win 均按攻击方/防守方统计
python3 evaluation/evaluate_attacker.py --config configs/defender_real_500k.yaml \
    --policy-team FRIENDLY --model runs/warning_defender_500k/model.pt \
    --opponent runs/warning_attacker_500k/model.pt --episodes 50 \
    --out runs/warning_defender_500k/eval.json
```

方向动作对敌我双方一致：`configs/defender_direction_500k.yaml` 为防守方启用与攻击方相同的 8 方向移动动作与前方阻挡，对手为冻结的方向动作攻击策略 `runs/warning_attacker_direction_500k/model.pt`。冻结的旧权重没有方向动作头时自动屏蔽方向列，新训练策略允许方向动作。

```bash
# 训练带方向动作的防守方
python3 train.py --config configs/defender_direction_500k.yaml --out runs/warning_defender_direction_500k

# 评估带方向动作的防守方对阵方向动作攻击策略
python3 evaluation/evaluate_attacker.py --config configs/defender_direction_500k.yaml \
    --policy-team FRIENDLY --model runs/warning_defender_direction_500k/model.pt \
    --opponent runs/warning_attacker_direction_500k/model.pt --episodes 50 \
    --out runs/warning_defender_direction_500k/eval.json
```

### 中心保护对象与胜负规则

每个场景在指挥中心生成一个友方固定建筑保护对象（`command_area.protected_target_type: protected_target`，类型定义见 `unit_types.protected_target`，血量 `command_area.defend_target_hp`，默认 100）：

- 保护对象是 `STRUCTURE`：不能移动/开火、不可被己方指挥，不占己方动作槽位；可作为攻击方的合法攻击目标（攻击方对手槽位中带“建筑”标记），其血量写入全局观察第 4 维。
- **攻击方胜利**：击毁保护对象（`terminal_reason=lose`，防守方按 `reward.defend_fail` 扣分）；仅击杀防守机动单位不算胜利。
- **防守方胜利**：全歼攻击方（`terminal_reason=win`，`reward.win_bonus`），或超时（`terminal_reason=timeout`；`command_area.timeout_defender_win: true` 时同样按防守胜利计奖励与胜负）。
- **不再通过突破判负**：敌方进入防御圈只产生 `enemy_breakthrough` 事件并用于统计，不再终止对局或逐 tick 扣分（`command_area.breakthrough_ends_episode: false`）。
- 脚本攻击方优先攻击机动防守单位，全部机动单位被消灭后才攻击保护对象；策略攻击方可直接选择保护对象为目标。

新规则训练配置（保留旧 `runs/` 产物，从上一版权重热启动）：

```bash
# 新规则攻击方：对阵冻结的方向动作防守策略
python3 train.py --config configs/attacker_objective_500k.yaml --out runs/warning_attacker_objective_500k
python3 evaluation/evaluate_attacker.py --config configs/attacker_objective_500k.yaml \
    --model runs/warning_attacker_objective_500k/model.pt \
    --opponent runs/warning_defender_direction_500k/model.pt --episodes 50 \
    --out runs/warning_attacker_objective_500k/eval.json

# 新规则防守方：对阵冻结的新规则攻击策略
python3 train.py --config configs/defender_objective_500k.yaml --out runs/warning_defender_objective_500k
python3 evaluation/evaluate_attacker.py --config configs/defender_objective_500k.yaml \
    --policy-team FRIENDLY --model runs/warning_defender_objective_500k/model.pt \
    --opponent runs/warning_attacker_objective_500k/model.pt --episodes 50 \
    --out runs/warning_defender_objective_500k/eval.json
```

评估列：`att_win` 攻击方击毁保护对象；`def_win` 防守方全歼攻击方或超时；`att_wipe` 攻击方全灭；`timeout` 超时；`breakthr` 对局中出现过敌方进入防御圈；`prot_hp` 保护对象平均剩余血量；`kills/lost` 为防守方/攻击方单位的平均损失。

### 攻击方奖励塑形（v2）与防守方奖励塑形（v2/v3）

攻击方 v1（`warning_attacker_objective_500k`）与防守方 v1 都存在大量选择方向移动动作（会清空攻击目标）的问题。在基础配置上增加两项可配置奖励（默认 0，不影响旧行为）：

- `reward.damage_dealt`：己方视野内对敌方造成的每点有效伤害奖励（溢出伤害不计），鼓励持续射击和集火。
- `reward.direction_command`：每次成功设置方向移动命令的奖励（负值为成本），抑制用方向动作替代目标分配。

```bash
# 攻击方 v2（1M 步）：伤害塑形 + 方向命令成本，对阵防守方 v2
python3 train.py --config configs/attacker_shaped_1m.yaml --out runs/warning_attacker_shaped_1m
python3 evaluation/evaluate_attacker.py --config configs/attacker_shaped_1m.yaml \
    --model runs/warning_attacker_shaped_1m/model.pt \
    --opponent runs/warning_defender_shaped_1m/model.pt --episodes 50 \
    --out runs/warning_attacker_shaped_1m/eval.json

# 防守方 v2（1M 步）：伤害塑形 + 方向命令成本，对阵攻击方 v1
python3 train.py --config configs/defender_shaped_1m.yaml --out runs/warning_defender_shaped_1m
python3 evaluation/evaluate_attacker.py --config configs/defender_shaped_1m.yaml \
    --policy-team FRIENDLY --model runs/warning_defender_shaped_1m/model.pt \
    --opponent runs/warning_attacker_objective_500k/model.pt --episodes 50 \
    --out runs/warning_defender_shaped_1m/eval.json

# 防守方 v3（1M 步）：对阵攻击方 v2
python3 train.py --config configs/defender_shaped_v3_1m.yaml --out runs/warning_defender_shaped_v3_1m
python3 evaluation/evaluate_attacker.py --config configs/defender_shaped_v3_1m.yaml \
    --policy-team FRIENDLY --model runs/warning_defender_shaped_v3_1m/model.pt \
    --opponent runs/warning_attacker_shaped_1m/model.pt --episodes 50 \
    --out runs/warning_defender_shaped_v3_1m/eval.json
```

已训练结果：攻击方 v2 对防守方 v2 500 局攻击方胜率 **0.792**；防守方 v2 对攻击方 v1 500 局防守胜率 **0.676**；防守方 v3 对攻击方 v2 500 局防守胜率 **0.510**（攻击方 0.490）。

评估时如需关闭方向动作对比，可在 `Policy.act_tensors(..., allow_directions=False)` 中屏蔽方向列（已加载旧/新权重均支持）。

### 20 单位上限微调（v3 攻击方 / v4 防守方）

transformer 策略权重与槽位数无关，扩上限时无需从头训练；20 个机动单位 + 1 个中心保护对象需要 21 个槽位（torch 向量化环境把保护对象放在己方原始槽内，双侧策略要求 F==E），因此训练配置 `max_friendly_slots/max_enemy_slots` 为 21，场景实际生成 20 对 20。配置对全部预设和 `random` 都按 20 单位展开（预设截断/轮转，random 重新随机兵种）。

```bash
# 攻击方 v3（20 单位，300k 步，约 7.4 分钟）：从攻击方 v2 热启动，对阵冻结的防守方 v3
python3 train.py --config configs/attacker_shaped20_300k.yaml
python3 evaluation/evaluate_attacker.py --config configs/attacker_shaped20_300k.yaml \
    --model runs/warning_attacker_shaped20_300k/model.pt \
    --opponent runs/warning_defender_shaped_v3_1m/model.pt --episodes 50 \
    --out runs/warning_attacker_shaped20_300k/eval.json

# 防守方 v4（20 单位，300k 步，约 6.8 分钟）：从防守方 v3 热启动，对阵攻击方 v3
python3 train.py --config configs/defender_shaped20_300k.yaml
python3 evaluation/evaluate_attacker.py --config configs/defender_shaped20_300k.yaml \
    --policy-team FRIENDLY --model runs/warning_defender_shaped20_300k/model.pt \
    --opponent runs/warning_attacker_shaped20_300k/model.pt --episodes 50 \
    --out runs/warning_defender_shaped20_300k/eval.json
```

500 局评估结果（每场景 50 局）：攻击方 v3 对防守方 v3 攻击方胜率 **0.902**；防守方 v4 对攻击方 v3 防守胜率 **0.046**（攻击方 0.954）。对比微调前攻击方 v2 在 20 单位下对防守方 v3 的 200 局胜率 **0.905**，攻方微调没有带来胜率提升；防守方 v4 相比防守方 v3 的约 0.095 胜率反而下降。20 单位下中心保护对象仍为固定 100 HP，被 20 个攻击单位集火后很快被击毁，当前规则下攻方明显优势，防守方微调未能扭转；后续需要先调整规则平衡（如按单位数缩放 `command_area.defend_target_hp`）再训练防守方。

### 预警圈塑形与次级保护目标

20 单位配置（含 `configs/web_rules_20.yaml`）启用以下可配置项，旧配置不配置时默认值为 0、不改变既有行为：

- `reward.enemy_expelled`：存活攻击方从预警圈内移动到圈外，防守方获得奖励（攻击方视角对称扣分）。
- `reward.defender_outside_defend`：防守方机动单位离开防御圈（朝预警圈方向）时，按“单位·秒”惩罚；攻击方视角对称得分。
- `reward.attacker_in_warning`：攻击方单位滞留在预警圈内时，按“单位·秒”奖励（防守方视角对称扣分）。
- `reward.protected_target_lost`：次级被保护固定目标被击毁时防守方的额外惩罚，攻击方获得对称正奖励（负值配置，攻击方取相反数）。

次级保护目标由 `command_area.secondary_target_type: secondary_target`、`secondary_target_count_range: [1, 5]` 与 `secondary_target_radius_range: [8, 22]` 控制，每局在预警圈内随机生成 1~5 个 `STRUCTURE` 目标，不进入双方机动单位槽、不影响胜负判定（只有中心 `protected_target` 被毁才判防守失败或全歼攻击方才判防守胜）。20 机动单位 + 1 中心保护对象 + 最多 5 个次级目标需要 26 个原始槽位，因此 20 单位训练/Web 规则配置的 `max_*_slots` 为 26；Web 对外单位上限仍为 20（`replay_web` 扣掉保护对象占用的槽位）。

CPU 与 torch 向量化环境均实现同一套事件与奖励，新增 `tests/test_warning_rewards.py` 覆盖奖励计算、随机目标生成、胜负独立性与双向后端一致性。

### 20 单位平衡调整与攻击方 v4（中心目标 1000 HP）

20 单位、中心保护目标 100 HP 时，20 个攻击单位集火可在约半秒内摧毁目标，防守方明显劣势。保持现有防守方 v4 与攻击方 v3，确定性评估 100 局（每场景 10 局、seed-base 1000）防守胜率随 `command_area.defend_target_hp` 变化为：100 HP 约 0.06、600 HP 约 0.58、800 HP 约 0.70、1000 HP 约 0.84。因此 `configs/web_rules_20.yaml` 与后续 20 单位训练配置采用 `defend_target_hp: 1000.0`；历史配置保持原值以便复现。

攻击方 v4（`configs/attacker_shaped20_v4_500k.yaml`）：从攻击方 v3 权重热启动，对阵冻结的防守方 v4（`warning_defender_shaped20_300k`），1000 HP 规则，491,520 步（约 42 分钟），确定性对手；奖励改为胜负 ±100 主导、击杀/伤害/区域塑形降低，`rollout_steps: 64` 覆盖完整对局。

```bash
python3 train.py --config configs/attacker_shaped20_v4_500k.yaml
python3 evaluation/evaluate_attacker.py --config configs/attacker_shaped20_v4_500k.yaml \
    --policy-team ENEMY --model runs/warning_attacker_shaped20_v4_500k/model.pt \
    --opponent runs/warning_defender_shaped20_300k/model.pt --episodes 50 \
    --out runs/warning_attacker_shaped20_v4_500k/eval.json
```

500 局评估（每场景 50 局、seed-base 1000）：攻击方 v4 对防守方 v4 攻击方胜率 **0.186**（防守方 0.814）；基线攻击方 v3 同条件下攻击方胜率 **0.172**（防守方 0.828）。攻击方胜率小幅提升 1.4 个百分点，防守方仍保持约 81% 胜率；分场景看 `after_losses` 攻击方胜率 0.70、`artillery_priority` 0.42，`tank_vs_tank` 与 `mirror_tank`/`mirror_mixed` 为 0。结果文件：`runs/warning_attacker_shaped20_v4_500k/eval.json`、`eval_prev_v3.json`。

### 攻击方 v5：20 对 16 且“全歼防守方”也判攻击方胜

新规则项 `command_area.attacker_wins_on_defender_wipe: true`：当防守方全部机动单位被击毁时，立即判攻击方胜利（中心保护对象仍存活也成立；中心保护对象与次级保护目标不计入“防守方机动单位”）；默认未配置时保持旧规则。

`configs/web_rules_20.yaml` 与攻击方 v5 训练配置采用默认攻击方 20 个机动单位、防守方 16 个机动单位（`scenario.enemy_count: 20`、`scenario.friendly_count: 16`），中心目标仍为 1000 HP。攻击方 v5（`configs/attacker_shaped20_v5_500k.yaml`）：从攻击方 v4 热启动，对阵冻结的防守方 v4，492k 步（约 23 分钟），胜负塑形同 v4。

```bash
python3 train.py --config configs/attacker_shaped20_v5_500k.yaml
python3 evaluation/evaluate_attacker.py --config configs/attacker_shaped20_v5_500k.yaml \
    --policy-team ENEMY --model runs/warning_attacker_shaped20_v5_500k/model.pt \
    --opponent runs/warning_defender_shaped20_300k/model.pt --episodes 50 \
    --out runs/warning_attacker_shaped20_v5_500k/eval.json
```

500 局评估（每场景 50 局、seed-base 1000）：攻击方 v5 对防守方 v4 胜率 **0.582**（防守方 0.418），基线攻击方 v4 在同一规则、同一对手下胜率 **0.334**（防守方 0.666）；攻击方 v5 的“全歼防守方机动单位”获胜占全部对局 **0.102**（基线 0.054），平均击毁防守方 **9.55** 个（基线 7.83），平均对局时长 83.6 秒（基线 96.0 秒）。攻击方胜率明显提升，全歼获胜场次约翻倍；但全歼仍只占攻击方胜局的约 17.5%，多数胜场仍靠击毁中心目标，说明“人数优势 + 全歼判胜”有效但尚未把全歼变成主导策略。训练末段 rollout 胜率仍在上升（0.41→0.45），继续训练可能进一步提升。

### 攻击方 v6：继续迭代达到约 75% 目标

`configs/attacker_shaped20_v6_500k.yaml` 从攻击方 v5 权重继续训练 491,520 步（约 15 分钟，CPU 向量化环境），规则和冻结对手防守方 v4 不变。500 局评估（每场景 50 局、seed-base 1000）：攻击方 v6 胜率 **0.842**（防守方 0.158），相比 v5 的 0.582 明显提升，已达到约 75% 的停止条件；全歼防守方机动单位获胜占全部对局 0.164（v5 0.102），平均对局时长 63.2 秒（v5 83.6 秒），平均击毁防守方 11.11 个（v5 9.55）。分场景中 `after_losses` 为 1.00、`mixed_aa_vs_air` 0.98、`friendly_advantage` 0.96、`multi_direction` 0.96，`tank_vs_tank` 与 `mirror_tank` 均为 0.58、`mirror_mixed` 0.78；攻击方训练末段 rollout 胜率 0.76。Web 默认对局中的攻击方切换为 `warning_attacker_shaped20_v6_500k`，随后以攻击方 v6 为对手训练防守方。

### 防守方 v6/v7：以攻击方 v6 为对手继续迭代

`configs/defender_shaped20_v6_500k.yaml` 从防守方 v4 权重热启动，20 攻 vs 16 防、1000 HP、全歼防守方机动单位判攻击方胜，冻结对手为攻击方 v6，训练 491,520 步；500 局评估防守方胜率 **0.142**（攻击方 0.858），低于防守方 v4 对同一攻击方的 0.158，训练末段 rollout 胜率仅 0.08。

`configs/defender_shaped20_v7_1m.yaml` 在防守方 v6 基础上继续训练 999,424 步（约 32 分钟），对手和规则不变。500 局评估防守方胜率 **0.292**（攻击方 0.708），相比 v6 的 0.142 明显提升；平均对局时长 63.6 秒，平均击毁攻击方 11.80 个（v6 8.87 个），超时率 0.250。分场景中 `mirror_mixed` 防守方胜率 0.74、`multi_direction` 0.72、`friendly_advantage` 0.54，`after_losses` 为 0.00、`tank_vs_tank`/`mirror_tank` 为 0.14。训练末段 rollout 胜率仍在上升（0.24→0.31），继续迭代仍有空间。Web 默认对局中的防守方切换为 `warning_defender_shaped20_v7_1m`。

当前观察状态仍不包含“谁正在被攻击/本步承受多少伤害”等显式历史特征；若要继续提升防守方对集火的响应，可优先在扩展输入层时加入这些特征或引入 RNN 记忆，再从 v7 权重继续微调。

### 攻击方固定单侧出生（让策略自己学包围）

`scenario.enemy_spawn_mode: fixed` 时，攻击方不再按 360° 随机方向出生，而是固定从 `enemy_spawn_angle_deg` 指定的方向、沿 `enemy_spawn_arc_deg` 弧线、在 `enemy_spawn_distance` 距离上出生；`multi_direction` 预设在该模式下也按单侧固定弧线生成，不再默认形成包围。包围、分兵和包抄由策略自行学习，`enemy_spawn_mode` 缺省仍为 `random` 以兼容历史配置。`configs/web_rules_20.yaml` 与攻击方 v7 固定出生配置已启用该模式；对应测试见 `tests/test_combat_obs.py::test_fixed_enemy_spawn_single_side`。

固定出生下，攻击方 v6 对防守方 v7 的 500 局攻击方胜率为 **0.580**（防守方 0.420），低于随机出生时的 0.708，说明单侧出生本身确实让防守方更容易守。随后 `configs/attacker_shaped20_v7_fixed_500k.yaml` 从 v6 热启动，在固定单侧出生下对防守方 v7 训练 491,520 步，500 局评估攻击方胜率提升到 **0.908**（防守方 0.092），训练末段 rollout 胜率 0.95；全歼防守方获胜占 0.096，平均对局 55.4 秒。即固定出生后模型仍能通过训练学会集中突破和机动，而不是依赖初始包围。Web 默认攻击方切换为 `warning_attacker_shaped20_v7_fixed_500k`。

### 模拟对局 Web 服务

用浏览器选择攻击方模型、防守方模型、场景与种子，直接模拟一局并播放（CPU 推理，确定性结果，同一输入可复现）：

```bash
python3 evaluation/replay_web.py --host 127.0.0.1 --port 8765
# 打开 http://127.0.0.1:8765/
```

默认规则配置为 `configs/web_rules_20.yaml`（中心保护对象 1000 HP / 防守方 16 单位、攻击方 20 单位 / 全歼防守方也判攻击方胜 / 超时判防守胜 / 突破不判负，单位上限 20，攻击方固定从东侧弧线出生），默认对局为 `warning_attacker_shaped20_v7_fixed_500k` vs `warning_defender_shaped20_v7_1m`，可用 `--rules-config` 指定其它配置；模型列表自动扫描 `runs/warning_*/model.pt`。页面展示中心保护对象、兵种、血条、目标线、方向箭头、预警/防御圈与事件日志，支持播放/暂停/步进/倍速；单位圆形以阵营色填充，外圈边框按兵种着色（`tank` 黄、`anti_air` 青、`infantry` 绿、`artillery` 紫、`aircraft` 橙）。

页面新增「防守方数量 / 攻击方数量」输入框：留空沿用场景默认编制，填写 `1~20` 会覆盖双方机动单位数量（固定预设按原兵种顺序截断或轮转重复，`random` 按新数量重新随机兵种），中心保护对象不计入数量。对应接口为 `GET /api/simulate?attacker=...&defender=...&scenario=...&seed=...&defender_count=4&attacker_count=6`；`/api/options` 返回 `max_units` 上限。

## 目录

```text
awacs-training/
├── environment/
│   ├── config.py        # 配置加载（PyYAML 可选，自带回退解析器）+ config_hash
│   ├── units.py         # 枚举、Unit 数据结构、兵种模板、威胁分
│   ├── battlefield.py   # 战场状态、命令应用、tick 推进与事件
│   ├── combat.py        # 距离/攻击资格/开火/同时伤害结算
│   ├── movement.py      # 直线移动模型（同时移动、边界裁剪）
│   ├── observation.py   # 固定槽位观察、mask、威胁排序截断
│   ├── action.py        # 目标分配合法性、动作掩码、解码、脚本敌人策略
│   ├── scenario.py      # 随机场景生成（固定预设 + random）
│   └── env.py           # Gymnasium 环境（决策步 = 推进到下次决策时刻）
├── ai/
│   ├── policy.py        # Entity Transformer 策略 + MLP 基线 + 掩码采样
│   ├── reward.py        # 可配置奖励函数
│   └── trainer.py       # PPO 训练器（GAE、clip、多 epoch、日志/保存）
├── scheduler/
│   └── decision_scheduler.py  # 周期/事件/战略决策与事件合并
├── evaluation/
│   ├── benchmark.py     # 固定种子评估指标、随机基线
│   ├── visualize.py     # 二维战场快照 PNG
│   ├── make_replay.py    # 对局回放数据 + 单文件 Web 可视化
│   ├── evaluate_attacker.py  # 策略对抗评估（攻击方/防守方任一方为策略）
│   ├── replay_web.py    # 模拟对局 Web 服务（浏览器选模型/场景/种子）
│   ├── advantage_test.py # 目标区域口径的攻防优势对照
│   └── perf_baseline.py / perf_vectorized.py  # 性能基准
├── adapters/
│   └── vera20k.py       # GameAdapter 接口 + 模拟适配器 + 真实接入占位
├── configs/default.yaml
├── configs/torch_fast.yaml        # torch 向量化 150k 快速验证（原口径 D5）
├── configs/warning_d7.yaml        # 预警圈口径 W24/D7，防御单位在防御圈内
├── configs/warning_d7_500k.yaml   # 同上，500k 步
├── configs/warning_real_500k.yaml # 预警圈 + 移动射击/回防等更真实机动规则，500k 步
├── configs/warning_direction_500k.yaml # 同上，启用 8 方向移动动作与前方阻挡
├── configs/defender_direction_500k.yaml # 防守方启用 8 方向移动动作，对阵方向动作攻击策略
├── configs/attacker_objective_500k.yaml # 新规则（中心保护对象/超时判防守胜/突破不判负）攻击方
├── configs/defender_objective_500k.yaml # 新规则防守方
├── configs/defender_shaped_1m.yaml # 新规则防守方 v2：伤害塑形 + 方向命令成本
├── configs/attacker_shaped_1m.yaml # 新规则攻击方 v2：伤害塑形 + 方向命令成本
├── configs/defender_shaped_v3_1m.yaml # 新规则防守方 v3：对阵攻击方 v2
├── configs/attacker_shaped20_300k.yaml # 20 单位微调攻击方 v3（槽位 26，20 机动 + 中心/次级保护对象）
├── configs/attacker_shaped20_v4_500k.yaml # 1000 HP 规则攻击方 v4（20 对 20，500k 步）
├── configs/attacker_shaped20_v5_500k.yaml # 20 对 16 + 全歼防守方判胜的攻击方 v5（对防守方 v4）
├── configs/defender_shaped20_300k.yaml # 20 单位微调防守方
├── configs/web_rules_20.yaml # Web 规则配置：20 单位上限
├── tests/
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

## 设计要点

- **观察空间**（`environment/observation.py`）：固定槽位 `max_friendly=12`、`max_enemy=12`。己方按 `id` 升序不截断（场景超限报错）；敌方按 `(威胁分降序, id 升序)` 截取前 12 个后按 `id` 排序入槽；被截断敌人不可分配。己方特征 12 维 + 5 兵种 one-hot，敌方特征 9 维 + 5 兵种 one-hot，全局特征 8 维（时间、区域/防区半径、数量比、高威胁存在、区域限制开关等）。
- **动作空间**：默认 `MultiDiscrete([max_enemy+1] * max_friendly)`，每个己方槽位选 `0=不分配` 或敌方槽位编号；解码器按当前步槽位映射转换成 `(attacker_id, target_id)`。配置 `action.move_directions_deg` 后每个单位还可选择方向移动动作，列 `max_enemy+1..max_enemy+D`（角度 0=+x 逆时针），列数变为 `max_enemy+1+D`；目标与方向命令互斥，选方向会清除攻击目标。方向移动优先于自动移动（追击、边打边撤/推进、回防等），每 tick 沿方向直线前进；若前方走廊（前向距离 `action.direction_block_distance`、横向半宽 `action.direction_block_half_width`）内存在任意存活单位（敌我均算，不含自身）则本 tick 停止前进，清除后自动恢复。切换冷却、同阵营/已死亡/攻击域不符/区域外/被截断目标都会被掩码屏蔽；环境再次校验并拒绝非法命令（计惩罚）。
- **移动与射击**：开火本身不占用移动时间（每 tick 冷却→目标校验→移动→开火，冷却只限制开火频率）。兵种模板可选 `fire_on_move: true/false`：为 true 的单位（tank/anti_air/infantry/aircraft）可在移动中开火；为 false（artillery）的单位本 tick 移动过则停火，须停稳后射击。`fire_on_move` 的防守单位在射程内且位于防御圈外时会边打边退回防御圈；`simulation.friendly_return_to_defend: true` 时，无目标的己方单位回防至防御圈内待命。
- **预警圈 / 防御圈**：`command_area.warning_radius` 是探测与目标可分配边界，`command_area.defend_radius` 是突破判负红线；约束 `warning_radius > defend_radius`，显式配置时还会校验「防御单位出生在防御圈内、敌人从预警圈外进入」。`warning_radius` 缺省时沿用 `command_area.radius`（旧行为不变）。示例见 `configs/warning_d7.yaml`（W24 / D7 / 己方 5~6.5 / 敌方 26~30）。
- **目标范围与攻防初始状态**：`command_area.target_zone` 支持 `inside`（只能打预警圈内的敌人，默认）、`buffer`（预警圈 + `target_buffer` 缓冲）、`all`（全图可打）。用 `python3 evaluation/advantage_test.py` 在镜像场景（`mirror_tank` / `mirror_mixed`，双方兵力完全相同）下做初始攻防优势对照，结果见 `runs/advantage_test.json`：`inside` 口径下防守方胜率约 0.37（镜像坦克）、放开范围后约 0.63。
- **决策调度**：周期 2s、战略 10s、事件触发（新敌进入、高威胁出现、己方死亡、目标丢失等）带 0.5s 合并冷却；所有参数在配置里。模拟步长 0.1s，互不混淆。
- **敌方行为**：第一版脚本敌人（每 2s 重新选择最近的可攻击己方单位；无目标时自动向防守中心推进），对应 `docs/对抗训练架构.md` 的第 1 阶段；后续对手池/自博弈可在 env 上替换对手策略。
- **网络**：实体集合 Transformer（己方/敌方/全局 token 自注意力，2 层、d=96、4 头），每个己方槽位 query 与敌方槽位 key 做内积得到目标 logits（含 no-op 列），掩码后按槽位独立采样；启用方向动作时额外用 `direction_head` 从 query 生成方向 logits（旧权重缺少该头时加载会用初始化值补齐）。价值头对带 mask 的 token 均值池化。同目录保留 MLP 基线（`--policy mlp`）用于对照（MLP 启用方向动作后与旧权重不兼容）。
- **奖励**：击杀、高威胁击杀、有效伤害塑形（`damage_dealt`）、方向命令成本（`direction_command`）、己方/防守损失、突破（新规则仅统计不扣分）、无效命令、无谓切换、时间惩罚、胜负终局奖励，全部在 `reward` 配置段，默认除以 30 归一化。
- **场景**：9 个固定预设（坦克对坦克、防空混编对空、己方/敌方数量优势、多方向、火炮优先、损失后残余、镜像坦克、镜像混编）+ `random` 随机编制；种子固定即可复现。

## 向量化后端（PyTorch 张量模拟器）

```bash
# 默认仍是 cpu（Python 模拟器）；torch 后端用于并行环境提速
python3 train.py --config configs/torch_fast.yaml --backend torch --out runs/torch_150k
python3 evaluation/perf_vectorized.py --devices cpu mps --envs 64 128 256 512 1024
python3 evaluation/perf_baseline.py
python3 -m unittest discover -s tests -v   # 52 个测试，含向量化/CPU 正确性对照
```

- `training.sim_backend`：`cpu`（默认，`environment/env.py`）或 `torch`（`environment/torch_vec_env.py`，批量为 `(B,N)` 张量，padding/mask、自动 reset）。
- `training.torch.device`：`cpu | cuda | mps`；`dtype`：`float32 | float64`（CPU）+ `compile` / `amp` 开关。
- PPO 设备侧训练器：`ai/torch_trainer.py`（rollout buffer / GAE / minibatch 全在设备张量上）。
- 限制：向量化后端只支持周期/战略决策时刻（未实现事件触发决策，需精确对齐时关闭 `decision.trigger_events`），且只支持 MOBILE 单位。
- 性能基准与结论见 [docs/性能优化报告.md](docs/性能优化报告.md)：当前 M1 Pro 上推荐 `torch` 后端 + `device: cpu` + `num_envs: 512`；MPS 因小算子在本次任务中反而更慢。

## 设备选择（CPU / GPU）

`training.device` 支持 `cpu`、`cuda`、`mps`、`auto`，也可用 `train.py --device` 覆盖。

实测（当前 M2 Mac、PyTorch 2.8、batch=8）：
- 策略前向 CPU 约 2.4 ms/batch，MPS 约 5.7 ms/batch —— **小网络 + 小 batch 下 MPS/Kernel 启动与传输开销大于计算收益，反而更慢**。
- 训练主要耗时在 Python 模拟器（每步 0.1s tick × 单位遍历）和单步推理的固定开销，模型本身计算量很小；单局/迭代时间几乎由 CPU 侧决定。
- 因此默认 `device: cpu`。只有换成 CUDA 显卡、并把 `num_envs` / 模型规模显著调大（例如 `num_envs` 32~64、`d_model` 256、batch 更大的 PPO 更新）时，GPU 才可能带来收益；届时用 `--device cuda` 即可，无需改代码。

## 第一版不做

- 无战争迷雾（完整信息）、无弹道/碰撞/地形/寻路、无建筑与海军/导弹实体（数据结构已预留，见 `docs/模拟单位数据结构.md` §12）。
- 续训用 `--init-model`（只加载网络参数，不恢复优化器状态和步数）；策略对手模式用 `training.controlled_team` 指定策略控制阵营（ENEMY=攻击方，FRIENDLY=防守方），`training.opponent_model` 指定冻结对手权重；防守方对手策略需显式 `training.opponent_policy: true`。
- `adapters/vera20k.py` 的 `Vera20kAdapter` 仅为占位，未研究真实 SDK 前不实现。

## 相关文档

- [目标背景.md](../目标背景.md)
- [模拟单位数据结构说明](../docs/模拟单位数据结构.md)
- [对抗训练架构](../docs/对抗训练架构.md)
