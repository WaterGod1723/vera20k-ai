# AWACS 预警指挥 AI 训练模拟环境

轻量级、与红警 20K 解耦的二维战场模拟器：AI 只输出「哪个己方单位攻击哪个敌方单位」的目标分配命令，移动、射程、冷却、伤害、死亡全部由模拟器执行。策略用 PPO 训练（自定义实现，支持多攻击者 × 多目标 + 合法动作掩码）。

## 资产来源与仓库关系（重要）

本节记录模型、训练代码和游戏接入代码分别在哪里，避免时间久了找不到来源。

### 仓库分工

| 仓库 / 目录 | 远端 | 作用 |
|---|---|---|
| `vera20k-ai`（本仓库） | `git@github.com:WaterGod1723/vera20k-ai.git`，分支 `main` | 训练模拟器、PPO/Transformer 策略、评估、Web 回放，以及训练的 `runs/` 产物。核心资产已于提交 `3fb5253` 入库（动态价值、协调观察、联盟奖励代码 + 最终 v13/v15 模型）。 |
| `vera20k` 游戏仓库，分支 `feature/neural-defense` | `fork = git@github.com:WaterGod1723/vera20k.git`；`origin = https://github.com/YuriPlanet/vera20k.git` | RTS 游戏本体和神经网络防御推理适配。提交：`a2e5445dc2`（实验性 AWACS defender 神经指挥层）、`6a3bdae517`（修复待命/重复攻击卡死）、`3f7a2d7474`（停止跨图追击并战斗后撤回）。该分支基于上游 `969cb6e71f`。 |
| `vera20k` 游戏仓库，分支 `feature/awacs` | 同上 | AWACS 预警指挥直升机 mod 本身（`data/Mods/AWACS`、`tools/awacs`），提交 `1899f1e279`。不是独立仓库；安装到游戏目录 `VERA20k/Mods/AWACS` 后在 Mod 管理器勾选 `AWACS` 使用。 |

### 最终模型与游戏接入

- **最终防守方（游戏内实际使用的模型）**：
  - 训练产物：`awacs-training/runs/warning_defender_shaped20_v13_secondary15_500k/model.pt`
  - 训练配置：`configs/defender_shaped20_v13_secondary15_500k.yaml`（从 `warning_defender_shaped20_v12_dynamic_value_cont4_500k` 热启动，对手为 `warning_attacker_shaped20_v13_secondary15_500k`，新几何 20 单位规则，30 迭代 × 16384 = 491,520 步）
  - 游戏内嵌入文件：`vera20k` 仓库 `src/sim/vera_commander/neural_defense_weights.bin`
    - 由该 `model.pt` 的权重按 `src/sim/vera_commander/neural_defense.rs::Model::load` 的固定顺序展开为 276,105 个 little-endian `f32`（1,104,420 字节）；修改模型结构或字段顺序时必须同步更新加载器。
    - 同目录 `neural_defense_probe.bin` 是 PyTorch 参考前向的输入/隐藏状态/期望 logits 探针，测试 `matches_pytorch_reference_probe` 用它校验 Rust 推理与 PyTorch 一致（<1e-3）。
  - 适配层：`vera20k` 仓库 `src/sim/vera_commander/neural_defense.rs`。游戏实际规则和训练模拟器有差异：预警半径 24 格、防御圈 18 格、接管半径 40 格、追击保持上限 48 格、最多 26 个己方/敌方槽位、`Cost/300` 截断到 `[1,8]` 后乘以等级倍率（新兵 ×1/老兵 ×2/精英 ×3）作为 `value/10` 输入；训练模拟器对应的是 20 单位、`warning_radius=20`、`defend_radius=15`，因此游戏内是定性试验而非逐位复刻。
- **最终攻击方（模拟评估/Web 回放，并已接入游戏）**：
  - `awacs-training/runs/warning_attacker_shaped20_v15_cont1_league_reward_500k/model.pt`
  - 前序基础模型：`awacs-training/runs/warning_attacker_shaped20_v15_league_reward_1m/model.pt`
  - 配置：`configs/attacker_shaped20_v15_league_reward_1m.yaml`、`configs/attacker_shaped20_v15_cont1_league_reward_500k.yaml`；训练引入协调观察（schema v2，己方 19 维/敌方 17 维）、联盟/价值奖励和对手池（防守方 v13 + v12 cont4）。
  - 游戏内嵌入文件：`vera20k` 仓库 `src/sim/vera_commander/neural_attack_weights.bin`（276,393 个 little-endian `f32`，1,105,572 字节），由同一套加载顺序展开，但特征维度为 19/17（schema v2）；对应 Rust 推理与适配在 `src/sim/vera_commander/neural_attack.rs`，由 AWACS mod 的 `ATTACK_AWACS` 攻击指挥直升机承载，玩家选中直升机后点击地图即可指定攻击中心。
  - 同目录 `neural_attack_probe.bin` 是攻击模型的 PyTorch 前向参考探针，测试 `neural_attack::tests::matches_pytorch_reference_probe` 校验 Rust 推理与 PyTorch 一致（<1e-3）。
- **权重导出**：`evaluation/export_neural_weights.py --config <yaml> --model <model.pt> --out-weights <bin> --out-probe <probe>` 按 Rust 加载器的固定顺序展开权重并生成探针；对防守方 v13 加 `--expect-weights` 可验证导出与游戏内现有 `neural_defense_weights.bin` 逐字节一致。修改模型结构或字段顺序时必须同步更新加载器。
- **游戏内单位价值**：`value = clamp(Cost/300, 1, 8) × 等级倍率`（新兵 ×1、老兵 ×2、精英 ×3），再以 `value/10` 输入防守和攻击模型。
- **Web 回放默认对局**：`configs/web_rules_20.yaml`，默认 `warning_attacker_shaped20_v15_cont1_league_reward_500k` vs `warning_defender_shaped20_v13_secondary15_500k`；回放服务 `evaluation/replay_web.py`。
- **命名约定**：`shaped20` = 20 单位版观察/动作布局；`vN` = 主要迭代版本；`contN` = 从上一段权重续训；`runs/warning_*/` 下旧版本大多只是历史归档，中间版本目录可能只留在本机工作区，不应假定都提交过。核心最终资产以本 README 和 `runs/.../summary.json`、`eval_dynamic.json` 为准。
- **游戏部署**：游戏 exe 由 `feature/neural-defense` 分支 release 构建后复制到游戏目录 `ra2/vera20k.exe`；游戏侧详细行为与测试说明见 `vera20k` 仓库 `docs/en/neural-defense.md`。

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
- `reward.attacker_outside_warning`：攻击方单位滞留在预警圈外时，按“单位·秒”惩罚（防守方视角对称得分）；用于抑制攻击方在劣势局畏战、逃到地图边缘苟到超时的行为（旧配置默认 0）。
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

### 防守方 v8（固定出生）：以攻击方 v7 为对手继续迭代

`configs/defender_shaped20_v8_fixed_1m.yaml` 从防守方 v7 权重热启动，在固定单侧出生规则下以冻结的攻击方 v7 为对手继续训练 999,424 步（RTX 4050 / CUDA 约 12 分钟，1,414 samples/s）。500 局评估（每场景 50 局、seed-base 1000）防守方胜率 **0.214**（攻击方 0.786），相比防守方 v7 对同一攻击方的 0.092 明显提升；平均对局时长 63.3 秒，平均击毁攻击方 10.35 个，超时率 0.194，攻击方全歼防守方机动单位获胜占 0.120。分场景中 `mirror_mixed` 防守方胜率 0.78、`enemy_advantage` 0.46、`tank_vs_tank`/`mirror_tank` 0.32、`random` 0.12，`friendly_advantage`/`after_losses`/`multi_direction` 仅 0.02；训练末段 rollout 胜率仍在上行（0.19→0.20）。Web 默认防守方切换为 `warning_defender_shaped20_v8_fixed_1m`，随后以防守方 v8 为对手训练攻击方 v8。

### 攻击方 v8（固定出生）：以防守方 v8 为对手继续迭代

`configs/attacker_shaped20_v8_fixed_500k.yaml` 从攻击方 v7 热启动，对阵冻结的防守方 v8 训练 491,520 步（CUDA 约 6 分钟，1,388 samples/s），训练末段 rollout 胜率 1.00。500 局评估（每场景 50 局、seed-base 1000）攻击方胜率 **0.996**（防守方 0.004），平均对局 44.2 秒，全歼防守方机动单位获胜占全部对局 0.238；除 `tank_vs_tank`/`mirror_tank` 为 0.98（防守方靠超时赢 0.02）外其余 8 个场景攻击方全胜。Web 默认攻击方切换为 `warning_attacker_shaped20_v8_fixed_500k`，随后防守方 v9 引入 RNN 记忆模块对阵攻击方 v8。

### 攻击方 v9（固定出生）：修复劣势局逃到地图边缘拖延超时的问题

回放观察发现攻击方 v8 在劣势局会让部分单位逃到地图边界/预警圈外“苟着”拖到超时：防守方获胜的 200 局评估中，超时局末平均有 1.26 个攻击方单位位于预警圈外（74% 的超时局至少有 1 个圈外单位），因为躲藏可避免 `friendly_loss: -5.0` 的阵亡扣分，而超时判负与战败同为 -100。

为此新增奖励项 `reward.attacker_outside_warning`（存活攻击方滞留预警圈外按“单位·秒”惩罚，防守方视角对称得分），CPU/torch 模拟器与 `RewardCalculator` 同步实现，并在 `evaluate_attacker.py` 增加 `avg_attacker_outside`、`attacker_outside_ratio` 诊断指标。`configs/attacker_shaped20_v9_fixed_500k.yaml` 从攻击方 v8 热启动，对手换为防守方 v9 cont6（带 RNN），`attacker_outside_warning: 0.1`、`attacker_in_warning: 0.03`，训练 491,520 步（CUDA 约 6 分钟，1,395 samples/s），训练末段 rollout 胜率从 0.85 升至 0.96。

评估对比（对手防守方 v9 cont6，20 局/场景、共 200 局）：

| 指标 | 攻击方 v8 | 攻击方 v9 |
|---|---:|---:|
| 攻击方胜率（seed-base 1000 / 2000） | 0.635 / 0.680 | **0.825 / 0.830** |
| 防守方胜率（seed-base 1000 / 2000） | 0.365 / 0.320 | **0.175 / 0.170** |
| 超时率 | 0.210 | 0.135 |
| 平均击毁防守方 / 攻击方损失 | 12.04 / 13.74 | 14.14 / 11.21 |
| 全部局圈外占比 | 0.169 | 0.126 |
| 超时败局末圈外单位数 / 圈外占比 | 1.26 / 0.251 | **0.37 / 0.092** |
| 超时败局中至少 1 个单位在圈外的比例 | 0.74 | **0.22** |

v9 不仅大幅提升攻击方胜率（约 +0.15~0.19），也把“超时败局中逃到圈外”的现象压低了约七成，并更多通过全歼防守方机动单位取胜（`defender_wipe_win_rate` 0.285→0.430）。Web 默认攻击方切换为 `warning_attacker_shaped20_v9_fixed_500k`。

### 价值型奖励与随机兵力：攻击方 v10 / 防守方 v10

需求调整为“不以胜败为基准，以损毁敌方价值和己方代价为主要奖励；防守方防守时间奖励、攻击方攻击时间负向惩罚；中心保护对象为高价值目标；攻击方兵力从少于到多于防守方随机变化”。实现如下（旧配置不启用时保持原行为）：

- `unit_types.<type>.value`：单位价值。未配置时回退为 `threat`。v10 配置：tank=3、anti_air=2、infantry=1、artillery=5、aircraft=4、secondary_target=5、**protected_target=50**（高价值目标）。
- `reward.enemy_value` / `reward.own_loss_cost`：击毁敌方单位按其价值乘以 `enemy_value` 加分；己方单位损失按其价值乘以 `own_loss_cost` 扣分（按视角对称：攻击方击毁守方得正分、损失攻击方扣分；防守方同理）。
- `reward.defender_time_bonus`：防守方按防守时间每秒获得奖励；`reward.attacker_time_penalty`：攻击方按攻击时间每秒扣分。
- 终局胜负奖励（`win_bonus`、`lose_penalty`、`defend_fail`、`enemy_kill`、`friendly_loss` 等）在 v10 配置中全部设为 0，胜负结果只通过单位价值（含 50 价值的中心保护目标）与时间项体现；仅保留极小的 `damage_dealt: 0.005`、方向命令成本 `-0.2` 与 `attacker_outside_warning: 0.05` 作为辅助塑形。
- `scenario.friendly_count_range` / `scenario.enemy_count_range`：每局按种子随机抽取双方兵力数量（覆盖所有预设与 `random`）；v10 配置为防守方 10~16、攻击方 6~20，使攻击方可能少于、等于或远多于防守方。
- `evaluation/evaluate_attacker.py` 新增 `avg_policy_return`（按训练奖励计算的平均回报，用于衡量价值型目标完成度）与圈外诊断指标。

训练与评估（`configs/attacker_shaped20_v10_value_random_500k.yaml`、`configs/defender_shaped20_v10_value_random_500k.yaml`，各 491,520 步）：

| 模型/对手 | 规则胜率（攻击方/防守方） | 平均回报（新奖励） | 平均时长 | 超时率 | 攻方圈外占比 |
|---|---:|---:|---:|---:|---:|
| 攻击方 v9（随机兵力配置评估，对 cont6） | 0.438 / 0.562 | -3.118 | 86.4s | 0.500 | 0.298 |
| **攻击方 v10**（对 cont6） | 0.442 / 0.558 | **-0.105** | 53.3s | 0.090 | 0.156 |
| 防守方 cont6（对攻击方 v10） | 0.558 / 0.442 | -1.274 | 53.3s | 0.090 | 0.156 |
| **防守方 v10**（对攻击方 v10） | 0.556 / 0.444 | **-0.963** | 55.3s | 0.140 | 0.164 |

（上述对比均为随机兵力、500 局、seed-base 4000。攻击方 v10 在新奖励目标上大幅优于 v9：回报 -3.118→-0.105、时长 86s→53s、超时率 0.50→0.09；规则胜率基本持平，符合“奖励不再以胜负为基准”。防守方 v10 规则胜率与 cont6 持平、新奖励回报有所改善。）

固定兵力模式对比（每模式 100 局、seed-base 6000，防守方胜率 / 攻击方胜率）：

| 攻击方 vs 防守方数量 | v9 vs cont6 旧组合 | v10 新组合 |
|---|---:|---:|
| 8 vs 14（攻方少于守方） | 0.07 / 0.93 | 0.08 / 0.92 |
| 10 vs 16（攻方少于守方） | 0.10 / 0.90 | 0.10 / 0.90 |
| 12 vs 12（均势） | 0.43 / 0.57 | 0.48 / 0.52 |
| 16 vs 16（均势） | 0.48 / 0.52 | 0.43 / 0.57 |
| 20 vs 16（攻方多于守方） | 0.75 / 0.25 | **0.91 / 0.09** |
| 20 vs 12（攻方远多于守方） | 0.74 / 0.26 | **0.98 / 0.02** |

随机兵力训练使 v10 在攻击方数量较多时优势明显扩大，同时保留了兵力劣势时的合理劣势；模型可通过 Web 下拉框选择，Web 默认对局仍保留规则胜率更均衡的 `warning_attacker_shaped20_v9_fixed_500k` vs `warning_defender_shaped20_v9_fixed_cont6_1m`。

### 大战场与更长超时：防守方 v11（以少胜多验证）

为给模型更多操作与反应时间，新增 `configs/defender_shaped20_v11_bigmap_500k.yaml` 与续训 `configs/defender_shaped20_v11_bigmap_cont1_500k.yaml`：战场从 [-30,30]² 扩大到 **[-45,45]²**（`pos_scale: 45`），超时从 120s 延长到 **180s**，攻击方固定出生距离从 28 改为 **36**（预警圈仍为 24，进场距离增加约 12），其余沿用 v10 的价值型奖励、随机兵力（守 10~16、攻 6~20）与 RNN 记忆；从防守方 v10 热启动，对手为冻结的攻击方 v10，共训练 1M 步（两段各 491,520 步，约 11 分钟/段）。训练 rollout 回报从 -1.40 提升到约 -0.86 后进入波动平台（第二段 -0.99→-0.86，无明显继续提升）。

大战场规则下固定兵力对比（每组合 100 局，seed-base 7000；防守方 v10 基线 / v11 首段 / v11 续训一段；防守方胜率即攻击方胜率的反向）：

| 攻击 vs 防守数量 | 防守方胜率 v10 基线 | v11 首段 | v11 续训一段 |
|---|---:|---:|---:|
| 20 vs 12（守方少 8 个） | 0.07 | 0.06 | 0.02 |
| 20 vs 16（守方少 4 个） | 0.19 | 0.16 | 0.17 |
| 16 vs 12（守方少 4 个） | 0.18 | 0.11 | 0.17 |
| 12 vs 12（均势） | 0.62 | 0.59 | 0.62 |
| 12 vs 8（守方少 4 个） | 0.04 | 0.04 | 0.02 |
| 8 vs 14（守方多 6 个） | 0.92 | 0.91 | 0.89 |

随机兵力条件统计（大战场规则、500 局、seed-base 4000，对攻击方 v10）：

| 兵力条件 | 局数 | v10 基线防守胜率 | v11 cont1 防守胜率 | v11 cont1 平均回报 |
|---|---:|---:|---:|---:|
| 攻方多于守方（守方以少打多） | 200 | 0.225 | 0.220 | -1.480（v10 -2.601） |
| 攻守相等 | 30 | 0.600 | 0.533 | -0.758（v10 -0.874） |
| 守方多于攻方 | 270 | 0.870 | 0.896 | 2.103（v10 1.453） |
| 攻方 ≥ 守方 +4 | 90 | 0.044 | 0.011 | -1.907（v10 -3.303） |
| 攻方 ≥ 守方 +8 | 20 | 0.050 | 0.000 | -2.400（v10 -3.627） |

结论：**经过大战场 + 180s 超时下的 1M 步训练，“以少胜多”并没有大量出现**；防守方胜场仍主要来自兵力相当或占优时全歼攻击方/拖到超时，攻方明显多于守方时防守胜率仍接近 0~2%。训练确实显著改善了防守方在新奖励目标下的回报（损失更少、击杀价值更高），但规则胜率（防守成功）在兵力劣势下没有结构性突破；原因是中心保护目标固定 1000 HP 且价值 50，少数防守单位难以在 18~34 个攻击单位集火下同时保护单位、拦截与拖满 180s。若希望以少胜多大量出现，需要进一步调整规则/奖励结构（例如提高中心目标 HP 或降低攻击方集火效率、增强时间奖励权重、并让攻击方也在大战场规则下重新训练作为自洽对手）。相关模型可通过 Web 下拉框选择（需重启服务发现新模型），默认对局保持不变。

### 防守方 RNN 记忆模块（v9）

配置 `model.transformer.rnn.enabled: true` 与 `rnn.team: FRIENDLY` 后，指定阵营（防守方）的实体 Transformer 在池化表示上增加 GRU 记忆单元（隐藏维度 = `d_model`），记忆向量经 `mem_proj` 注入每个查询/键 token 与价值头；对手（攻击方）保持原非 RNN 结构。训练时按回合重置隐藏状态（环境 done 时清零），PPO 更新按整条 rollout 序列做截断 BPTT（`minibatch_size` 表示转移数，序列条数 = `minibatch_size // rollout_steps`）；评估/Web 回放逐步携带隐藏状态并在回合结束时重置。权重加载兼容旧非 RNN 权重（缺记忆参数时按初始化值补充），也支持在未声明 RNN 的配置中加载含记忆权重的检查点自动启用 RNN。对应测试见 `tests/test_rnn_memory.py`。`configs/defender_shaped20_v9_fixed_1m.yaml` 从防守方 v8 热启动，对阵攻击方 v8 训练 1M 步（CUDA 约 22 分钟，752 samples/s）。训练 rollout 胜率从 0.04 持续升至 0.139，末段仍在上升；500 局评估防守方胜率 **0.078**（攻击方 0.922），相比防守方 v8 对同一攻击方的 0.004 明显提升，平均对局 50.5 秒，平均击毁攻击方 10.61 个，超时率 0.060，攻击方全歼防守方机动单位获胜占 0.294。分场景中 `mirror_mixed` 防守方胜率 0.30、`after_losses` 0.18、`random` 0.12、`enemy_advantage` 0.08，其余场景 0.00~0.04。因仍处上升趋势，按约定继续以 `configs/defender_shaped20_v9_fixed_cont_1m.yaml` 从首段权重续训 1M 步；达到 75% 或无明显提升时暂停。Web 默认防守方切换为 `warning_defender_shaped20_v9_fixed_1m`。

`configs/defender_shaped20_v9_fixed_cont_1m.yaml` 续训 1M 步（约 22 分钟，759 samples/s）：rollout 胜率从 0.13 升至 0.22 并维持上行，500 局评估防守方胜率 **0.150**（攻击方 0.850），相比首段 0.078 接近翻倍；平均对局 57.7 秒，平均击毁攻击方 11.94 个，超时率 0.124，攻击方全歼防守方机动单位获胜占 0.306。分场景中 `mirror_mixed` 防守方 0.54、`after_losses` 0.32、`random` 0.20、`tank_vs_tank`/`mirror_tank`/`enemy_advantage` 0.10、`multi_direction` 0.08。训练末段仍在上行，继续以 `configs/defender_shaped20_v9_fixed_cont2_1m.yaml` 续训第二段 1M 步；Web 默认防守方切换为 `warning_defender_shaped20_v9_fixed_cont_1m`。

`configs/defender_shaped20_v9_fixed_cont2_1m.yaml` 续训第二段 1M 步（约 22 分钟，755 samples/s）：rollout 胜率从 0.22 升至 0.27，500 局评估防守方胜率 **0.194**（攻击方 0.806），较续训一段 0.150 继续提升但增幅放缓；平均对局 60.2 秒，平均击毁攻击方 12.54 个，超时率 0.144，攻击方全歼防守方机动单位获胜占 0.300。分场景中 `mirror_mixed` 防守方 0.62、`after_losses` 0.36、`random` 0.26、`enemy_advantage` 0.20、`tank_vs_tank`/`mirror_tank` 0.16、`multi_direction` 0.14。仍处上行趋势，继续以 `configs/defender_shaped20_v9_fixed_cont3_1m.yaml` 续训第三段 1M 步；Web 默认防守方切换为 `warning_defender_shaped20_v9_fixed_cont2_1m`。

`configs/defender_shaped20_v9_fixed_cont3_1m.yaml` 续训第三段 1M 步（约 22 分钟，760 samples/s）：rollout 胜率在 0.25~0.33 波动、末轮 0.29；500 局评估防守方胜率 **0.226**（攻击方 0.774），较二段 0.194 继续提升但增幅降至 +0.032；平均对局 61.0 秒，平均击毁攻击方 12.68 个，超时率 0.160，攻击方全歼防守方机动单位获胜占 0.310。分场景中 `mirror_mixed` 防守方 0.72、`after_losses` 0.34、`enemy_advantage` 0.28、`multi_direction` 0.26、`random` 0.26、`tank_vs_tank`/`mirror_tank` 0.16。增幅持续收窄，再以 `configs/defender_shaped20_v9_fixed_cont4_1m.yaml` 续训第四段 1M 步：若评估较 0.226 提升不足 0.02 或训练停滞则暂停。Web 默认防守方切换为 `warning_defender_shaped20_v9_fixed_cont3_1m`。

`configs/defender_shaped20_v9_fixed_cont4_1m.yaml` 续训第四段 1M 步（约 22 分钟，755 samples/s）：rollout 胜率 0.26~0.34、末轮 0.29；500 局评估防守方胜率 **0.256**（攻击方 0.744），较三段 0.226 提升 +0.030（仍达到 +0.02 续训阈值）；平均对局 61.9 秒，平均击毁攻击方 12.81 个，超时率 0.174，攻击方全歼防守方机动单位获胜占 0.328。分场景中 `mirror_mixed` 防守方 0.78、`after_losses` 0.42、`multi_direction` 0.32、`tank_vs_tank`/`mirror_tank`/`random` 0.28、`enemy_advantage` 0.14。继续以 `configs/defender_shaped20_v9_fixed_cont5_1m.yaml` 续训第五段 1M 步；下一段若较 0.256 提升不足 0.02 或训练停滞则暂停并按计划诊断仿真器。Web 默认防守方切换为 `warning_defender_shaped20_v9_fixed_cont4_1m`。

`configs/defender_shaped20_v9_fixed_cont5_1m.yaml` 续训第五段 1M 步（约 22 分钟，762 samples/s）：rollout 胜率 0.27~0.36、末轮 0.32；500 局评估防守方胜率 **0.276**（攻击方 0.724），较四段 0.256 提升 +0.020（刚好达到 +0.02 续训阈值）；平均对局 62.7 秒，平均击毁攻击方 13.41 个，超时率 0.180，攻击方全歼防守方机动单位获胜占 0.334。分场景中 `mirror_mixed` 防守方 0.78、`enemy_advantage` 0.44、`after_losses` 0.40、`multi_direction` 0.36、`tank_vs_tank`/`mirror_tank` 0.26、`random` 0.16。增幅已收窄至刚好达标，继续以 `configs/defender_shaped20_v9_fixed_cont6_1m.yaml` 续训第六段 1M 步：若较 0.276 提升不足 0.02 或训练停滞则暂停并诊断仿真器。Web 默认防守方切换为 `warning_defender_shaped20_v9_fixed_cont5_1m`。

`configs/defender_shaped20_v9_fixed_cont6_1m.yaml` 续训第六段 1M 步（约 22 分钟，759 samples/s）：rollout 胜率 0.29~0.40、末轮 0.40；500 局评估防守方胜率 **0.356**（攻击方 0.644），较五段 0.276 提升 **+0.080**，明显回升；平均对局 66.0 秒，平均击毁攻击方 13.70 个，超时率 0.232，攻击方全歼防守方机动单位获胜占 0.292。分场景中 `mirror_mixed` 防守方 0.84、`multi_direction` 0.60、`after_losses` 0.48、`tank_vs_tank`/`mirror_tank` 0.38、`enemy_advantage`/`random` 0.34、`friendly_advantage` 0.18。继续以 `configs/defender_shaped20_v9_fixed_cont7_1m.yaml` 续训第七段 1M 步；若较 0.356 提升不足 0.02 或训练停滞则暂停并诊断仿真器。Web 默认防守方切换为 `warning_defender_shaped20_v9_fixed_cont6_1m`。

`configs/defender_shaped20_v9_fixed_cont7_1m.yaml` 续训第七段 1M 步（约 22 分钟，746 samples/s）：rollout 胜率 0.34~0.41、末轮 0.37；500 局评估（seed-base 1000）防守方胜率 **0.302**（攻击方 0.698），较六段 0.356 反降 0.054，未达到 +0.02 续训阈值，**暂停续训**，Web 默认保留表现最好的 `warning_defender_shaped20_v9_fixed_cont6_1m`。在独立评估集 seed-base 2000（每场景 20 局、共 200 局）上，六段防守方胜率 0.320、七段 0.330，差异仅 0.010，说明两模型实际持平，500 局差异主要来自种子方差，防守方对冻结攻击方 v8 已进入平台期（约 0.32~0.36）。

**仿真器诊断结论（平台期排查）**：全部 66 项测试通过，含 CPU/torch 向量化后端一致性、预警圈奖励、保护目标、Web 回放与 RNN 记忆测试；检查观察/动作 mask/奖励塑形各项符号与视角、RNN 隐藏状态在 rollout/评估/重放中的传递与回合重置、回合胜负规则，未发现仿真器实现纰漏；RNN 记忆权重有效（隐藏状态随步变化并影响动作选择）。平台期主要来自规则与对手结构：20 攻 vs 16 守、中心目标 1000 HP、全歼防守方机动单位判攻击方胜，使防守方胜场高度依赖超时/全歼（cont6 防守胜 0.356 中超时 0.232、全歼攻击方 0.124），而 `mixed_aa_vs_air` 与 `artillery_priority` 在所有 RNN 续训段防守胜率均为 0（攻击方 20 单位集火 1000 HP 目标的兵种/数量优势）；此外持续对同一冻结攻击方 v8 反复重置学习率续训已出现过拟合与增量枯竭。后续若要继续提升，建议优先从规则平衡（如双方数量/目标 HP 调整）、观察特征增强（被集火/承伤历史）或交替训练新的攻击方 v9 入手，而不是继续对同一对手盲目续训。

### 攻击方 RNN 与大战场连续迭代（v11 / cont1~cont3）

攻击方 v11 在大战场规则（[-45,45]²、180s 超时、预警圈 24、中心目标 1000 HP、攻 6~20 vs 守 10~16）下继续训练攻击方。`configs/attacker_shaped20_v11_bigmap_500k.yaml` 要点：

- `model.transformer.rnn: {enabled: true, team: ENEMY}`：攻击方启用 GRU 记忆；冻结对手防守方 v11 cont1 的检查点含记忆权重，加载时自动按 RNN 运行（即使配置的 `rnn.team` 是 ENEMY）。
- 从攻击方 v10 权重热启动（新增 RNN 参数按初始化补充），冻结对手为 `warning_defender_shaped20_v11_bigmap_cont1_500k`。
- 设备选择：同一配置、256 环境、rollout 64、minibatch 2048、16384 步实测 **CPU 288 samples/s（56.9s）vs CUDA 576 samples/s（28.4s）**，GPU 约快 2 倍，后续使用 `cuda`。
- 随机兵力独立均匀抽取，理论占比攻方少于/等于/多于守方为 46.7%/6.7%/46.7%；训练日志 `metrics.jsonl` 的 `force_attacker_less/equal/more` 实际统计：首段 14921 局为 44.7%/6.3%/49.0%，cont1 16384 局为 47.5%/5.9%/46.6%，cont2 为 47.0%/5.9%/47.2%，cont3 为 46.7%/5.9%/47.4%。

评估（对防守方 v11 cont1，500 局 = 每场景 50 局，seed-base 4000；`cost_ratio=攻击方代价/防守方损失` 越低越好，`value_exchange_ratio` 为其倒数；`mobile_*` 只统计双方可移动作战单位，不含中心/次级固定目标）：

| 模型 | 攻击方胜率 | 攻击方代价 | 防守方损失 | cost_ratio | 交换比 | 机动代价比 | 机动交换比 | 平均时长 | 平均回报 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 攻击方 v10（无 RNN） | 0.396 | 25.54 | 32.63 | 0.783 | 1.278 | 1.504 | 0.665 | 82.5s | -2.793 |
| 攻击方 v11 首段 | 0.440 | 25.91 | 40.41 | 0.641 | 1.560 | 1.492 | 0.670 | 51.2s | -0.329 |
| v11 cont1 | 0.470 | 24.95 | 43.91 | 0.568 | 1.760 | 1.378 | 0.726 | 49.3s | +0.296 |
| v11 cont2 | 0.482 | 24.13 | 46.26 | 0.522 | 1.917 | 1.268 | 0.789 | 48.8s | +0.727 |
| **v11 cont3** | **0.502** | **23.50** | **48.90** | **0.481** | **2.080** | **1.205** | **0.830** | 51.8s | **+1.032** |

每轮续训 500k 步（CUDA 约 11~14 分钟），总代价比 0.783→0.641→0.568→0.522→0.481 连续明显下降，因此连续迭代到 cont3；机动代价比也持续下降（1.504→1.205），说明纯单位交换在改善，但到 cont3 仍未到 1（打掉守方 1 点机动单位价值仍损失约 1.21 点）。分兵力条件（v11 cont3）：攻方少于守方时总代价比 1.172→0.894（已转为正交换），攻守相等 0.469，攻方多于守方 0.272；攻击方胜率分别为 0.170/0.567/0.940。所有评估汇总与分场景结果保存在 `runs/warning_attacker_shaped20_v11_bigmap_500k/eval_exchange.json`。

### 动态价值模式（value.dynamic）与攻击方 v12

静态价值表中价值只由单位类型决定，策略观察里也没有 `value` 数值，模型容易记住“类型→优先级”而无法泛化到换单位/改价值。新增动态价值模式（`configs/attacker_shaped20_v12_dynamic_value_500k.yaml`）：

- `value.dynamic: true`：`environment/scenario.py` 在每局生成末尾为每个单位抽取实际价值。配置 `value.mobile_range: [1,8]` 时，**机动单位价值直接从 [1,8] 均匀抽取、与单位类型解耦**（同类型单位可差 8 倍，类型无法预测价值）；固定目标按 `类型 value × U(multiplier_range[0.5,1.5])` 抖动（中心保护目标 25~75 仍为高价值）。实际价值同时用于奖励结算与评估统计（CPU `RewardCalculator` 读取 `unit_died.value`，torch 环境用每单位 `self.value`）。
- `value.observe: true`（dynamic 时强制）：观察中每个单位追加 1 维归一化价值 `unit.value / value.scale`（v12 用 `scale=10`；机动单位约 0.1~0.8、中心目标约 2.5~7.5）。`scale=50` 时机动单位特征仅 0.01~0.15，实测价值列权重只有 0.04、几乎学不会，因此改为 10。CPU 与 torch 后端一致；旧配置不启用时观察维度不变，旧模型/测试完全兼容。
- 网络无需改结构：`observation_dims` 自动把 `friendly_dim/enemy_dim` 各加 1（本配置 17→18、14→15），`f_proj/e_proj` 第一层输入宽度自动适配；检查点热启动时 `Policy.load` 在 `f_proj.0/e_proj.0` 权重末尾补零列（新增价值特征初始不影响旧策略输出），训练后再学习该列；检查点元数据新增 `observe_value`。
- 防守方 v11 cont1 为不含价值特征的冻结对手，加载到 v12 时同样补零列，按原行为运行。

v12 从 v11 cont3 热启动，在动态价值规则下训练 500k 步（CUDA 约 12.5 分钟）。评估对照中基线为 cont3 补零列后的“价值盲”检查点（`runs/warning_attacker_shaped20_v12_dynamic_value_500k/init_model_padded.pt`，价值特征权重全 0、行为与 cont3 相同），v12 与基线使用同一批 500 局、seed-base 4000：

| 评估集（500 局） | 模型 | 攻击方胜率 | 攻击方代价 | 防守方损失 | cost_ratio | 交换比 | 机动代价比 | 平均回报 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 动态价值，机动单位 U(1,8) | 价值盲基线 | 0.502 | 34.62 | 61.83 | 0.560 | 1.786 | 1.070 | +1.214 |
| 动态价值，机动单位 U(1,8) | **v12** | **0.530** | **33.23** | **64.00** | **0.519** | **1.926** | **0.988** | **+1.563** |
| 交换后的价值表（坦克6/防空4/飞机3/火炮1.5/步兵0.5，仍动态） | 价值盲基线 | 0.502 | 34.62 | 59.21 | 0.585 | 1.710 | 1.070 | +0.951 |
| 交换后的价值表（同上） | **v12** | **0.528** | **33.23** | **61.47** | **0.541** | **1.850** | **0.987** | **+1.313** |

- 正常动态价值表下，v12 把总代价比从 0.560 降到 0.519，机动代价比首次降到 **<1（0.988）**，即纯机动单位交换也转为正收益。
- 把价值表交换后，价值盲基线代价比恶化到 0.585；v12 仍能保持 0.541、机动代价比 0.987，说明行为会随观察到的价值变化而调整，而不是只记住单位类型。
- 价值特征权重与敏感性：训练后 `f_proj`/`e_proj` 价值列权重范数约为其他列平均范数的 2.3%/2.8%（基线为 0）；将敌方观察中的价值列置零后，有效攻击动作 logit 平均绝对变化 0.055、最优目标改变率 5.4%（基线均为 0）。价值已是因果起作用的输入，但权重仍偏小，策略主要仍依赖单位类型/属性，价值是重要的次级修正信号；继续训练或增大网络容量可进一步加强。
- 中间版本留档：`runs/warning_attacker_shaped20_v12_dynamic_value_scale50_500k`（scale=50，价值权重过小，cost_ratio 0.479→0.467）；`runs/warning_attacker_shaped20_v12_dynamic_value_scale10_typecorr_500k`（scale=10 但价值仍与类型相关，cost_ratio 0.479→0.442）。最终配置与结果均以 `warning_attacker_shaped20_v12_dynamic_value_500k` 为准，评估明细见 `eval_dynamic.json` 与 `eval_swapped.json`。

### 攻击方 v12 续训（对手切换为防守方 v12 cont4）

防守方 v12 cont4 训练完成后，将攻击方冻结对手切换为 `runs/warning_defender_shaped20_v12_dynamic_value_cont4_500k/model.pt`，从攻击方 v12 权重续训 500k 步（相同动态价值/RNN/大战场配置）。攻击方视角、500 局、seed-base 4000：

| 模型 | 攻击方胜率 | 攻击方损失 | 防守方损失 | **攻击方代价比**（攻损/守损，越低越好） | 交换比（倒数） | 攻击方机动代价比 | 平均攻击回报 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 攻击方 v12（基线，对防守方 cont4） | 0.440 | 38.53 | 55.63 | 0.693 | 1.444 | 1.314 | +0.101 |
| 攻击方 v12 cont1 | 0.454 | 37.48 | 58.00 | 0.646 | 1.548 | 1.221 | +0.454 |
| **攻击方 v12 cont2（采用）** | **0.468** | **37.43** | **58.95** | **0.635** | **1.575** | **1.179** | **+0.603** |

- cont1 攻击方代价比 0.693→0.646（下降 0.047，约 -6.8%），攻击方胜率 0.440→0.454，机动代价比 1.314→1.221，属明显优化，继续续训 cont2。
- cont2 代价比进一步降到 0.635（较 cont1 再降 0.011，约 -1.7%），胜率升至 0.468、机动代价比 1.179；增量低于 0.02 的明显优化阈值，按约定停止继续迭代，以 cont2 作为最终攻击方。评估明细见 `runs/warning_attacker_shaped20_v12_dynamic_value_cont1_500k/eval_dynamic.json`。

### 攻击方 v13（提高次要目标价值：secondary_target 5→15）

针对攻击方在次要目标较远时基本不绕路的现象，`configs/attacker_shaped20_v13_secondary15_500k.yaml` 将 `unit_types.secondary_target.value` 从 5 提高到 15（动态价值范围 7.5~22.5，中心保护目标仍为 25~75，约 3.3 倍差距），从 v12 cont2 热启动续训 500k 步，冻结对手仍为防守方 v12 cont4。同一动态价值规则下（次要目标=15）、500 局、seed-base 4000：

| 模型 | 攻击方胜率 | 攻击方损失 | 防守方损失 | 攻击方代价比 | 机动代价比 | 平均时长 | 平均攻击回报 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v12 cont2（旧模型，次要目标=15 推理） | 0.466 | 37.72 | 71.52 | 0.527 | 1.210 | 47.0 | +1.849 |
| **v13（次要目标=15 重训）** | **0.478** | **37.45** | **75.71** | **0.495** | **1.185** | **50.1** | **+2.187** |

- 30 局轨迹抽样（mirror_mixed + multi_direction，seed 6000~6014）：v12 cont2 次要目标摧毁 37/82、瞄准步占比 7.85%；v13 摧毁 44/82、瞄准步占比 8.53%，同时中心保护对象平均剩余血量更低（0.52 vs 0.58）。
- 提高价值并重训后攻击方确实更愿意打次要目标，代价比再降 0.032（约 -6.1%）、胜率略升，但平均时长增加约 3 秒；攻击主目标仍是绝对优先。评估明细见 `runs/warning_attacker_shaped20_v13_secondary15_500k/eval_dynamic.json`。

### 新战场几何（预警 20 / 防御 15 / 次要目标 8~13）+ 新几何对称训练

战场几何调整为 `warning_radius=20`、`defend_radius=15`、`secondary_target_radius_range=[8,13]`（所有次要目标落在防御圈内），同步更新 `configs/web_rules_20.yaml` 与 v13/v14 训练配置，并重新训练双方（次要目标价值 15）：

- 防守方 v13（新几何，从 v12 cont4 热启动，对手攻击方 v13）：500 局下对攻击方 v13，防守方胜率 0.446→0.486，防守方代价比 2.396→2.272，机动代价比 1.033→0.992。
- 攻击方 v14（新几何，从 v13 热启动，对手防守方 v13）：500 局下对防守方 v13：

| 模型 | 攻击方胜率 | 攻击方代价比 | 机动代价比 | 平均攻击回报 |
|---|---:|---:|---:|---:|
| v13（旧几何，按新规则推理） | 0.514 | 0.440 | 1.008 | +2.584 |
| **v14（新几何重训）** | **0.568** | **0.393** | **0.956** | **+3.421** |

新几何下 v14 攻击方代价比再降 0.047（约 -10.7%），胜率提升 5.4 个百分点，机动代价比首次低于 1。评估明细见 `runs/warning_attacker_shaped20_v14_geometry_secondary15_500k/eval_dynamic.json` 与 `runs/warning_defender_shaped20_v13_secondary15_500k/eval_dynamic.json`。

### 攻击方高智能升级（v15：协调观察 + 奖励重塑 + 对手池）

`configs/attacker_shaped20_v15_league_reward_1m.yaml` 从攻击方 v14 热启动（旧的观察输入列自动补零），训练 1M 步，主要升级：

- **协调/距离观察**（`observation.coordination: true`，observation schema v2）：己方单位追加“当前目标在敌方槽位中的归一化位置”；敌方单位追加“被多少己方单位同时瞄准（重叠目标数，4 个封顶）”与“到最近己方机动单位的归一化距离”。观察维度：己方 18→19、敌方 15→17。
- **奖励重塑**：终局胜负 ±50（归一化后约 ±5）、价值加权伤害塑形 `damage_value_weight=0.5`（按目标价值/最大HP 折算有效伤害）、溢出伤害惩罚 `overkill_penalty=0.02`（同时结算超出剩余血量的无效集火扣分）。
- **对手池**：每局随机从防守方 v13（新几何）与 v12 cont4（旧几何）中抽取冻结对手，减少对单一对手的过拟合（`training.opponent_models`）。

评估为 500 局、seed-base 4000，对手为防守方 v13，双方均在新规则配置下运行（v14 新增观察列补零、v15 使用完整协调特征）：

| 模型 | 攻击方胜率 | 攻击方代价比 | 机动代价比 | 平均攻击回报 |
|---|---:|---:|---:|---:|
| v14 | 0.568 | 0.393 | 0.956 | +8.207 |
| v15（协调观察+奖励+对手池，1M） | 0.594 | 0.344 | 0.905 | +9.860 |
| **v15 cont1（续训 500k，最终采用）** | **0.604** | **0.337** | **0.887** | **+10.150** |

v15 相比 v14 攻击方代价比降 0.049（约 -12.4%），胜率提升 2.6 个百分点，机动代价比 0.956→0.905；攻方少于守方时代价比 0.661→0.583，攻守相等时胜率 0.867→1.000。cont1 续训 500k 后代价比再降 0.007（低于 0.02 继续阈值），但胜率、机动代价比与回报均略有改善且无明显回退，按约定停止迭代并采用 cont1 作为最终攻击方。评估明细见 `runs/warning_attacker_shaped20_v15_league_reward_1m/eval_dynamic.json` 与 `runs/warning_attacker_shaped20_v15_cont1_league_reward_500k/eval_dynamic.json`。

### 防守方动态价值迭代（v12 / cont1~cont4）

与攻击方 v12 对称，`configs/defender_shaped20_v12_dynamic_value_500k.yaml` 在大战场规则下为防守方启用动态价值与 RNN：机动单位价值 U(1,8) 与类型解耦、固定目标 base×U(0.5,1.5)、观察追加 `value/10`（观察维度同样 17→18、14→15，旧检查点补零列热启动）；从防守方 v11 cont1 热启动，冻结对手为攻击方 v12（动态价值 + RNN，加载到新配置时价值特征列补零、按原行为运行），CUDA 训练 500k 步约 12.8 分钟。随机兵力仍覆盖攻方少于/等于/多于守方（首段 16362 局实际占比 47.2%/5.9%/46.9%，cont1 16642 局为 47.7%/6.0%/46.4%）。

评估为防守方视角、500 局、seed-base 4000，对手冻结为攻击方 v12；基线为防守方 v11 cont1 补零列后的“价值盲”检查点（行为与原 v11 cont1 相同）：

| 模型 | 防守方胜率 | 防守方损失 | 攻击方损失 | **防守方代价比**（守损/攻损，越低越好） | 防守方交换比（倒数） | 防守方机动代价比 | 平均防守回报 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 价值盲基线（v11 cont1 补零列） | 0.470 | 64.00 | 33.23 | 1.926 | 0.519 | 1.012 | -2.718 |
| 防守方 v12 首段 | 0.526 | 61.44 | 35.50 | 1.731 | 0.578 | 0.933 | -2.009 |
| 防守方 v12 cont1 | 0.536 | 58.96 | 36.57 | 1.612 | 0.620 | 0.852 | -1.605 |
| 防守方 v12 cont2 | 0.560 | 56.66 | 37.32 | 1.518 | 0.659 | 0.804 | -1.326 |
| 防守方 v12 cont3 | 0.562 | 55.68 | 38.64 | 1.441 | 0.694 | 0.765 | -1.019 |
| **防守方 v12 cont4（采用）** | **0.560** | **55.63** | **38.53** | **1.444** | **0.693** | **0.761** | **-1.003** |

- 首段防守方代价比 1.926→1.731（约 -10%），cont1 再降到 1.612（-6.9%），cont2 降到 1.518（-5.8%），cont3 降到 1.441（-5.1%）；cont4 为 1.444，与 cont3 基本持平（+0.003，增量远小于 0.02），按约定停止继续迭代，以 cont4 作为最终防守方（机动代价比 0.761 略优于 cont3）。
- 分兵力条件（cont3）：攻方少于守方时防守胜率 0.863、防守方代价比 0.800；攻守相等 0.567 / 1.287；攻方多于守方 0.155 / 2.334。防守方在兵力劣势时仍难守住高价值中心目标，但相比基线（攻方多于守方防守胜率 0.050、防守方代价比 3.283）已有改善。
- 评估汇总与分场景明细保存在 `runs/warning_defender_shaped20_v12_dynamic_value_500k/eval_dynamic.json`。

### 模拟对局 Web 服务

用浏览器选择攻击方模型、防守方模型、场景与种子，直接模拟一局并播放（CPU 推理，确定性结果，同一输入可复现）：

```bash
python3 evaluation/replay_web.py --host 127.0.0.1 --port 8765
# 打开 http://127.0.0.1:8765/
```

默认规则配置为 `configs/web_rules_20.yaml`（中心保护对象 500 HP / 防守方 16 单位、攻击方 20 单位 / 预警圈 20、防御圈 15、次级目标半径范围 8~13 均落在防御圈内 / 全歼防守方也判攻击方胜 / 超时判防守胜 / 突破不判负，单位上限 20，攻击方固定从东侧弧线出生），默认对局为 `warning_attacker_shaped20_v15_cont1_league_reward_500k` vs `warning_defender_shaped20_v13_secondary15_500k`（各模型仍按同目录 `config.yaml` 自动合并价值/动态价值、观察协调特征与网络架构配置：`value`、`unit_types.*.value`、`model`、`observation.coordination`，旧模型无对应特征时由 `Policy.load` 补零列兼容；新的动态价值/协调观察检查点因此可直接在 Web 统一 20 单位规则下运行），可用 `--rules-config` 指定其它配置；模型列表自动扫描 `runs/warning_*/model.pt`。页面展示中心保护对象、兵种、血条、目标线、方向箭头、预警/防御圈与事件日志，支持播放/暂停/步进/倍速；单位圆形以阵营色填充，外圈边框按兵种着色（`tank` 黄、`anti_air` 青、`infantry` 绿、`artillery` 紫、`aircraft` 橙）。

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
├── configs/attacker_shaped20_v7_fixed_500k.yaml # 固定单侧出生攻击方 v7（对防守方 v7）
├── configs/attacker_shaped20_v8_fixed_500k.yaml # 固定单侧出生攻击方 v8（对防守方 v8）
├── configs/attacker_shaped20_v9_fixed_500k.yaml # 攻击方 v9：新增 attacker_outside_warning 抑制贴边畏战（对防守方 v9 cont6）
├── configs/attacker_shaped20_v10_value_random_500k.yaml # 攻击方 v10：价值型奖励 + 随机兵力（对防守方 v9 cont6）
├── configs/defender_shaped20_v10_value_random_500k.yaml # 防守方 v10：价值型奖励 + 随机兵力 + RNN（对攻击方 v10）
├── configs/defender_shaped20_v11_bigmap_500k.yaml # 防守方 v11：大战场 [-45,45]² + 180s 超时（对攻击方 v10）
├── configs/defender_shaped20_v11_bigmap_cont1_500k.yaml # 防守方 v11 大战场续训一段
├── configs/defender_shaped20_v8_fixed_1m.yaml # 固定单侧出生防守方 v8（对攻击方 v7）
├── configs/defender_shaped20_v9_fixed_1m.yaml # 防守方 v9：RNN 记忆模块（对攻击方 v8）
├── configs/defender_shaped20_v9_fixed_cont_1m.yaml # 防守方 v9 续训 1M（从首段权重继续）
├── configs/defender_shaped20_v9_fixed_cont2_1m.yaml # 防守方 v9 第二段续训 1M
├── configs/defender_shaped20_v9_fixed_cont3_1m.yaml # 防守方 v9 第三段续训 1M
├── configs/defender_shaped20_v9_fixed_cont4_1m.yaml # 防守方 v9 第四段续训 1M
├── configs/defender_shaped20_v9_fixed_cont5_1m.yaml # 防守方 v9 第五段续训 1M
├── configs/defender_shaped20_v9_fixed_cont6_1m.yaml # 防守方 v9 第六段续训 1M
├── configs/defender_shaped20_v9_fixed_cont7_1m.yaml # 防守方 v9 第七段续训 1M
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
