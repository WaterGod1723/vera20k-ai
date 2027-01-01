# vera20k-ai

本仓库是红警 VERA20K 的 AI 训练与模型资产仓库，主目录：

- [`awacs-training/`](awacs-training/README.md)：20 单位战场模拟器、PPO/Transformer 训练、评估、Web 对局回放与训练 `runs/`。
- [`docs/`](docs/)：训练架构与模拟单位数据结构文档。

## 资产来源速查

- **训练代码 / 模型**：本仓库 `main` 分支（`git@github.com:WaterGod1723/vera20k-ai.git`），核心代码与最终 v13/v15 模型资产提交于 `3fb5253`。
- **游戏接入代码**：`vera20k` 游戏仓库（`fork = github.com/WaterGod1723/vera20k`）的 `feature/neural-defense` 分支，提交 `a2e5445dc2`、`6a3bdae517`、`3f7a2d7474`；神经网络推理与游戏适配位于 `src/sim/vera_commander/neural_defense.rs`。
- **AWACS 指挥机 mod**：同一 `vera20k` 仓库的 `feature/awacs` 分支（`1899f1e279`），不是独立仓库。
- **游戏当前使用的防守模型**：最终防守方 `runs/warning_defender_shaped20_v13_secondary15_500k/model.pt`，导出为游戏内 `src/sim/vera_commander/neural_defense_weights.bin`（276,105 个 f32），由 `AWACS` 预警指挥直升机承载。
- **游戏当前使用的攻击模型**：最终攻击方 `runs/warning_attacker_shaped20_v15_cont1_league_reward_500k/model.pt`，导出为游戏内 `src/sim/vera_commander/neural_attack_weights.bin`（276,393 个 f32），由 `ATTACK_AWACS` 攻击指挥直升机承载，支持玩家指定攻击中心。
- **导出脚本**：`awacs-training/evaluation/export_neural_weights.py` 负责把 `model.pt` 按游戏 Rust 加载器顺序展开为 `*_weights.bin` 并生成 PyTorch 前向校验探针 `*_probe.bin`。
- **Web 回放默认对局**：`configs/web_rules_20.yaml`，v15 cont1 攻击方 vs v13 防守方。

完整来源、配置、续训链和游戏适配差异见 [`awacs-training/README.md`](awacs-training/README.md) 的「资产来源与仓库关系」一节，以及游戏仓库 `docs/en/neural-defense.md`。
