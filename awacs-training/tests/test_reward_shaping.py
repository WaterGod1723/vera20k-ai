"""奖励塑形测试：伤害奖励、方向命令成本，以及 CPU/向量化后端一致性。"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ai.reward import RewardCalculator  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402
from environment.torch_vec_env import TorchBattlefieldEnv  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "defender_shaped_1m.yaml")


class TestRewardShaping(unittest.TestCase):
    def test_reward_calculator_damage_and_direction(self):
        cfg = load_config(CFG_PATH)
        calc = RewardCalculator(cfg)
        events = [
            {"type": "damage", "team": "ENEMY", "damage": 20.0},
            {"type": "damage", "team": "FRIENDLY", "damage": 20.0},
            {"type": "direction_accepted", "direction": 0},
            {"type": "direction_accepted", "direction": None},
        ]
        reward = calc.step_reward(events, elapsed=0.0)
        self.assertAlmostEqual(reward, 0.05 * 20.0 + (-0.2), places=9)

    def test_cpu_torch_shaped_reward_parity(self):
        cfg = load_config(CFG_PATH)
        cfg["decision"]["trigger_events"] = []
        cfg["training"]["device"] = "cpu"
        cfg["training"]["torch"]["device"] = "cpu"
        cfg["training"]["opponent_policy"] = False
        cpu = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        co, _ = cpu.reset(seed=7)
        vec = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
        vo = vec.reset(seeds=[7])
        E = vec.E
        total_diff = 0.0
        saw_damage = False
        saw_direction = False
        for step in range(40):
            mask = co["action_mask"]
            act = np.zeros(mask.shape[0], dtype=np.int64)
            if step == 0:
                for i in range(mask.shape[0]):
                    if co["friendly_mask"][i]:
                        act[i] = E + 1  # 方向动作（+x），触发方向命令成本
                saw_direction = True
            else:
                # 每个存活己方单位选最近的合法攻击目标
                for i in range(mask.shape[0]):
                    if not co["friendly_mask"][i]:
                        continue
                    legal = np.flatnonzero(mask[i, 1 : E + 1])
                    if legal.size == 0:
                        continue
                    fx, fy = co["friendly"][i, 0], co["friendly"][i, 1]
                    enemy = co["enemy"][legal]
                    act[i] = 1 + int(legal[np.argmin((enemy[:, 0] - fx) ** 2 + (enemy[:, 1] - fy) ** 2)])
            co, rc, dc, ic = cpu.step(act)
            vo, rv, dv, iv = vec.step(torch.as_tensor(act)[None, :])
            total_diff = max(total_diff, abs(rc - float(rv[0])))
            if rc > 0:
                saw_damage = True
            self.assertEqual(bool(dc), bool(dv[0]))
            if dc:
                self.assertEqual(
                    {"win": 0, "lose": 1, "breakthrough": 2, "timeout": 3}[ic["terminal_reason"]],
                    int(iv["done_reason"][0]),
                )
                break
        self.assertTrue(saw_direction)
        self.assertTrue(saw_damage, "对局中应产生伤害奖励")
        self.assertLess(total_diff, 5e-3)


if __name__ == "__main__":
    unittest.main()
