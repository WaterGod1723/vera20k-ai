"""预警圈奖励与次级保护目标测试。"""
import copy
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
from environment.scenario import generate_scenario  # noqa: E402
from environment.torch_vec_env import TorchBattlefieldEnv  # noqa: E402
from environment.units import Team  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "web_rules_20.yaml")


class TestWarningRewards(unittest.TestCase):
    def test_reward_calculator_zone_and_secondary_target_terms(self):
        cfg = load_config(CFG_PATH)
        calc = RewardCalculator(cfg)
        self.assertAlmostEqual(calc.step_reward([{"type": "enemy_left", "unit_id": 1}], 0.0), 2.0)
        self.assertAlmostEqual(
            calc.step_reward([{"type": "enemy_in_warning", "count": 2, "dt": 0.1}], 0.0),
            -0.05 * 2 * 0.1,
        )
        self.assertAlmostEqual(
            calc.step_reward([{"type": "defender_outside_defend", "count": 1, "dt": 0.1}], 0.0),
            -0.05 * 0.1,
        )
        # 次级保护目标丢失：普通友军损失 + 额外保护惩罚
        secondary = calc.step_reward(
            [{"type": "unit_died", "team": "FRIENDLY", "unit_type": "secondary_target", "threat": 0.0}], 0.0
        )
        primary = calc.step_reward(
            [{"type": "unit_died", "team": "FRIENDLY", "unit_type": "protected_target", "threat": 0.0}], 0.0
        )
        self.assertAlmostEqual(secondary, -10.0 - 10.0)
        self.assertAlmostEqual(primary, -10.0)

    def test_secondary_targets_spawn_in_warning_zone_and_do_not_affect_terminal(self):
        cfg = load_config(CFG_PATH)
        scenario = generate_scenario(cfg, seed=7, name="tank_vs_tank")
        secondary = [u for u in scenario["units"] if u["type"] == "secondary_target"]
        primary = [u for u in scenario["units"] if u["type"] == "protected_target"]
        self.assertTrue(1 <= len(secondary) <= 5)
        self.assertEqual(len(primary), 1)
        warning = float(cfg["command_area"]["warning_radius"])
        for unit in secondary:
            self.assertEqual(unit["team"], Team.FRIENDLY)
            self.assertLessEqual((unit["x"] ** 2 + unit["y"] ** 2) ** 0.5, warning + 1e-9)

        env = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        env.reset(seed=7)
        secondary_units = [u for u in env.field.units.values() if u.type == "secondary_target"]
        for unit in secondary_units:
            unit.hp = 0.0
        # 次级目标全部丢失不影响胜负：攻击方仍存活，中心保护对象仍在
        self.assertEqual(env._check_terminal(), "")
        env.field.protected_target.hp = 0.0
        self.assertEqual(env._check_terminal(), "lose")

    def test_cpu_torch_zone_reward_parity(self):
        cfg = load_config(CFG_PATH)
        cfg["decision"]["trigger_events"] = []
        cfg["training"]["controlled_team"] = "FRIENDLY"
        cfg["training"]["opponent_policy"] = False
        cpu = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        co, _ = cpu.reset(seed=7)
        vec = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
        vec.reset(seeds=[7])
        max_diff = 0.0
        saw_zone_reward = False
        for _ in range(20):
            act = np.zeros(co["action_mask"].shape[0], dtype=np.int64)
            co, rc, dc, ic = cpu.step(act)
            _, rv, dv, iv = vec.step(torch.as_tensor(act)[None, :])
            max_diff = max(max_diff, abs(rc - float(rv[0])))
            if abs(rc) > 0.002:
                saw_zone_reward = True
            self.assertEqual(bool(dc), bool(dv[0]))
            if dc:
                break
        self.assertTrue(saw_zone_reward)
        self.assertLess(max_diff, 1e-3)

    def test_torch_secondary_target_death_reward_both_perspectives(self):
        for team, expected in (("ENEMY", 10.0), ("FRIENDLY", -10.0)):
            with self.subTest(team=team):
                cfg = load_config(CFG_PATH)
                cfg["training"]["controlled_team"] = team
                cfg["training"]["opponent_policy"] = False
                env = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
                env.reset(seeds=[7])
                sec = int(torch.nonzero(env.is_secondary & env.alive[0])[0, 1])
                attacker = int(torch.nonzero(env.alive[0] & env.enemy_slot)[0, 0])
                env.hp[0, sec] = 1.0
                env.x[0, attacker] = env.x[0, sec] + 1.0
                env.y[0, attacker] = env.y[0, sec]
                env.cd_remaining[0, attacker] = 0.0
                env.current[0, attacker] = sec
                env.assigned[0, attacker] = sec
                reward, _, _, _ = env._tick(
                    torch.ones(1, dtype=torch.bool),
                    r_enemy_kill=0,
                    r_ht_bonus=0,
                    r_friendly_loss=0,
                    r_break=0,
                    r_time=0,
                    r_damage=0,
                    r_protect_loss=-10.0,
                )
                self.assertFalse(bool(env.alive[0, sec]))
                self.assertAlmostEqual(float(reward[0]), expected, places=6)


if __name__ == "__main__":
    unittest.main()
