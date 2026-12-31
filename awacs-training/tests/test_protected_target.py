"""中心保护对象与胜负规则测试：击毁保护对象才判攻击方胜利，突破不判负，超时判防守胜。"""
import copy
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from environment.battlefield import Battlefield  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402
from environment.observation import build_observation, select_slots  # noqa: E402
from environment.scenario import generate_scenario  # noqa: E402
from environment.torch_vec_env import (  # noqa: E402
    TERM_LOSE,
    TERM_TIMEOUT,
    TERM_WIN,
    TorchBattlefieldEnv,
)
from environment.units import Team  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "warning_d7.yaml")


class TestProtectedTarget(unittest.TestCase):
    def test_scenario_spawns_center_protected_target(self):
        cfg = load_config(CFG_PATH)
        scenario = generate_scenario(cfg, seed=7, name="tank_vs_tank")
        protected = [u for u in scenario["units"] if u["type"] == "protected_target"]
        self.assertEqual(len(protected), 1)
        self.assertEqual(protected[0]["team"], Team.FRIENDLY)
        self.assertEqual((protected[0]["x"], protected[0]["y"]), (0.0, 0.0))
        # 保护对象血量取 defend_target_hp，且不出现在己方可控槽位
        cfg2 = copy.deepcopy(cfg)
        cfg2["command_area"]["defend_target_hp"] = 80.0
        # 用环境生成验证 HP 与观察
        env = BattlefieldEnv(cfg2, scenario_name="tank_vs_tank")
        obs, _ = env.reset(seed=7)
        self.assertAlmostEqual(env.field.protected_target.hp, 80.0)
        self.assertAlmostEqual(float(obs["global"][3]), 1.0)
        friendly_slots, _ = select_slots(env.field)
        self.assertTrue(all(u is None or u.type != "protected_target" for u in friendly_slots))

    def test_cpu_breakthrough_not_terminal_and_objective_destroyed_loses(self):
        cfg = load_config(CFG_PATH)
        env = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        env.reset(seed=7)
        field = env.field
        protected = field.protected_target
        self.assertIsNotNone(protected)
        # 杀光所有机动防守单位但保护对象仍在：不算失败
        for unit in field.units.values():
            if unit.alive and unit.team is Team.FRIENDLY and unit is not protected:
                unit.hp = 0.0
        enemy = next(u for u in field.units.values() if u.alive and u.team is Team.ENEMY)
        enemy.x, enemy.y = 0.5, 0.0  # 进入防御圈（突破），但保护对象仍在
        self.assertEqual(env._check_terminal(), "")
        # 击毁保护对象才判防守失败
        protected.hp = 0.0
        self.assertEqual(env._check_terminal(), "lose")

    def test_cpu_timeout_counts_as_defender_win(self):
        cfg = load_config(CFG_PATH)
        cfg["simulation"]["max_time"] = 0.5
        env = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        obs, _ = env.reset(seed=7)
        done = False
        info = {}
        steps = 0
        while not done and steps < 20:
            obs, reward, done, info = env.step([0] * cfg["action"]["max_friendly_slots"])
            steps += 1
        self.assertTrue(done)
        self.assertEqual(info["terminal_reason"], "timeout")
        self.assertTrue(info["won"])

    def test_torch_protected_target_visible_to_attacker_and_destroy_wins(self):
        cfg = load_config(CFG_PATH)
        cfg["training"]["controlled_team"] = "ENEMY"
        env = TorchBattlefieldEnv(cfg, 2, device="cpu", scenario_name="tank_vs_tank", seed=7)
        obs = env.reset(seeds=[7, 8])
        # 攻击方视角的对手槽位中可见保护对象（is_structure 特征=1、位于中心）
        structure = obs["enemy"][:, :, 7] > 0.5
        self.assertTrue(bool((structure & obs["enemy_mask"]).any()))
        self.assertTrue(bool((env.is_protected & env.alive).any()))
        # 直接击毁保护对象，下一 tick 判定攻击方胜利（TERM_LOSE）
        env.hp = torch.where(env.is_protected, torch.zeros_like(env.hp), env.hp)
        actions = torch.zeros(2, env.E, dtype=torch.long)
        opp_actions = torch.zeros(2, env.F, dtype=torch.long)
        _, _, done, info = env.step(actions, opponent_actions=opp_actions)
        self.assertTrue(bool(done.any()))
        self.assertEqual(int(info["done_reason"][0]), TERM_LOSE)
        self.assertTrue(bool(info["won"][0]))

    def test_torch_breakthrough_not_terminal_and_timeout_defender_win(self):
        cfg = load_config(CFG_PATH)
        # 把一名敌人放进防御圈，突破不终局
        env = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", seed=7)
        env.reset(seeds=[7])
        enemy_slot = int(torch.nonzero(env.alive & env.enemy_slot.unsqueeze(0))[0, 1])
        env.x[0, enemy_slot] = 1.0
        env.y[0, enemy_slot] = 0.0
        _, _, done, info = env.step(torch.zeros(1, env.F, dtype=torch.long))
        self.assertFalse(bool(done[0]))
        self.assertTrue(bool(info["breakthrough"][0]))
        # 短时限超时：防守方（FRIENDLY）胜利
        cfg2 = load_config(CFG_PATH)
        cfg2["simulation"]["max_time"] = 0.2
        env2 = TorchBattlefieldEnv(cfg2, 1, device="cpu", scenario_name="tank_vs_tank", seed=7)
        env2.reset(seeds=[7])
        _, _, done2, info2 = env2.step(torch.zeros(1, env2.F, dtype=torch.long))
        self.assertTrue(bool(done2[0]))
        self.assertEqual(int(info2["done_reason"][0]), TERM_TIMEOUT)
        self.assertTrue(bool(info2["won"][0]))

    def test_torch_timeout_is_attacker_loss(self):
        cfg = load_config(CFG_PATH)
        cfg["simulation"]["max_time"] = 0.2
        cfg["training"]["controlled_team"] = "ENEMY"
        env = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", seed=7)
        env.reset(seeds=[7])
        _, _, done, info = env.step(
            torch.zeros(1, env.E, dtype=torch.long),
            opponent_actions=torch.zeros(1, env.F, dtype=torch.long),
        )
        self.assertTrue(bool(done[0]))
        self.assertEqual(int(info["done_reason"][0]), TERM_TIMEOUT)
        self.assertFalse(bool(info["won"][0]))


if __name__ == "__main__":
    unittest.main()
