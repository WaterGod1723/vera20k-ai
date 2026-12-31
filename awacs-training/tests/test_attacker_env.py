"""攻击方（attacker 模式）向量化环境与边打边进规则测试。"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from environment.battlefield import Battlefield  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.torch_vec_env import TorchBattlefieldEnv  # noqa: E402
from environment.units import Team  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "warning_d7.yaml")


class TestAttackerEnv(unittest.TestCase):
    def test_enemy_fire_on_move_advances_in_range(self):
        cfg = load_config(CFG_PATH)
        field = Battlefield(cfg)
        friendly = field.create_unit(Team.FRIENDLY, "tank", 6.5, 0.0)
        enemy = field.create_unit(Team.ENEMY, "tank", 11.3, 0.0)
        self.assertLessEqual(abs(enemy.x - friendly.x), enemy.attack_range + 1e-9)
        self.assertGreater(enemy.x, field.defend_radius)
        field.apply_commands([(enemy.id, friendly.id)])
        x_before = enemy.x
        field.tick(0.1)
        self.assertLess(enemy.x, x_before, "射程内的敌方 fire_on_move 单位应边打边向中心推进")

    def test_attacker_mode_obs_and_step(self):
        cfg = load_config(CFG_PATH)
        cfg["training"]["controlled_team"] = "ENEMY"
        env = TorchBattlefieldEnv(cfg, 2, device="cpu", scenario_name="tank_vs_tank", seed=7)
        obs = env.reset(seeds=[7, 8])
        self.assertEqual(obs["friendly"].shape[0], 2)
        self.assertEqual(obs["action_mask"].shape, (2, env.F, env.E + 1))
        self.assertIsNotNone(env.opp_obs)
        self.assertEqual(env.opp_obs["action_mask"].shape, (2, env.F, env.E + 1))
        actions = torch.zeros(2, env.E, dtype=torch.long)
        opponent_actions = torch.zeros(2, env.F, dtype=torch.long)
        obs2, reward, done, info = env.step(actions, opponent_actions=opponent_actions)
        self.assertEqual(reward.shape, (2,))
        self.assertEqual(done.shape, (2,))
        self.assertTrue(torch.isfinite(reward).all())
        self.assertIn("won", info)
        self.assertIsNotNone(env.opp_obs)

    def test_defender_mode_with_policy_opponent(self):
        cfg = load_config(CFG_PATH)
        cfg["training"]["controlled_team"] = "FRIENDLY"
        cfg["training"]["opponent_policy"] = True
        env = TorchBattlefieldEnv(cfg, 2, device="cpu", scenario_name="tank_vs_tank", seed=7)
        obs = env.reset(seeds=[7, 8])
        self.assertIsNotNone(env.opp_obs)
        self.assertEqual(env.opp_obs["action_mask"].shape, (2, env.F, env.E + 1))
        with self.assertRaises(ValueError):
            env.step(torch.zeros(2, env.F, dtype=torch.long))
        obs2, reward, done, info = env.step(
            torch.zeros(2, env.F, dtype=torch.long),
            opponent_actions=torch.zeros(2, env.E, dtype=torch.long),
        )
        self.assertEqual(reward.shape, (2,))
        self.assertTrue(torch.isfinite(reward).all())
        self.assertIn("won", info)

    def test_attacker_trainer_smoke(self):
        import tempfile
        from ai.policy import Policy
        from ai.torch_trainer import TorchPPOTrainer
        cfg = load_config(CFG_PATH)
        cfg["training"]["controlled_team"] = "ENEMY"
        cfg["training"]["device"] = "cpu"
        cfg["training"]["torch"]["device"] = "cpu"
        cfg["training"]["num_envs"] = 2
        cfg["training"]["rollout_steps"] = 2
        cfg["training"]["total_timesteps"] = 4
        cfg["training"]["minibatch_size"] = 4
        cfg["training"]["update_epochs"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            opp = Policy(cfg)
            opp_path = os.path.join(tmp, "opp.pt")
            opp.save(opp_path)
            cfg["training"]["opponent_model"] = opp_path
            trainer = TorchPPOTrainer(cfg, tmp)
            summary = trainer.train()
            self.assertTrue(trainer.env.controlled_enemy)
            self.assertIsNotNone(trainer.opponent_policy)
            self.assertEqual(summary["iterations"], 1)
            self.assertTrue(os.path.exists(os.path.join(tmp, "model.pt")))

    def test_defender_trainer_smoke(self):
        import tempfile
        from ai.policy import Policy
        from ai.torch_trainer import TorchPPOTrainer
        cfg = load_config(CFG_PATH)
        cfg["training"]["controlled_team"] = "FRIENDLY"
        cfg["training"]["opponent_policy"] = True
        cfg["training"]["device"] = "cpu"
        cfg["training"]["torch"]["device"] = "cpu"
        cfg["training"]["num_envs"] = 2
        cfg["training"]["rollout_steps"] = 2
        cfg["training"]["total_timesteps"] = 4
        cfg["training"]["minibatch_size"] = 4
        cfg["training"]["update_epochs"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            opp = Policy(cfg)
            opp_path = os.path.join(tmp, "opp.pt")
            opp.save(opp_path)
            cfg["training"]["opponent_model"] = opp_path
            trainer = TorchPPOTrainer(cfg, tmp)
            summary = trainer.train()
            self.assertFalse(trainer.env.controlled_enemy)
            self.assertTrue(trainer.env.policy_opponent)
            self.assertIsNotNone(trainer.opponent_policy)
            self.assertEqual(summary["iterations"], 1)
            self.assertTrue(os.path.exists(os.path.join(tmp, "model.pt")))


if __name__ == "__main__":
    unittest.main()
