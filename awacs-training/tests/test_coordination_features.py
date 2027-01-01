"""协调观察特征、价值加权伤害/溢出惩罚奖励与对手池训练测试。"""
import copy
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ai.policy import Policy  # noqa: E402
from ai.torch_trainer import TorchPPOTrainer  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402
from environment.observation import coordination_feature_enabled, observation_dims  # noqa: E402
from environment.torch_vec_env import TorchBattlefieldEnv  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "attacker_shaped20_v15_league_reward_1m.yaml")


def coord_cfg():
    cfg = load_config(CFG_PATH)
    cfg["training"]["device"] = "cpu"
    cfg["training"]["torch"]["device"] = "cpu"
    return cfg


class TestCoordinationFeatures(unittest.TestCase):
    def test_observation_dims_and_cpu_torch_parity(self):
        cfg = coord_cfg()
        self.assertTrue(coordination_feature_enabled(cfg))
        dims = observation_dims(cfg)
        self.assertEqual(dims["friendly_dim"], 12 + dims["n_types"] + 1 + 1)
        self.assertEqual(dims["enemy_dim"], 9 + dims["n_types"] + 1 + 2)
        cfg["training"]["controlled_team"] = "FRIENDLY"
        cfg["training"]["opponent_policy"] = False
        cpu = BattlefieldEnv(cfg, scenario_name="mirror_mixed")
        co, _ = cpu.reset(seed=778998)
        vec = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="mirror_mixed", dtype="float64")
        to = vec.reset(seeds=[778998])
        for key in ("friendly", "friendly_mask", "enemy", "enemy_mask", "global"):
            np.testing.assert_allclose(co[key], to[key][0].cpu().numpy(), rtol=1e-5, atol=1e-6)
        self.assertTrue(np.array_equal(co["action_mask"], to["action_mask"][0].cpu().numpy()))
        # 手动指派目标后协调特征应出现非零（己方目标槽位、敌方重叠目标数与最近距离）
        own_slots = torch.nonzero(vec.alive[0] & torch.as_tensor(vec.friendly_slot, device=vec.device)).flatten()
        enemy_slots = torch.nonzero(vec.alive[0] & torch.as_tensor(vec.enemy_slot, device=vec.device)).flatten()
        vec.current[0, own_slots[0]] = int(enemy_slots[0])
        vec.current[0, own_slots[1]] = int(enemy_slots[0])
        obs_after = vec._observe()
        self.assertTrue(float(obs_after["friendly"][0, :, -1].abs().max()) > 0.0)
        self.assertTrue(float(obs_after["enemy"][0, :, -2].abs().max()) > 0.0)
        self.assertTrue(float(obs_after["enemy"][0, :, -1].abs().max()) > 0.0)

    def test_policy_warm_start_pads_coordination_columns(self):
        old_cfg = coord_cfg()
        old_cfg["observation"] = {"coordination": False}
        new_cfg = coord_cfg()
        old = Policy(old_cfg, team="ENEMY")
        new = Policy(new_cfg, team="ENEMY")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "old.pt")
            old.save(path)
            new.load(path)
        # 老权重输入维度较少：己方补 1 列（coord），敌方补 2 列（重叠目标+最近距离）
        f_w = new.net.f_proj[0].weight.detach()
        e_w = new.net.e_proj[0].weight.detach()
        self.assertTrue(torch.all(f_w[:, -1] == 0.0))
        self.assertTrue(torch.all(e_w[:, -2:] == 0.0))
        self.assertEqual(new.net.f_proj[0].in_features, observation_dims(new_cfg)["friendly_dim"])
        self.assertEqual(new.net.e_proj[0].in_features, observation_dims(new_cfg)["enemy_dim"])

    def test_damage_value_and_overkill_rewards(self):
        cfg = coord_cfg()
        cfg["scenario"]["friendly_count"] = 4
        cfg["scenario"]["enemy_count"] = 2
        cfg["training"]["controlled_team"] = "ENEMY"
        env = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
        env.reset(seeds=[7])
        prot = int(torch.nonzero(env.is_protected & env.alive[0])[0, 1])
        attackers = torch.nonzero(env.alive[0] & env.enemy_slot).flatten()
        a0, a1 = int(attackers[0]), int(attackers[1])
        env.max_hp[0, prot] = 100.0
        env.hp[0, prot] = 10.0
        env.value[0, prot] = 20.0
        for a in (a0, a1):
            env.x[0, a] = env.x[0, prot] + 1.0
            env.y[0, a] = env.y[0, prot]
            env.damage[0, a] = 15.0
            env.cd_remaining[0, a] = 0.0
            env.current[0, a] = prot
            env.assigned[0, a] = prot
            env.dir_index[0, a] = -1
        reward, _, _, _ = env._tick(
            torch.ones(1, dtype=torch.bool),
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0,
            r_damage_value=1.0,
            r_overkill=1.0,
        )
        # 有效伤害 10 * (20/100)=2；两单位合计伤害 30，溢出 20 扣 20
        self.assertAlmostEqual(float(reward[0]), 2.0 - 20.0, places=6)

    def test_opponent_pool_training_step(self):
        cfg = coord_cfg()
        small = os.path.join(ROOT, "configs", "attacker_shaped20_v14_geometry_secondary15_500k.yaml")
        src = load_config(small)
        src["training"]["device"] = "cpu"
        src["training"]["torch"]["device"] = "cpu"
        src["observation"] = {"coordination": False}
        with tempfile.TemporaryDirectory() as tmp:
            opp_path = os.path.join(tmp, "opp.pt")
            Policy(src, team="FRIENDLY").save(opp_path)
            cfg["training"].update(
                {
                    "sim_backend": "torch",
                    "device": "cpu",
                    "opponent_model": opp_path,
                    "opponent_models": [opp_path, opp_path],
                    "init_model": None,
                    "total_timesteps": 32,
                    "num_envs": 4,
                    "rollout_steps": 4,
                    "minibatch_size": 8,
                    "update_epochs": 1,
                    "log_interval": 1,
                    "save_interval": 100,
                }
            )
            cfg["training"]["torch"]["dtype"] = "float32"
            trainer = TorchPPOTrainer(cfg, os.path.join(tmp, "out"))
            self.assertEqual(len(trainer.opponent_policies), 2)
            summary = trainer.train()
            self.assertGreaterEqual(int(summary["total_timesteps"]), 32)


if __name__ == "__main__":
    unittest.main()
