"""方向移动动作测试：CPU/向量化环境动作掩码、方向移动与前方单位阻挡、策略动作头兼容。"""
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
from environment.action import n_direction_actions  # noqa: E402
from environment.battlefield import Battlefield  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402
from environment.torch_vec_env import TorchBattlefieldEnv  # noqa: E402
from environment.units import Team  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "warning_d7.yaml")
KEYS = ["friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"]
TERM_MAP = {"win": 0, "lose": 1, "breakthrough": 2, "timeout": 3}


def direction_cfg():
    cfg = load_config(CFG_PATH)
    cfg["action"]["move_directions_deg"] = [0, 90, 180, 270]
    cfg["action"]["direction_block_distance"] = 4.0
    cfg["action"]["direction_block_half_width"] = 1.0
    return cfg


class TestDirectionMovement(unittest.TestCase):
    def test_direction_blocked_by_friendly_and_enemy_then_resumes(self):
        cfg = direction_cfg()
        cfg["simulation"]["enemy_advance"] = False
        field = Battlefield(cfg)
        u = field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
        friend = field.create_unit(Team.FRIENDLY, "tank", 3.0, 0.0)
        field.apply_direction_commands([(u.id, 0)])  # 向东
        field.tick(0.1)
        self.assertAlmostEqual(u.x, 0.0, places=9, msg="前方己方单位在阻挡范围内时不能前进")
        # 侧向超出半宽不再阻挡
        friend.x, friend.y = 3.0, 2.0
        field.tick(0.1)
        self.assertGreater(u.x, 0.0)
        # 前方换成敌方单位同样阻挡
        u.x, u.y = 0.0, 0.0
        friend.x, friend.y = 20.0, 20.0
        enemy = field.create_unit(Team.ENEMY, "tank", 2.0, 0.0)
        field.tick(0.1)
        self.assertAlmostEqual(u.x, 0.0, places=9, msg="前方敌方单位在阻挡范围内时不能前进")
        # 清除阻挡后恢复前进
        enemy.x, enemy.y = 20.0, 20.0
        field.tick(0.1)
        self.assertGreater(u.x, 0.0)

    def test_direction_command_and_target_are_mutually_exclusive(self):
        cfg = direction_cfg()
        field = Battlefield(cfg)
        u = field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
        e = field.create_unit(Team.ENEMY, "tank", 2.0, 0.0)
        field.apply_commands([(u.id, e.id)])
        self.assertEqual(u.current_target_id, e.id)
        self.assertIsNone(u.move_direction)
        field.apply_direction_commands([(u.id, 1)])
        self.assertIsNone(u.current_target_id)
        self.assertEqual(u.move_direction, 1)
        field.apply_commands([(u.id, e.id)])
        self.assertEqual(u.current_target_id, e.id)
        self.assertIsNone(u.move_direction)

    def test_cpu_env_action_mask_and_direction_step(self):
        cfg = direction_cfg()
        cfg["action"]["direction_block_distance"] = 0.0  # 本用例单独关闭阻挡，验证方向动作生效
        env = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        obs, _ = env.reset(seed=7)
        E = env.dims["max_enemy"]
        n_dir = n_direction_actions(cfg)
        self.assertEqual(n_dir, 4)
        self.assertEqual(env.action_space.nvec[0], E + 1 + n_dir)
        mask = obs["action_mask"]
        self.assertEqual(mask.shape, (env.dims["max_friendly"], E + 1 + n_dir))
        self.assertTrue(mask[0, E + 1 :].all())
        fid = int(obs["friendly_ids"][0])
        unit = env.field.units[fid]
        x0 = unit.x
        action = np.zeros(env.dims["max_friendly"], dtype=np.int64)
        action[0] = E + 1  # 方向 0（+x）
        env.step(action)
        self.assertIsNone(unit.current_target_id)
        self.assertEqual(unit.move_direction, 0)
        self.assertGreater(unit.x, x0)

    def test_torch_env_mask_and_direction_parity(self):
        cfg = direction_cfg()
        cfg["decision"]["trigger_events"] = []
        cpu = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        co, _ = cpu.reset(seed=7)
        vec = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
        vo = vec.reset(seeds=[7])
        F, E = vec.F, vec.E
        n_dir = vec.n_dir
        self.assertEqual(n_dir, 4)
        self.assertEqual(vo["action_mask"].shape, (1, F, E + 1 + n_dir))
        self.assertTrue(bool(vo["action_mask"][0, 0, E + 1 :].all()))
        for step in range(30):
            act = np.zeros(F, dtype=np.int64)
            alive = co["friendly_mask"]
            for i in range(F):
                if alive[i]:
                    act[i] = E + 1 + ((step + i) % n_dir)  # 各槽位轮流朝不同方向移动
            co, r_cpu, d_cpu, info_cpu = cpu.step(act)
            vo, r_vec, d_vec, info_vec = vec.step(torch.as_tensor(act)[None, :])
            self.assertTrue(np.allclose(r_cpu, float(r_vec[0]), atol=5e-3), "step %d reward" % step)
            self.assertEqual(bool(d_cpu), bool(d_vec[0]))
            if d_cpu:
                self.assertEqual(int(info_vec["done_reason"][0]), TERM_MAP[info_cpu["terminal_reason"]])
                break
            for k in KEYS:
                is_bool = k in ("friendly_mask", "enemy_mask", "action_mask")
                a = np.asarray(co[k], bool if is_bool else np.float32)
                b = vo[k][0].cpu().numpy()
                if is_bool:
                    self.assertTrue(np.array_equal(a, b), "step %d %s mismatch" % (step, k))
                elif k == "friendly":
                    aa = np.delete(a, [10, 11], axis=1)
                    bb = np.delete(b, [10, 11], axis=1)
                    self.assertTrue(np.allclose(aa, bb, atol=2e-3), "step %d friendly" % step)
                else:
                    self.assertTrue(np.allclose(a, b, atol=2e-3), "step %d %s" % (step, k))

    def test_attacker_mode_direction_actions(self):
        cfg = direction_cfg()
        cfg["training"]["controlled_team"] = "ENEMY"
        env = TorchBattlefieldEnv(cfg, 2, device="cpu", scenario_name="tank_vs_tank", seed=7)
        obs = env.reset(seeds=[7, 8])
        self.assertEqual(obs["action_mask"].shape, (2, env.E, env.F + 1 + env.n_dir))
        self.assertEqual(env.opp_obs["action_mask"].shape, (2, env.F, env.E + 1 + env.n_dir))
        actions = torch.zeros(2, env.E, dtype=torch.long)
        actions[0, 0] = env.F + 1 + 2  # 敌方槽位 0 向 -x（西）移动
        opp_actions = torch.zeros(2, env.F, dtype=torch.long)
        x0 = env.x[0, env.F].item()
        env.step(actions, opponent_actions=opp_actions)
        self.assertLess(env.x[0, env.F].item(), x0)

    def test_policy_supports_direction_actions_and_old_checkpoint(self):
        old_cfg = load_config(CFG_PATH)
        new_cfg = direction_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "old.pt")
            old_policy = Policy(old_cfg)
            old_policy.save(path)
            policy = Policy(new_cfg)
            policy.load(path)  # 旧权重缺少方向动作头，应允许加载
            self.assertFalse(policy.direction_head_loaded)
            env = BattlefieldEnv(new_cfg, scenario_name="tank_vs_tank")
            obs, _ = env.reset(seed=7)
            self.assertEqual(obs["action_mask"].shape[-1], new_cfg["action"]["max_enemy_slots"] + 1 + 4)
            batch = {k: obs[k][None, ...] for k in KEYS}
            E = new_cfg["action"]["max_enemy_slots"]
            for _ in range(10):
                out = policy.act_tensors(batch, deterministic=False)
                valid_actions = out["actions"][0][obs["friendly_mask"]]
                self.assertTrue(int(valid_actions.max()) <= E, "旧权重应屏蔽方向动作列")
            # 新权重带方向头，加载后允许方向动作
            new_path = os.path.join(tmp, "new.pt")
            policy.save(new_path)
            reloaded = Policy(new_cfg)
            reloaded.load(new_path)
            self.assertTrue(reloaded.direction_head_loaded)
            out = reloaded.act_tensors(batch, deterministic=True, allow_directions=True)
            self.assertEqual(tuple(out["actions"].shape), (1, policy.F))

    def test_defender_mode_direction_actions(self):
        cfg = direction_cfg()
        cfg["action"]["direction_block_distance"] = 0.0
        cfg["training"]["controlled_team"] = "FRIENDLY"
        cfg["training"]["opponent_policy"] = True
        env = TorchBattlefieldEnv(cfg, 2, device="cpu", scenario_name="tank_vs_tank", seed=7)
        obs = env.reset(seeds=[7, 8])
        self.assertEqual(obs["action_mask"].shape, (2, env.F, env.E + 1 + env.n_dir))
        self.assertEqual(env.opp_obs["action_mask"].shape, (2, env.E, env.F + 1 + env.n_dir))
        actions = torch.zeros(2, env.F, dtype=torch.long)
        actions[0, 0] = env.E + 1 + 1  # 己方槽位 0 向 +y 移动
        opp_actions = torch.zeros(2, env.E, dtype=torch.long)
        y0 = env.y[0, 0].item()
        env.step(actions, opponent_actions=opp_actions)
        self.assertGreater(env.y[0, 0].item(), y0)

    def test_defender_direction_trainer_smoke(self):
        from ai.torch_trainer import TorchPPOTrainer
        cfg = direction_cfg()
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
            self.assertTrue(trainer.opponent_allow_directions)
            self.assertTrue(trainer.opponent_policy.direction_head_loaded)
            self.assertEqual(trainer.policy.net.direction_head.out_features, 4)
            self.assertEqual(summary["iterations"], 1)

    def test_direction_trainer_smoke(self):
        from ai.torch_trainer import TorchPPOTrainer
        cfg = direction_cfg()
        cfg["training"]["device"] = "cpu"
        cfg["training"]["torch"]["device"] = "cpu"
        cfg["training"]["num_envs"] = 2
        cfg["training"]["rollout_steps"] = 2
        cfg["training"]["total_timesteps"] = 4
        cfg["training"]["minibatch_size"] = 4
        cfg["training"]["update_epochs"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            trainer = TorchPPOTrainer(cfg, tmp)
            summary = trainer.train()
            self.assertEqual(summary["iterations"], 1)
            self.assertEqual(trainer.policy.net.direction_head.out_features, 4)


if __name__ == "__main__":
    unittest.main()
