"""防守方 RNN 记忆模块测试：按阵营启用、隐藏状态传递、权重兼容与训练冒烟。"""
import copy
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from ai.policy import Policy  # noqa: E402
from ai.torch_trainer import TorchPPOTrainer  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.torch_vec_env import TorchBattlefieldEnv  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "warning_d7.yaml")


def rnn_cfg():
    cfg = load_config(CFG_PATH)
    cfg["model"]["transformer"]["rnn"] = {"enabled": True, "team": "FRIENDLY"}
    cfg["training"]["device"] = "cpu"
    cfg["training"]["torch"]["device"] = "cpu"
    return cfg


class TestRNNMemory(unittest.TestCase):
    def _obs(self, cfg):
        env = TorchBattlefieldEnv(cfg, 2, device="cpu", scenario_name="mirror_mixed", seed=7)
        return env.reset(seeds=[7, 8])

    def test_rnn_enabled_only_for_configured_team(self):
        cfg = rnn_cfg()
        defender = Policy(cfg, team="FRIENDLY")
        attacker = Policy(cfg, team="ENEMY")
        self.assertTrue(defender.use_rnn)
        self.assertFalse(attacker.use_rnn)
        obs = self._obs(cfg)
        h0 = defender.init_hidden(2)
        self.assertEqual(tuple(h0.shape), (2, defender.net.d))
        out1 = defender.act_tensors(obs, deterministic=True, hidden=h0)
        self.assertIsNotNone(out1["hidden"])
        self.assertGreater(float(out1["hidden"].abs().sum()), 0.0)
        out2 = defender.act_tensors(obs, deterministic=True, hidden=out1["hidden"])
        self.assertFalse(torch.allclose(out1["hidden"], out2["hidden"]))
        att_out = attacker.act_tensors(obs, deterministic=True)
        self.assertIsNone(att_out["hidden"])

    def test_rnn_save_load_and_cross_config(self):
        cfg = rnn_cfg()
        pol = Policy(cfg, team="FRIENDLY")
        obs = self._obs(cfg)
        out = pol.act_tensors(obs, deterministic=True, hidden=pol.init_hidden(2))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rnn.pt")
            pol.save(path)
            reloaded = Policy(cfg, team="FRIENDLY")
            reloaded.load(path)
            self.assertTrue(reloaded.use_rnn)
            out2 = reloaded.act_tensors(obs, deterministic=True, hidden=reloaded.init_hidden(2))
            self.assertTrue(torch.equal(out["actions"], out2["actions"]))
            self.assertTrue(torch.allclose(out["hidden"], out2["hidden"]))
            # 规则配置未声明 RNN 时，加载含记忆权重的检查点应自动启用 RNN
            cfg2 = copy.deepcopy(cfg)
            cfg2["model"]["transformer"]["rnn"]["enabled"] = False
            auto = Policy(cfg2, team="FRIENDLY")
            auto.load(path)
            self.assertTrue(auto.use_rnn)
            out3 = auto.act_tensors(obs, deterministic=True, hidden=auto.init_hidden(2))
            self.assertTrue(torch.equal(out["actions"], out3["actions"]))
            # 旧（非 RNN）权重加载到 RNN 策略：记忆模块按初始化值补充
            old = Policy(cfg2, team="FRIENDLY")
            old_path = os.path.join(tmp, "old.pt")
            old.save(old_path)
            fresh = Policy(cfg, team="FRIENDLY")
            fresh.load(old_path)
            self.assertTrue(fresh.use_rnn)
            self.assertIsNotNone(fresh.act_tensors(obs, deterministic=True)["hidden"])

    def test_attacker_rnn_and_rnn_opponent_autoload(self):
        cfg = rnn_cfg()
        cfg["model"]["transformer"]["rnn"]["team"] = "ENEMY"
        attacker = Policy(cfg, team="ENEMY")
        defender_non_rnn = Policy(cfg, team="FRIENDLY")
        self.assertTrue(attacker.use_rnn)
        self.assertFalse(defender_non_rnn.use_rnn)
        obs = self._obs(cfg)
        h0 = attacker.init_hidden(2)
        out = attacker.act_tensors(obs, deterministic=True, hidden=h0)
        self.assertIsNotNone(out["hidden"])
        self.assertGreater(float(out["hidden"].abs().sum()), 0.0)
        # 攻击方 RNN 权重保存后可在同配置下恢复并复现动作
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "attacker_rnn.pt")
            attacker.save(path)
            reloaded = Policy(cfg, team="ENEMY")
            reloaded.load(path)
            self.assertTrue(reloaded.use_rnn)
            out2 = reloaded.act_tensors(obs, deterministic=True, hidden=reloaded.init_hidden(2))
            self.assertTrue(torch.equal(out["actions"], out2["actions"]))
            self.assertTrue(torch.allclose(out["hidden"], out2["hidden"]))
            # 攻击方训练配置（rnn.team=ENEMY）加载含记忆权重的防守方检查点时，
            # 对手按检查点自动启用 RNN，不会被配置中的 ENEMY 阵营过滤掉
            dcfg = rnn_cfg()  # rnn.team=FRIENDLY
            dpol = Policy(dcfg, team="FRIENDLY")
            dpath = os.path.join(tmp, "defender_rnn.pt")
            dpol.save(dpath)
            opp = Policy(cfg, team="FRIENDLY")
            self.assertFalse(opp.use_rnn)
            opp.load(dpath)
            self.assertTrue(opp.use_rnn)
            self.assertIsNotNone(opp.act_tensors(obs, deterministic=True)["hidden"])

    def test_attacker_v11_config_rnn_and_force_ranges(self):
        cfg_path = os.path.join(ROOT, "configs", "attacker_shaped20_v11_bigmap_500k.yaml")
        cfg = load_config(cfg_path)
        cfg["training"]["device"] = "cpu"
        cfg["training"]["torch"]["device"] = "cpu"
        self.assertEqual(cfg["model"]["transformer"]["rnn"], {"enabled": True, "team": "ENEMY"})
        self.assertTrue(Policy(cfg, team="ENEMY").use_rnn)
        self.assertFalse(Policy(cfg, team="FRIENDLY").use_rnn)
        # 训练兵力随机区间必须同时覆盖攻方少于、等于、多于守方
        from environment.scenario import generate_scenario  # noqa: E402
        from environment.units import Team  # noqa: E402

        smaller = equal = larger = False
        for seed in range(1000, 1300):
            sc = generate_scenario(cfg, seed=seed, name="random")
            n_def = sum(
                1 for u in sc["units"]
                if u["team"] is Team.FRIENDLY and u["type"] not in ("protected_target", "secondary_target")
            )
            n_att = sum(1 for u in sc["units"] if u["team"] is Team.ENEMY)
            self.assertTrue(10 <= n_def <= 16)
            self.assertTrue(6 <= n_att <= 20)
            smaller |= n_att < n_def
            equal |= n_att == n_def
            larger |= n_att > n_def
        self.assertTrue(smaller and equal and larger)

    def test_rnn_trainer_smoke(self):
        cfg = rnn_cfg()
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
            opp = Policy(cfg, team="ENEMY")
            opp_path = os.path.join(tmp, "opp.pt")
            opp.save(opp_path)
            cfg["training"]["opponent_model"] = opp_path
            cfg["training"]["init_model"] = None
            trainer = TorchPPOTrainer(cfg, tmp)
            summary = trainer.train()
            self.assertTrue(trainer.policy.use_rnn)
            self.assertFalse(trainer.opponent_policy.use_rnn)
            self.assertEqual(summary["iterations"], 1)
            self.assertTrue(os.path.exists(os.path.join(tmp, "model.pt")))


if __name__ == "__main__":
    unittest.main()
