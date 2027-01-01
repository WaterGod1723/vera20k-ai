"""动态价值模式测试：逐单位采样、观察价值特征、奖励/统计按单位价值、旧权重热启动补零。"""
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
from ai.reward import RewardCalculator  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402
from environment.observation import observation_dims, value_feature_enabled  # noqa: E402
from environment.scenario import generate_scenario  # noqa: E402
from environment.torch_vec_env import TorchBattlefieldEnv  # noqa: E402
from environment.units import Team  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "attacker_shaped20_v11_bigmap_500k.yaml")


def dynamic_cfg():
    cfg = load_config(CFG_PATH)
    cfg["value"] = {
        "dynamic": True,
        "observe": True,
        "scale": 50.0,
        "multiplier_range": [0.5, 1.5],
    }
    cfg["training"]["device"] = "cpu"
    cfg["training"]["torch"]["device"] = "cpu"
    return cfg


def static_cfg():
    cfg = load_config(CFG_PATH)
    cfg.pop("value", None)
    return cfg


class TestDynamicValue(unittest.TestCase):
    def test_dynamic_samples_per_unit_value_and_keeps_static_mode_unchanged(self):
        cfg = dynamic_cfg()
        units = []
        for seed in range(20):
            sc = generate_scenario(cfg, seed=seed, name="mirror_mixed")
            units.extend(sc["units"])
            for u in sc["units"]:
                base = float(cfg["unit_types"][u["type"]].get("value", cfg["unit_types"][u["type"]].get("threat", 0.0)))
                self.assertIn("value", u)
                self.assertGreaterEqual(u["value"], base * 0.5 - 1e-9)
                self.assertLessEqual(u["value"], base * 1.5 + 1e-9)
                self.assertAlmostEqual(u["value"], base * u["value_multiplier"])
        tanks = [u["value"] for u in units if u["type"] == "tank"]
        self.assertGreater(max(tanks) - min(tanks), 0.1, "同类型不同单位应抽到不同价值")
        # mobile_range：机动单位价值与类型解耦，独立从区间抽取；固定目标仍按基础价值倍率抖动
        cfg2 = dynamic_cfg()
        cfg2["value"]["mobile_range"] = [1.0, 8.0]
        sc2 = generate_scenario(cfg2, seed=7, name="mirror_mixed")
        mobile_vals = []
        for u in sc2["units"]:
            is_mobile = str(cfg2["unit_types"][u["type"]].get("category", "MOBILE")).upper() == "MOBILE"
            if is_mobile:
                self.assertTrue(1.0 <= u["value"] <= 8.0)
                mobile_vals.append(u["value"])
            else:
                base = float(cfg2["unit_types"][u["type"]].get("value", cfg2["unit_types"][u["type"]].get("threat", 0.0)))
                self.assertTrue(base * 0.5 - 1e-9 <= u["value"] <= base * 1.5 + 1e-9)
        self.assertGreater(len(mobile_vals), 2)
        self.assertGreater(max(mobile_vals) - min(mobile_vals), 0.5)
        # 静态模式不带 value 字段，保持旧行为与随机序列
        sc_static = generate_scenario(static_cfg(), seed=7, name="mirror_mixed")
        self.assertTrue(all("value" not in u for u in sc_static["units"]))

    def test_observation_dims_and_value_feature_cpu_torch_parity(self):
        cfg = dynamic_cfg()
        self.assertTrue(value_feature_enabled(cfg))
        dims = observation_dims(cfg)
        self.assertEqual(dims["friendly_dim"], 12 + dims["n_types"] + 1)
        self.assertEqual(dims["enemy_dim"], 9 + dims["n_types"] + 1)
        # 观察对照使用防守方视角（与 CPU 环境一致）；攻击方视角在奖励测试中单独验证
        cfg["training"]["controlled_team"] = "FRIENDLY"
        cfg["training"]["opponent_policy"] = False
        cpu = BattlefieldEnv(cfg, scenario_name="mirror_mixed")
        co, _ = cpu.reset(seed=7)
        vec = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="mirror_mixed", dtype="float64")
        to = vec.reset(seeds=[7])
        self.assertEqual(co["friendly"].shape[1], dims["friendly_dim"])
        self.assertEqual(co["enemy"].shape[1], dims["enemy_dim"])
        for key in ("friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"):
            np.testing.assert_allclose(co[key], to[key][0].cpu().numpy(), rtol=1e-6, atol=1e-6)
        # 观察最后一维归一化价值 = 单位实际价值 / value.scale；
        # 动态价值下同类型单位价值不同，观察中的价值列也必须不同
        enemy_vals = [u["value"] for u in generate_scenario(cfg, seed=7, name="mirror_mixed")["units"] if u["team"] is Team.ENEMY]
        self.assertTrue(enemy_vals)
        # 动态价值下同类型单位价值不同，观察中的价值列也必须不同
        attacker_slots = torch.nonzero(to["enemy_mask"][0]).flatten()
        observed = to["enemy"][0, attacker_slots, -1].cpu().numpy() * 50.0
        self.assertGreater(float(np.max(observed) - np.min(observed)), 0.1)

    def test_torch_reward_and_loss_metrics_use_unit_value(self):
        cfg = dynamic_cfg()
        cfg["scenario"]["friendly_count"] = 3
        cfg["scenario"]["enemy_count"] = 3
        cfg["training"]["controlled_team"] = "ENEMY"
        env = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
        env.reset(seeds=[7])
        prot = int(torch.nonzero(env.is_protected & env.alive[0])[0, 1])
        attacker = int(torch.nonzero(env.alive[0] & env.enemy_slot)[0, 0])
        env.value[0, attacker] = 2.75
        env.hp[0, prot] = 1.0
        env.x[0, attacker] = env.x[0, prot] + 1.0
        env.y[0, attacker] = env.y[0, prot]
        env.cd_remaining[0, attacker] = 0.0
        env.current[0, attacker] = prot
        env.assigned[0, attacker] = prot
        reward, _, _, _ = env._tick(
            torch.ones(1, dtype=torch.bool),
            0, 0, 0, 0, 0,
            r_enemy_value=1.0,
            r_own_loss_cost=1.0,
        )
        prot_value = float(env.value[0, prot])
        self.assertFalse(bool(env.alive[0, prot]))
        self.assertAlmostEqual(float(reward[0]), prot_value, places=6)
        self.assertAlmostEqual(float(env.ep_friendly_value_lost[0]), prot_value, places=6)
        self.assertAlmostEqual(float(env.ep_enemy_value_lost[0]), 0.0, places=6)

    def test_cpu_reward_calculator_uses_dynamic_event_value(self):
        cfg = dynamic_cfg()
        cfg["reward"].update(
            {
                "enemy_kill": 0.0,
                "high_threat_kill_bonus": 0.0,
                "friendly_loss": 0.0,
                "protected_target_lost": 0.0,
                "enemy_value": 1.0,
                "own_loss_cost": 1.0,
            }
        )
        calc = RewardCalculator(cfg)
        ev_enemy = {"type": "unit_died", "team": "ENEMY", "unit_type": "tank", "threat": 0.0, "value": 9.5}
        ev_friendly = {"type": "unit_died", "team": "FRIENDLY", "unit_type": "tank", "threat": 0.0, "value": 9.5}
        self.assertAlmostEqual(calc.step_reward([ev_enemy], 0.0), 9.5)
        self.assertAlmostEqual(calc.step_reward([ev_friendly], 0.0), -9.5)
        # 无 value 字段的旧事件回退到类型价值（tank=3）
        ev_old = {"type": "unit_died", "team": "ENEMY", "unit_type": "tank", "threat": 0.0}
        self.assertAlmostEqual(calc.step_reward([ev_old], 0.0), 3.0)

    def test_policy_warm_start_pads_value_feature_weights(self):
        old_cfg = static_cfg()
        old_cfg["model"]["transformer"]["rnn"] = {"enabled": True, "team": "ENEMY"}
        new_cfg = dynamic_cfg()
        new_cfg["model"]["transformer"]["rnn"] = {"enabled": True, "team": "ENEMY"}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "old_static.pt")
            old = Policy(old_cfg, team="ENEMY")
            old.save(path)
            new = Policy(new_cfg, team="ENEMY")
            payload = new.load(path)
            self.assertTrue(new.use_value_obs)
            self.assertTrue(bool(payload.get("rnn")))
            f_w = new.net.f_proj[0].weight.detach()
            e_w = new.net.e_proj[0].weight.detach()
            self.assertTrue(torch.all(f_w[:, -1] == 0.0))
            self.assertTrue(torch.all(e_w[:, -1] == 0.0))
            # 新保存的检查点记录价值特征元数据
            new_path = os.path.join(tmp, "new_dynamic.pt")
            new.save(new_path)
            loaded = Policy(new_cfg, team="ENEMY")
            payload2 = loaded.load(new_path)
            self.assertTrue(bool(payload2.get("observe_value")))
            self.assertTrue(torch.equal(loaded.net.f_proj[0].weight, f_w))


if __name__ == "__main__":
    unittest.main()
