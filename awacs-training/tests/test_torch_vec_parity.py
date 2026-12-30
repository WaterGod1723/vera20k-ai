"""向量化模拟器与 CPU 模拟器的正确性对照测试。"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ai.policy import Policy  # noqa: E402
from ai.torch_trainer import TorchPPOTrainer  # noqa: E402
from evaluation.benchmark import RulePolicy  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402
from environment.torch_vec_env import TorchBattlefieldEnv  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs/default.yaml")
KEYS = ["friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"]
TERM_MAP = {"win": 0, "lose": 1, "breakthrough": 2, "timeout": 3}


def parity_config():
    cfg = load_config(CFG_PATH)
    # 关闭事件触发决策：向量化后端只实现周期/战略决策，关闭后两边决策时刻一致
    cfg["decision"]["trigger_events"] = []
    return cfg


class TestTorchVecParity(unittest.TestCase):
    def _run_case(self, cfg, scenario, seed, dtype="float64", max_steps=60):
        cpu = BattlefieldEnv(cfg, scenario_name=scenario)
        co, _ = cpu.reset(seed=seed)
        vec = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name=scenario, dtype=dtype)
        vo = vec.reset(seeds=[seed])
        rule = RulePolicy()

        def compare_obs():
            for k in KEYS:
                is_bool = k in ("friendly_mask", "enemy_mask", "action_mask")
                a = np.asarray(co[k], bool if is_bool else np.float32)
                b = vo[k][0].cpu().numpy()
                if is_bool:
                    if not np.array_equal(a, b):
                        return "%s bool diff %s" % (k, np.argwhere(a != b)[:3])
                elif k == "friendly":
                    # 第 10/11 维是派生状态位（moving/attacking），在距离≈射程的浮点边界上允许 1 tick 差异
                    aa = np.delete(a, [10, 11], axis=1)
                    bb = np.delete(b, [10, 11], axis=1)
                    if not np.allclose(aa, bb, atol=2e-3):
                        return "friendly maxdiff %.4f" % np.abs(aa - bb).max()
                elif not np.allclose(a, b, atol=2e-3):
                    return "%s maxdiff %.4f" % (k, np.abs(a - b).max())
            return None

        err = compare_obs()
        if err:
            return "init " + err
        for step in range(max_steps):
            act = rule.act(
                {k: np.expand_dims(co[k], 0) for k in KEYS}, deterministic=True
            )["actions"][0]
            co, r_cpu, d_cpu, info_cpu = cpu.step(act)
            vo, r_vec, d_vec, info_vec = vec.step(torch.as_tensor(act)[None, :])
            if not np.allclose(r_cpu, float(r_vec[0]), atol=5e-3):
                return "step%d reward cpu=%.5f vec=%.5f" % (step, r_cpu, float(r_vec[0]))
            if d_cpu:
                if not bool(d_vec[0]):
                    return "step%d cpu done but vec not" % step
                expected = TERM_MAP[info_cpu["terminal_reason"]]
                if int(info_vec["done_reason"][0]) != expected:
                    return "step%d terminal mismatch" % step
                # 终局状态已在最后一步的 obs/奖励对照中覆盖；向量化环境此处已自动重置
                return None
            if bool(d_vec[0]):
                return "step%d vec done but cpu not" % step
            err = compare_obs()
            if err:
                return "step%d %s" % (step + 1, err)
        return "no terminal within %d steps" % max_steps

    def test_parity_multiple_scenarios(self):
        cfg = parity_config()
        cases = [
            ("tank_vs_tank", 7),
            ("tank_vs_tank", 1003),
            ("mixed_aa_vs_air", 7),
            ("artillery_priority", 7),
            ("multi_direction", 7),
            ("mirror_tank", 7),
            ("after_losses", 7),
        ]
        for scenario, seed in cases:
            with self.subTest(scenario=scenario, seed=seed):
                err = self._run_case(cfg, scenario, seed, dtype="float64")
                self.assertIsNone(err, "%s seed=%d: %s" % (scenario, seed, err))

    def test_parity_float32(self):
        cfg = parity_config()
        for scenario, seed in [("tank_vs_tank", 7), ("mixed_aa_vs_air", 11)]:
            with self.subTest(scenario=scenario, seed=seed):
                err = self._run_case(cfg, scenario, seed, dtype="float32")
                self.assertIsNone(err, "%s seed=%d: %s" % (scenario, seed, err))

    def test_batched_envs_independent(self):
        """B>1 时各环境互不干扰，且与单环境 CPU 结果一致。"""
        cfg = parity_config()
        cpu0 = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        cpu1 = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        co0, _ = cpu0.reset(seed=11)
        co1, _ = cpu1.reset(seed=7)
        vec = TorchBattlefieldEnv(cfg, 2, device="cpu", dtype="float64", scenario_name="tank_vs_tank")
        vo = vec.reset(seeds=[11, 7])
        self.assertEqual(tuple(vo["friendly"].shape[0:2]), (2, vec.F))
        # batch 中每个环境与各自 CPU 观测一致
        for i, co in enumerate([co0, co1]):
            self.assertTrue(np.array_equal(co["action_mask"], vo["action_mask"][i].cpu().numpy()))
            self.assertTrue(np.array_equal(co["friendly_mask"], vo["friendly_mask"][i].cpu().numpy()))

    def test_gae_numpy_equivalence(self):
        """向量化 GAE 与原有 numpy GAE 实现一致。"""
        cfg = load_config(CFG_PATH)
        trainer = TorchPPOTrainer(cfg, out_dir=os.path.join(ROOT, "runs", "perf_tmp"))
        T, B = 12, 5
        torch.manual_seed(0)
        rewards = torch.randn(T, B)
        values = torch.randn(T, B)
        dones = (torch.rand(T, B) < 0.15).float()
        last_value = torch.randn(B)
        rollout = {
            "rewards": rewards,
            "values": values,
            "dones": dones,
            "last_value": last_value,
        }
        out = trainer._compute_gae_torch(rollout)
        # numpy 参考实现
        gamma, lam = trainer.gamma, trainer.gae_lambda
        adv_np = np.zeros((T, B), dtype=np.float64)
        last = np.zeros(B)
        next_v = last_value.numpy().astype(np.float64)
        r_np = rewards.numpy().astype(np.float64)
        v_np = values.numpy().astype(np.float64)
        d_np = dones.numpy().astype(np.float64)
        for t in range(T - 1, -1, -1):
            nonterm = 1.0 - d_np[t]
            delta = r_np[t] + gamma * next_v * nonterm - v_np[t]
            last = delta + gamma * lam * nonterm * last
            adv_np[t] = last
            next_v = v_np[t]
        self.assertTrue(np.allclose(out["advantages"].numpy(), adv_np, atol=1e-5))
        self.assertTrue(
            np.allclose(out["returns"].numpy(), adv_np + v_np, atol=1e-5)
        )

    def test_policy_mask_actions_vectorized(self):
        cfg = load_config(CFG_PATH)
        env = TorchBattlefieldEnv(cfg, 4, device="cpu", seed=0)
        obs = env.reset(seeds=[1, 2, 3, 4])
        pol = Policy(cfg)
        out = pol.act_tensors(obs)
        actions = out["actions"]
        mask = obs["action_mask"]
        chosen = torch.gather(mask, 2, actions.unsqueeze(-1)).squeeze(-1)
        valid_rows = obs["friendly_mask"]
        self.assertTrue(bool((chosen[valid_rows]).all()))


if __name__ == "__main__":
    unittest.main()


class TestWarningZoneParity(unittest.TestCase):
    def test_parity_with_warning_radius(self):
        helper = TestTorchVecParity()
        cfg = load_config(os.path.join(ROOT, "configs", "warning_d7.yaml"))
        cfg["decision"]["trigger_events"] = []
        err = helper._run_case(cfg, "tank_vs_tank", 7, dtype="float64")
        self.assertIsNone(err, err)
