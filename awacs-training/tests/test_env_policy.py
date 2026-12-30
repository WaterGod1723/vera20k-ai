import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from ai.policy import Policy  # noqa: E402
from evaluation.benchmark import RandomPolicy, run_episode  # noqa: E402
from scheduler.decision_scheduler import DecisionScheduler  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "default.yaml")


class TestScheduler(unittest.TestCase):
    def test_periodic_event_and_merge(self):
        cfg = load_config(CFG_PATH)
        sched = DecisionScheduler(cfg)
        sched.mark_decided(0.0, "initial")
        self.assertFalse(sched.should_decide(1.0)[0])
        # 事件触发（经 cooldown 后）
        sched.notify([{"type": "unit_died", "team": "FRIENDLY"}])
        sched.last_event_decision_time = -10.0
        ok, reason = sched.should_decide(1.0)
        self.assertTrue(ok)
        self.assertEqual(reason, "event")
        sched.mark_decided(1.0, "event")
        self.assertEqual(sched.pending_events, 0)
        # 周期触发
        sched.mark_decided(2.0, "periodic")
        ok, reason = sched.should_decide(4.0)
        self.assertTrue(ok)
        self.assertEqual(reason, "periodic")
        # 战略触发
        sched.mark_decided(10.0, "strategic")
        ok, reason = sched.should_decide(20.0)
        self.assertTrue(ok)
        self.assertEqual(reason, "strategic")


class TestEnvironment(unittest.TestCase):
    def test_env_episode_with_random_policy(self):
        cfg = load_config(CFG_PATH)
        env = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        ep = run_episode(RandomPolicy(), env, seed=7)
        self.assertIn(ep["terminal_reason"], ["win", "lose", "breakthrough", "timeout"])
        self.assertGreater(ep["decisions"], 0)
        self.assertEqual(ep["invalid_commands"], 0)
        self.assertEqual(ep["invalid_switches"], 0)

    def test_policy_actions_respect_mask(self):
        cfg = load_config(CFG_PATH)
        env = BattlefieldEnv(cfg, scenario_name="mixed_aa_vs_air")
        policy = Policy(cfg)
        np.random.seed(0)
        obs, _ = env.reset(seed=11)
        for _ in range(3):
            batch = {k: obs[k][None, ...] for k in ["friendly", "friendly_mask", "enemy", "enemy_mask", "global", "action_mask"]}
            out = policy.act(batch)
            actions = out["actions"][0]
            mask = obs["action_mask"]
            for i, fm in enumerate(obs["friendly_mask"]):
                if fm:
                    self.assertTrue(mask[i, actions[i]], "策略选中了非法动作")
            obs, reward, done, info = env.step(actions)
            if done:
                break
        self.assertTrue(np.isfinite(reward))


if __name__ == "__main__":
    unittest.main()
