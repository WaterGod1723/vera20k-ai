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
from environment.torch_vec_env import TERM_LOSE, TorchBattlefieldEnv  # noqa: E402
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
        # 固定 3 对 3 以沿用该等价性用例的原始编制（Web 默认编制已改为 20 对 16）
        cfg["scenario"]["friendly_count"] = 3
        cfg["scenario"]["enemy_count"] = 3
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

    def test_attacker_outside_warning_reward_both_perspectives(self):
        cfg = load_config(CFG_PATH)
        cfg["reward"]["attacker_outside_warning"] = 0.2
        calc = RewardCalculator(cfg)
        self.assertAlmostEqual(
            calc.step_reward([{"type": "enemy_outside_warning", "count": 3, "dt": 0.1}], 0.0),
            0.2 * 3 * 0.1,
        )
        for team, expected in (("ENEMY", -0.2 * 20 * 0.1), ("FRIENDLY", 0.2 * 20 * 0.1)):
            with self.subTest(team=team):
                cfg2 = copy.deepcopy(cfg)
                cfg2["training"]["controlled_team"] = team
                env = TorchBattlefieldEnv(cfg2, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
                env.reset(seeds=[7])
                reward, _, _, _ = env._tick(
                    torch.ones(1, dtype=torch.bool),
                    0, 0, 0, 0, 0,
                    r_attacker_outside=0.2,
                )
                self.assertAlmostEqual(float(reward[0]), expected, places=6)

    def test_value_based_kill_reward_and_time_rewards_both_perspectives(self):
        cfg = load_config(CFG_PATH)
        cfg["reward"].update(
            {
                "enemy_kill": 0.0,
                "high_threat_kill_bonus": 0.0,
                "friendly_loss": 0.0,
                "win_bonus": 0.0,
                "lose_penalty": 0.0,
                "defend_fail": 0.0,
                "time_penalty_per_second": 0.0,
                "normalize": False,
            }
        )
        cfg["unit_types"]["protected_target"]["value"] = 50.0
        cfg["unit_types"]["secondary_target"]["value"] = 5.0
        cfg["reward"]["enemy_value"] = 1.0
        cfg["reward"]["own_loss_cost"] = 1.0
        calc = RewardCalculator(cfg)
        # 防守方视角：击毁敌方单位 +价值，损失己方单位 -价值
        self.assertAlmostEqual(
            calc.step_reward([{"type": "unit_died", "team": "ENEMY", "unit_type": "tank", "threat": 0.0}], 0.0),
            float(cfg["unit_types"]["tank"].get("value", cfg["unit_types"]["tank"].get("threat", 0.0))),
        )
        self.assertAlmostEqual(
            calc.step_reward([{"type": "unit_died", "team": "FRIENDLY", "unit_type": "protected_target", "threat": 0.0}], 0.0),
            -50.0,
        )
        # 防守方防守时间奖励
        cfg["reward"]["defender_time_bonus"] = 0.5
        calc = RewardCalculator(cfg)
        self.assertAlmostEqual(calc.step_reward([], 10.0), 5.0)

        for team, expected in (("ENEMY", 50.0), ("FRIENDLY", -50.0)):
            with self.subTest(team=team):
                cfg2 = copy.deepcopy(cfg)
                cfg2["training"]["controlled_team"] = team
                env = TorchBattlefieldEnv(cfg2, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
                env.reset(seeds=[7])
                prot = int(torch.nonzero(env.is_protected & env.alive[0])[0, 1])
                attacker = int(torch.nonzero(env.alive[0] & env.enemy_slot)[0, 0])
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
                self.assertFalse(bool(env.alive[0, prot]))
                self.assertAlmostEqual(float(reward[0]), expected, places=6)

        # 时间项：防守方 +0.5/s，攻击方 -0.5/s
        for team, expected in (("ENEMY", -0.5 * 0.1), ("FRIENDLY", 0.5 * 0.1)):
            with self.subTest(team=team, kind="time"):
                cfg3 = copy.deepcopy(cfg)
                cfg3["training"]["controlled_team"] = team
                cfg3["decision"]["trigger_events"] = []
                env = TorchBattlefieldEnv(cfg3, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
                env.reset(seeds=[7])
                reward, _, _, _ = env._tick(
                    torch.ones(1, dtype=torch.bool),
                    0, 0, 0, 0, 0,
                    r_defender_time=0.5,
                    r_attacker_time=0.5,
                )
                self.assertAlmostEqual(float(reward[0]), expected, places=6)

    def test_episode_value_loss_metrics_track_unit_values(self):
        cfg = load_config(CFG_PATH)
        cfg["scenario"]["friendly_count"] = 3
        cfg["scenario"]["enemy_count"] = 3
        cfg["training"]["controlled_team"] = "FRIENDLY"
        cfg["unit_types"]["protected_target"]["value"] = 50.0
        env = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
        env.reset(seeds=[7])
        self.assertAlmostEqual(float(env.ep_friendly_value_lost[0]), 0.0)
        self.assertAlmostEqual(float(env.ep_enemy_value_lost[0]), 0.0)
        prot = int(torch.nonzero(env.is_protected & env.alive[0])[0, 1])
        attacker = int(torch.nonzero(env.alive[0] & env.enemy_slot)[0, 0])
        env.hp[0, prot] = 1.0
        env.x[0, attacker] = env.x[0, prot] + 1.0
        env.y[0, attacker] = env.y[0, prot]
        env.cd_remaining[0, attacker] = 0.0
        env.current[0, attacker] = prot
        env.assigned[0, attacker] = prot
        env._tick(torch.ones(1, dtype=torch.bool), 0, 0, 0, 0, 0)
        self.assertFalse(bool(env.alive[0, prot]))
        prot_value = float(cfg["unit_types"]["protected_target"]["value"])
        self.assertAlmostEqual(float(env.ep_friendly_value_lost[0]), prot_value)
        self.assertAlmostEqual(float(env.ep_friendly_mobile_value_lost[0]), 0.0)
        self.assertAlmostEqual(float(env.ep_enemy_value_lost[0]), 0.0)
        self.assertAlmostEqual(float(env.ep_enemy_mobile_value_lost[0]), 0.0)
        # 新回合重置累计值
        env.reset(seeds=[8])
        self.assertAlmostEqual(float(env.ep_friendly_value_lost[0]), 0.0)
        self.assertAlmostEqual(float(env.ep_enemy_value_lost[0]), 0.0)

    def test_cpu_torch_value_and_time_reward_parity(self):
        cfg = load_config(CFG_PATH)
        cfg["scenario"]["friendly_count"] = 3
        cfg["scenario"]["enemy_count"] = 3
        cfg["decision"]["trigger_events"] = []
        cfg["training"]["controlled_team"] = "FRIENDLY"
        cfg["training"]["opponent_policy"] = False
        cfg["reward"].update(
            {
                "enemy_value": 1.3,
                "own_loss_cost": 0.9,
                "defender_time_bonus": 0.2,
                "attacker_time_penalty": 0.2,
                "time_penalty_per_second": 0.0,
                "normalize": False,
            }
        )
        for uname in ("tank", "anti_air", "infantry", "artillery", "aircraft", "protected_target", "secondary_target"):
            cfg["unit_types"][uname]["value"] = float(cfg["unit_types"][uname].get("value", 0.0)) or 2.0
        cpu = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        co, _ = cpu.reset(seed=7)
        vec = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
        vec.reset(seeds=[7])
        max_diff = 0.0
        for _ in range(20):
            act = np.zeros(co["action_mask"].shape[0], dtype=np.int64)
            co, rc, dc, ic = cpu.step(act)
            _, rv, dv, _ = vec.step(torch.as_tensor(act)[None, :])
            max_diff = max(max_diff, abs(rc - float(rv[0])))
            self.assertEqual(bool(dc), bool(dv[0]))
            if dc:
                break
        self.assertLess(max_diff, 1e-3)

    def test_scenario_count_ranges_cover_smaller_and_larger_attacker(self):
        cfg = load_config(CFG_PATH)
        cfg["scenario"]["friendly_count_range"] = [10, 16]
        cfg["scenario"]["enemy_count_range"] = [6, 20]
        friendly_counts = set()
        enemy_counts = set()
        smaller = larger = False
        for seed in range(1000, 1200):
            sc = generate_scenario(cfg, seed=seed, name="mirror_mixed")
            nf = sum(1 for u in sc["units"] if u["team"] is Team.FRIENDLY and u["type"] not in ("protected_target", "secondary_target"))
            ne = sum(1 for u in sc["units"] if u["team"] is Team.ENEMY)
            self.assertTrue(10 <= nf <= 16)
            self.assertTrue(6 <= ne <= 20)
            friendly_counts.add(nf)
            enemy_counts.add(ne)
            smaller |= ne < nf
            larger |= ne > nf
        self.assertGreater(len(friendly_counts), 3)
        self.assertGreater(len(enemy_counts), 6)
        self.assertTrue(smaller and larger)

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

    def test_default_counts_attacker_outnumbers_defender(self):
        cfg = load_config(CFG_PATH)
        scenario = generate_scenario(cfg, seed=7, name="mirror_mixed")
        friendly = [u for u in scenario["units"] if u["team"] is Team.FRIENDLY and u["type"] not in ("protected_target", "secondary_target")]
        enemy = [u for u in scenario["units"] if u["team"] is Team.ENEMY]
        self.assertEqual(len(friendly), 16)
        self.assertEqual(len(enemy), 20)

    def test_attacker_wins_when_all_mobile_defenders_dead(self):
        cfg = load_config(CFG_PATH)
        cfg["decision"]["trigger_events"] = []
        # 旧配置未启用该规则：杀光机动防守方仍不判负
        old = copy.deepcopy(cfg)
        old["command_area"]["attacker_wins_on_defender_wipe"] = False
        env_old = BattlefieldEnv(old, scenario_name="tank_vs_tank")
        env_old.reset(seed=7)
        for unit in env_old.field.units.values():
            if unit.alive and unit.team is Team.FRIENDLY and unit.category.value == "MOBILE":
                unit.hp = 0.0
        self.assertEqual(env_old._check_terminal(), "")

        # 新规则：机动防守方全灭即攻击方胜，即使中心保护对象仍在
        env = BattlefieldEnv(cfg, scenario_name="tank_vs_tank")
        env.reset(seed=7)
        for unit in env.field.units.values():
            if unit.alive and unit.team is Team.FRIENDLY and unit.category.value == "MOBILE":
                unit.hp = 0.0
        self.assertTrue(env.field.protected_target.alive)
        self.assertEqual(env._check_terminal(), "lose")

        cfg["training"]["controlled_team"] = "FRIENDLY"
        cfg["training"]["opponent_policy"] = False
        vec = TorchBattlefieldEnv(cfg, 1, device="cpu", scenario_name="tank_vs_tank", dtype="float64")
        vec.reset(seeds=[7])
        mask = (~vec.enemy_slot) & vec.is_mobile[0]
        vec.hp[0, mask] = 0.0
        _, _, done, reason = vec._tick(torch.ones(1, dtype=torch.bool), 0, 0, 0, 0, 0)
        self.assertTrue(bool(done[0]))
        self.assertEqual(int(reason[0]), TERM_LOSE)
        self.assertTrue(bool(vec.alive[0, vec.is_protected[0]].any()))


if __name__ == "__main__":
    unittest.main()
