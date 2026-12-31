import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from environment.action import build_action_mask, derive_status, target_legal  # noqa: E402
from environment.battlefield import Battlefield  # noqa: E402
from environment.config import load_config  # noqa: E402
from environment.observation import build_observation, select_slots  # noqa: E402
from environment.scenario import generate_scenario  # noqa: E402
from environment.units import Category, Status, Team  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "default.yaml")


def make_field():
    cfg = load_config(CFG_PATH)
    return Battlefield(cfg)


class TestCombatAndLegality(unittest.TestCase):
    def test_attack_cooldown_and_death(self):
        field = make_field()
        t = field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
        e = field.create_unit(Team.ENEMY, "infantry", 2.0, 0.0)
        field.apply_commands([(t.id, e.id)])
        events = []
        for _ in range(40):
            events.extend(field.tick(0.1))
        dead = [x for x in events if x["type"] == "unit_died"]
        self.assertTrue(any(x["unit_id"] == e.id for x in dead))
        self.assertFalse(e.alive)
        self.assertGreater(t.kills, 0)
        self.assertGreater(t.damage_dealt, 0)

    def test_domain_restriction(self):
        field = make_field()
        t = field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
        aa = field.create_unit(Team.FRIENDLY, "anti_air", 0.0, 1.0)
        plane = field.create_unit(Team.ENEMY, "aircraft", 3.0, 0.0)
        ok, reason = target_legal(field, t, plane, field.t, field.cfg)
        self.assertFalse(ok)
        self.assertEqual(reason, "target_domain_not_attackable")
        ok, _ = target_legal(field, aa, plane, field.t, field.cfg)
        self.assertTrue(ok)

    def test_outside_area_target_rejected(self):
        field = make_field()
        t = field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
        far = field.create_unit(Team.ENEMY, "tank", 25.0, 0.0)
        self.assertEqual(far.area_state.value, "OUTSIDE")
        ok, reason = target_legal(field, t, far, field.t, field.cfg)
        self.assertFalse(ok)
        self.assertEqual(reason, "target_outside_area")

    def test_switch_cooldown(self):
        field = make_field()
        attacker = field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
        e1 = field.create_unit(Team.ENEMY, "tank", 1.0, 0.0)
        e2 = field.create_unit(Team.ENEMY, "tank", 0.0, 1.0)
        field.apply_commands([(attacker.id, e1.id)])
        field.tick(0.1)
        ok, reason = target_legal(field, attacker, e2, field.t, field.cfg)
        self.assertFalse(ok)
        self.assertEqual(reason, "switch_cooldown")
        # 冷却过后可以切换
        field.t = attacker.last_switch_time + field.cfg["decision"]["switch_cooldown"] + 0.1
        ok, _ = target_legal(field, attacker, e2, field.t, field.cfg)
        self.assertTrue(ok)
        events = field.apply_commands([(attacker.id, e2.id)])
        self.assertTrue(events[0]["switched"])
        self.assertEqual(attacker.target_switch_count, 1)

    def test_invalid_command_keeps_target(self):
        field = make_field()
        attacker = field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
        e = field.create_unit(Team.ENEMY, "tank", 1.0, 0.0)
        field.apply_commands([(attacker.id, e.id)])
        events = field.apply_commands([(attacker.id, 999999)])
        self.assertEqual(events[0]["type"], "command_rejected")
        self.assertEqual(attacker.assigned_target_id, e.id)


class TestObservationAndScenario(unittest.TestCase):
    def test_scenario_deterministic(self):
        cfg = load_config(CFG_PATH)
        a = generate_scenario(cfg, seed=123, name="mixed_aa_vs_air")
        b = generate_scenario(cfg, seed=123, name="mixed_aa_vs_air")
        self.assertEqual(a, b)
        c = generate_scenario(cfg, seed=124, name="mixed_aa_vs_air")
        self.assertNotEqual(a, c)

    def test_fixed_enemy_spawn_single_side(self):
        cfg = load_config(CFG_PATH)
        cfg["scenario"]["enemy_spawn_mode"] = "fixed"
        cfg["scenario"]["enemy_spawn_angle_deg"] = 0.0
        cfg["scenario"]["enemy_spawn_arc_deg"] = 60.0
        cfg["scenario"]["enemy_spawn_distance"] = 28.0
        a = generate_scenario(cfg, seed=1, name="multi_direction")
        b = generate_scenario(cfg, seed=9, name="multi_direction")
        ea = [u for u in a["units"] if u["team"] is Team.ENEMY]
        eb = [u for u in b["units"] if u["team"] is Team.ENEMY]
        self.assertEqual([(u["x"], u["y"]) for u in ea], [(u["x"], u["y"]) for u in eb])
        self.assertTrue(all(u["x"] > 0 for u in ea))
        self.assertGreater(len({round(u["y"], 4) for u in ea}), 1)
        for u in ea:
            self.assertAlmostEqual((u["x"] ** 2 + u["y"] ** 2) ** 0.5, 28.0, places=4)

    def test_all_presets_within_slots(self):
        cfg = load_config(CFG_PATH)
        for name in cfg["scenario"]["names"]:
            for seed in range(10):
                sc = generate_scenario(cfg, seed=seed, name=name)
                friendly = [u for u in sc["units"] if u["team"] is Team.FRIENDLY]
                enemy = [u for u in sc["units"] if u["team"] is Team.ENEMY]
                self.assertLessEqual(len(friendly), cfg["action"]["max_friendly_slots"], name)
                self.assertLessEqual(len(enemy), cfg["action"]["max_enemy_slots"], name)

    def test_scenario_count_overrides(self):
        cfg = load_config(CFG_PATH)
        cfg["scenario"]["friendly_count"] = 7
        cfg["scenario"]["enemy_count"] = 2
        sc = generate_scenario(cfg, seed=7, name="tank_vs_tank")
        friendly = [u for u in sc["units"] if u["team"] is Team.FRIENDLY and u["type"] != "protected_target"]
        enemy = [u for u in sc["units"] if u["team"] is Team.ENEMY]
        self.assertEqual(len(friendly), 7)
        self.assertEqual(len(enemy), 2)
        self.assertEqual({u["type"] for u in friendly}, {"tank"})
        self.assertEqual({u["type"] for u in enemy}, {"tank"})
        # random 场景同样精确控制数量，兵种从允许池随机
        cfg["scenario"]["friendly_count"] = 1
        cfg["scenario"]["enemy_count"] = 5
        sc = generate_scenario(cfg, seed=7, name="random")
        friendly = [u for u in sc["units"] if u["team"] is Team.FRIENDLY and u["type"] != "protected_target"]
        enemy = [u for u in sc["units"] if u["team"] is Team.ENEMY]
        self.assertEqual(len(friendly), 1)
        self.assertEqual(len(enemy), 5)
        # 超过槽位上限直接报错
        cfg["scenario"]["friendly_count"] = cfg["action"]["max_friendly_slots"] + 1
        with self.assertRaises(ValueError):
            generate_scenario(cfg, seed=7, name="tank_vs_tank")

    def test_observation_masks_and_shapes(self):
        cfg = load_config(CFG_PATH)
        field = Battlefield(cfg)
        field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
        field.create_unit(Team.FRIENDLY, "anti_air", 1.0, 0.0)
        plane = field.create_unit(Team.ENEMY, "aircraft", 3.0, 0.0)
        tank = field.create_unit(Team.ENEMY, "tank", 4.0, 0.0)
        obs = build_observation(field)
        self.assertEqual(obs["friendly"].shape, (cfg["action"]["max_friendly_slots"], 17))
        self.assertEqual(obs["enemy"].shape, (cfg["action"]["max_enemy_slots"], 14))
        self.assertEqual(obs["action_mask"].shape, (cfg["action"]["max_friendly_slots"], cfg["action"]["max_enemy_slots"] + 1))
        fslots, eslots = select_slots(field)
        self.assertEqual(fslots[0].type, "tank")
        self.assertEqual(fslots[1].type, "anti_air")
        enemy_ids = [s.id for s in eslots if s is not None]
        self.assertIn(plane.id, enemy_ids)
        self.assertIn(tank.id, enemy_ids)
        # tank 不能打飞机
        plane_col = enemy_ids.index(plane.id) + 1
        tank_col = enemy_ids.index(tank.id) + 1
        self.assertFalse(obs["action_mask"][0, plane_col])
        self.assertTrue(obs["action_mask"][0, tank_col])
        # anti_air 可以打飞机
        aa_row = 1
        self.assertTrue(obs["action_mask"][aa_row, plane_col])

    def test_enemy_truncation_prefers_high_threat(self):
        cfg = load_config(CFG_PATH)
        cfg["action"]["max_enemy_slots"] = 2
        field = Battlefield(cfg)
        field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
        field.create_unit(Team.ENEMY, "infantry", 2.0, 0.0)
        field.create_unit(Team.ENEMY, "artillery", 3.0, 0.0)
        field.create_unit(Team.ENEMY, "tank", 3.0, 1.0)
        _, eslots = select_slots(field)
        types = [s.type for s in eslots if s is not None]
        self.assertEqual(sorted(types), ["artillery", "tank"])


if __name__ == "__main__":
    unittest.main()


class TestTargetZone(unittest.TestCase):
    def test_zone_modes(self):
        import copy

        base = load_config(CFG_PATH)
        for zone, expected_ok in [("inside", False), ("buffer", True), ("all", True)]:
            cfg = copy.deepcopy(base)
            cfg["command_area"]["target_zone"] = zone
            cfg["command_area"]["target_buffer"] = 8.0
            field = Battlefield(cfg)
            t = field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
            e = field.create_unit(Team.ENEMY, "tank", 24.0, 0.0)  # 半径 20 外、缓冲 28 内
            ok, reason = target_legal(field, t, e, field.t, cfg)
            self.assertEqual(ok, expected_ok, zone)
            if not ok:
                self.assertEqual(reason, "target_outside_area")

    def test_mirror_presets_symmetric(self):
        from environment.scenario import PRESETS

        for name in ("mirror_tank", "mirror_mixed"):
            preset = PRESETS[name]
            self.assertEqual(sorted(preset["friendly"]), sorted(preset["enemy"]))


class TestWarningZone(unittest.TestCase):
    def test_warning_radius_governs_target_zone_and_events(self):
        import copy

        cfg = load_config(CFG_PATH)
        cfg["command_area"]["warning_radius"] = 24.0
        cfg["command_area"]["radius"] = 20.0
        cfg["command_area"]["defend_radius"] = 7.0
        cfg["scenario"]["friendly_spawn_radius"] = [5.0, 6.5]
        cfg["scenario"]["enemy_distance_range"] = [26.0, 30.0]
        field = Battlefield(cfg)
        t = field.create_unit(Team.FRIENDLY, "tank", 0.0, 0.0)
        e_out = field.create_unit(Team.ENEMY, "tank", 25.0, 0.0)
        e_in = field.create_unit(Team.ENEMY, "tank", 23.0, 0.0)
        ok_out, reason_out = target_legal(field, t, e_out, field.t, cfg)
        self.assertFalse(ok_out)
        self.assertEqual(reason_out, "target_outside_area")
        ok_in, _ = target_legal(field, t, e_in, field.t, cfg)
        self.assertTrue(ok_in)
        # 从预警圈外进入圈内触发 enemy_entered 事件（enemy_advance 默认开启）
        e_enter = field.create_unit(Team.ENEMY, "infantry", 26.0, 0.0)
        entered = False
        for _ in range(400):
            events = field.tick(0.1)
            if any(ev["type"] == "enemy_entered" and ev["unit_id"] == e_enter.id for ev in events):
                entered = True
                break
        self.assertTrue(entered)

    def test_warning_radius_must_exceed_defend_radius(self):
        import copy

        cfg = load_config(CFG_PATH)
        cfg["command_area"]["warning_radius"] = 5.0
        cfg["command_area"]["defend_radius"] = 5.0
        with self.assertRaises(ValueError):
            Battlefield(cfg)

    def test_warning_layout_invariants(self):
        import copy

        cfg = load_config(CFG_PATH)
        cfg["command_area"]["warning_radius"] = 24.0
        cfg["command_area"]["defend_radius"] = 7.0
        cfg["scenario"]["friendly_spawn_radius"] = [5.0, 8.0]  # 超出防御圈
        with self.assertRaises(ValueError):
            Battlefield(cfg)
        cfg = copy.deepcopy(cfg)
        cfg["scenario"]["friendly_spawn_radius"] = [5.0, 6.5]
        cfg["scenario"]["enemy_distance_range"] = [20.0, 30.0]  # 在预警圈内出生
        with self.assertRaises(ValueError):
            Battlefield(cfg)
