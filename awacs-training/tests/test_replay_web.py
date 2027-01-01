"""模拟对局 Web 服务测试：模型发现、单局模拟生成与服务端接口。"""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai.policy import Policy  # noqa: E402
from environment.config import load_config  # noqa: E402
from evaluation import replay_web  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "warning_d7.yaml")


class TestReplayWeb(unittest.TestCase):
    def test_discover_models_roles(self):
        found = replay_web.discover_models(ROOT, "runs")
        atk = {m["id"] for m in found["attackers"]}
        deff = {m["id"] for m in found["defenders"]}
        self.assertIn("warning_attacker_objective_500k", atk)
        self.assertIn("warning_defender_objective_500k", deff)
        self.assertIn("warning_defender_shaped_1m", deff)
        self.assertIn("warning_defender_shaped_v3_1m", deff)
        self.assertIn("warning_attacker_shaped20_v7_fixed_500k", atk)
        self.assertIn("warning_attacker_shaped20_v8_fixed_500k", atk)
        self.assertIn("warning_attacker_shaped20_v9_fixed_500k", atk)
        self.assertIn("warning_defender_shaped20_v7_1m", deff)
        self.assertIn("warning_defender_shaped20_v8_fixed_1m", deff)
        self.assertIn("warning_defender_shaped20_v9_fixed_1m", deff)
        self.assertIn("warning_defender_shaped20_v9_fixed_cont_1m", deff)
        self.assertIn("warning_defender_shaped20_v9_fixed_cont2_1m", deff)
        self.assertIn("warning_defender_shaped20_v9_fixed_cont3_1m", deff)
        self.assertIn("warning_defender_shaped20_v9_fixed_cont4_1m", deff)
        self.assertIn("warning_defender_shaped20_v9_fixed_cont5_1m", deff)
        self.assertIn("warning_defender_shaped20_v9_fixed_cont6_1m", deff)
        self.assertTrue(atk.isdisjoint(deff))

    def test_record_match_replay_returns_frames_and_result(self):
        cfg = load_config(CFG_PATH)
        cfg["simulation"]["max_time"] = 2.0
        with tempfile.TemporaryDirectory() as tmp:
            att = Policy(cfg)
            deff = Policy(cfg)
            att_path = os.path.join(tmp, "att.pt")
            def_path = os.path.join(tmp, "def.pt")
            att.save(att_path)
            deff.save(def_path)
            data = replay_web.record_match_replay(cfg, att_path, def_path, "tank_vs_tank", 7)
        self.assertGreater(len(data["frames"]), 1)
        self.assertTrue(any(u.get("protected") for u in data["meta"]["units"]))
        self.assertEqual(data["meta"]["result"]["terminal_reason"], "timeout")
        self.assertTrue(data["meta"]["result"]["defender_won"])
        self.assertEqual(data["meta"]["radii"]["warning"], 24.0)
        # 帧内每行要么 None（padding/不存在槽位），要么 5 元组
        frame = data["frames"][0]
        self.assertTrue(frame["u"])
        for row in frame["u"]:
            if row is not None:
                self.assertEqual(len(row), 5)

    def test_record_match_replay_with_unit_counts(self):
        cfg = load_config(CFG_PATH)
        cfg["simulation"]["max_time"] = 2.0
        with tempfile.TemporaryDirectory() as tmp:
            att = Policy(cfg)
            deff = Policy(cfg)
            att_path = os.path.join(tmp, "att.pt")
            def_path = os.path.join(tmp, "def.pt")
            att.save(att_path)
            deff.save(def_path)
            data = replay_web.record_match_replay(
                cfg, att_path, def_path, "tank_vs_tank", 7, attacker_count=2, defender_count=4
            )
        units = [u for u in data["meta"]["units"] if u.get("exists")]
        friendly = [u for u in units if u["team"] == "FRIENDLY" and not u.get("protected")]
        enemy = [u for u in units if u["team"] == "ENEMY"]
        self.assertEqual(len(friendly), 4)
        self.assertEqual(len(enemy), 2)
        self.assertEqual(data["meta"]["result"]["terminal_reason"], "timeout")

    def test_record_match_replay_with_twenty_units(self):
        cfg = load_config(os.path.join(ROOT, "configs", "web_rules_20.yaml"))
        cfg["simulation"]["max_time"] = 2.0
        with tempfile.TemporaryDirectory() as tmp:
            att = Policy(cfg)
            deff = Policy(cfg)
            att_path = os.path.join(tmp, "att.pt")
            def_path = os.path.join(tmp, "def.pt")
            att.save(att_path)
            deff.save(def_path)
            data = replay_web.record_match_replay(
                cfg, att_path, def_path, "random", 7, attacker_count=20, defender_count=20
            )
        units = [u for u in data["meta"]["units"] if u.get("exists")]
        friendly = [
            u for u in units
            if u["team"] == "FRIENDLY" and not u.get("protected") and not u.get("secondary_protected")
        ]
        enemy = [u for u in units if u["team"] == "ENEMY"]
        self.assertEqual(len(friendly), 20)
        self.assertEqual(len(enemy), 20)
        self.assertTrue(any(u.get("protected") for u in units))
        secondary = [u for u in units if u.get("secondary_protected")]
        self.assertTrue(1 <= len(secondary) <= 5)

    def test_twenty_unit_trained_models_load_under_web_rules(self):
        cfg = load_config(replay_web.DEFAULT_RULES_CONFIG)
        cfg["simulation"]["max_time"] = 2.0
        attacker = os.path.join(ROOT, "runs", "warning_attacker_shaped20_300k", "model.pt")
        defender = os.path.join(ROOT, "runs", "warning_defender_shaped20_300k", "model.pt")
        data = replay_web.record_match_replay(
            cfg, attacker, defender, "random", 7, attacker_count=20, defender_count=20
        )
        units = [u for u in data["meta"]["units"] if u.get("exists")]
        friendly = [
            u for u in units
            if u["team"] == "FRIENDLY" and not u.get("protected") and not u.get("secondary_protected")
        ]
        enemy = [u for u in units if u["team"] == "ENEMY"]
        self.assertEqual(len(friendly), 20)
        self.assertEqual(len(enemy), 20)
        self.assertEqual(data["meta"]["result"]["terminal_reason"], "timeout")

    def test_dynamic_value_models_load_under_web_rules(self):
        """v12 动态价值检查点应自动合并 value 配置，可在 Web 统一规则下运行。"""
        cfg = load_config(replay_web.DEFAULT_RULES_CONFIG)
        cfg["simulation"]["max_time"] = 2.0
        attacker = os.path.join(
            ROOT, "runs", "warning_attacker_shaped20_v12_dynamic_value_500k", "model.pt"
        )
        defender = os.path.join(
            ROOT, "runs", "warning_defender_shaped20_v12_dynamic_value_cont4_500k", "model.pt"
        )
        data = replay_web.record_match_replay(
            cfg, attacker, defender, "mirror_mixed", 7, attacker_count=5, defender_count=5
        )
        self.assertGreater(len(data["frames"]), 1)
        self.assertIn(data["meta"]["result"]["terminal_reason"], ("win", "lose", "timeout", "breakthrough"))

    def test_coordination_model_loads_under_web_rules(self):
        """v15 协调观察检查点应自动启用 coordination 特征，并与旧防守模型配对运行。"""
        cfg = load_config(replay_web.DEFAULT_RULES_CONFIG)
        cfg["simulation"]["max_time"] = 2.0
        attacker = os.path.join(
            ROOT, "runs", "warning_attacker_shaped20_v15_cont1_league_reward_500k", "model.pt"
        )
        defender = os.path.join(
            ROOT, "runs", "warning_defender_shaped20_v13_secondary15_500k", "model.pt"
        )
        data = replay_web.record_match_replay(
            cfg, attacker, defender, "mirror_mixed", 7, attacker_count=5, defender_count=5
        )
        self.assertGreater(len(data["frames"]), 1)
        self.assertIn(data["meta"]["result"]["terminal_reason"], ("win", "lose", "timeout", "breakthrough"))

    def test_http_options_and_page(self):
        httpd = replay_web.build_server("127.0.0.1", 0, "runs", replay_web.DEFAULT_RULES_CONFIG)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=10) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("AWACS 模拟对局", html)
            self.assertIn("兵种描边", html)
            self.assertIn("typeBorder", html)
            self.assertIn("#f2c94c", html)
            with urllib.request.urlopen("http://127.0.0.1:%d/api/options" % port, timeout=10) as resp:
                opts = json.loads(resp.read().decode("utf-8"))
            self.assertIn("warning_attacker_objective_500k", [m["id"] for m in opts["attackers"]])
            self.assertIn("mirror_mixed", opts["scenarios"])
            self.assertEqual(opts["default_attacker"], "warning_attacker_shaped20_v15_cont1_league_reward_500k")
            self.assertEqual(opts["default_defender"], "warning_defender_shaped20_v13_secondary15_500k")
            self.assertEqual(opts["max_units"], {"attacker": 20, "defender": 20})
            self.assertIn("全歼防守方机动单位", opts["rules"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
