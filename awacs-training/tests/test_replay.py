import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from environment.config import load_config  # noqa: E402
from evaluation.benchmark import RandomPolicy  # noqa: E402
from evaluation.make_replay import record_episode, render_replay_html  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "default.yaml")


class TestReplay(unittest.TestCase):
    def test_record_episode_and_html(self):
        cfg = load_config(CFG_PATH)
        data = record_episode(cfg, RandomPolicy(), "tank_vs_tank", 7)
        meta = data["meta"]
        self.assertEqual(meta["scenario"], "tank_vs_tank")
        self.assertEqual(meta["seed"], 7)
        self.assertIn(meta["result"]["terminal_reason"], ["win", "lose", "breakthrough", "timeout"])
        self.assertGreater(len(meta["frames"]), 1)
        self.assertEqual(len(meta["units"]), 7)  # 3 己方 + 3 敌方 + 1 中心保护对象
        self.assertIn("protected_target", [u["type"] for u in meta["units"]])
        self.assertGreaterEqual(len(meta["units"]), 0)
        for row in meta["frames"][0]["u"]:
            self.assertEqual(len(row), 5)
        html = render_replay_html(data)
        self.assertTrue(html.startswith("<!doctype html>"))
        self.assertIn("AWACS", html)
        # __DATA__ 已被内联 JSON 替换
        self.assertNotIn("__DATA__", html)
        json_part = html.split('<script id="data" type="application/json">', 1)[1]
        json_part = json_part.split("</script>", 1)[0]
        parsed = json.loads(json_part)
        self.assertEqual(parsed["scenario"], "tank_vs_tank")
        self.assertIn("frames", parsed)


if __name__ == "__main__":
    unittest.main()
