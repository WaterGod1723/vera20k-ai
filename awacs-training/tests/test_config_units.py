import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from environment.config import config_hash, load_config  # noqa: E402
from environment.env import BattlefieldEnv  # noqa: E402
from environment.observation import observation_dims  # noqa: E402
from environment.units import parse_unit_types  # noqa: E402

CFG_PATH = os.path.join(ROOT, "configs", "default.yaml")


def make_cfg():
    return load_config(CFG_PATH)


class TestConfigAndUnits(unittest.TestCase):
    def test_config_hash_stable(self):
        cfg1, cfg2 = make_cfg(), make_cfg()
        self.assertEqual(config_hash(cfg1), config_hash(cfg2))
        self.assertEqual(cfg1["simulation"]["dt"], 0.1)

    def test_unit_types(self):
        cfg = make_cfg()
        specs = parse_unit_types(cfg)
        self.assertIn("tank", specs)
        self.assertEqual(specs["aircraft"].domain.value, "AIR")
        self.assertEqual([t.value for t in specs["anti_air"].allowed_teams], ["FRIENDLY"])
        self.assertEqual(sorted(d.value for d in specs["anti_air"].attackable_domains), ["AIR"])

    def test_observation_dims(self):
        cfg = make_cfg()
        dims = observation_dims(cfg)
        self.assertEqual(dims["max_friendly"], 12)
        self.assertEqual(dims["friendly_dim"], 12 + 5)
        self.assertEqual(dims["enemy_dim"], 9 + 5)


if __name__ == "__main__":
    unittest.main()
