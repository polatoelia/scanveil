import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import scanveil  # noqa: F401
except ImportError:  # running from a checkout without installing
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scanveil.format import MAX, parse_layers, read_info, read_layers, uniform_sample, write_layers


class FormatTest(unittest.TestCase):
    def test_round_trip_within_half_a_step(self):
        rng = np.random.default_rng(1)
        n = 300
        pos = rng.uniform([-10, -2, -5], [10, 3, 5], (n, 3))
        # unique colour per point, to match points after the spatial reordering
        idx = np.arange(n)
        rgb = np.stack([idx % 256, idx // 256, np.zeros(n)], 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_layers(tmp, "cloud", pos, rgb, [100, 200], verbose=False)
            info = read_info(path)
            self.assertEqual(info["count"], n)
            self.assertEqual([layer["count"] for layer in info["layers"]], [100, 200])
            back, col = read_layers(path)
        order = col[:, 0].astype(int) + 256 * col[:, 1].astype(int)
        size = np.asarray(info["size"])
        err = np.abs(back - pos[order])
        self.assertTrue(np.all(err <= size / MAX / 2 + 1e-4), err.max(0))

    def test_first_layer_alone(self):
        rng = np.random.default_rng(2)
        pos = rng.normal(size=(50, 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = write_layers(tmp, "c", pos, np.full((50, 3), 200), [20, 30], verbose=False)
            back, _ = read_layers(path, max_layers=1)
        self.assertEqual(len(back), 20)

    def test_rewrite_removes_old_layers_only(self):
        pos = np.random.default_rng(3).normal(size=(40, 3))
        with tempfile.TemporaryDirectory() as tmp:
            write_layers(tmp, "a", pos, np.zeros((40, 3)), [10, 10, 20], verbose=False)
            write_layers(tmp, "a-b", pos, np.zeros((40, 3)), [40], verbose=False)
            write_layers(tmp, "a", pos, np.zeros((40, 3)), [40], verbose=False)
            files = sorted(p.name for p in Path(tmp).glob("*.pnz"))
        self.assertEqual(files, ["a-0.pnz", "a-b-0.pnz"])

    def test_viewpoint_and_extra_in_json(self):
        pos = np.random.default_rng(4).normal(size=(10, 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = write_layers(tmp, "v", pos, np.zeros((10, 3)), [10], viewpoint=[1, 2, 3],
                                extra={"synthetic": True}, verbose=False)
            info = json.loads(Path(path).read_text())
        self.assertEqual(info["viewpoint"], [1, 2, 3])
        self.assertTrue(info["synthetic"])
        self.assertEqual((info["format"], info["version"]), ("scanveil", 1))

    def test_uniform_sample_returns_unique_indices(self):
        rng = np.random.default_rng(5)
        xyz = np.concatenate([rng.normal(0, 0.05, (5000, 3)), rng.uniform(-5, 5, (500, 3))])
        chosen = uniform_sample(xyz, 800, rng, verbose=False)
        self.assertLessEqual(len(chosen), 800)
        self.assertEqual(len(np.unique(chosen)), len(chosen))
        # the dense clump must not take most of the budget
        self.assertLess(np.mean(chosen < 5000), 0.8)

    def test_parse_layers(self):
        self.assertEqual(parse_layers("10, 20,30"), [10, 20, 30])
        with self.assertRaises(ValueError):
            parse_layers("10,-1")


if __name__ == "__main__":
    unittest.main()
