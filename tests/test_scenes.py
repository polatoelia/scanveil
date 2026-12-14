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

from scanveil.e57 import find_zones, viewpoint_at
from scanveil.synthetic import generate_plant

try:
    import PIL  # noqa: F401

    HAS_PIL = True
except ImportError:
    HAS_PIL = False


class ZonesTest(unittest.TestCase):
    def test_two_separate_blocks(self):
        rng = np.random.default_rng(1)
        a = rng.uniform([0, 0, 0], [10, 10, 3], (6000, 3))
        b = rng.uniform([40, 0, 0], [45, 5, 3], (2000, 3))
        noise = rng.uniform([100, 100, 0], [100.5, 100.5, 1], (10, 3))
        labels, n = find_zones(np.concatenate([a, b, noise]))
        self.assertEqual(n, 2)
        self.assertTrue(np.all(labels[:6000] == 0))
        self.assertTrue(np.all(labels[6000:8000] == 1))
        self.assertTrue(np.all(labels[8000:] == -1))

    def test_viewpoint_on_local_ground(self):
        rng = np.random.default_rng(2)
        ground = np.column_stack([rng.uniform(0, 10, (5000, 2)), np.full(5000, 3.0)])
        roof = np.column_stack([rng.uniform(0, 10, (2000, 2)), np.full(2000, 9.0)])
        vp = viewpoint_at(np.concatenate([ground, roof]), (5, 5), eye_height=1.7)
        np.testing.assert_allclose(vp, [5, 5, 4.7])


try:
    import pye57

    HAS_E57 = True
except ImportError:
    HAS_E57 = False


@unittest.skipUnless(HAS_E57, "pye57 not installed")
class E57Test(unittest.TestCase):
    def test_two_zones_with_stations(self):
        from scanveil.e57 import prepare_e57

        rng = np.random.default_rng(3)
        origin = np.array([612_345.0, 4_123_456.0, 10.0])
        blocks = [([0, 0, 0], [12, 8, 4]), ([60, 0, 0], [66, 6, 4])]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "scans.e57"
            e = pye57.E57(str(src), mode="w")
            for lo, hi in blocks:
                pts = origin + rng.uniform(lo, hi, (20_000, 3))
                station = origin + (np.array(lo) + np.array(hi)) / 2
                local = pts - station
                data = {"cartesianX": local[:, 0], "cartesianY": local[:, 1], "cartesianZ": local[:, 2],
                        "intensity": rng.uniform(0, 1, len(pts))}
                e.write_scan_raw(data, rotation=np.array([1.0, 0, 0, 0]), translation=station)
            e.close()
            out = prepare_e57(src, Path(tmp) / "web", "site", [1000, 1000], read_points=20_000)
            self.assertEqual([p.name for p in out], ["site-1.json", "site-2.json"])
            for p in out:
                info = json.loads(p.read_text())
                self.assertIn("viewpoint", info)
                self.assertTrue(all(abs(v) < 50 for v in info["min"] + info["viewpoint"]))
                self.assertEqual(info["count"], 2000)


class SyntheticTest(unittest.TestCase):
    def test_small_plant(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_plant(tmp, "p", layers=[3000, 4000], density=150, step_deg=0.5)
            info = json.loads(Path(path).read_text())
            self.assertTrue(info["synthetic"])
            self.assertEqual(info["count"], 7000)
            self.assertIn("viewpoint", info)
            if HAS_PIL:
                from scanveil.video import camera, default_path, load_cloud, render_frame

                xyz, col = load_cloud(path)
                eye, target = camera(default_path(path), 0.5)
                im = np.asarray(render_frame(xyz, col, eye, target, 160, 90))
                self.assertEqual(im.shape, (90, 160, 3))
                self.assertGreater(im.max(), 100, "frame should show some points")


if __name__ == "__main__":
    unittest.main()
