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

from scanveil.anonymize import mask_markings, veil
from scanveil.format import read_layers, viewer_to_world


class VeilTest(unittest.TestCase):
    def test_centred_and_relative_distances_kept(self):
        rng = np.random.default_rng(1)
        xyz = rng.uniform([612_345, 4_123_456, 12], [612_385, 4_123_466, 20], (2000, 3))
        vp = np.array([612_365, 4_123_461, 14.0])
        pos, vpv = veil(xyz, viewpoint=vp, rotate=33)
        self.assertLess(np.abs(pos).max(), 30)
        world = viewer_to_world(pos)
        vw = viewer_to_world(vpv[None, :])[0]
        np.testing.assert_allclose(np.linalg.norm(world - vw, axis=1), np.linalg.norm(xyz - vp, axis=1), atol=1e-6)

    def test_auto_rotation_puts_long_side_along_x(self):
        rng = np.random.default_rng(2)
        t = rng.uniform(-50, 50, 5000)
        xyz = np.stack([t * np.cos(0.8), t * np.sin(0.8), rng.uniform(0, 5, 5000)], 1)
        xyz[:, :2] += rng.normal(0, 1, (5000, 2))
        pos, _ = veil(xyz, rotate="auto")
        extent = pos.max(0) - pos.min(0)
        self.assertGreater(extent[0], 5 * extent[2])

    def test_no_rotation_keeps_north(self):
        xyz = np.array([[0.0, 0, 0], [0, 10, 0], [2, 0, 1]])
        pos, _ = veil(xyz, rotate="none")
        world = viewer_to_world(pos)
        np.testing.assert_allclose(world[1] - world[0], [0, 10, 0])


class LasTest(unittest.TestCase):
    def test_real_coordinates_never_reach_the_output(self):
        import laspy

        from scanveil.las import prepare_las

        rng = np.random.default_rng(3)
        n = 20_000
        header = laspy.LasHeader(point_format=3, version="1.2")
        header.offsets = [612_345, 4_123_456, 0]
        header.scales = [0.001, 0.001, 0.001]
        las = laspy.LasData(header)
        las.x = rng.uniform(612_345, 612_405, n)
        las.y = rng.uniform(4_123_456, 4_123_481, n)
        las.z = rng.uniform(12, 22, n)
        for band in ("red", "green", "blue"):
            setattr(las, band, rng.integers(0, 65535, n, dtype=np.uint16))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "site.las"
            las.write(src)
            out = prepare_las(src, Path(tmp) / "web", "site", [2000, 3000])
            text = out.read_text()
            info = json.loads(text)
            pos, col = read_layers(out)
        self.assertNotIn("612", text)
        self.assertNotIn("4123", text)
        self.assertTrue(all(abs(v) < 100 for v in info["min"]))
        self.assertLess(np.abs(pos).max(), 40)
        self.assertEqual(len(pos), 5000)
        self.assertEqual(info["colors"], "rgb")
        self.assertLessEqual(int(col.max()), 255)


class MaskTest(unittest.TestCase):
    def test_dark_text_painted_over(self):
        rng = np.random.default_rng(4)
        xyz = rng.uniform(0, 1, (1000, 3))
        rgb = np.full((1000, 3), 220, dtype=np.uint8)
        text = (xyz[:, 0] > 0.4) & (xyz[:, 0] < 0.6)
        rgb[text] = 20
        new, changed = mask_markings(xyz, rgb, [0, 0, 0], [1, 1, 1], rng)
        self.assertEqual(changed, int(text.sum()))
        self.assertTrue(np.all(new >= 200))
        self.assertTrue(np.all(rgb[text] == 20), "input must not be modified")

    def test_outside_box_untouched(self):
        xyz = np.array([[5.0, 5, 5], [0.5, 0.5, 0.5]])
        rgb = np.array([[10, 10, 10], [200, 200, 200]], dtype=np.uint8)
        new, changed = mask_markings(xyz, rgb, [0, 0, 0], [1, 1, 1])
        self.assertEqual(changed, 0)
        np.testing.assert_array_equal(new, rgb)


if __name__ == "__main__":
    unittest.main()
