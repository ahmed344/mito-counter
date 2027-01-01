"""CPU tests for DMD field coverage, independent of any private acquisitions."""

import json
import unittest

import numpy as np

from dmd_1x.pipeline.coverage import (
    coverage,
    coverage_at,
    geometry,
    owner_at,
    tissue_mask,
    tissue_qc,
    to_common,
)


def field(i, compartment="IMF", group="TA_WT", number="1"):
    return {"id": str(i), "group": group, "number": number, "compartment": compartment}


def shift(a, b, x, y=0):
    """Offsets of B's field origin in A's native pixels."""
    return {"a": str(a), "b": str(b), "accept": "1", "affine": f"1,0,{-x / 4},0,1,{-y / 4}"}


class CoverageTests(unittest.TestCase):
    def test_isolated_fields(self):
        g = geometry([field(2), field(1, "SS")], [])
        self.assertEqual(g[2]["members"], (2,))
        self.assertEqual(g[1]["component"], 1)
        owned, mixed = coverage(2, g, (24, 32))
        self.assertTrue(owned.all())
        self.assertFalse(mixed.any())
        ids, _ = coverage_at(1, g, (24, 32), [[-0.5, 0], [31.49, 23], [31.5, 0], [0, -1]])
        np.testing.assert_array_equal(ids, [1, 1, -1, -1])

    def test_pixel_centres_and_inverse(self):
        m = np.array([[0.991, 0.003, -25.0], [-0.002, 1.04, 130.0]])
        pair = {"a": "1", "b": "2", "affine": ",".join(map(str, m.ravel()))}
        g = geometry([field(1), field(2)], [pair])
        a = np.array([[8.0, 7.0], [910.0, 760.0], [506.1, 531.7]])
        b = a @ m[:, :2].T + m[:, 2]
        native_a, native_b = (a + 0.5) * 4 - 0.5, (b + 0.5) * 4 - 0.5
        np.testing.assert_allclose(to_common(2, g, native_b), native_a, atol=1e-8)
        np.testing.assert_allclose(g[2]["matrix"] @ g[2]["inverse"], np.eye(3), atol=1e-9)

    def test_strict_nearest_centre_and_mixed_area(self):
        g = geometry([field(1), field(2, "SS")], [shift(1, 2, 17)])
        a, ma = coverage(1, g, (40, 64))
        b, mb = coverage(2, g, (40, 64))
        # A centre 31.5, B centre 48.5. Column 40 is equidistant and goes to A.
        self.assertTrue(a[:, :41].all() and not a[:, 41:].any())
        self.assertTrue(b[:, 24:].all() and not b[:, :24].any())
        self.assertTrue(ma[:, 17:].all() and not ma[:, :17].any())
        self.assertTrue(mb[:, :47].all() and not mb[:, 47:].any())
        np.testing.assert_array_equal(a[:, 17:], ~b[:, :47])
        # Ownership is geometric even if B is the only field with a detection.
        ids, mixed = owner_at(2, g, (40, 64), [[22.99, 2], [23.0, 2], [23.01, 2]])
        np.testing.assert_array_equal(ids, [1, 1, 2])
        self.assertTrue(mixed.all())
        self.assertEqual(int(owner_at(2, g, (40, 64), [23.0, 2])[0]), 1)

    def test_triple_coverage_and_cycle(self):
        fields = [field(3, "SS"), field(2), field(1)]
        pairs = [shift(2, 3, 16), shift(1, 2, 16), shift(1, 3, 32)]
        g = geometry(fields, pairs)
        self.assertEqual(g[3]["members"], (1, 2, 3))
        self.assertLess(g[3]["fit_error_px"], 1e-7)
        xy = np.column_stack((np.arange(96), np.zeros(96)))
        ids, mixed = coverage_at(1, g, (40, 64), xy)
        np.testing.assert_array_equal(ids, [1] * 40 + [2] * 16 + [3] * 40)
        # SS field 3 meets IMF fields 1 and 2. Intersections count just once.
        np.testing.assert_array_equal(mixed, [False] * 32 + [True] * 48 + [False] * 16)
        count = np.zeros(96, dtype=int)
        for i, offset in enumerate((0, 16, 32), 1):
            own, cross = coverage(i, g, (40, 64))
            count[offset : offset + 64] += own[0]
            np.testing.assert_array_equal(cross[0], mixed[offset : offset + 64])
        np.testing.assert_array_equal(count, np.ones(96))

    def test_scanline_and_point_agreement(self):
        fields = [field(1), field(3, "SS"), field(7)]
        pairs = [
            {"a": "1", "b": "3", "affine": ".97,.03,-9.6,-.02,.985,5"},
            {"a": "7", "b": "1", "affine": "1,.04,7,.01,1.02,3.8"},
        ]
        g = geometry(fields, pairs)
        shape = (106, 127)
        points = np.indices(shape)[::-1].transpose(1, 2, 0)
        for i in g:
            ids, mixed = owner_at(i, g, shape, points)
            mask, cross = coverage(i, g, shape)
            np.testing.assert_array_equal(mask, ids == i)
            np.testing.assert_array_equal(cross, mixed)

    def test_same_centre_and_nonmatching_pairs(self):
        fields = [field(2), field(1), field(3, "SS")]
        ignored = dict(shift(2, 3, 10), accept="0")
        g = geometry(fields, [shift(2, 1, 0), ignored])
        self.assertEqual(g[3]["members"], (3,))
        self.assertTrue(coverage(1, g, (16, 20))[0].all())
        self.assertFalse(coverage(2, g, (16, 20))[0].any())
        self.assertFalse(coverage(2, g, (16, 20))[1].any())
        for other in (field(2, group="TA_DMD"), field(2, number="2")):
            with self.assertRaisesRegex(ValueError, "sample boundary"):
                geometry([field(1), other], [shift(1, 2, 0)])


class FibreTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(413).normal(100.0, 8.0, (512, 512)).astype(np.float32)

    def test_external_margin_only(self):
        self.image[:68] = 146
        self.image[200:300, 240:360] = 160  # pale enclosed vacuole
        self.image[320:410, 340:460] = 45  # nucleus
        self.image[440:474, :198] = 160  # long pale space clipping one edge
        mask, info = tissue_qc(self.image)
        self.assertEqual(mask.dtype, np.dtype(bool))
        self.assertFalse(mask[:63].any())
        self.assertTrue(mask[78:].all())
        self.assertAlmostEqual(info["excluded_fraction"], 68 / 512, delta=0.015)
        self.assertEqual(info["margin_components"], 1)
        self.assertIn("ambiguous_border", info["flags"])
        self.assertIn("large_pale_interior", info["flags"])
        json.dumps(info, allow_nan=False)

    def test_no_margin_and_resolution(self):
        self.assertTrue(tissue_mask(self.image).all())
        self.image[-90:] = 150
        mask = tissue_mask(self.image.repeat(2, 0).repeat(2, 1))
        self.assertEqual(mask.shape, (1024, 1024))
        self.assertTrue(mask[:820].all() and not mask[-165:].any())

    def test_low_texture_and_invalid_input(self):
        mask, info = tissue_qc(np.ones((128, 128)))
        self.assertIn("low_texture", info["flags"])
        self.assertTrue(mask.all())
        with self.assertRaises(ValueError):
            tissue_mask(np.ones((32, 32, 3)))
        self.image[11, 12] = np.nan
        with self.assertRaises(ValueError):
            tissue_mask(self.image)


if __name__ == "__main__":
    unittest.main()
