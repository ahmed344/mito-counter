import unittest

import numpy as np

from dmd_1x.pipeline.cleanup import regularize, rejection


class RegularMaskTests(unittest.TestCase):
    def test_strict_share_inclusive_shape_without_rounding(self):
        self.assertEqual(rejection(20000, 100000, 1, 1, 0), "≤20%")
        self.assertEqual(rejection(20001, 100000, 0.95, 0.55, 0), "")
        self.assertEqual(rejection(21, 100, 0.94999, 0.8, 0), "low solidity")
        self.assertEqual(rejection(21, 100, 1, 0.54999, 0), "low circularity")
        self.assertEqual(rejection(21, 100, 1, 1, 12), "enclosed")

    def test_discard_individually_without_recalculating_denominator(self):
        a = np.zeros((24, 24), np.uint16)
        a[1:7, 1:11] = 4
        a[9:13, 1:6] = 4
        a[15:19, 1:6] = 4
        a[1:4, 18:20] = 9
        b, kept, audit = regularize(a)
        self.assertEqual(set(kept), {4, 9})
        self.assertEqual([r["why"] for r in audit.values()], ["", "≤20%", "≤20%"])
        self.assertEqual(int((a == 4).sum()), 100)
        self.assertEqual(int((b == 4).sum()), 60)
        self.assertFalse(b[9:].any())
        np.testing.assert_array_equal(b == 9, a == 9)

    def test_keep_irregular_main_and_regular_extra_but_drop_thin_extra(self):
        a = np.zeros((48, 48), np.uint16)
        a[2:12, 2:12] = 6
        a[2:8, 5:9] = 0
        a[15:22, 2:10] = 6
        a[28:30, 2:28] = 6
        b, kept, decisions = regularize(a, reserved=[10])
        self.assertEqual(set(kept), {6, 11})
        self.assertEqual(decisions[6]["decision"], "main")
        self.assertLess(decisions[6]["solidity"], 0.95)
        self.assertEqual(decisions[11]["decision"], "split")
        self.assertEqual(decisions[12]["why"], "low circularity")
        self.assertEqual(int(b[17, 5]), 11)
        self.assertFalse(b[28:].any())

    def test_enclosed_piece_removed_without_filling_neighbour(self):
        a = np.zeros((24, 24), np.uint16)
        a[2:11, 2:11] = 5
        a[13:23, 13:23] = 8
        a[14:22, 14:22] = 5
        b, kept, decisions = regularize(a)
        self.assertEqual(set(kept), {5, 8})
        self.assertEqual(decisions[9]["enclosed"], 8)
        self.assertEqual(decisions[9]["why"], "enclosed")
        self.assertFalse(b[14:22, 14:22].any())
        np.testing.assert_array_equal(a == 8, b == 8)

    def test_several_independent_extras_and_stable_ids(self):
        a = np.zeros((28, 12), np.uint16)
        for y in (1, 10, 19):
            a[y : y + 7, 1:8] = 1
        b, kept, _ = regularize(a)
        self.assertEqual(set(kept), {1, 2, 3})
        np.testing.assert_array_equal(b[[1, 10, 19], 1], [1, 2, 3])
        np.testing.assert_array_equal(regularize(b)[0], b)
