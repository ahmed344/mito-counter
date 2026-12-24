"""Numerical sensitivity of the manuscript's median-contrast annotations."""
import unittest

import numpy as np

from dmd_1x.joint.stability import assess


class ChainStability(unittest.TestCase):
    def test_removing_an_outlier_chain(self):
        positive = np.linspace(.1, .9, 500)
        x = np.stack([positive]*3 + [-positive])
        result = assess(x)
        self.assertNotEqual(result['full_symbol'], '*')
        self.assertEqual(result['without_chain_4'], '*')
        self.assertTrue(result['star_sensitive'])
        self.assertFalse(result['sign_sensitive'])

    def test_all_chains_agree(self):
        result = assess(np.tile(np.linspace(-.9, -.1, 500), (4,1)))
        self.assertFalse(result['symbol_sensitive'])
        self.assertFalse(result['star_sensitive'])
        self.assertFalse(result['sign_sensitive'])
        self.assertLess(result['max_HDI_high'],0)
        with self.assertRaises(ValueError):
            assess(np.empty((3,100)))
