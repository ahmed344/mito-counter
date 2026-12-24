import unittest

import numpy as np

from dmd_1x.pipeline.components import neighbours, split_labels, verify_split
from dmd_1x.tests.comparisons.split_masks import main_candidate


class SplitMasksTest(unittest.TestCase):
    def test_per_id_connectivity_and_reserved_ids(self):
        labels = np.zeros((10, 10), np.uint16)
        labels[1, 1] = labels[2, 2] = 3  # Diagonal connection.
        labels[3, 2] = 1  # Other label in contact.
        labels[6:9, 6:9] = 3
        before = labels.copy()
        split, pieces = split_labels(labels, reserved=[2, 9])
        np.testing.assert_array_equal(labels, before)
        self.assertEqual(set(pieces), {1, 3, 10})
        self.assertEqual(split[2, 2], 10)
        self.assertEqual(split[3, 2], 1)
        self.assertEqual(split[7, 7], 3)
        self.assertEqual(pieces[10], {"parent": 3, "rank": 2, "parts": 2, "area": 2})
        verify_split(labels, split, pieces, [2, 9])
        split[1, 1] = 1
        with self.assertRaises(ValueError):
            verify_split(labels, split, pieces, [2, 9])

    def test_stable_ties_and_selective_ids(self):
        labels = np.array([[1, 0, 1], [2, 0, 2]], dtype=np.uint16)
        full, _ = split_labels(labels)
        selective, pieces = split_labels(labels, selected={2})
        np.testing.assert_array_equal(full, [[1, 0, 3], [2, 0, 4]])
        np.testing.assert_array_equal(selective, [[1, 0, 1], [2, 0, 4]])
        verify_split(labels, selective, pieces, [])

    def test_no_id_wrap(self):
        with self.assertRaises(OverflowError):
            split_labels(np.array([[1, 0, 1]], dtype=np.uint16), reserved=[65535])

    def test_main_only_rule(self):
        main = {"area": 99, "reason": ""}
        tiny = {"area": 1, "reason": "axis_size"}
        self.assertTrue(main_candidate("disconnected", 0, [main, tiny]))
        for reason, lost, pieces in (
            ("disconnected", 0, [main, tiny, tiny]),
            ("disconnected", 1, [main, tiny]),
            ("edge|disconnected", 0, [main, tiny]),
            ("disconnected", 0, [main, {**tiny, "reason": ""}]),
            ("disconnected", 0, [{**main, "reason": "edge"}, tiny]),
        ):
            with self.subTest(pieces=pieces, reason=reason, lost=lost):
                self.assertFalse(main_candidate(reason, lost, pieces))

    def test_other_label_rim_and_border(self):
        mask = np.zeros((5, 5), np.uint8)
        mask[2, 2] = 1
        labels = np.full(mask.shape, 7, np.uint16)
        labels[2, 2] = 1
        self.assertEqual(neighbours(mask, labels), (True, 7))
        self.assertEqual(neighbours(mask[:3], labels[:3]), (True, 0))
        labels[1, 1] = 8
        self.assertEqual(neighbours(mask, labels), (True, 0))
        labels[:] = 0
        self.assertEqual(neighbours(mask, labels), (False, 0))
