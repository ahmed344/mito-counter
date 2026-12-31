"""Regression tests for minimum caliper width measured at pixel centres."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from minimum_feret import compute_minimum_feret_diameter as feret


def trapezoid():
    y, x = np.indices((4, 5))
    return (x + 2 * y <= 6).astype(np.uint8)


class MinimumFeretTest(unittest.TestCase):
    def test_narrowest_strip_can_have_larger_rectangle_area(self):
        mask = trapezoid()
        contour, = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        self.assertAlmostEqual(min(cv2.minAreaRect(contour)[1]), 3)
        self.assertAlmostEqual(feret(mask), 6 / np.sqrt(5))

    def test_invariance(self):
        for k in range(4):
            mask = np.pad(np.rot90(trapezoid(), k), ((3, 5), (1, 2)))
            self.assertAlmostEqual(feret(mask), 6 / np.sqrt(5))
            self.assertAlmostEqual(feret(mask[:, ::-1]), 6 / np.sqrt(5))

    def test_degenerate_and_rectangle(self):
        for mask in (np.zeros((4, 5)), np.eye(1), np.eye(7), np.ones((1, 9))):
            self.assertEqual(feret(mask), 0)
        self.assertAlmostEqual(feret(np.ones((6, 9), dtype=bool)), 5)

    def test_concavity_and_separate_components(self):
        mask = np.ones((6, 9), dtype=np.uint8)
        mask[:4, 1:8] = 0
        self.assertAlmostEqual(feret(mask), 5)
        mask[2:4] = 0
        self.assertAlmostEqual(feret(mask), 5)

    def test_inference_csv_preserves_precision(self):
        from mitonet_infenence import compute_instance_metrics, write_metrics_csv
        with TemporaryDirectory() as d:
            path = Path(d) / 'metrics.csv'
            write_metrics_csv(path, compute_instance_metrics(trapezoid()))
            with path.open(newline='') as f:
                row, = csv.DictReader(f)
            self.assertAlmostEqual(float(row['Minimum_Feret_Diameter']), 6 / np.sqrt(5), places=13)
