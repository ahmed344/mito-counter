"""Small synthetic fixtures for the paired article exports. No study files needed."""

import contextlib
import csv
import io
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from dmd_1x.article import tables
from dmd_1x.article.__main__ import main


class ArticleTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_contrasts(self):
        plan = list(tables.contrast_plan())
        self.assertEqual(len(plan), 19)
        self.assertEqual(len({(kind, name) for _, kind, name, _ in plan}), 19)
        # A non-additive design distinguishes all signs, including the three-way.
        cells = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0])
        coefficients = np.stack([r[-1] for r in plan])
        np.testing.assert_array_equal(coefficients.sum(axis=1), 0)
        np.testing.assert_array_equal(
            coefficients @ cells,
            [
                15,
                30,
                60,
                120,
                3,
                6,
                48,
                96,
                1,
                16,
                4,
                64,
                15,
                60,
                45,
                45,
                90,
                3,
                48,
            ],
        )

    def test_signed_differences_are_draw_wise(self):
        # The median DMD minus the median WT is 10, but the paired effect is 1.
        samples = np.ones((4, 3, 8))
        samples[:, :, 0] = [1, 10, 20]
        samples[:, :, 4] = [2, 30, 20]
        for metric in tables.OUTCOMES:
            np.savez(self.root / f"{metric}.npz", sample=samples)
        groups, contrasts = tables.build_tables(self.root)
        self.assertEqual(
            groups[1]["Posterior median"] - groups[0]["Posterior median"], 10
        )
        self.assertEqual(contrasts[0]["median"], 1)
        self.assertEqual(contrasts[0]["marker"], "ns")

    def test_rat_order_and_equal_weights(self):
        rats = np.arange(4 * 12 * 6 * 4, dtype=float).reshape(4, 12, 6, 4)
        file = self.root / "test.npz"
        np.savez(file, rats=rats, rat_names=tables.RATS, condition=tables.CONDITIONS)
        expected = np.concatenate(
            [rats[:, :, :3].mean(axis=2), rats[:, :, 3:].mean(axis=2)], axis=2
        )
        np.testing.assert_array_equal(tables.load_groups(file, "NND"), expected)
        np.savez(file, rats=rats, sample=expected + 1)
        with self.assertRaisesRegex(ValueError, "equal-rat"):
            tables.load_groups(file, "NND")
        for field, bad in (
            ("rat_names", tables.RATS[::-1]),
            ("condition", tables.CONDITIONS[::-1]),
        ):
            np.savez(file, rats=rats, **{field: bad})
            with self.assertRaisesRegex(ValueError, field):
                tables.load_groups(file, "NND")

    def test_interval_and_markers(self):
        x = np.r_[np.arange(39), 1000.0].reshape(4, 10, 1)
        median, lo, hi = tables.summarize(x)
        self.assertEqual([median.item(), lo.item(), hi.item()], [19.5, 0, 38])
        self.assertEqual(tables.marker(-0.03, -0.01, 0.99), "*")
        self.assertEqual(tables.marker(0, 0.01, 0.9), "†")
        self.assertEqual(tables.marker(-0.03, 0.01, 0.899), "ns")
        self.assertEqual(
            tables.display(0.001, -0.00012, 0.01, "Solidity"),
            "+0.0010  [−0.0001, +0.0100]",
        )

    def test_draw_format(self):
        path = self.root / "wrong.npz"
        for bad in (np.ones((4, 10, 7)), np.ones((40, 8)), np.full((4, 10, 8), np.nan)):
            np.savez(path, sample=bad)
            with self.assertRaisesRegex(ValueError, "finite"):
                tables.load_groups(path, "NND")

    def test_export_and_width_override(self):
        samples = np.ones((4, 10, 8))
        for metric in tables.OUTCOMES:
            np.savez(self.root / f"{metric}.npz", sample=samples)
        np.savez(
            self.root / f"{tables.WIDTH}.npz",
            sample=samples,
            chain_file="w_gmix_-1_0.npz",
        )
        with self.assertRaisesRegex(ValueError, "--width"):
            tables.build_tables(self.root)
        width = self.root / "corrected.npz"
        np.savez(width, sample=samples * 2)
        out = self.root / "paper"
        argv = ["--draws", str(self.root), "--width", str(width), "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            main(argv)
        with (out / "Violin_estimates.csv").open(encoding="utf-8-sig") as src:
            groups = list(csv.DictReader(src))
        with (out / "Supplementary_values.csv").open(encoding="utf-8") as src:
            contrasts = list(csv.DictReader(src))
        self.assertEqual(len(groups), 56)
        self.assertEqual(len(contrasts), 133)
        self.assertEqual(
            Counter(row["figure"] for row in contrasts),
            {"S1": 28, "S2": 28, "S3": 28, "S4": 21, "S5": 28},
        )
        self.assertEqual(
            {row["Panel"] for row in groups if float(row["Posterior median"]) == 2},
            {"2I", "2J"},
        )
        self.assertEqual(
            [r["figure"] for r in contrasts if r["metric"] == "Voronoi_Cell_Area"][:8],
            ["S1"] * 4 + ["S2"] * 4,
        )
        with self.assertRaisesRegex(ValueError, "differs"):
            tables.verify(out)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(argv)  # Existing output is protected.


if __name__ == "__main__":
    unittest.main()
