"""Exercise the counting registrations on synthetic fields without study files."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from dmd_1x.pipeline import registration as reg


def field(i, x=0, y=0, group="TA_WT", number="1", compartment="IMF"):
    return {
        "id": str(i),
        "group": group,
        "number": number,
        "compartment": compartment,
        "folder": f"{compartment}_{number}",
        "path": f"field-{i}.dm3",
        "acquired": f"2026-01-01T00:00:{i:02d}+01:00",
        "x": str(x),
        "y": str(y),
    }


class RegistrationTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(TemporaryDirectory()))

    def test_partition_precedes_distance_and_image_access(self):
        # Even identical stage coordinates in distinct samples must be ignored.
        fields = [
            field(1),
            field(2, number="2"),
            field(3, group="EOM_WT"),
            field(4, group="TA_DMD"),
        ]
        with (
            patch.object(reg.math, "hypot") as distance,
            patch.object(reg, "_prepare") as prepare,
        ):
            self.assertEqual(reg.build_overlaps(fields, self.cache), [])
            distance.assert_not_called()
            prepare.assert_not_called()
        for other in fields[1:]:
            with self.assertRaisesRegex(ValueError, "one sample"):
                reg._sample_overlaps([fields[0], other], self.cache, None)
            with self.assertRaisesRegex(ValueError, "one sample"):
                reg._register(fields[0], other, {})

    def test_duplicate_ids_and_missing_sample_are_rejected(self):
        for bad in (field(1, number="2"), field(2, group=""), field(2, number="")):
            with self.assertRaises(ValueError):
                reg.build_overlaps([field(1), bad], self.cache)

    def test_apply_stage_radius_within_sample_and_sort_by_numeric_id(self):
        fields = [
            field(12, y=16.0001),
            field(3, number="2"),
            field(10, x=16),
            field(1),
            field(2, number="2"),
        ]

        def record(a, b, frames):
            return {"a": a["id"], "b": b["id"]}

        with (
            patch.object(reg, "_prepare") as prepare,
            patch.object(reg, "_register", record),
        ):
            rows = reg.build_overlaps(fields, self.cache)
        self.assertEqual(
            rows,
            [
                {"match_id": "R001", "a": "1", "b": "10"},
                {"match_id": "R002", "a": "2", "b": "3"},
            ],
        )
        self.assertCountEqual(
            [c.args[1]["id"] for c in prepare.call_args_list], ["1", "2", "3", "10"]
        )

    def test_mixed_compartment_crops_have_expected_affine_and_columns(self):
        image = (
            np.random.default_rng(42)
            .uniform(1, 100, size=(1024, 1280))
            .astype(np.float32)
        )
        a, b = field(1), field(2, x=16, compartment="SS")
        for row, start in [(a, 0), (b, 256)]:
            crop = image[:, start : start + 1024].copy()
            np.save(self.cache / f"{row['id']}.npy", crop)
            row["frame1024_sha256"] = hashlib.sha256(crop).hexdigest()

        before = reg.cv.getNumThreads()
        (row,) = reg.build_overlaps([b, a], self.cache, workers=2)
        self.assertEqual(reg.cv.getNumThreads(), before)
        self.assertEqual(tuple(row), reg.OVERLAP_COLUMNS)
        self.assertTrue(all(isinstance(value, str) for value in row.values()))
        self.assertEqual(
            (row["a"], row["b"], row["accept"], row["flip"]), ("1", "2", "1", "0")
        )
        self.assertEqual(
            (row["folder_a"], row["folder_b"], row["gap_s"]), ("IMF_1", "SS_1", "1.0")
        )
        np.testing.assert_allclose(
            np.fromstring(row["affine"], sep=","), [1, 0, -256, 0, 1, 0], atol=0.1
        )
        self.assertGreater(float(row["corr"]), 0.99)
        self.assertGreater(int(row["votes"]), 5)

        a["frame1024_sha256"] = b["frame1024_sha256"]
        with self.assertRaisesRegex(ValueError, "registration image"):
            reg.build_overlaps([a, b], self.cache)
        self.assertEqual(reg.cv.getNumThreads(), before)

    def test_geometric_filters_precede_patch_matching(self):
        for transform, inliers in (
            ([[1, 0, 0], [0, 1, 0]], 11),
            ([[-1, 0, 1023], [0, 1, 0]], 12),
            ([[1, 0, 0], [0, 1.11, 0]], 12),
            ([[1, 0, 1000], [0, 1, 0]], 12),
        ):
            with (
                self.subTest(transform=transform, inliers=inliers),
                patch.object(
                    reg, "_fit", return_value=(np.array(transform, float), inliers)
                ),
                patch.object(reg, "_patches") as patches,
            ):
                self.assertIsNone(
                    reg._register(field(1), field(2), {"1": Mock(), "2": Mock()})
                )
                patches.assert_not_called()

    def test_patch_votes_and_rounded_median(self):
        fit = (np.eye(2, 3), 12)
        for votes, median, expected in [
            (4, 0.8, False),
            (5, 0.54994, False),
            (5, 0.54996, True),
        ]:
            with (
                self.subTest(votes=votes, median=median),
                patch.object(reg, "_fit", return_value=fit),
                patch.object(reg, "_patches", return_value=(8, votes, median)),
                patch.object(reg, "_correlation", return_value=(1, 99)),
            ):
                row = reg._register(field(1), field(2), {"1": Mock(), "2": Mock()})
                self.assertEqual(row is not None, expected)
