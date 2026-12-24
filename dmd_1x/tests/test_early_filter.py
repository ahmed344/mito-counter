"""Verify that the first masks and measurements written already exclude the review."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

from dmd_1x.pipeline import early_filter as early
from dmd_1x.pipeline import expanded_review, fusion, segment
from dmd_1x.pipeline.dataset import read_table, save_json, sha


class EarlyFilterTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(early, "SIZE", 48))
        self.row = {"id": "1", "sha256": "synthetic"}
        self.d = self.root / "0001"
        self.d.mkdir()
        save_json(self.d / "input.json", self.row)
        for name in ("native.tif", "corrected.tif"):
            tifffile.imwrite(self.d / name, np.zeros((48, 48), np.uint8))

        # Source IDs are reused for different objects on the two scales. The
        # middle profile covers one pixel of the largest profile after fusion.
        self.maps = {s: np.zeros((48, 48), np.uint16) for s in (2, 4)}
        self.maps[4][4:20, 4:20] = 7
        self.maps[4][20:30, 20:30] = 2
        self.maps[2][19:29, 19:29] = 7
        self.maps[2][32:38, 32:38] = 2
        self.fused, self.objects, _ = fusion.combine(self.maps, (2, 4))
        self.assertEqual(self.fused[19, 19], 2)
        self.review = self.decision([2])

    def decision(self, ids):
        sig = expanded_review.signature(self.maps, self.fused, self.objects, ids)
        return {"ids": ids, "signature": sig}

    def test_inference_filters_before_every_write_and_measurement(self):
        expected = {
            "2": np.where(self.maps[2] == 7, 0, self.maps[2]),
            "4": np.where(self.maps[4] == 2, 0, self.maps[4]),
            "4-2": np.where(self.fused == 2, 0, self.fused),
        }
        calls = []

        def checked(writer):
            def wrapper(path, labels):
                calls.append(path.name)
                np.testing.assert_array_equal(labels, expected[path.stem.split("_")[1]])
                writer(path, labels)

            return wrapper

        with (
            patch.object(early, "ACTIVE", self.root),
            patch.object(early, "baseline_folder", return_value=self.root / "absent"),
            patch.object(early, "load_review", return_value={"fields": {"1": self.review}}),
            patch.object(segment, "write_tif", checked(segment.write_tif)),
            patch.object(fusion, "metrics", checked(fusion.metrics)),
        ):
            early.run([self.row], lambda image, scale: self.maps[scale].copy())

        self.assertCountEqual(calls, [f for f in early.ARTIFACTS if not f.endswith(".json")])
        for scale, mask in expected.items():
            np.testing.assert_array_equal(tifffile.imread(self.d / f"labels_{scale}.tif"), mask)
            rows = read_table(self.d / f"metrics_{scale}.csv")
            areas = {int(r["Id"]): float(r["Area"]) for r in rows}
            self.assertEqual(areas, {i: (mask == i).sum() for i in np.unique(mask) if i})
        lineage = json.loads((self.d / "lineage_4-2.json").read_text())
        self.assertEqual(lineage["objects"], {str(i): self.objects[i] for i in (1, 3)})
        # The retained neighbours are now farther apart than the removed middle profile.
        for row in read_table(self.d / "metrics_4-2.csv"):
            self.assertGreater(float(row["NND"]), 30)

    def test_changed_nonrepresentative_outline_stops_before_writing(self):
        self.maps[4][29, 29] = 0
        fused, _, _ = fusion.combine(self.maps, (2, 4))
        np.testing.assert_array_equal(fused, self.fused)
        initial = set(self.d.iterdir())
        with (
            patch.object(segment, "write_tif") as write,
            patch.object(fusion, "metrics") as measure,
        ):
            with self.assertRaisesRegex(ValueError, "reviewed outlines"):
                early.publish(self.d, self.row, self.maps, self.review)
            write.assert_not_called()
            measure.assert_not_called()
        self.assertEqual(set(self.d.iterdir()), initial)

    def test_rejecting_every_profile_leaves_empty_valid_outputs(self):
        early.publish(self.d, self.row, self.maps, self.decision([1, 2, 3]))
        for scale in ("2", "4", "4-2"):
            self.assertFalse(tifffile.imread(self.d / f"labels_{scale}.tif").any())
            self.assertEqual(read_table(self.d / f"metrics_{scale}.csv"), [])
        self.assertTrue(early.complete(self.d, self.row))

    def test_cache_depends_on_image_review_and_all_outputs(self):
        early.publish(self.d, self.row, self.maps, self.review)
        self.assertTrue(early.complete(self.d, self.row))
        self.assertFalse(early.complete(self.d, dict(self.row, sha256="another-image")))
        with patch.object(early, "PACK_SHA", "another-review"):
            self.assertFalse(early.complete(self.d, self.row))
        for name in (*early.ARTIFACTS, "native.tif", "corrected.tif", "input.json"):
            with self.subTest(name=name):
                path = self.d / name
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                self.assertFalse(early.complete(self.d, self.row))
                path.write_bytes(original)

    def test_tampered_decision_file_is_rejected(self):
        pack = self.root / "review.json"
        save_json(pack, {"fields": {}})
        with (
            patch.object(expanded_review, "PACK", pack),
            self.assertRaisesRegex(ValueError, "Changed expanded review"),
        ):
            expanded_review.load_review()

    def test_bad_cache_stops_before_publishing_even_in_unaffected_field(self):
        baseline = self.root / "source"
        baseline.mkdir()
        hashes = {"corrected.tif": sha(self.d / "corrected.tif")}
        for scale, mask in self.maps.items():
            path = baseline / f"labels_{scale}.tif"
            tifffile.imwrite(path, mask)
            hashes[path.name] = sha(path)
        hashes["labels_4.tif"] = "stale"
        with (
            patch.object(early, "ACTIVE", self.root),
            patch.object(early, "baseline_folder", return_value=baseline),
            patch.object(early, "load_review", return_value={"fields": {}}),
            patch.object(early, "reviewed_inputs", return_value={"1": hashes}),
            patch.object(early, "publish") as publish,
        ):
            with self.assertRaisesRegex(ValueError, "Changed input"):
                early.run([self.row], None, from_cache=True)
            publish.assert_not_called()

    def test_full_fusion_never_regenerates_filtered_outputs(self):
        early.publish(self.d, self.row, self.maps, self.review)
        with (
            patch.object(early, "ACTIVE", self.root),
            patch.object(early, "load_review"),
            patch.object(fusion, "inventory", return_value=([self.row], [])),
            patch.object(early, "OUTPUT", self.root / "filtered"),
            patch.object(fusion, "mask_field", return_value={"field_id": 1}) as tissue,
            patch.object(fusion, "process") as raw_fusion,
        ):
            fusion.run("4-2")
            self.assertEqual(read_table(early.OUTPUT / "tissue_qc.csv"), [{"field_id": "1"}])
            tissue.assert_called_once_with(self.row, self.root)
            raw_fusion.assert_not_called()
            (self.d / "screened.json").unlink()
            with self.assertRaisesRegex(ValueError, "Missing or stale"):
                fusion.run("4-2")
            raw_fusion.assert_not_called()
