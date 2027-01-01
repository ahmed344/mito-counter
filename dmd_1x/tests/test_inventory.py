"""DM3 inventory checks using synthetic native pixels and a stand-in tag reader."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dmd_1x.pipeline import inventory


class InventoryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name) / "RAW"
        self.cache = Path(tmp.name) / "frames"
        self.images = {}
        self.pixels = np.arange(64, dtype="<f4").reshape(8, 8)
        self.enterContext(patch.object(inventory, "SIZE", 8))
        self.enterContext(
            patch.object(inventory, "DigitalMicrographReader", self.reader)
        )

    def reader(self, stream):
        image = self.images[Path(stream.name)]
        return SimpleNamespace(
            parse_file=lambda: None,
            tags_dict={"ImageList": {"TagGroup1": image}},
        )

    def add(self, name, tick=0):
        path = self.raw / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test" + self.pixels.tobytes())
        dim = {"Scale": 0.0025, "Units": "µm"}
        self.images[path] = {
            "ImageData": {
                "Data": {
                    "offset": 4,
                    "endian": "little",
                    "size_bytes": self.pixels.nbytes,
                },
                "DataType": 2,
                "Dimensions": {"Data0": 8, "Data1": 8},
                "Calibrations": {
                    "Dimension": {"TagGroup0": dim, "TagGroup1": dim.copy()}
                },
            },
            "ImageTags": {
                "DataBar": {"Acquisition Time (OS)": 116444736000000000 + tick},
                "Microscope Info": {
                    "Indicated Magnification": 4800,
                    "Stage Position": {"Stage X": -1.5, "Stage Y": 3.25},
                },
            },
        }
        return path

    def test_acquisition_order_relative_paths_and_frame_hashes(self):
        self.add("EOM WT/S3/IMF/ME DATA/a.dm3", tick=10)
        first = self.add("TA DMD/S1/SS/ME DATA/b.DM3")
        rows = inventory.build_inventory(self.raw, self.cache, workers=2)
        self.assertEqual([r["id"] for r in rows], ["1", "2"])
        row = rows[0]
        self.assertEqual(tuple(row), inventory.INVENTORY_COLUMNS)
        self.assertEqual(row["path"], first.relative_to(self.raw).as_posix())
        self.assertEqual(row["acquired"], "1970-01-01T01:00:00.000000+01:00")
        self.assertEqual(row["group"], "TA_DMD")
        self.assertEqual(row["folder"], "SS_1")
        self.assertEqual((row["nm"], row["x"], row["y"]), ("2.5", "-1.5", "3.25"))
        self.assertEqual(row["sha256"], hashlib.sha256(first.read_bytes()).hexdigest())
        self.assertEqual(row["pixel_sha256"], hashlib.sha256(self.pixels).hexdigest())
        frame = np.load(self.cache / "1.npy", allow_pickle=False)
        self.assertEqual((frame.shape, frame.dtype), ((1024, 1024), np.float32))
        self.assertEqual(row["frame1024_sha256"], hashlib.sha256(frame).hexdigest())

    def test_refuse_ambiguous_acquisition_ids(self):
        self.add("TA WT/S1/IMF/ME DATA/a.dm3")
        self.add("TA WT/S1/IMF/ME DATA/b.dm3")
        with self.assertRaisesRegex(ValueError, "distinct acquisition timestamps"):
            inventory.build_inventory(self.raw, self.cache)
        self.assertFalse(self.cache.exists())

    def test_bad_calibration_or_layout(self):
        path = self.add("TA WT/S2/SS/ME DATA/a.dm3")
        data = self.images[path]["ImageData"]
        second = data["Calibrations"]["Dimension"]["TagGroup1"]
        for target, key, value in (
            (second, "Scale", 0.003),
            (data["Dimensions"], "Data0", 7),
            (data["Data"], "endian", "big"),
            (data["Data"], "offset", 8),
        ):
            with (
                self.subTest(key=key),
                patch.dict(target, {key: value}),
                self.assertRaisesRegex(ValueError, "layout or calibration"),
            ):
                inventory.build_inventory(self.raw, self.cache)

    def test_refuse_source_tree_or_existing_frames(self):
        self.add("TA WT/S2/SS/ME DATA/a.dm3")
        with self.assertRaisesRegex(ValueError, "outside RAW"):
            inventory.build_inventory(self.raw, self.raw / "subdir")
        self.cache.mkdir()
        existing = self.cache / "1.npy"
        existing.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            inventory.build_inventory(self.raw, self.cache)
        self.assertEqual(existing.read_bytes(), b"keep")

    def test_nonfinite_pixels(self):
        self.pixels[0, 0] = np.nan
        self.add("TA WT/S1/IMF/ME DATA/a.dm3")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            inventory.build_inventory(self.raw, self.cache)


if __name__ == "__main__":
    unittest.main()
