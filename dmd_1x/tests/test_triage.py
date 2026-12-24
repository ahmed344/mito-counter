"""Synthetic TEM signals, conservative safeguards and screened cohort measurements."""

import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from dmd_1x.pipeline import analysis, dataset
from dmd_1x.tests.comparisons import triage, triage_screen
from dmd_1x.tests.comparisons.triage_crops import KEY, crop, sample
from dmd_1x.tests.comparisons.triage_features import image_features
from dmd_1x.tests.comparisons.triage_followup import followup_key
from dmd_1x.tests.comparisons.triage_lines import continuity
from dmd_1x.tests.comparisons.triage_residual import residual_key
from dmd_1x.tests.test_analysis import fixture, read
from dmd_1x.visualizations.triage_report import reason


class SignalTest(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.indices((240, 240)) - 120
        self.r = np.hypot(self.x, self.y)
        self.mask = self.r < 51
        self.flat = np.full(self.mask.shape, 120, np.uint8)

    def features(self, image):
        return image_features(
            image, self.mask.astype(np.uint16), np.ones_like(self.mask), 1, 120, 20
        )

    def test_alignment_and_line_continuity_are_distinct(self):
        def stripes(axis):
            return np.rint(120 + 20 * np.cos(axis * 2 * np.pi / 14)).astype(np.uint8)

        parallel = stripes(self.x)
        rotated = np.where(self.mask, stripes(self.y), parallel)
        reversed_tone = np.where(self.mask, 240 - parallel, parallel)
        self.assertGreater(self.features(parallel)["alignment"], 0.95)
        self.assertLess(self.features(rotated)["alignment"], -0.95)
        self.assertGreater(self.features(reversed_tone)["alignment"], 0.95)
        # A reversal preserves the line axis but breaks dark-to-dark correspondence.
        score = continuity(parallel, self.mask, ~self.mask)
        self.assertGreater(score["continuity"], 0.95)
        self.assertGreater(score["excess_continuity"], 0.5)
        self.assertLess(continuity(reversed_tone, self.mask, ~self.mask)["continuity"], -0.9)

    def test_bright_island_dark_rim_and_step(self):
        plain = self.features(self.flat)
        for key in ("texture", "bright", "coherence", "parallel", "rim_fraction", "contrast"):
            self.assertAlmostEqual(plain[key], 0, msg=key)
        island = self.features(np.where(self.r < 25, 200, self.flat))
        self.assertGreater(island["texture"], 3)
        self.assertGreater(island["bright"], 0.20)
        self.assertAlmostEqual(island["bright"], island["island"])
        rim = self.features(np.where(abs(self.r - 51) < 3, 35, self.flat))
        self.assertGreater(rim["rim_fraction"], 0.9)
        self.assertAlmostEqual(rim["contrast"], 0, places=2)
        step = self.features(np.where(self.mask, 85, self.flat))
        self.assertAlmostEqual(step["contrast"], (120 - 85) / 20, places=2)
        self.assertLess(step["rim_fraction"], 0.1)

    def test_missing_context_is_unknown_even_with_adjacent_profiles(self):
        labels = np.where(self.mask, 1, 2).astype(np.uint16)
        for tissue in (np.ones_like(self.mask), self.mask):
            other = labels if tissue.all() else self.mask.astype(np.uint16)
            f = image_features(self.flat, other, tissue, 1, 120, 20)
            self.assertEqual(f["ring_pixels"], 0)
            self.assertEqual(f["valid_arc"], 0)
            for name in ("alignment", "contrast", "rim", "rim_fraction", "boundary_step"):
                self.assertTrue(np.isnan(f[name]), name)
        lines = continuity(self.flat, self.mask, np.zeros_like(self.mask))
        self.assertTrue(all(np.isnan(v) for v in lines.values()))

    def test_padding_and_outline_match_near_corner(self):
        image = np.zeros_like(self.flat)
        box = np.s_[1:21, 2:42]
        image[box] = 220
        tile, side, outline = crop(image, image[box] > 0, box, size=220)
        self.assertEqual(side, 220)
        self.assertEqual(tile.shape, (220, 220))
        self.assertEqual(tile[0, 0], 32)
        self.assertEqual(tile[110, 110], 220)
        xy = np.fromstring(outline[1:-1].replace(",", " "), sep=" ").reshape(-1, 2)
        np.testing.assert_allclose(xy.min(axis=0), [90, 100], atol=1)
        np.testing.assert_allclose(xy.max(axis=0), [130, 120], atol=1)


class DecisionTest(unittest.TestCase):
    def test_report_uses_profile_features_and_scale_support(self):
        profile = pd.Series(
            {
                "aligned": False,
                "continuity": 0.0,
                "texture": 2.0,
                "bright": 0.1,
                "solidity": 0.95,
                "rim": 0.5,
                "rim_fraction": 0.55,
                "iou": 0.8,
            }
        )
        self.assertEqual(reason(profile), "Strong overlap across scales.")
        profile["iou"] = 0.1
        self.assertEqual(reason(profile), "No prominent individual cue.")

    def test_review_queues_are_disjoint_and_cover_all_initial_candidates(self):
        ids = np.arange(1800)
        data = pd.DataFrame(
            {
                "field_id": ids // 30,
                "Id": ids % 30,
                "action": np.where(ids < 150, "flag", np.where(ids < 400, "check", "keep")),
                "rat": "A",
                "muscle": "TA",
                "compartment": "IMF",
                "scale_votes": np.tile(["2", "4", "2|4"], 600),
                "precise": ids / len(ids),
                "continuity": 0,
                "rim_fraction": 0,
                "contrast": 0,
                "dark_rim": 0,
                "texture": 0,
            }
        )
        dev = sample(data)
        self.assertEqual(len(dev), 3 * 8)
        audit = triage.audit_key(data, dev)
        followup = followup_key(data, dev, audit)
        used = pd.concat([dev, audit, followup])
        required = data[data.action != "keep"].set_index(KEY).index
        self.assertTrue(required.isin(used.set_index(KEY).index).all())
        residual = residual_key(data, used)
        self.assertFalse(pd.concat([used, residual]).duplicated(KEY).any())
        signal = residual.merge(data, on=KEY).groupby("search").precise
        self.assertGreater(signal.min()["parallel"], signal.max()["control"])

    def test_calls_require_distinct_keys_and_consensus(self):
        key = pd.DataFrame({"field_id": 1, "Id": [4, 3, 2, 1], "code": [4, 3, 2, 1]})
        with TemporaryDirectory() as tmp, patch.object(triage, "HERE", Path(tmp)):
            (Path(tmp) / "test_a.txt").write_text("M F T U")
            (Path(tmp) / "test_b.txt").write_text("F T T F")
            result = triage.calls(key, "test")
            self.assertEqual(result.Id.tolist(), [1, 2, 3, 4])
            self.assertEqual(result.v.tolist(), ["F", "U", "T", "U"])
            with self.assertRaisesRegex(ValueError, "Invalid review key"):
                triage.calls(key.assign(Id=1), "test")
            (Path(tmp) / "test_b.txt").write_text("F T T")
            with self.assertRaisesRegex(ValueError, "do not match"):
                triage.calls(key, "test")

    def test_holdout_excludes_entire_rat_from_model_and_imputation(self):
        data = pd.DataFrame(
            {"rat": list("AABBCC"), "v": list("FTFTFT"), "signal": [8, np.nan, 3, 0, 4, 1]}
        )
        scores, fits = triage.crossfit(data, data, ["signal"])
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(fits["A"]["trained_on"], ["B", "C"])
        self.assertEqual(fits["A"]["median"], [2])
        self.assertGreater(scores[0], scores[1])
        changed = data.copy()
        changed.loc[changed.rat == "A", ["v", "signal"]] = [["T", -10], ["F", 42]]
        again, _ = triage.crossfit(data, changed, ["signal"])
        np.testing.assert_allclose(scores[:2], again[:2])

    def test_conservative_conditions_and_uncertainty_vetoes(self):
        base = {
            "score": 0.85,
            "only4": 1,
            "iou": 0.1,
            "dark_rim": 1,
            "rim_fraction": 0.4,
            "contrast": 0.5,
            "v": "F",
            "initial_action": "keep",
        }
        changes = [
            {"score": 0.849},
            {"only4": 0},
            {"iou": 0.20},
            {"dark_rim": 1.5},
            {"rim_fraction": 0.55},
            {"contrast": 1},
            {"contrast": np.nan},
            {"rim_fraction": np.nan},
        ]
        rows = [base, *(base | c for c in changes), base | {"v": "U"}, base | {"v": "T"}]
        out = triage_screen.decisions(pd.DataFrame(rows))
        self.assertEqual(out.priority.tolist(), [True] + [False] * len(changes) + [True, True])
        self.assertEqual(out.proposed.tolist(), [True] + [False] * (len(rows) - 1))
        self.assertEqual(out.action.tolist(), ["flag"] + ["check"] * (len(rows) - 1))
        with self.assertRaisesRegex(ValueError, "Incomplete visual review"):
            triage_screen.decisions(pd.DataFrame([base | {"v": None}]))
        low = triage_screen.decisions(pd.DataFrame([base | {"score": 0.01, "v": None}]))
        self.assertEqual(low.action.tolist(), ["keep"])


class ScreenedCohortTest(unittest.TestCase):
    def test_screened_owner_removes_shape_and_owned_pixels_only(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(analysis, "SHAPE", (96, 96)),
            patch.object(analysis, "FIELD_COUNT", 24),
            patch.object(dataset, "RESULTS", Path(tmp)),
        ):
            src = Path(tmp) / "inputs"
            src.mkdir()
            fields = []
            groups = product(("EOM_WT", "TA_WT", "EOM_DMD", "TA_DMD"), "123", ("SS", "IMF"))
            for i, (g, n, c) in enumerate(groups, 1):
                fields.append(
                    {
                        "group": g,
                        "number": n,
                        "compartment": c,
                        "id": str(i),
                        "path": f"{i}.dm3",
                        "nm": "10",
                    }
                )
                labels = np.zeros(analysis.SHAPE, np.uint16)
                if i == 1:
                    labels[55:65, 38:71] = 3  # SS owner, mixed, 300 of 330 px owned
                    labels[:10, 7:40] = 7  # edge, still contributes foreground
                elif i == 2:
                    labels[55:65, 1:34] = 9  # farther view of the screened profile
                    labels[15:25, 55:88] = 3  # same ID in a different field
                elif i == 3:
                    labels[30:40, 34:67] = 2
                    labels[49:59, 34:67] = 3
                fixture(src, i, labels, np.full(analysis.SHAPE, 255, np.uint8))
            pairs = [{"a": "1", "b": "2", "affine": "1,0,-10,0,1,0"}]
            ids = frozenset({(1, 3), (3, 2)})
            base = Path(tmp) / "tests/measurements/4"
            alt = Path(tmp) / "tests/false_positive_screen/4/conservative"
            before = analysis.analyze(fields, pairs, src, base, "4")
            after = analysis.analyze(fields, pairs, src, alt, "4", screened_ids=ids)
            self.assertEqual(before["raw_profiles"], after["raw_profiles"])
            self.assertEqual((before["primary_profiles"], after["primary_profiles"]), (4, 2))
            self.assertEqual(after["exclusions"], {"fp_screen": 2, "edge": 1, "nonowner": 1})

            def rows(folder, name, *keys):
                return {tuple(row[k] for k in keys): row for row in read(folder / f"{name}.csv")}

            original = rows(base, "measurements", "field_id", "Id")
            raw = rows(alt, "measurements", "field_id", "Id")
            self.assertEqual(raw["1", "3"]["sensitivity_exclusion"], "fp_screen|mixed")
            self.assertEqual(raw["3", "2"]["sensitivity_exclusion"], "fp_screen")
            self.assertEqual(raw["2", "9"], original["2", "9"])
            self.assertEqual(raw["1", "7"], original["1", "7"])
            prior = rows(base, "fields", "field_id", "view")
            current = rows(alt, "fields", "field_id", "view")
            for key, old in prior.items():
                new = current[key]
                self.assertEqual(old["owned_tissue_px"], new["owned_tissue_px"])
                fid, view = key
                # The mixed centroid was already absent from sensitivity counts,
                # but two columns of the screened profile extend into SS-only tissue.
                loss = {"1": 300 if view != "sensitivity" else 20, "3": 330}.get(fid, 0)
                self.assertEqual(int(old["owned_mito_px"]) - int(new["owned_mito_px"]), loss, key)
            cleaned = rows(alt, "measurements_cleaned", "field_id", "Id", "view")
            self.assertEqual(
                set(cleaned), set(product("23", ["3"], ("primary", "pooled", "sensitivity")))
            )
            old = rows(base, "measurements_cleaned", "field_id", "Id", "view")
            self.assertAlmostEqual(float(old["3", "3", "primary"]["nnd_um"]), 0.19)
            self.assertEqual(cleaned["3", "3", "primary"]["nnd_um"], "")
            self.assertAlmostEqual(
                float(cleaned["3", "3", "primary"]["voronoi_um2"]), 96**2 * 0.01**2
            )
            for bad, reason in [((1, 7), "subset of primary"), ((1, 99), "Unknown screened")]:
                with self.assertRaisesRegex(ValueError, reason):
                    analysis.analyze(fields, pairs, src, alt, "4", screened_ids={bad})
            for protected in (
                Path(tmp) / "measurements",
                Path(tmp) / "intermediate/filtered",
                base,
            ):
                with (
                    self.subTest(path=protected),
                    self.assertRaisesRegex(ValueError, "separate directory"),
                ):
                    analysis.analyze(fields, pairs, src, protected, "4", screened_ids=ids)
