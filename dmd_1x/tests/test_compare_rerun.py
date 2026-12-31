"""Regression cases for the read-only rerun comparison. No study data required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from dmd_1x.pipeline import compare_rerun as compare


def estimate(ident, **fields):
    row = dict(id=ident, delta=0.1, HDI_low=-0.1, HDI_high=0.3, pd_percent=90, symbol="†",
               engine_fit_status="ok", fit_status="ok", estimate_status="available",
               warning_message="", divergences=0, rhat_max=1.0, ess_bulk_min=500, ess_tail_min=500,
               ppc_fraction_over_one=0, check_symbol=None, check_delta=None)
    return {**row, **fields}


class RerunComparison(unittest.TestCase):
    def test_agreement_requires_intervals_on_the_same_side(self):
        frame = pd.DataFrame({
            "M2_HDI_low": [1, -3, -3, -3], "M2_HDI_high": [3, -1, -1, -1],
            "M3a_HDI_low": [2, -2, 1, -1], "M3a_HDI_high": [3, -1, 2, 0],
        })
        self.assertEqual(compare._agreement(frame, ["M2", "M3a"]).tolist(), [True, True, False, False])

    def test_chain_check_uses_percentage_points_and_original_draws(self):
        import h5py
        import numpy as np
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fits" / "a" / "checkpoint" / "trace.nc"
            path.parent.mkdir(parents=True)
            samples = np.full((4, 100), 0.02)
            samples[0, :18] = -0.01
            with h5py.File(path, "w") as trace:
                trace["posterior/delta_median_response"] = samples
                trace["sample_stats/reached_max_treedepth"] = np.zeros_like(samples)
                trace["sample_stats/energy"] = np.random.default_rng(42).normal(size=samples.shape)
            frame = pd.DataFrame([dict(id="a", trace_path=str(path), draws=100, metric="Area_fraction",
                                       delta=2.0, symbol="*")]).set_index("id")
            result = compare._m1_checks(frame, Path(tmp)).loc["a"]
            self.assertTrue(result.star_sensitive)
            self.assertFalse(result.sign_sensitive)
            self.assertEqual(result.full_delta, 2.0)
            with self.assertRaisesRegex(ValueError, "differs from the trace"):
                compare._m1_checks(frame.assign(symbol="†"), Path(tmp))

    def test_exact_matching_ignores_order_and_rejects_stale_results(self):
        rows = [estimate("a", n_obs_A=1), estimate("b", n_obs_A=2)]
        indexed = compare._indexed(pd.DataFrame(rows), 2, "run")
        compare._match(indexed, indexed.iloc[::-1], ["n_obs_A", "check_delta"], "run")
        with self.assertRaisesRegex(ValueError, "distinct contrast IDs"):
            compare._indexed(pd.DataFrame([rows[0], rows[0]]), 2, "run")
        with self.assertRaisesRegex(ValueError, "different contrast IDs"):
            compare._match(indexed, indexed.rename(index={"b": "c"}), ["delta"], "run")
        for field in ("n_obs_A", "HDI_high"):
            changed = indexed.copy()
            changed.loc["a", field] += 1
            with self.assertRaisesRegex(ValueError, field):
                compare._match(indexed, changed, [field], "run")

    def test_count_joint_diagnostics_per_fit_and_sensitivity_per_contrast(self):
        rows = [estimate(str(i), job_id="job", engine_fit_status="warn", fit_status="warn",
                         warning_message="divergences,ppc_sd_mismatch", divergences=3,
                         symbol_sensitive=False, star_sensitive=False, sign_sensitive=i == 2,
                         check_symbol="†" if i else "*", check_delta=0.1) for i in range(5)]
        frame = compare._flags(pd.DataFrame(rows).set_index("id"))
        counts = compare._diagnostics({"M2": frame}).loc["M2"]
        for field in ("fits", "sampler", "ppc", "sampler_and_ppc", "divergent_fits",
                      "repeated_fits", "repeat_changes", "chain_changes"):
            self.assertEqual(counts[field], 1, field)
        self.assertEqual(counts.divergences, 3)

    def test_separate_coverage_from_mismatch_and_unavailable_repeats(self):
        data = pd.DataFrame([
            estimate("a", ppc_fraction_over_one=10, ppc_fit_status="ok"),
            estimate("b", ppc_fit_status="warn", fit_status="warn"),
            estimate("c", ppc_fit_status="ok", check_symbol="†", check_delta=-0.2),
            estimate("d", ppc_fit_status="ok"),
        ]).set_index("id")
        frame = compare._flags(data)
        self.assertEqual(frame.review.tolist(), [True, True, True, False])
        self.assertEqual(frame.repeated.sum(), 1)
        self.assertEqual(frame.repeat_change.sum(), 1)
        self.assertEqual(frame.ppc.sum(), 1)
        self.assertEqual(frame.above_100.sum(), 1)
        with self.assertRaisesRegex(ValueError, "Incorrect annotation"):
            compare._flags(data.assign(symbol="*"))
        with self.assertRaisesRegex(ValueError, "Incomplete independent repeat"):
            compare._flags(data.assign(check_delta=None))

    def test_reversal_and_star_change_are_independent(self):
        old = pd.DataFrame([estimate("a"), estimate("b", symbol="*"), estimate("c", symbol="*")])
        new = pd.DataFrame([estimate("a", symbol="*", HDI_low=0.05, delta=0.2),
                            estimate("b"), estimate("c", symbol="*", delta=-1)])
        changes = compare._changes(old, new)
        self.assertEqual(changes.changed.tolist(), [True, True, False])
        self.assertEqual(changes.gained.tolist(), [True, False, False])
        self.assertEqual(changes.lost.tolist(), [False, True, False])
        self.assertEqual(changes.reversed.tolist(), [False, False, True])
        self.assertAlmostEqual(changes.width_change[0], -0.15)
        self.assertAlmostEqual(changes.delta_change[0], 0.1)

    def test_never_write_in_input_tree(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for output in (root, root / "statistics", root / "joint" / "report"):
                with self.assertRaisesRegex(ValueError, "separate output"):
                    compare.compare(root / "statistics", root / "rerun", root / "joint", output)
            self.assertFalse(any(root.iterdir()))


if __name__ == "__main__":
    unittest.main()
