"""The statistics workflow must reuse only verified jobs and stop at broken exports."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, call

from dmd_1x.pipeline import stats_fit as fit, stats_data, stats_reports as reports, stats_run as run
from dmd_1x.pipeline.dataset import sha


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = patch.object(fit, "ROOT", Path(temp.name))
        root.start()
        self.addCleanup(root.stop)
        self.job = {"id": "test", "seed": 22, "tune": 7000}
        self.inputs = {"source": "a"}
        base = fit.folder(self.job, self.inputs)
        base.mkdir(parents=True)
        self.trace = base / "trace.nc"
        self.trace.write_bytes(b"traceA")
        self.info = dict(job=self.job, signature=fit.signature(self.job, self.inputs),
                         bytes=6, sha256=sha(self.trace),
                         result=dict(trace_path=str(self.trace), fit_status="warn"))
        self.path = base / "complete.json"

    def test_strict_resume(self):
        self.assertIsNone(fit.checkpoint(self.job, self.inputs))
        self.path.write_text(json.dumps(self.info))
        self.assertEqual(fit.checkpoint(self.job, self.inputs, verify=True), self.info["result"])
        self.assertIsNone(fit.checkpoint(self.job, {"source": "b"}))
        for key in ("seed", "tune"):
            self.assertIsNone(fit.checkpoint({**self.job, key: 11}, self.inputs))
        self.trace.write_bytes(b"traceB")
        self.assertIsNone(fit.checkpoint(self.job, self.inputs, verify=True))
        self.trace.write_bytes(b"trace")
        self.assertIsNone(fit.checkpoint(self.job, self.inputs))

    def test_bad_metadata(self):
        self.path.write_text('{"job":')
        self.assertIsNone(fit.checkpoint(self.job, self.inputs))
        self.path.write_text(json.dumps({**self.info, "result": {"fit_status": "error",
                                                                  "trace_path": str(self.trace)}}))
        self.assertIsNone(fit.checkpoint(self.job, self.inputs))

    def test_single_writer(self):
        with run.lock(), self.assertRaises(BlockingIOError), run.lock():
            self.fail("writer lock was not held")


class StatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = stats_data.jobs()

    def test_coverage(self):
        self.assertEqual(len(reports.groups(self.jobs)), 136)
        self.assertEqual(len(reports.groups(self.jobs[:20])), 7)
        with self.assertRaises(ValueError):
            reports.groups(self.jobs[:19])
        self.assertEqual(len({reports.filename(job) for job in self.jobs}), 8)
        self.assertIn("hierarchical_bayes_muscle_no_compartment_statistics_image_summary.csv",
                      {reports.filename(job) for job in self.jobs})

    def test_flag_before_rounding_without_changing_original_fit(self):
        import h5py
        import pandas as pd

        with TemporaryDirectory() as folder:
            import numpy as np
            path = Path(folder) / "trace.nc"
            with h5py.File(path, "w") as trace:
                trace["posterior/genotype_mean"] = [[[1.0, 2.0]]]
                for key in ("delta_mean", "delta_median"):
                    trace["posterior/" + key + "_response"] = np.random.default_rng(42).normal(size=(4, 2000))
            row = dict(family="positive", likelihood="lognormal", level="image_summary",
                       trace_path=str(path), rhat_max=1.01, divergences=0, fit_status="ok",
                       ppc_fit_status="ok", ppc_warning_message="")
            summary = pd.DataFrame([dict(r_hat=1.0116, ess_bulk=410.1, ess_tail=399.98)])
            with patch("arviz.summary", return_value=summary) as summarizer:
                precise = reports.reported(row)
            self.assertEqual(summarizer.call_args.kwargs["round_to"], "none")
            self.assertEqual(precise["fit_status"], "warn")
            self.assertEqual(precise["warning_message"], "rhat_gt_1.01;ess_tail_lt_400")
            self.assertEqual(row["fit_status"], "ok")

    def test_skew_t_location_and_expected_mean_are_distinct(self):
        import numpy as np

        draw = dict(genotype_mean=np.array([[[1., 3.]]]), image_sigma=np.array([[[1., 1.]]]),
                    skew_student_t_a=np.array([[[2., 2.]]]), skew_student_t_b=np.array([[[2., 2.]]]))
        np.testing.assert_allclose(reports.expected_difference(draw, 1.5), [[3.]])
        draw["skew_student_t_a"][0, 0, 1] = 4.
        self.assertGreater(reports.expected_difference(draw, 1.5).item(), 3.)
        reverse = {key: value[..., ::-1] for key, value in draw.items()}
        np.testing.assert_allclose(reports.expected_difference(draw, 1.5),
                                   -reports.expected_difference(reverse, 1.5))

    def test_replication_thresholds_are_distinct_from_warning_thresholds(self):
        baseline = dict(divergences=19, draws=5000, chains=4, rhat_max=1.01, ess_bulk_min=400,
                        ess_tail_min=400, engine_warning_message="divergences")
        self.assertFalse(run.needs_replication(baseline))
        for change in (dict(divergences=20), dict(rhat_max=1.01001), dict(ess_bulk_min=399.9),
                       dict(ess_tail_min=390), dict(engine_warning_message="delta_median_mixing")):
            self.assertTrue(run.needs_replication({**baseline, **change}))

    @patch("os.sched_getaffinity", return_value=set(range(32)))
    @patch("os.sched_setaffinity")
    def test_affinity_budget(self, affinity, _):
        with patch.dict("os.environ"):
            self.assertEqual(run.budget(), 30)
            affinity.assert_called_once_with(0, list(range(30)))

    def test_failed_checks_do_not_start_batch(self):
        with patch.object(run, "budget", return_value=30), patch.object(run, "lock"), \
                patch.object(run, "preflight", return_value=(self.jobs, {})), \
                patch.object(run, "check_warnings"), patch.object(reports, "write_inputs"), \
                patch.object(run, "sample") as sample, patch.object(run, "remaining") as remaining, \
                patch.object(reports, "publish", side_effect=ValueError("incomplete plot")):
            with self.assertRaisesRegex(ValueError, "incomplete plot"):
                run.main()
            sample.assert_called_once_with(self.jobs[:20], {}, 30)
            remaining.assert_not_called()

    def test_completed_preview_advances_and_reports_only_never_samples(self):
        with patch.object(run, "budget", return_value=30), patch.object(run, "lock"), \
                patch.object(run, "preflight", return_value=(self.jobs, {})), \
                patch.object(run, "check_warnings"), patch.object(reports, "write_inputs"), \
                patch.object(run, "sample") as sample, patch.object(run, "remaining") as remaining, \
                patch.object(reports, "publish") as publish, patch("dmd_1x.pipeline.dataset.save_json"), \
                patch("dmd_1x.visualizations.stats_overlays.run"):
            run.main()
            sample.assert_called_once_with(self.jobs[:20], {}, 30)
            remaining.assert_called_once_with(self.jobs, {}, 30)
            self.assertEqual(publish.call_args_list, [call(self.jobs[:20], {}, 30, preview=True),
                                                       call(self.jobs, {}, 30, preview=False)])
            sample.reset_mock()
            remaining.reset_mock()
            run.main(reports_only=True)
            sample.assert_not_called()
            remaining.assert_not_called()
