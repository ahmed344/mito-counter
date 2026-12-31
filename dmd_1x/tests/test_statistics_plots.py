"""Synthetic checks of the corrected-study figures, without acquisition data."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dmd_1x.paper_tables import WT, DMD, MUSCLES, REGIONS
from dmd_1x.pipeline import stats_data
from dmd_1x.visualizations import statistics as charts


def _example():
    jobs, rows, fields = [], [], []
    rng = np.random.default_rng(445)
    for muscle in MUSCLES:
        for region in REGIONS:
            job = dict(id=f"example_{len(jobs)}", level="image_summary", axis="genotype",
                       view="primary", muscle=muscle, compartment=region, metric="Area_fraction")
            jobs.append(job)
            row = dict(**job, model_level=job["level"], fit_status="ok", wt_label=WT, ko_label=DMD,
                       family="positive", n_obs_wt=30, n_obs_ko=30, likelihood_name="lognormal")
            for key in ["delta_mean", "delta_median", "delta_image_variance"]:
                row[key] = 0.012
                row[key + "_hdi_low"] = -0.003
                row[key + "_hdi_high"] = 0.025
                row[key + "_pd"] = 92.4
            rows.append(row)
            for condition, mean in ((WT, 0.10), (DMD, 0.112)):
                for i, value in enumerate([0, np.nan, *rng.normal(mean, 0.02, 30)]):
                    fields.append(dict(Condition=condition, Muscle=muscle, Block=i % 3 + 1,
                                       Compartment=region, image=str(len(fields)), Area_fraction=value))
    rows[0].update(fit_status="warn", engine_fit_status="warn")
    return jobs, rows, pd.DataFrame(fields)


def _trace(path, data):
    rng = np.random.default_rng(42)
    shape = 4, 100
    posterior = dict(genotype_mean=rng.normal(size=(*shape, 2)), animal_variance=rng.gamma(2, size=shape),
                     image_variance=rng.gamma(2, size=(*shape, 2)), delta_mean=rng.normal(size=shape),
                     delta_image_variance=rng.normal(size=shape))
    for name in ("delta_median", "delta_mean", "delta_image_variance"):
        posterior[name + "_response"] = rng.normal(0.012, 0.01, shape)
    ppc = rng.normal(data.y, 0.1, size=(*shape, len(data.y)))
    idata = az.from_dict(posterior=posterior, posterior_predictive={"observed_metric": ppc},
                         sample_stats=dict(energy=rng.normal(size=shape), diverging=np.zeros(shape, bool)))
    idata.to_netcdf(path)


class StatisticsPlots(unittest.TestCase):
    def test_metric_labels_and_fit_filter(self):
        for metric in (*stats_data.IMAGE_METRICS, *stats_data.INSTANCE_METRICS):
            self.assertNotIn("center", charts._axis_label(metric))
        jobs, rows, frame = _example()
        sample = charts._samples(jobs[0], rows[0], frame)
        self.assertEqual(len(sample), 60)
        self.assertTrue(sample.Value.between(1, 100).all())
        self.assertEqual(charts._effect(rows[0], "delta_median"), ("1.2  [-0.3, 2.5]  92.4%", "†"))
        self.assertIn("sampler", charts._warning(rows[0]))
        self.assertEqual(charts._effect(rows[0], "delta_image_variance")[0].split()[0], "120")
        self.assertEqual(charts._axis_label("Density"), "Profile count (profiles/image)")

    def test_individual_and_grouped_annotations_keep_all_review_reasons(self):
        jobs, rows, _ = _example()
        rows[0].update(ppc_fit_status="warn", ppc_fraction_over_one=2, symbol_changed=True)
        rows[1].update(ppc_fraction_over_one=1)
        for size in (1, len(jobs)):
            with self.subTest(comparisons=size):
                fig, ax = plt.subplots()
                try:
                    charts._annotate(ax, jobs[:size], rows[:size], ["WT", "DMD"])
                    labels = [text.get_text() for text in ax.texts]
                    self.assertEqual(labels.count("Median   1.2  [-0.3, 2.5]  92.4%  †"), size)
                    self.assertEqual(labels.count("Mean   1.2  [-0.3, 2.5]  92.4%"), size)
                    self.assertIn("Review sampler and predictive check\nPredicted area exceeds 100%\n"
                                  "Symbol varies by seed", labels)
                    self.assertEqual(labels.count("Predicted area exceeds 100%"), int(size > 1))
                finally:
                    plt.close(fig)

    def test_pooled_muscle_groups(self):
        jobs, rows, frame = _example()
        frame["Compartment"] = "All compartments"
        frame["Circularity"] = frame["Area_fraction"]
        frame["Id"] = 1
        job = dict(jobs[0], level="instance", axis="muscle", muscle=DMD,
                   compartment="All compartments", view="pooled", metric="Circularity")
        row = dict(rows[0], **job, model_level="instance", family="bounded",
                   wt_label=MUSCLES[0], ko_label=MUSCLES[1], n_obs_wt=62, n_obs_ko=62)
        sample = charts._samples(job, row, frame)
        self.assertEqual(set(sample.Group), {"EOM", "TA"})
        self.assertEqual(set(sample.Comparison), {"DMD"})
        self.assertEqual(sample.Value.min(), 0)
        with self.assertRaises(ValueError):
            charts._samples(job, dict(row, wt_label=WT), frame)

    def test_complete_primary_plot(self):
        jobs, rows, frame = _example()
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            with self.assertRaises(ValueError):
                charts.render_group(jobs[:3], rows[:3], frame, output)
            with self.assertRaises(ValueError):
                charts.render_group(jobs, rows[::-1], frame, output)
            existing = plt.get_fignums()
            paths = charts.render_group(jobs[::-1], rows[::-1], frame, output)
            self.assertEqual({p.name for p in paths}, {"superviolin.png", "superbeeswarm.png"})
            self.assertTrue(all(p.stat().st_size > 1000 for p in paths))
            self.assertEqual(plt.get_fignums(), existing)

    def test_diagnostics(self):
        from dmd_1x import hierarchical_bayes_metrics as hb

        jobs, rows, frame = _example()
        job, row = jobs[0], rows[0]
        data = hb.prepare_image_summary_metric_data(frame, job["muscle"], job["compartment"],
                                                    job["metric"], positive_likelihood="lognormal")
        original = data.observed_y.copy()
        existing = plt.get_fignums()
        with TemporaryDirectory() as tmp:
            row["trace_path"] = str(Path(tmp) / "trace.nc")
            _trace(row["trace_path"], data)
            paths = charts.render_fit(job, row, data, frame, Path(tmp) / "figures")
            self.assertEqual({p.stem for p in paths}, {
                "superviolin", "superbeeswarm", "trace", "rank", "forest_rhat", "energy",
                "delta_mean", "delta_median", "delta_image_variance", "ppc_density",
                "ppc_density_by_condition", "ppc_quantiles", "ppc_animal_mean",
            })
            self.assertTrue(all(p.stat().st_size > 1000 for p in paths))
        np.testing.assert_array_equal(original, data.observed_y)
        self.assertEqual(existing, plt.get_fignums())
