"""Synthetic checks of paired DMD figures. No study data or sampler required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from dmd_1x.joint import figures
from dmd_1x.pipeline.stats_data import GENOTYPES, MUSCLES


def _observed(job, *, observed=False):
    if not observed:
        raise AssertionError("The plots need observations before boundary adjustment.")
    records = []
    for cell in range(4):
        for r in range(3):
            for i in range(4):
                records.append(dict(cell=cell, rat=r + 3 * (cell // 2),
                                    y=(10 + 3 * cell + cell**2 + r + i) / 100))
    return pd.DataFrame(records)


def _rows(region="SS"):
    job = f"image_summary__{region}__area_fraction".lower()
    common = dict(
        job_id=job, short_region=region, view="pooled" if region == "pooled" else "primary",
        level="image_summary", metric="Area_fraction", variant="M3a", unit="percentage points",
        delta=3.0, HDI_low=-0.1, HDI_high=6.1, pd_percent=90, symbol="†", fit_status="ok",
        delta_mean=3.9, mean_HDI_low=0.1, mean_HDI_high=7.8, mean_pd_percent=99,
        n_obs_A=12, n_obs_B=12, likelihood="lognormal",
    )
    rows = []
    for axis, labels in (("genotype", MUSCLES), ("muscle", GENOTYPES)):
        for key, label in labels.items():
            rows.append(dict(common, axis=axis, group=label, id=f"{job}__{axis}__{key}"))
    rows.append(dict(common, axis="interaction", group="Interaction", id=job + "__interaction",
                     delta=4, HDI_low=0.2, symbol="*", fit_status="warn"))
    return rows


@patch.object(figures, "prepare", _observed)
class JointFigures(unittest.TestCase):
    def test_only_muscle_plots_link_rat_means(self):
        rows = _rows()
        samples = {rows[0]["job_id"]: figures._observations(rows[0])}
        for row in rows[:4]:
            fig = figures._superplot([row], samples, "superviolin")
            panel = fig.axes[0]
            pairs = [line for line in panel.lines if (line.get_gid() or "").startswith("pair-")]
            if row["axis"] == "muscle":
                self.assertEqual(len(pairs), 3)
                expected = 4 if row["group"] == GENOTYPES["WT"] else 8
                for line in pairs:
                    self.assertAlmostEqual(np.diff(line.get_ydata()).item(), expected)
            else:
                self.assertFalse(pairs)
            self.assertTrue(any("90.00%   †" in text.get_text() for text in panel.texts))
            fig.clear()
        fig = figures._interactions(rows[-1:], samples)
        raw, posterior = fig.axes
        # The six observed differences belong to two independent genotypes.
        groups = [artist.get_offsets()[:, 0] for artist in raw.collections
                  if hasattr(artist, "get_sizes")]
        np.testing.assert_allclose(groups, [[4] * 3, [8] * 3])
        self.assertTrue(any("Review fit" in text.get_text() for text in posterior.texts))
        self.assertTrue(any("Median   4 " in text.get_text() for text in posterior.texts))
        fig.clear()

    def test_validated_symbols_and_membership(self):
        rows = _rows()
        with self.assertRaisesRegex(ValueError, "Incorrect symbol"):
            figures._annotation(dict(rows[0], symbol="*"))
        with self.assertRaisesRegex(ValueError, "Invalid posterior"):
            figures._annotation(dict(rows[0], pd_percent=np.nan))
        with self.assertRaisesRegex(ValueError, "Missing comparison"):
            figures._records(pd.DataFrame(rows[:-1]), preview=True)
        with self.assertRaisesRegex(ValueError, "Missing region"):
            figures._records(pd.DataFrame(rows), preview=False)
        self.assertEqual(len(figures._records(pd.DataFrame(rows), preview=True)), 1)

    def test_all_plot_types_and_embedded_annotations(self):
        rows = pd.DataFrame(_rows("SS") + _rows("IMF") + _rows("pooled"))
        source = rows.set_index("id")
        with TemporaryDirectory() as folder, patch.object(figures, "_DPI", 50):
            manifest = figures.render(Path(folder), rows.sample(frac=1, random_state=6))
            self.assertEqual(len(manifest), 34)
            self.assertEqual(sum(m["scope"] == "individual" for m in manifest.values()), 24)
            for path, meta in manifest.items():
                with Image.open(Path(folder) / path) as img:
                    info = json.loads(img.info["Description"])
                    summaries = info.pop("summaries")
                    self.assertEqual(info, meta)
                    self.assertEqual([r["id"] for r in summaries], meta["ids"])
                    for row in summaries:
                        for k in ("delta", "HDI_low", "HDI_high", "pd_percent", "symbol"):
                            self.assertEqual(row[k], source.loc[row["id"], k])
                    img.verify()
                if meta["kind"] == "interaction":
                    self.assertEqual(len(meta["ids"]), 2 if meta["view"] == "primary" else 1)
