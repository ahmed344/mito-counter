"""Read-only check of the mixed profile/field figure tables against revised M1."""

import json
from pathlib import Path

import arviz as az
import h5py
import numpy as np
import pandas as pd

from dmd_1x import paper_tables as paper
from dmd_1x.pipeline import stats_data
from dmd_1x.pipeline.dataset import PROJECT, RESULTS


ROOT = RESULTS / "statistics_scaled"
SOURCE = PROJECT / "outputs/manuscript_M1_instance/Manuscript/Sources"
SHORT = {v: k for d in (stats_data.MUSCLES, stats_data.GENOTYPES, stats_data.COMPARTMENTS)
         for k, v in d.items()}
SHORT["All compartments"] = "Pooled"


def expected_brackets():
    """Derive 84 slots from the paper independently of the drawing order."""
    fits = pd.read_csv(ROOT / "tables/extended_summary.csv", float_precision="round_trip")
    keys = ["level", "view", "axis", "group", "region", "metric"]
    lookup = fits.set_index(keys, drop=False).sort_index()
    assert lookup.index.is_unique
    inverse = {stats_data.IMAGE[k]: m for k, m in stats_data.PROFILE.items()}
    records = []
    for table, (axis, groups, regions, mapping) in enumerate(paper.TABLES, 1):
        source = pd.read_csv(ROOT / f"tables/Table_{table}.csv")
        original = source.set_index(["panel", "group", "region"]).sort_index()
        assert original.index.is_unique
        view = "pooled" if axis == "pooled" else "primary"
        for panel, metric in mapping:
            for group in groups:
                for region in regions:
                    old = original.loc[panel, group, region]
                    target = inverse.get(metric, metric)
                    level = "instance" if metric in inverse else "image_summary"
                    stratum = (view, "genotype" if axis == "genotype" else "muscle", group, region)
                    assert old.metric == metric
                    assert old.id == lookup.loc[("image_summary", *stratum, metric)].id
                    fit = lookup.loc[(level, *stratum, target)]
                    assert fit.estimate_status == "available" and fit.contrast == old.contrast
                    records.append(dict(table=table, panel=panel, image_id=old.id, **fit.to_dict()))
    result = pd.DataFrame(records)
    assert len(result) == result.id.nunique() == result.image_id.nunique() == 84
    assert result.level.value_counts().to_dict() == {"instance": 57, "image_summary": 27}
    assert set(result.loc[result.level == "image_summary", "metric"]) == {paper.COUNT, paper.PAIR, paper.CV}
    return result


def observations(frame, fit):
    """Reconstruct each side in the native M1 order, retaining the object ID."""
    genotype = fit.axis == "genotype"
    fixed, varying = ("Muscle", "Condition") if genotype else ("Condition", "Muscle")
    labels = (paper.WT, paper.DMD) if genotype else paper.MUSCLES
    assert labels == (fit.label_A, fit.label_B)
    mask = frame[fixed].eq(fit.group) & frame.Compartment.eq(fit.region)
    mask &= np.isfinite(frame[fit.metric])
    if fit.positive_only:
        mask &= frame[fit.metric].gt(0)
    src = frame.loc[mask].copy()
    if fit.level == "image_summary":
        src["Id"] = pd.NA
    src = src.sort_values([varying, "Block", "image", "Id"]).reset_index(drop=True)
    src["group"] = src[varying].map(dict(zip(labels, "AB")))
    for side in "AB":
        part = src[src.group == side]
        assert len(part) == getattr(fit, f"n_obs_{side}"), fit.id
        assert part.image.nunique() == getattr(fit, f"n_images_{side}"), fit.id
        assert set(part.Block) == {1, 2, 3}
    src["genotype"] = src.Condition.map(SHORT)
    src["muscle"] = src.Muscle.map(SHORT)
    return src.assign(region=SHORT[fit.region], panel=fit.panel, metric=fit.metric,
                      id=fit.id, value=src[fit.metric], label=src[varying])


def check_trace(fit, rows):
    """Use the embedded observations and all four chains of the original seed."""
    trace = Path(fit.trace_path)
    assert trace.resolve().is_relative_to(ROOT / "fits" / fit.id)
    done = json.loads(trace.with_name("complete.json").read_text())
    assert done["job"]["id"] == fit.id and trace.stat().st_size == done["bytes"]
    raw = done["result"]
    values = rows.value.to_numpy(dtype=float, copy=True)
    if fit.likelihood == "beta":
        # Only the likelihood moves exact 0/1 endpoints into the open interval.
        values[values == 0] = 1e-6
        values[values == 1] = 1 - 1e-6
    values = (values - raw["positive_offset"]) / raw["positive_scale"]
    labels = rows.label + "__" + rows.Block.astype(str) + "__" + fit.region + "__" + rows.image
    with h5py.File(trace, "r") as f:
        assert f.attrs["signature"] == done["signature"] and f.attrs["fit_stem"] == fit.id
        # Signed field summaries have one observation per image with implicit order.
        stored = f["constant_data/image"].asstr()[:]
        if "image_idx_obs" in f["constant_data"]:
            stored = stored[f["constant_data/image_idx_obs"][:]]
        np.testing.assert_array_equal(stored, labels)
        np.testing.assert_array_equal(f["constant_data/genotype_idx_obs"][:], rows.group.eq("B"))
        np.testing.assert_allclose(f["observed_data/observed_metric"][:], values, atol=1e-12, rtol=1e-10)
        assert int(f["sample_stats/diverging"][:].sum()) == fit.divergences
        draws = f["posterior/delta_median_response"][:]
    assert draws.shape == (4, fit.draws) and np.isfinite(draws).all()
    lo, hi = az.hdi(draws.ravel(), hdi_prob=.95)
    probability = 100 * max(np.mean(draws > 0), np.mean(draws < 0))
    np.testing.assert_allclose([np.median(draws), lo, hi, probability],
                               [fit.delta, fit.HDI_low, fit.HDI_high, fit.pd_percent],
                               atol=1e-12, rtol=1e-10)
    assert fit.symbol == ("*" if lo > 0 or hi < 0 else "†" if probability >= 90 else "ns")


def main(source=SOURCE):
    """Check all plotted values, profile IDs, sample assignments and brackets."""
    target = expected_brackets()
    saved = pd.read_csv(source / "M1_comparisons.csv", float_precision="round_trip")
    cols = ["id", "image_id", "table", "panel", "level", "view", "metric", "unit", "axis",
            "contrast", "group", "region", "n_obs_A", "n_obs_B", "delta", "HDI_low", "HDI_high",
            "pd_percent", "symbol", "fit_status", "warning_message", "divergences", "seed"]
    pd.testing.assert_frame_equal(saved[cols].set_index("id").sort_index(),
                                  target[cols].set_index("id").sort_index(), check_dtype=False,
                                  check_exact=False, atol=1e-12, rtol=1e-10)
    plotted = pd.read_csv(source / "M1_plotted_observations.csv", dtype={"image": str, "Id": "Int64"},
                          float_precision="round_trip")
    assert set(plotted.id) == set(target.id) and not plotted.duplicated(["id", "image", "Id"]).any()
    series = {key: block for key, block in plotted.groupby("id")}
    frames = {(level, view): stats_data.load_frame(level, view)
              for level in stats_data.LEVELS for view in stats_data.VIEWS}
    check = ["panel", "group", "genotype", "muscle", "region", "metric", "Block", "image", "Id", "value"]
    for fit in target.itertuples():
        rows = observations(frames[fit.level, fit.view], fit)
        check_trace(fit, rows)
        actual = series[fit.id][check].sort_values(["image", "Id"]).reset_index(drop=True)
        expected = rows[check].sort_values(["image", "Id"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                      atol=1e-12, rtol=1e-10, obj=fit.id)
    print(f"Verified {len(target)} M1 brackets in {target.panel.nunique()} panels against revised traces.")
    print(f"Checked {plotted.Id.notna().sum()} profile and {plotted.Id.isna().sum()} field placements.")
    print(pd.crosstab(target.level, target.symbol))


if __name__ == "__main__":
    main()
