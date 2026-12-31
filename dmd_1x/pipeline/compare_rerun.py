"""Audit both DMD M1 runs and the three joint models using tables and traces."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from dmd_1x.joint.reports import JOINT, TABLE_SIZES, TYPICAL_FIELDS, _check_estimate
from .dataset import RESULTS

EFFECT = ["delta", "HDI_low", "HDI_high", "pd_percent", "symbol"]
METADATA = ["level", "view", "metric", "axis", "contrast", "group", "region", "unit", "likelihood"]
COUNTS = [f"{key}_{side}" for side in "AB" for key in ("label", "n_obs", "n_images", "n_animals")]
DIAGNOSTICS = ["divergences", "rhat_max", "ess_bulk_min", "ess_tail_min", "fit_status",
               "warning_message", "ppc_fraction_over_one", "ppc_fraction_total"]
SENSITIVITY = ["symbol_sensitive", "star_sensitive", "sign_sensitive"]
BASELINE = "Baseline"
DIRECT = [BASELINE, "M1", *JOINT]


def _read(path):
    return pd.read_csv(path, float_precision="round_trip")


def _indexed(frame, size, label):
    if len(frame) != size or frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError(f"{label} requires {size} distinct contrast IDs")
    return frame.set_index("id")


def _match(expected, actual, fields, label):
    """Compare by ID, preserving exact round-tripped values and optional blanks."""
    if not expected.index.sort_values().equals(actual.index.sort_values()):
        raise ValueError(f"{label} has different contrast IDs")
    actual = actual.reindex(expected.index)
    for field in fields:
        a, b = expected[field], actual[field]
        same = a.eq(b) | (a.isna() & b.isna())
        if not same.all():
            raise ValueError(f"{label} disagrees on {field} for {same[~same].index[0]}")


def _paper(root):
    tables = []
    for number, size in enumerate(TABLE_SIZES, start=1):
        table = _read(root / f"Table_{number}.csv")
        if len(table) != size or ("table" in table and not table.table.eq(number).all()):
            raise ValueError(f"Unexpected rows in {root}/Table_{number}.csv")
        tables.append(table.assign(table=number))
    return _indexed(pd.concat(tables), sum(TABLE_SIZES), str(root))


def _flags(frame):
    result = frame.copy()
    if not (frame.estimate_status.eq("available").all() and frame.fit_status.isin(["warn", "ok"]).all()
            and frame.engine_fit_status.isin(["ok", "warn"]).all()
            and np.isfinite(frame[DIAGNOSTICS[:4]]).all().all()):
        raise ValueError("Missing or invalid estimates or diagnostics")
    for fields in [EFFECT] + ([list(TYPICAL_FIELDS)] if "typical_symbol" in frame else []):
        for row in frame[fields].set_axis(EFFECT, axis=1).reset_index().to_dict("records"):
            _check_estimate(dict(row, variant="DMD comparison"))
    result["sampler"] = frame.engine_fit_status.eq("warn")
    if "ppc_fit_status" in frame:
        if not frame.ppc_fit_status.isin(["ok", "warn"]).all():
            raise ValueError("Incomplete M1 posterior predictive checks")
        result["ppc"] = frame.ppc_fit_status.eq("warn")
    else:
        # Joint fits record these codes together with the sampler messages.
        result["ppc"] = frame.warning_message.fillna("").astype(str).str.contains(r"(?:^|,)ppc_")
    result["above_100"] = frame.ppc_fraction_over_one.gt(0)
    result["repeated"] = frame.check_symbol.notna()
    if not result.repeated.eq(frame.check_delta.notna()).all():
        raise ValueError("Incomplete independent repeat")
    result["repeat_change"] = result.repeated & (
        frame.symbol.ne(frame.check_symbol) | (frame.delta * frame.check_delta).lt(0)
    )
    result["chain_change"] = frame[SENSITIVITY].any(axis=1) if "star_sensitive" in frame else False
    result["review"] = (frame.fit_status.eq("warn") |
                        result[["sampler", "ppc", "above_100", "repeat_change", "chain_change"]].any(axis=1))
    return result


def _m1_checks(frame, root):
    """Apply the same four leave-one-chain-out checks used for the paired fits."""
    import arviz as az
    import h5py
    from dmd_1x.joint.stability import assess

    checks = []
    for row in frame.itertuples():
        path = Path(row.trace_path).resolve()
        if not path.is_relative_to((root / "fits" / row.Index).resolve()):
            raise ValueError(f"Unexpected M1 trace for {row.Index}")
        with h5py.File(path) as trace:
            samples = trace["posterior/delta_median_response"][:]
            depth = int(trace["sample_stats/reached_max_treedepth"][:].sum())
            bfmi = float(az.bfmi(trace["sample_stats/energy"][:]).min())
        if samples.shape != (4, row.draws) or not np.isfinite(bfmi):
            raise ValueError(f"Incomplete M1 chains for {row.Index}")
        if row.metric == "Area_fraction":
            samples *= 100
        out = assess(samples)
        if out["full_symbol"] != row.symbol or not np.isclose(out["full_delta"], row.delta, atol=1e-10):
            raise ValueError(f"M1 annotation or delta differs from the trace for {row.Index}")
        checks.append(dict(id=row.Index, bfmi_min=bfmi, maxdepth=depth, **out))
    return frame.join(pd.DataFrame(checks).set_index("id"))


def _load(baseline, revised, joint):
    folder = joint / "comparison"
    direct = _indexed(_read(folder / "direct.csv"), 408, "direct comparisons")
    interactions = _indexed(_read(folder / "interactions.csv"), 102, "interactions")
    panels = _indexed(_read(folder / "Tables_1-6.csv"), 84, "joint table comparisons")
    _match(direct[direct.table.notna()], panels, direct.columns, "table comparisons")
    if (not direct.job_id.value_counts().eq(4).all() or direct.job_id.nunique() != 102
            or set(interactions.index) != {f"{job}__interaction" for job in direct.job_id}
            or not interactions.axis.eq("interaction").all()
            or not interactions.index.equals(pd.Index(interactions.job_id + "__interaction"))):
        raise ValueError("Each joint fit must have four direct contrasts and one interaction")

    estimates = _read(joint / "estimates.csv")
    sensitivity = _read(joint / "chain_sensitivity.csv")
    combined = pd.concat([direct, interactions])
    runs = {}
    for model in DIRECT:
        if model in JOINT:
            grid, tables = combined, joint / "tables" / model
            frame = _indexed(estimates[estimates.variant == model], 510, model)
            chains = _indexed(sensitivity[sensitivity.variant == model], 510, model + " chain checks")
            _match(frame, chains.rename(columns={"full_delta": "delta", "full_symbol": "symbol"}),
                   ["delta", "symbol"], model + " chain checks")
            frame = frame.join(chains[SENSITIVITY])
            _match(grid, frame, ["job_id"], model)
            if frame.groupby("job_id")[DIAGNOSTICS + ["engine_fit_status"]].nunique(dropna=False).gt(1).any().any():
                raise ValueError(f"Inconsistent fit diagnostics for {model}")
        else:
            grid = direct
            tables = (baseline if model == BASELINE else revised) / "tables"
            frame = _indexed(_read(tables / "extended_summary.csv"), 408, model)
            frame = _m1_checks(frame, tables.parent)
        _match(grid, frame, METADATA, model)
        if model != BASELINE:
            _match(runs[BASELINE], frame.loc[direct.index], COUNTS + ["positive_only"], model)
            if model == "M1":
                _match(runs[BASELINE], frame, ["chains", "draws", "tune", "target_accept", "seed"], model)
            elif model != "M2":
                _match(runs["M2"], frame, COUNTS, model)
            fields = EFFECT + DIAGNOSTICS + ["check_symbol", "check_delta"]
            if model in JOINT:
                fields += list(TYPICAL_FIELDS)
            _match(frame, grid[[f"{model}_{f}" for f in fields]].set_axis(fields, axis=1),
                   fields, model + " comparison")
        paper = _paper(tables)
        _match(panels, paper, ["table", "panel"], model + " manuscript")
        _match(frame.loc[paper.index], paper, EFFECT + ["metric", "unit", "region", "group", "contrast",
               "n_obs_A", "n_obs_B", "n_animals_A", "n_animals_B", "fit_status", "warning_message",
               "check_symbol"] + (list(TYPICAL_FIELDS) if model in JOINT else []), model + " manuscript")
        runs[model] = _flags(frame)
    return runs, direct, interactions


def _diagnostics(runs):
    records = []
    for model, frame in runs.items():
        fits = frame.drop_duplicates("job_id") if model in JOINT else frame
        records.append(dict(
            model=model, fits=len(fits), sampler=fits.sampler.sum(),
            divergent_fits=fits.divergences.gt(0).sum(), divergences=int(fits.divergences.sum()),
            rhat_gt_1_01=fits.rhat_max.gt(1.01).sum(), bulk_ess_lt_400=fits.ess_bulk_min.lt(400).sum(),
            tail_ess_lt_400=fits.ess_tail_min.lt(400).sum(), ppc=fits.ppc.sum(),
            sampler_and_ppc=(fits.sampler & fits.ppc).sum(), above_100=fits.above_100.sum(),
            warned=fits.fit_status.eq("warn").sum(), repeated_fits=fits.repeated.sum(),
            repeat_changes=frame.repeat_change.sum(),
            chain_changes=frame.chain_change.sum(),
        ))
    return pd.DataFrame(records).set_index("model")


def _changes(a, b):
    """Keep reversals independent of whether the 95% HDI crossed zero."""
    return pd.DataFrame({
        "changed": a.symbol.ne(b.symbol),
        "gained": a.symbol.ne("*") & b.symbol.eq("*"),
        "lost": a.symbol.eq("*") & b.symbol.ne("*"),
        "reversed": (a.delta * b.delta).lt(0),
        "delta_change": b.delta - a.delta,
        "width_change": (b.HDI_high - b.HDI_low) - (a.HDI_high - a.HDI_low),
    })


def _references(models):
    """Compare the M1 rerun with baseline, M2 with M1 and both priors with M2."""
    reference = None
    for model in models:
        yield model, reference
        if model in (BASELINE, "M1", "M2"):
            reference = model


def _rows(grid, runs, models):
    columns = ["table", "panel", "job_id", *METADATA, "arm", "short_region"]
    parts = [grid[columns], runs[models[0]].loc[grid.index, COUNTS]]
    for model, reference in _references(models):
        frame = runs[model].loc[grid.index]
        fields = EFFECT + ["review", "sampler", "divergences", "ppc", "above_100", "repeat_change", *SENSITIVITY]
        if model in JOINT:
            fields += list(TYPICAL_FIELDS)
        parts.append(frame[fields].add_prefix(model + "_"))
        if reference:
            diff = _changes(runs[reference].loc[grid.index], frame)
            parts.append(diff.add_prefix(f"{reference}_to_{model}_"))
    rows = pd.concat(parts, axis=1)
    rows["table"] = rows.table.astype("Int64")
    current = [m for m in models if m != BASELINE]
    rows["same_sign_star_sampled"] = _agreement(rows, current)
    rows["same_sign_star_typical"] = _agreement(rows, JOINT, typical=True)
    rows["same_sign_star_both"] = (rows.same_sign_star_sampled & rows.same_sign_star_typical
                                   & (rows.M2_delta * rows.M2_delta_typical > 0))
    rows["review_any_current"] = rows[[m + "_review" for m in current]].any(axis=1)
    return rows


def _agreement(rows, models, typical=False):
    """Require each interval to exclude zero on the same side."""
    keys = [m + ("_typical_HDI_" if typical else "_HDI_") for m in models]
    return (rows[[k + "low" for k in keys]].gt(0).all(axis=1)
            | rows[[k + "high" for k in keys]].lt(0).all(axis=1))


def _interval(row, name, typical=False):
    value = row[name + ("_delta_typical" if typical else "_delta")]
    key = name + ("_typical_" if typical else "_")
    low, high = row[key + "HDI_low"], row[key + "HDI_high"]
    return f"{value:+.4g} [{low:+.4g}, {high:+.4g}] {row[key + 'symbol']}"


def _agreement_report(panels, direct, interactions):
    focus = panels[panels.table.isin([3, 5])]
    lines = [
        "## Which findings hold across models?", "",
        "Each count requires all relevant 95% intervals to exclude zero on the same side. "
        "Sampled-rat contrasts use M1, M2, M3a and M3b. Interactions and typical-rat estimates "
        "use the three joint models. The last column also excludes rows with a review flag "
        "in any current model. Counts overlap across scopes.", "",
        "| Scope | Total | Sampled rats | Typical rat | Both in same direction | Both without review flags |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, rows in [("Tables 1–6", panels), ("Tables 3 and 5", focus),
                        ("All direct comparisons", direct), ("Interactions", interactions)]:
        clean = rows.same_sign_star_both & ~rows.review_any_current
        lines.append(f"| {label} | {len(rows)} | {rows.same_sign_star_sampled.sum()} | "
                     f"{rows.same_sign_star_typical.sum()} | {rows.same_sign_star_both.sum()} | {clean.sum()} |")
    lines += [
        "", "### DMD minus WT in Tables 3 and 5", "",
        "These rows have a 95% interval excluding zero under at least one current model for the sampled rats. "
        "The entries show the estimated difference in medians and its 95% interval. "
        "Density here counts profiles per image. The typical-rat column uses M2. "
        "Check the [full table](manuscript.csv) for the corresponding sensitivity estimates and flags.", "",
        "| Panel | Muscle | Region | Outcome | M1 | M2 | M3a | M3b | M2 typical rat |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    current = ["M1", *JOINT]
    selected = focus[[m + "_symbol" for m in current]].eq("*").any(axis=1)
    for _, row in focus[selected].iterrows():
        estimates = [_interval(row, m) for m in current] + [_interval(row, "M2", typical=True)]
        estimates = [x.replace("*", "★") for x in estimates]
        lines.append(f"| {row.panel} | {row.arm} | {row.short_region} | {row.metric} ({row.unit}) | "
                     + " | ".join(estimates) + " |")
    lines += ["", "For evidence of a different DMD effect in TA and EOM, read the "
              "[interaction intervals](interactions.csv) directly. A difference between annotations "
              "does not establish an interaction. The typical-rat results depend on between-rat variation "
              "estimated from three nominal rats per genotype. Their identities have not been independently verified.", ""]
    return lines


def _report(runs, diagnostics, panels, direct, interactions):
    old, new = runs[BASELINE], runs["M1"]
    resolved = (old.sampler & ~new.sampler).sum()
    new_flags = (~old.sampler & new.sampler).sum()
    remaining = (old.sampler & new.sampler).sum()
    relative_shift = (new.delta - old.delta).abs() / (old.HDI_high - old.HDI_low)
    if not np.isfinite(relative_shift).all():
        raise ValueError("Invalid baseline HDI width")
    lines = [
        "# DMD 1× rerun", "",
        f"Of {old.sampler.sum()} M1 sampler warnings, {resolved} cleared and {remaining} persisted. "
        f"The rerun flagged {new_flags} additional fits. Divergent transitions changed from "
        f"{old.divergences.sum():,} to {new.divergences.sum():,}.", "",
        "For each M1 contrast, we divided the absolute change in the estimate by the width of its "
        f"baseline 95% interval. The median shift was {relative_shift.median():.2%} of that width. "
        f"The largest shift was {relative_shift.max():.2%} for `{relative_shift.idxmax()}`.", "",
        "Open the [M1 tables and plots](../visualizations/statistics_scaled/index.html) or the "
        "[paired models and plots](../joint_statistics_scaled/index.html). M2 is the primary paired model. "
        "M3a and M3b vary the prior on the genotype by muscle interaction. "
        "The baseline is the earlier M1 run on the same 498 fields.", "",
        *_agreement_report(panels, direct, interactions),
        "## Fit diagnostics", "",
        "| Run | Fits | Sampler flags | Fits with divergences | Divergences | Predictive mismatches | "
        "Both flags | Coverage >100% | Repeated fits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in diagnostics.iterrows():
        fields = ["fits", "sampler", "divergent_fits", "divergences", "ppc", "sampler_and_ppc",
                  "above_100", "repeated_fits"]
        lines.append(f"| {name} | " + " | ".join(f"{row[k]:,.0f}" for k in fields) + " |")
    lines += [
        "", "Each M1 fit gives one contrast. Each joint fit gives four direct contrasts and an interaction. "
        "A predictive mismatch in any joint cell flags all five estimates. The coverage column counts fits "
        "with at least one prediction above 100%. These categories overlap. "
        "See [diagnostics](diagnostics.csv) and [individual checks](checks.csv).", "",
        "Independent repeats and single-chain omissions check numerical sensitivity. The counts below "
        "are contrasts where the sign or annotation changed. Each repeated joint fit checks five contrasts. "
        "A dash means no check was available.", "",
        "| Run | Changes in repeats | Changes when omitting one chain |",
        "|---|---:|---:|",
    ]
    for name, frame in runs.items():
        repeated = frame.repeated.sum()
        repeat = f"{frame.repeat_change.sum()} / {repeated}" if repeated else "—"
        chain = f"{frame.chain_change.sum()} / {len(frame)}"
        lines.append(f"| {name} | {repeat} | {chain} |")
    lines += [
        "",
        "## Changes in annotations", "",
        "A star means the 95% highest-density interval (HDI) excludes zero. Otherwise † means at least "
        "90% probability of direction and ns covers the remainder. These exploratory annotations have no "
        "multiplicity adjustment. A gain or loss of a star alone cannot establish a difference between models.",
        "", "| Scope | Run | Relative to | Stars | Gained | Lost | Any label change | Sign flips | "
        "Stars for review | Typical-rat stars | Stars retained with same sign in typical rat |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, scope, models in [("Tables 1–6", panels, DIRECT), ("All direct", direct, DIRECT),
                                 ("Interactions", interactions, JOINT)]:
        for model, reference in _references(models):
            x = runs[model].loc[scope.index]
            stars = x.symbol.eq("*")
            change = "— | — | — | —"
            if reference:
                diff = _changes(runs[reference].loc[scope.index], x)
                change = " | ".join(str(diff[k].sum()) for k in ("gained", "lost", "changed", "reversed"))
            typical = "— | —"
            if model in JOINT:
                typical_star = x.typical_symbol.eq("*")
                retained = stars & typical_star & (x.delta * x.delta_typical).gt(0)
                typical = f"{typical_star.sum()} | {retained.sum()}"
            lines.append(f"| {label} ({len(scope)}) | {model} | {reference or '—'} | {stars.sum()} | "
                         f"{change} | {(x.review & stars).sum()} | {typical} |")
    lines += [
        "", "[Tables 1–6](manuscript.csv) are a subset of [all direct contrasts](direct.csv). "
        "The conditional estimates describe the sampled rats. Typical-rat estimates set rat and field "
        "deviations to zero and include population parameter uncertainty. Only three rats per genotype "
        "are assumed, with paired muscles identified by sample number within genotype.", "",
        "M2 is the primary paired model. It changes several modelling assumptions from M1. M3a and M3b "
        "vary the interaction prior. The [interaction](interactions.csv) measures DMD − WT in TA minus "
        "DMD − WT in EOM. Direct effects use DMD − WT or TA − EOM. Each delta is the posterior median "
        "of a difference in response medians. Changes in delta and interval width are in the row's units.", "",
        "Review flags include sampler or predictive issues, out-of-range coverage, or a change of sign "
        "or annotation in an independent repeat or when omitting one chain. Blank repeats indicate "
        "no repeat. All estimates retain the original seed.", "",
        "## Table rows with changes", "",
        "The entries below show changes of annotation or direction between runs for the sampled rats. "
        "A subscript ᵣ marks a review flag. See the CSV files for unrounded effects and intervals.", "",
        "| Table | Panel | Outcome | Group | Region | Baseline | M1 | M2 | M3a | M3b |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    count = 0
    for _, row in panels.iterrows():
        if not row.filter(regex=r"_(changed|reversed)$").any():
            continue
        count += 1
        values = [f"`{row[m+'_delta']:+.3g} {row[m+'_symbol']}`" + ("ᵣ" if row[m+"_review"] else "")
                  for m in DIRECT]
        lines.append(f"| {row.table} | {row.panel} | {row.metric} ({row.unit}) | {row.arm} | "
                     f"{row.short_region} | " + " | ".join(values) + " |")
    if not count:
        lines[-2:] = ["No changes in the manuscript rows."]
    return "\n".join(lines) + "\n"


def compare(baseline: Path, revised: Path, joint: Path, output: Path):
    """Read completed exports only. Refuse nested destinations and unrelated files."""
    output = output.resolve()
    if any(output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output)
           for p in (baseline, revised, joint)):
        raise ValueError("Choose a separate output directory outside the input trees")
    runs, grid, interaction_grid = _load(baseline, revised, joint)
    diagnostics = _diagnostics(runs)
    direct = _rows(grid, runs, DIRECT)
    panels = direct[direct.table.notna()]
    interactions = _rows(interaction_grid, runs, JOINT)
    fields = ["job_id", *METADATA, *EFFECT, *DIAGNOSTICS, "bfmi_min", "maxdepth",
              "sampler", "ppc", "above_100", "repeated", "check_delta", "check_symbol",
              "check_warning_message", "check_message", "repeat_change",
              *SENSITIVITY, "review"]
    checks = pd.concat({m: frame.reindex(columns=fields) for m, frame in runs.items()}, names=["model", "id"])
    files = {"direct.csv": direct, "manuscript.csv": panels, "interactions.csv": interactions,
             "diagnostics.csv": diagnostics, "checks.csv": checks}
    summary = _report(runs, diagnostics, panels, direct, interactions)
    output.mkdir(parents=True, exist_ok=True)
    if any(f.name not in {*files, "README.md"} for f in output.iterdir()):
        raise ValueError("Comparison directory contains unrelated files")
    with TemporaryDirectory(dir=output) as temp:
        for name, frame in files.items():
            frame.to_csv(Path(temp) / name, encoding="utf-8-sig")
        (Path(temp) / "README.md").write_text(summary, encoding="utf-8")
        for name in [*files, "README.md"]:
            (Path(temp) / name).replace(output / name)
    return output / "README.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=RESULTS / "statistics")
    parser.add_argument("--revised", type=Path, default=RESULTS / "statistics_scaled")
    parser.add_argument("--joint", type=Path, default=RESULTS / "joint_statistics_scaled")
    parser.add_argument("--output", type=Path, required=True)
    print(compare(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
