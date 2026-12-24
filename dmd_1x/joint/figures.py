"""Annotated superplots and interaction intervals from one joint-model export.

Each direct comparison gets its own violin and beeswarm, plus the same two
views grouped by metric. Interaction panels show the six animal differences
alongside the posterior interval computed from matched joint draws.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from dmd_1x import stats_utils as plots
from dmd_1x.pipeline.stats_data import GENOTYPES, MUSCLES
from dmd_1x.visualizations.statistics import _factor, _quantity
from .inputs import prepare


_INK, _MUTED, _GRID, _TEAL, _WARNING = "#122e45", "#495e70", "#dce6ed", "#006e70", "#994713"
_VARIANT = {"M2": "Primary", "M3a": "Moderate pooling", "M3b": "Weaker pooling"}
_STRATA = {"muscle": GENOTYPES, "genotype": MUSCLES}
_LABELS = [("WT", "EOM"), ("WT", "TA"), ("DMD", "EOM"), ("DMD", "TA")]
# Use the same display within each metric across views and models. For these
# long-tailed distributions a few observations would otherwise hide most points.
_LOG_AXIS = {"Area", "Corrected_area", "Elongation", "Voronoi_Cell_Area", "Voronoi_Cell_Area_center_mean"}
_ARMS = {
    ("muscle", GENOTYPES["WT"]): (0, 1),
    ("muscle", GENOTYPES["DMD"]): (2, 3),
    ("genotype", MUSCLES["EOM"]): (0, 2),
    ("genotype", MUSCLES["TA"]): (1, 3),
}
_DPI = 300


@dataclass
class _Cell:
    """Raw eligible observations in plot units, with rat indices local to this cell."""

    values: np.ndarray
    rat: np.ndarray
    means: np.ndarray
    grid: np.ndarray
    density: np.ndarray
    swarm: np.ndarray


def _observations(row):
    job = {key: row[key] for key in ("level", "view", "metric", "likelihood")}
    frame = prepare(dict(job, region=row["short_region"]), observed=True)
    cells = []
    for cell in range(4):
        subset = frame.loc[frame.cell == cell]
        rat = subset.rat.to_numpy(int) - 3 * (cell // 2)
        if set(rat) != {0, 1, 2}:
            raise ValueError(f"Incorrect rats in {row['job_id']} cell {cell}")
        values = subset.y.to_numpy(float) * _factor(row["metric"])
        means = np.array([values[rat == i].mean() for i in range(3)])
        # Smooth on the display scale. Rat means and credible intervals are
        # always expressed in the original response units.
        use_log = row["metric"] in _LOG_AXIS
        display = np.log(values) if use_log else values
        by_rat = [display[rat == i] for i in range(3)]
        # Restrict the violin to observed support, including bounded beta metrics.
        grid = np.linspace(display.min(), display.max(), 192)
        density = np.array([plots.estimate_density(a, grid) * len(a) for a in by_rat])
        width = density.sum(axis=0).max()
        if not np.isfinite(width) or width <= 0:
            raise ValueError(f"Invalid density in {row['job_id']} cell {cell}")
        density *= 0.19 / width
        x = plots.build_violin_like_swarm_positions(
            pd.DataFrame({"value": display}), "value", grid, density.sum(axis=0), 0.0, seed=cell
        )
        cells.append(_Cell(values, rat, means, np.exp(grid) if use_log else grid, density, x))
    return cells


def _number(value):
    return f"{value:.4g}".replace("-", "−")


def _annotation(row, *, mean=False):
    keys = (("delta_mean", "mean_HDI_low", "mean_HDI_high", "mean_pd_percent") if mean
            else ("delta", "HDI_low", "HDI_high", "pd_percent"))
    value, low, high, pd_pct = (float(row[k]) for k in keys)
    if not np.isfinite([value, low, high, pd_pct]).all() or low > high or not 0 <= pd_pct <= 100:
        raise ValueError(f"Invalid posterior summary for {row['id']}")
    expected = "*" if low > 0 or high < 0 else "†" if pd_pct >= 90 else "ns"
    if not mean and expected != row["symbol"]:
        raise ValueError(f"Incorrect symbol for {row['id']}")
    symbol = "" if mean else "   " + row["symbol"]
    return f"{_number(value)}   [{_number(low)}, {_number(high)}]   {pd_pct:.2f}%{symbol}"


def _warning(row):
    if row.get("symbol_changed"):
        return "Symbol changed in repeat"
    if row["fit_status"] != "ok" or row.get("warning_message") or row.get("ppc_fraction_over_one"):
        return "Review fit"
    return ""


def _header(fig, row, subtitle):
    metric, _ = _quantity(row["metric"])
    variant = row["variant"]
    level = "Field summaries" if row["level"] == "image_summary" else "Individual profiles"
    positive = "   ·   Positive values only" if row["likelihood"] == "lognormal" else ""
    fig.text(0.048, 0.938, metric, weight="bold", fontsize=16, color=_INK)
    fig.text(0.955, 0.942, f"{variant}   ·   {_VARIANT[variant]}", ha="right",
             fontsize=10, weight="bold", color=_TEAL)
    fig.text(0.048, 0.891, f"{subtitle}   ·   {level}{positive}", color=_MUTED, fontsize=10)


def _key(fig):
    fig.text(0.5, 0.035, "Median difference     *  95% HDI excludes zero     †  Otherwise, pd ≥ 90%     ns  All other estimates",
             ha="center", color=_MUTED, fontsize=8.5)


def _draw_cell(ax, cell, idx, center, side, kind):
    stops = plots.GENOTYPE_MUSCLE_COLOR_STOPS[_LABELS[idx]]
    colors = (stops[0], stops[2], stops[3])
    if kind == "superviolin":
        edge = center - cell.density.sum(axis=0)
        for density, color in zip(cell.density, colors, strict=True):
            ax.fill_betweenx(cell.grid, edge, edge + 2 * density, color=color,
                             alpha=0.76, linewidth=0.4, edgecolor="white", zorder=2)
            edge += 2 * density
    else:
        n = len(cell.values)
        size = np.clip(1200 / n, 3.2, 23)
        for i, color in enumerate(colors):
            mask = cell.rat == i
            ax.scatter(center + cell.swarm[mask], cell.values[mask], s=size, color=color,
                       alpha=0.70 if n < 300 else 0.50, lw=0.2, edgecolor=stops[0], zorder=2)
    # Show each rat beside the pooled observations, on the inside of a pair.
    # The outer black marker gives equal weight to all three rats.
    xs = center + side * np.array([0.11, 0.157, 0.204])
    ax.scatter(xs, cell.means, c=colors, edgecolor="white", linewidths=1.1,
               s=56, marker="D", zorder=6)
    ax.errorbar(center - side * 0.21, cell.means.mean(), yerr=cell.means.std(ddof=1) / np.sqrt(3),
                fmt="o", markersize=5, elinewidth=1.3, capsize=3, color="#101922", zorder=6)
    return xs


def _superplot(rows, samples, kind):
    first = rows[0]
    metric, axis = first["metric"], first["axis"]
    paired = axis == "muscle"
    n = len(rows)
    width = max(8.45, 0.95 + 4.65 * n)
    fig = Figure(figsize=(width, 7.3), dpi=_DPI)
    _header(fig, first, "Paired muscles   ·   TA − EOM" if paired else "Independent genotypes   ·   DMD − WT")
    ax = fig.add_axes((0.82 / width, 0.226, 1 - 1.14 / width, 0.448))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=_MUTED, labelsize=9, pad=6)
    if metric in _LOG_AXIS:
        ax.set_yscale("log")
        steps = (1, 2, 5) if metric == "Elongation" else (1, 3)
        ax.yaxis.set_major_locator(LogLocator(subs=steps, numticks=15))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
    ax.grid(axis="y", color=_GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlim(0, n)
    labels, ticks = [], []
    _, units = _quantity(metric)
    ax.set_ylabel((units or "Unitless") + ("  ·  Log scale" if metric in _LOG_AXIS else ""),
                  fontsize=10, color=_MUTED)
    for j, row in enumerate(rows):
        cells = samples[row["job_id"]]
        a, b = _ARMS[axis, row["group"]]
        if j:
            ax.axvline(j, lw=1, color=_GRID, zorder=-1)
        marker_xy = []
        for idx, arm, side in ((a, "A", 1), (b, "B", -1)):
            count = len(cells[idx].values)
            if count != int(row[f"n_obs_{arm}"]):
                raise ValueError(f"Observation count mismatch for {row['id']} arm {arm}")
            center = j + (0.25 if side == 1 else 0.75)
            ticks.append(center)
            labels.append(f"{_LABELS[idx][int(paired)]}   ·   {count:,}")
            xs = _draw_cell(ax, cells[idx], idx, center, side, kind)
            marker_xy.append((xs, cells[idx].means))
        if paired:
            (x1, y1), (x2, y2) = marker_xy
            for k in range(3):
                ax.plot([x1[k], x2[k]], [y1[k], y2[k]], color=_INK, alpha=0.82,
                        lw=1.2, zorder=4, gid=f"pair-{j}-{k}")
        # Annotation and samples use one row and one arm ordering throughout.
        name = f"{_LABELS[a][int(not paired)]}   ·   {row['short_region'].replace('pooled', 'Pooled')}"
        warn = _warning(row)
        if warn:
            name += "   ·   " + warn
        title = dict(ha="center", color=_WARNING if warn else _TEAL, weight="bold")
        xform = ax.get_xaxis_transform()
        ax.text(j + 0.5, 1.342, name, transform=xform, fontsize=10.4, **title)
        for mean, y, label in ((False, 1.213, "Median"), (True, 1.102, "Mean")):
            ax.text(j + 0.5, y, f"{label}   {_annotation(row, mean=mean)}", transform=xform,
                    color=_MUTED if mean else _INK, weight="normal" if mean else "bold",
                    ha="center", fontsize=9 if mean else 9.5)
        ax.plot(np.array([0.25, 0.25, 0.75, 0.75]) + j, [1.01, 1.045, 1.045, 1.01],
                transform=xform, clip_on=False, lw=1, color=_WARNING if warn else "#8ea7b8")
    ax.set_xticks(ticks, labels, weight="bold", color=_INK)
    ax.margins(y=0.06)
    ax.set_ylim(*_axis_limits(ax.get_ylim(), metric, first["likelihood"]))
    units_note = " in percentage points" if metric == "Area_fraction" else ""
    fig.text(0.5, 0.136, f"Posterior differences{units_note}    [95% HDI]    probability of direction (pd)",
             weight="bold", ha="center", color=_INK, fontsize=9)
    pairing = "Lines join the same rat." if paired else "WT and DMD rats are independent."
    fig.text(0.5, 0.097, f"Diamonds show rat means. {pairing} Black circles show the mean of three rats ± SEM.",
             ha="center", color=_MUTED, fontsize=8.5)
    unit = "fields" if first["level"] == "image_summary" else "profiles"
    fig.text(0.5, 0.066, f"Counts show eligible {unit}. Each colour runs from dark to light for S1, S2 and S3.",
             ha="center", color=_MUTED, fontsize=8.5)
    _key(fig)
    return fig


def _axis_limits(limits, metric, likelihood):
    lo, hi = limits
    if likelihood == "lognormal":
        lo = max(lo, 1.0 if metric.startswith("Elongation") else 0.0)
    elif likelihood == "beta":
        lo, hi = max(0.0, lo), min(1.0, hi)
    return lo, min(100.0, hi) if metric == "Area_fraction" else hi


def _interactions(rows, samples):
    """Keep the raw, paired differences separate from the model contrasts."""
    first = rows[0]
    n = len(rows)
    fig = Figure(figsize=(11.5, 5.1 + (n - 1) * 2.4), dpi=_DPI)
    _header(fig, first, "Interaction   ·   (TA − EOM) in DMD minus (TA − EOM) in WT")
    raw = fig.add_axes((0.149, 0.242, 0.325, 0.505))
    model = fig.add_axes((0.56, 0.242, 0.40, 0.505))
    for ax, title in ((raw, "Observed TA − EOM for each rat"),
                      (model, "Genotype × muscle interaction")):
        ax.set_title(title, fontsize=11, color=_INK, weight="bold", pad=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", lw=0.7, color=_GRID)
        ax.axvline(0, color=_MUTED, lw=0.9, linestyle="--", zorder=1)
        ax.tick_params(length=0, labelcolor=_MUTED, pad=6, labelsize=8.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.set_ylim(-0.49, n - 0.51)
        ax.margins(x=0.105)
        if n == 2:
            ax.axhline(0.5, lw=1.0, color=_GRID)
    ticks, labels = [], []
    model.set_yticks([])
    for i, row in enumerate(rows):
        y = n - i - 1
        region = row["short_region"].replace("pooled", "Pooled")
        raw.text(-0.37, y, region, transform=raw.get_yaxis_transform(), va="center",
                 ha="left", fontsize=10, color=_TEAL, weight="bold")
        groups = samples[row["job_id"]]
        for g, label in enumerate(("WT", "DMD")):
            difference = groups[2 * g + 1].means - groups[2 * g].means
            ys = y + (0.25 if g == 0 else -0.25) + np.array([0.133, 0, -0.133])
            color = "#08519c" if g == 0 else "#9c2776"
            ticks.extend(ys)
            labels.extend(f"{label}  S{k}" for k in (1, 2, 3))
            raw.hlines(ys, 0, difference, color=color, lw=1.3, alpha=0.60)
            raw.scatter(difference, ys, color=color, edgecolors="white", s=43, zorder=3, marker="D")
        for mean, dy, label in ((False, 0.14, "Median"), (True, -0.23, "Mean")):
            prefix = "mean_" if mean else ""
            low, high = row[prefix + "HDI_low"], row[prefix + "HDI_high"]
            val = row["delta_mean" if mean else "delta"]
            color = _MUTED if mean else _TEAL
            model.plot([low, high], [y + dy] * 2, color=color, lw=1.7, marker="|", ms=8, zorder=3)
            model.scatter([val], [y + dy], color=color, s=48, edgecolors="white", zorder=4)
            model.text(0.5, y + dy + 0.123, f"{label}   {_annotation(row, mean=mean)}",
                       transform=model.get_yaxis_transform(), color=_MUTED if mean else _INK,
                       ha="center", va="center", fontsize=9.4, weight="normal" if mean else "bold",
                       bbox=dict(fc="white", ec="none", pad=1))
        if warning := _warning(row):
            model.text(0.5, y - 0.391, warning, transform=model.get_yaxis_transform(),
                       ha="center", va="center", color=_WARNING, fontsize=9, weight="bold",
                       bbox=dict(fc="white", ec="none", pad=1))
    raw.set_yticks(ticks, labels)
    fig.text(0.5, 0.136, f"Differences in {first['unit']}    ·    Posterior estimate    [95% HDI]    probability of direction (pd)"
             if first["unit"] != "unitless" else "Posterior estimate    [95% HDI]    probability of direction (pd)",
             ha="center", color=_INK, fontsize=9, weight="bold")
    fig.text(0.5, 0.087, "Diamonds show differences between observed muscle means for one rat. WT and DMD rats are independent.",
             ha="center", color=_MUTED, fontsize=8.5)
    _key(fig)
    return fig


def _records(rows, preview):
    """Validate joint fit membership before building individual or grouped images."""
    records = rows.astype(object).where(rows.notna(), None).to_dict("records")
    first = records[0]
    regions = ("pooled",) if first["view"] == "pooled" else ("SS", "IMF")
    by_region = {}
    for r in records:
        expected = f"{r['level']}__{r['short_region']}__{r['metric']}".lower()
        if r["short_region"] not in regions or r["job_id"] != expected:
            raise ValueError(f"Incorrect job or region for {r['id']}")
        key = r["axis"], r["group"]
        group = by_region.setdefault(r["short_region"], {})
        if key in group:
            raise ValueError(f"Duplicate comparison for {r['id']}")
        group[key] = r
    expected_cells = set(_ARMS) | {("interaction", "Interaction")}
    if any(set(group) != expected_cells for group in by_region.values()):
        raise ValueError(f"Missing comparison in joint fit for {first['metric']}")
    if not preview and set(by_region) != set(regions):
        raise ValueError(f"Missing region for {first['metric']}")
    return [by_region[r] for r in regions if r in by_region]


def _publish(root, record, samples):
    """Write each PNG atomically with the unrounded posterior values in metadata."""
    scope, kind, rows = record
    first = rows[0]
    axis, level, view, metric = (first[k] for k in ("axis", "level", "view", "metric"))
    key = first["id"] if scope == "individual" else f"{level}__{axis}__{view}__{metric}".lower()
    path = root / "figures" / first["variant"] / scope / key / (kind + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    info = dict(variant=first["variant"], ids=[r["id"] for r in rows], kind=kind, scope=scope,
                job_ids=list(dict.fromkeys(r["job_id"] for r in rows)), axis=axis, level=level,
                view=view, metric=metric)
    cols = ("id", "unit", "delta", "HDI_low", "HDI_high", "pd_percent", "symbol", "fit_status",
            "delta_mean", "mean_HDI_low", "mean_HDI_high", "mean_pd_percent")
    notes = dict(info, summaries=[{k: row[k] for k in cols} for row in rows])
    fig = _interactions(rows, samples) if axis == "interaction" else _superplot(rows, samples, kind)
    target = path.with_suffix(".tmp")
    try:
        FigureCanvasAgg(fig).print_png(target, metadata={"Description": json.dumps(notes, allow_nan=False)},
                                       pil_kwargs={"compress_level": 3})
        target.replace(path)
    finally:
        fig.clear()
        fig.set_canvas(None)
    return path.relative_to(root).as_posix(), info


def _panels(regions):
    for axis, labels in _STRATA.items():
        rows = [r[axis, label] for label in labels.values() for r in regions]
        for kind in ("superviolin", "superbeeswarm"):
            for row in rows:
                yield "individual", kind, [row]
            yield "grouped", kind, rows
    yield "grouped", "interaction", [r["interaction", "Interaction"] for r in regions]


def render(root: Path, rows: pd.DataFrame, *, preview=False) -> dict:
    """Render a complete set or a partition into whole metric/level/view groups.

    The driver handles process concurrency. The preview may have one region
    of a metric, but each included job must have all five posterior contrasts.
    """
    if rows.empty or rows.duplicated(["variant", "id"]).any() or not rows.variant.isin(_VARIANT).all():
        raise ValueError("Missing, duplicate or unknown joint-model figure rows")
    manifest = {}
    with threadpool_limits(limits=1), rc_context({"font.family": "DejaVu Sans", "figure.facecolor": "white"}):
        for _, group in rows.groupby(["level", "metric", "view"], sort=False):
            samples = {}
            for _, batch in group.groupby("variant", sort=False):
                regions = _records(batch, preview)
                for region in regions:
                    row = region["interaction", "Interaction"]
                    if row["job_id"] not in samples:
                        samples[row["job_id"]] = _observations(row)
                for record in _panels(regions):
                    key, info = _publish(root, record, samples)
                    if key in manifest:
                        raise ValueError(f"Duplicate joint-model figure {key}")
                    manifest[key] = info
    return manifest
