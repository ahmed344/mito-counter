"""Publish comparable DMD estimates, manuscript tables and a local figure index."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from html.parser import HTMLParser
from math import isfinite
from os.path import relpath
from pathlib import Path

import pandas as pd
from PIL import Image

from dmd_1x import paper_tables as paper
from dmd_1x.pipeline.dataset import RESULTS
from dmd_1x.pipeline.stats_data import COMPARTMENTS, GENOTYPES, MUSCLES

from . import report_html


JOINT = ("M2", "M3a", "M3b")
MODELS = ("M1", *JOINT)
ABBR = {v: k for k, v in {**GENOTYPES, **MUSCLES, **COMPARTMENTS}.items()}
# Last axis of posterior.npz arrays in posterior.CONTRASTS order.
DRAW_INDEX = {group: i for i, group in enumerate((*paper.MUSCLES, paper.WT, paper.DMD, "Interaction"))}
TABLE_SIZES = (10, 20, 20, 10, 16, 8)
ESTIMATE_FIELDS = (
    "delta", "HDI_low", "HDI_high", "pd_percent", "symbol", "fit_status", "warning_message",
    "divergences", "rhat_max", "ess_bulk_min", "ess_tail_min", "ppc_fraction_over_one",
    "ppc_fraction_total", "check_symbol", "check_delta", "symbol_changed", "review",
    "trace_path", "diagnostics_path",
)
TYPICAL_FIELDS = ("delta_typical", "typical_HDI_low", "typical_HDI_high",
                  "typical_pd_percent", "typical_symbol")


def _panels():
    """The order and labels come from the original manuscript, never the fit order."""
    for number, (source, groups, regions, panels) in enumerate(paper.TABLES, 1):
        axis = "muscle" if source == "pooled" else source
        for panel, metric in panels:
            for group in groups:
                for region in regions:
                    yield (axis, group, region, metric), (number, panel)


def _check_estimate(row):
    estimate, lo, hi, pd_pct = (row[k] for k in ("delta", "HDI_low", "HDI_high", "pd_percent"))
    if (not all(x is not None and isfinite(x) for x in (estimate, lo, hi, pd_pct))
            or lo > hi or not 0 <= pd_pct <= 100):
        raise ValueError(f"Missing or invalid posterior interval for {row['variant']} {row['id']}")
    expected = "*" if lo > 0 or hi < 0 else "†" if pd_pct >= 90 else "ns"
    if row["symbol"] != expected:
        raise ValueError(f"Incorrect annotation for {row['variant']} {row['id']}, expected {expected}")


def _prepare(root, rows, preview):
    """Join all variants on the immutable baseline ID, including original M1 warnings."""
    baseline = pd.read_csv(RESULTS / "statistics/tables/extended_summary.csv", float_precision="round_trip")
    if len(baseline) != 408 or baseline.id.duplicated().any():
        raise ValueError("M1 requires 408 distinct direct comparisons")
    if rows.duplicated(["variant", "id"]).any() or set(rows.variant) != set(JOINT):
        raise ValueError("Expected distinct contrasts for all three joint models")
    panels = dict(_panels())
    order = {k: i for i, k in enumerate(panels)}
    baseline["variant"] = "M1"
    baseline["short_region"] = baseline.region.map(ABBR)
    baseline["job_id"] = (baseline.level + "__" + baseline.short_region + "__" + baseline.metric).str.lower()
    if preview:
        baseline = baseline.loc[baseline.job_id.isin(rows.job_id)]
    jobs = set(baseline.job_id)
    if not jobs or len(baseline) != 4 * len(jobs):
        raise ValueError("Incomplete baseline grid for the selected fits")
    expected = set(baseline.id) | {f"{j}__interaction" for j in jobs}
    for model in JOINT:
        subset = rows[rows.variant == model]
        if set(subset.id) != expected or set(subset.job_id) != jobs:
            raise ValueError(f"Wrong set of comparisons for {model}")

    grid = defaultdict(dict)
    columns = ("level", "view", "region", "metric", "unit", "likelihood")
    specs = baseline.set_index("job_id")[list(columns)].groupby(level=0).first().to_dict("index")
    for frame in (baseline, rows):
        for row in frame.astype(object).where(frame.notna(), None).to_dict("records"):
            version, key, job = row["variant"], row["id"], row["job_id"]
            _check_estimate(row)
            if any(row[k] != value for k, value in specs[job].items()) or row["short_region"] != ABBR[row["region"]]:
                raise ValueError(f"Measurement, units or view mismatch for {version} {key}")
            if row["axis"] == "interaction":
                if key != job + "__interaction" or row["group"] != "Interaction":
                    raise ValueError(f"Wrong interaction ID for {version} {key}")
            elif version != "M1":
                source = grid[key]["M1"]
                for field in ("job_id", "axis", "group", "contrast", "n_obs_A", "n_obs_B", "n_animals_A", "n_animals_B"):
                    if source[field] != row[field]:
                        raise ValueError(f"M1 mismatch in {field} for {version} {key}")
            # Keep raw warning codes for machine readers and display repeat instability
            # and out-of-range predictions even when the sampler reported success.
            row["review"] = bool(row["fit_status"] != "ok" or row.get("warning_message")
                                 or row.get("symbol_changed") or row.get("ppc_fraction_over_one"))
            trace = Path(row["trace_path"])
            if version == "M1":
                trace = Path(relpath(trace, root))
            elif trace.is_absolute() or (".." in trace.parts and not preview):
                raise ValueError(f"Unexpected joint trace path {trace}")
            elif preview and not (root / trace).is_file() and (root.parent / trace).is_file():
                trace = Path("..") / trace
            if version != "M1":
                row["draw_array"] = "median_contrast"
                row["contrast_index"] = DRAW_INDEX[row["group"]]
            row["check_symbol"] = row.get("check_symbol") or None
            row["trace_path"] = str(trace)
            row["diagnostics_path"] = str(trace.with_name("complete.json" if version == "M1" else "diagnostics.json"))
            grid[key][version] = row

    comparisons = []
    for key, versions in grid.items():
        primary = versions["M2"]
        marker = tuple(primary[k] for k in ("axis", "group", "region", "metric"))
        table, panel = panels.get(marker, ("", "")) if primary["level"] == "image_summary" else ("", "")
        info = {field: primary[field] for field in (
            "id", "job_id", "level", "metric", "axis", "contrast", "group", "view",
            "region", "short_region", "unit", "likelihood",
        )}
        info.update(table=table, panel=panel, arm=ABBR.get(info["group"], "Interaction"))
        comparisons.append((order.get(marker, 999) if table else 999, key, info, versions))
    return [(info, versions) for _, _, info, versions in sorted(comparisons)]


def _change(first, second):
    a, b = first["symbol"], second["symbol"]
    return {
        "transition": f"{a} → {b}",
        "significance": ("retained" if b == "*" else "lost") if a == "*" else
                        ("gained" if b == "*" else "neither"),
        "reversed": first["delta"] * second["delta"] < 0,
        "pd_change_points": second["pd_percent"] - first["pd_percent"],
        "delta_change": second["delta"] - first["delta"],
        "HDI_width_change": (second["HDI_high"] - second["HDI_low"]) -
                            (first["HDI_high"] - first["HDI_low"]),
    }


def _compare(info, versions):
    record = {"table": info["table"], "panel": info["panel"], **info}
    for variant in MODELS:
        if variant not in versions:
            continue
        row = versions[variant]
        fields = (ESTIMATE_FIELDS if variant == "M1" else
                  ESTIMATE_FIELDS + TYPICAL_FIELDS + ("draw_array", "contrast_index"))
        record.update({f"{variant}_{field}": row.get(field) for field in fields})
        for reference in ("M1", "M2"):
            if reference in versions and MODELS.index(reference) < MODELS.index(variant):
                diff = _change(versions[reference], row)
                record.update({f"{reference}_to_{variant}_{k}": value for k, value in diff.items()})
    return record


def _summary(records):
    """Count changes independently of reversals. Overlapping scopes must not be added."""
    groups = defaultdict(list)
    for row in records:
        groups["Interactions" if row["axis"] == "interaction" else "All direct"].append(row)
        if row["table"]:
            groups["Tables 1–6"].append(row)
            groups["Tables 3 and 5" if row["axis"] == "genotype" else "Tables 1, 2, 4 and 6"].append(row)
            groups[f"Table {row['table']}"].append(row)
    for label, group in groups.items():
        variants = JOINT if label == "Interactions" else MODELS
        for variant in variants:
            reference = variants[0] if variant != variants[0] else None
            stars = [r for r in group if r[f"{variant}_symbol"] == "*"]
            result = dict(scope=label, variant=variant, comparisons=len(group), significant=len(stars),
                          indicative=sum(r[f"{variant}_symbol"] == "†" for r in group),
                          flagged=sum(r[f"{variant}_review"] for r in group),
                          flagged_significant=sum(r[f"{variant}_review"] for r in stars),
                          reference=reference)
            if variant != "M1" and all(r[f"{variant}_typical_symbol"] for r in group):
                result["typical_significant"] = sum(r[f"{variant}_typical_symbol"] == "*" for r in group)
                result["retained_in_typical_same_sign"] = sum(
                    r[f"{variant}_typical_symbol"] == "*" and
                    r[f"{variant}_delta_typical"] * r[f"{variant}_delta"] > 0 for r in stars
                )
            if reference:
                prefix = f"{reference}_to_{variant}_"
                for change in ("gained", "lost", "retained"):
                    result[change] = sum(r[prefix + "significance"] == change for r in group)
                result["reversed"] = sum(r[prefix + "reversed"] for r in group)
                result["retained_reversed"] = sum(r[prefix + "reversed"] and r[prefix + "significance"] == "retained"
                                                    for r in group)
            yield result


def _write_csv(root, name, records):
    """Write atomically and check for row loss, duplicate IDs and precision loss."""
    path = root / name
    path.parent.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(records)
    temp = path.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    saved = pd.read_csv(temp, float_precision="round_trip")
    if len(frame) != len(saved) or ("id" in saved and (saved.id.duplicated().any() or not saved.id.equals(frame.id))):
        raise ValueError(f"Table verification failed for {path}")
    for field in frame:
        if field in ("delta", "HDI_low", "HDI_high", "pd_percent", "symbol") or field.endswith(
            ("_delta", "_HDI_low", "_HDI_high", "_pd_percent", "_symbol")
        ):
            if not (saved[field].eq(frame[field]) | (saved[field].isna() & frame[field].isna())).all():
                raise ValueError(f"{field} did not round-trip in {path}")
    temp.replace(path)
    return len(saved)


def _tables(root, comparisons, preview):
    tables = {}
    for variant in JOINT:
        rows = [{**info, **versions[variant]} for info, versions in comparisons]
        for i, expected in enumerate(TABLE_SIZES, 1):
            selection = [r for r in rows if r["table"] == i]
            if not preview and len(selection) != expected:
                raise ValueError(f"Wrong number of rows for {variant} Table {i}")
            if selection:
                tables[f"tables/{variant}/Table_{i}.csv"] = selection
        tables[f"tables/{variant}/direct.csv"] = [r for r in rows if r["axis"] != "interaction"]
        tables[f"tables/{variant}/interactions.csv"] = [r for r in rows if r["axis"] == "interaction"]
    records = [_compare(*entry) for entry in comparisons]
    summary = list(_summary(records))
    tables["comparison/summary.csv"] = summary
    tables["comparison/Tables_1-6.csv"] = [r for r in records if r["table"]]
    tables["comparison/Tables_3_and_5.csv"] = [r for r in records if r["table"] in (3, 5)]
    tables["comparison/direct.csv"] = [r for r in records if r["axis"] != "interaction"]
    tables["comparison/interactions.csv"] = [r for r in records if r["axis"] == "interaction"]
    counts = {name: _write_csv(root, name, data) for name, data in tables.items() if data}
    return counts, summary


def _map_figures(root, comparisons, figures):
    """Check all memberships, including every annotation on a grouped plot."""
    expected = defaultdict(set)
    estimates = {info["id"]: versions for info, versions in comparisons}
    for info, _ in comparisons:
        key = tuple(info[k] for k in ("axis", "level", "view", "metric"))
        expected[key].add((info["id"], info["job_id"]))
    links = defaultdict(dict)
    counts = Counter()
    for path, meta in figures.items():
        variant, kind, scope = meta["variant"], meta["kind"], meta["scope"]
        ids = set(meta["ids"])
        key = tuple(meta[k] for k in ("axis", "level", "view", "metric"))
        members = expected[key]
        if scope == "individual":
            members = {(k, j) for k, j in members if k in ids}
        if (not ids or variant not in JOINT or (scope == "individual" and len(ids) != 1)
                or {x[0] for x in members} != ids or {x[1] for x in members} != set(meta["job_ids"])):
            raise ValueError(f"Wrong contrasts assigned to {path}")
        file = Path(path)
        if file.is_absolute() or ".." in file.parts:
            raise ValueError(f"Figure outside the report directory {file}")
        with Image.open(root / file, formats=["PNG"]) as image:
            notes = json.loads(image.info["Description"])
            summaries = notes.pop("summaries")
            if notes != meta or [r["id"] for r in summaries] != meta["ids"]:
                raise ValueError(f"Figure metadata mismatch in {file}")
            for record in summaries:
                row = estimates[record["id"]][variant]
                for field in ("unit", "delta", "HDI_low", "HDI_high", "pd_percent", "symbol",
                              "fit_status", "delta_mean", "mean_HDI_low", "mean_HDI_high", "mean_pd_percent"):
                    if record[field] != row[field]:
                        raise ValueError(f"Annotation mismatch for {field} in {file}")
            image.verify()
        counts[f"{variant}/{scope}/{kind}"] += 1
        for identity in ids:
            bucket = links[variant, identity]
            if (scope, kind) in bucket:
                raise ValueError(f"Duplicate plot {path}")
            bucket[scope, kind] = str(path)
    direct = {(s, k) for s in ("individual", "grouped") for k in ("superviolin", "superbeeswarm")}
    for info, _ in comparisons:
        required = {("grouped", "interaction")} if info["axis"] == "interaction" else direct
        for variant in JOINT:
            if links[variant, info["id"]].keys() != required:
                raise ValueError(f"Missing or unexpected figures for {variant} {info['id']}")
    return links, dict(counts)


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = set()
        self.anchors = set()
        self.targets = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.targets.add(attrs["id"])
        if tag == "a":
            href = attrs["href"]
            if href.startswith("#"):
                self.anchors.add(href[1:])
            else:
                self.files.add(href)


def build(root: Path, rows: pd.DataFrame, figures, *, preview=False):
    """Return audit counts for the run's validation.json after checking the local links."""
    root = root.resolve()
    comparisons = _prepare(root, rows, preview)
    plot_links, plot_counts = _map_figures(root, comparisons, figures)
    tables, summary = _tables(root, comparisons, preview)
    document = report_html.render(root, comparisons, plot_links, tables, summary, preview)
    audit = _Links()
    audit.feed(document)
    audit.close()
    # validation.json is written by the caller using the result of this audit.
    missing = {f for f in audit.files if f != "validation.json" and
               (not (root / f).is_file() or not (root / f).stat().st_size)}
    omitted = (set(tables) | set(map(str, figures))) - audit.files
    if missing or omitted or not audit.anchors <= audit.targets:
        raise ValueError(f"Missing links {sorted(missing)[:3]}, unlinked outputs {sorted(omitted)[:3]}, "
                         f"broken anchors {audit.anchors - audit.targets}")
    temp = root / "index.html.tmp"
    temp.write_text(document, encoding="utf-8")
    temp.replace(root / "index.html")
    return dict(preview=preview, tables=tables, summary=summary, figures=len(figures),
                figure_counts=plot_counts, files_linked=len(audit.files),
                broken_links=[], missing_estimates=[], validation_link_written_by_caller=True)
