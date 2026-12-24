"""Static report markup. Search, filtering and figure previews work offline."""
from __future__ import annotations

from html import escape
from os.path import relpath
from pathlib import Path

from dmd_1x.pipeline.dataset import RESULTS
from dmd_1x.visualizations.statistics import _quantity


MODELS = {"M1": "Separate fits", "M2": "Primary", "M3a": "Moderate pooling", "M3b": "Weaker pooling"}
AXES = {"genotype": "DMD − WT", "muscle": "TA − EOM", "interaction": "Genotype × muscle"}
LEVELS = {"image_summary": "Field", "instance": "Profile"}
PLOT_NAMES = {"superviolin": "Violin", "superbeeswarm": "Beeswarm", "interaction": "Interaction"}


def _link(path, text, *, plot=False):
    attr = ' class="plot"' if plot else ""
    return f'<a href="{escape(str(path))}"{attr}>{escape(text)}</a>'


def _number(value):
    return f"{value:.4g}".replace("-", "−")


def _status(row):
    warnings = []
    if row.get("warning_message"):
        warnings += str(row["warning_message"]).replace(",", ";").split(";")
    if row.get("symbol_changed"):
        warnings.append("Annotation changed in repeat")
    if row.get("ppc_fraction_over_one"):
        bad, total = int(row["ppc_fraction_over_one"]), int(row["ppc_fraction_total"])
        warnings.append(f"{bad:,} / {total:,} predictions above 100%")
    if row["review"] and not warnings:
        warnings.append("Review fit")
    return " · ".join(warnings).replace("_", " ")


def _estimate(version, row, scale):
    if row is None:
        return '<span class="estimate muted"><b>M1</b>No interaction</span>'
    lo, hi, delta = (row[k] for k in ("HDI_low", "HDI_high", "delta"))
    left, width, pos = (50 * (1 + lo / scale), 50 * (hi - lo) / scale, 50 * (1 + delta / scale))
    flag = f'<em title="{escape(_status(row))}">Review</em>' if row["review"] else ""
    star = "star" if row["symbol"] == "*" else ""
    return (
        f'<span class="estimate {version} {star}"><b>{version}</b>'
        f'<strong>{_number(delta)} <span class="symbol">{row["symbol"]}</span></strong>{flag}'
        f'<span class="interval" aria-hidden="true"><i style="left:{left:.3f}%;width:{width:.3f}%"></i>'
        f'<u style="left:{pos:.3f}%"></u></span>'
        f'<span>[{_number(lo)}, {_number(hi)}]</span><small>pd {row["pd_percent"]:.2f}%</small></span>'
    )


def _details(row, plots):
    warning = _status(row)
    links = [_link(path, ("Group " if scope == "grouped" and kind != "interaction" else "")
                  + PLOT_NAMES[kind], plot=True) for (scope, kind), path in sorted(plots.items(), reverse=True)]
    variant = row["variant"]
    stats = (f'R̂ max {_number(row["rhat_max"])} · {int(row["divergences"])} divergences'
             f'<br>Min. ESS {row["ess_bulk_min"]:.0f} bulk / {row["ess_tail_min"]:.0f} tail')
    if row.get("check_symbol"):
        stats += f'<br>Repeat Δ {_number(row["check_delta"])} {row["check_symbol"]}'
    if warning:
        stats += f'<br><em>{escape(warning)}</em>'
    if row.get("typical_symbol"):
        stats += (f'<br><br><b>Typical rat</b> · {_number(row["delta_typical"])} {row["typical_symbol"]}'
                  f'<br>[{_number(row["typical_HDI_low"])}, {_number(row["typical_HDI_high"])}]'
                  f' · pd {row["typical_pd_percent"]:.2f}%')
    return (
        f'<section class="{variant}"><b>{variant} · {MODELS[variant]}</b>'
        f'<div class="links">{"".join(links)}</div><p>{stats}</p>'
        f'<div class="links">{_link(row["diagnostics_path"], "Diagnostics")}'
        f'{_link(row["trace_path"], "Draws")}</div></section>'
    )


def _result(info, versions, plots, baseline):
    key, axis, level = info["id"], info["axis"], info["level"]
    table, panel, arm = info["table"], info["panel"], info["arm"]
    region, unit = info["short_region"].replace("pooled", "Pooled"), info["unit"]
    metric, _ = _quantity(info["metric"])
    m2 = versions["M2"]
    tags, badges = [axis, level, region, m2["symbol"]], []
    if table:
        tags.extend(["paper", f"t{table}", "condition" if axis == "genotype" else "paired"])
    if axis != "interaction":
        tags.append("direct")
        base = versions["M1"]
        if (base["symbol"] == "*") != (m2["symbol"] == "*"):
            change = "Gained" if m2["symbol"] == "*" else "Lost"
            tags.append(change.lower())
            badges.append(f"{change} *")
        if base["delta"] * m2["delta"] < 0:
            tags.append("reversed")
            badges.append("Reversed")
    if any(v["review"] for v in versions.values()):
        tags.append("review")
    if m2["review"]:
        tags.append("m2review")
    if any(v.get("symbol_changed") for v in versions.values()):
        tags.append("repeat")
    if m2.get("typical_symbol") and (m2["typical_symbol"] != m2["symbol"]
                                     or m2["delta_typical"] * m2["delta"] < 0):
        tags.append("typical")
        badges.append("Typical rat differs")
    if any(versions[m]["symbol"] != m2["symbol"] or versions[m]["delta"] * m2["delta"] < 0
           for m in ("M3a", "M3b")):
        tags.append("sensitive")
        badges.append("Prior sensitive")
    if all(versions[m]["symbol"] == "*" and versions[m]["delta"] * m2["delta"] > 0
           for m in ("M2", "M3a", "M3b")):
        tags.append("consistent")

    scale = max(abs(row[k]) for row in versions.values() for k in ("HDI_low", "HDI_high", "delta")) or 1
    effects = "".join(_estimate(m, versions.get(m), scale) for m in MODELS)
    sections = []
    for version in MODELS:
        if version not in versions:
            sections.append('<section><b>M1 · Separate fits</b><p>No paired interaction draws.</p></section>')
            continue
        if version == "M1":
            links = {("individual", k): baseline / "individual" / key / f"{k}.png"
                     for k in ("superviolin", "superbeeswarm")}
        else:
            links = plots[version, key]
        sections.append(_details(versions[version], links))
    label = AXES[axis] if axis == "interaction" else f"{AXES[axis]} in {arm}"
    prefix = f"T{table} · {panel}  /  " if table else ""
    # Legacy "Density" is the raw count. Keep the two measurements distinct
    # when someone searches for the area-normalised density.
    search_key = key.replace("__density", "__count") if info["metric"] == "Density" else key
    search = " ".join((search_key, prefix, metric, info["region"], label, LEVELS[level], unit)).lower()
    return (
        f'<details class="result" id="{escape(key)}" data-tags="{" ".join(tags)}" data-search="{escape(search)}">'
        f'<summary><span class="label"><small>{prefix}{LEVELS[level]} · {region}</small>'
        f'<strong>{escape(metric)}</strong><span>{label} · {escape(unit)}</span>'
        f'<span class="badges">{"".join(f"<i>{b}</i>" for b in badges)}</span></span>{effects}'
        '<span class="expand" aria-hidden="true">+</span></summary>'
        f'<div class="detail">{"".join(sections)}</div></details>'
    )


def _overview(summary):
    by_scope = {(r["scope"], r["variant"]): r for r in summary}
    scopes = [("Tables 3 and 5", "DMD − WT", "condition"), ("Tables 1, 2, 4 and 6", "TA − EOM", "paired"),
              ("Interactions", "Genotype × muscle", "interaction")]
    cards = []
    for scope, title, action in scopes:
        if (scope, "M2") not in by_scope:
            continue
        main = by_scope[scope, "M2"]
        n = main["comparisons"]
        if scope == "Interactions":
            note = "A positive interaction means the DMD effect is more positive in TA than in EOM."
        else:
            gained, lost = main["gained"], main["lost"]
            if gained and lost:
                change = f'M2 gained {gained} and lost {lost} compared with M1.'
            elif gained or lost:
                count = gained or lost
                change = f'M2 {"gained" if gained else "lost"} {count} star{"s" if count != 1 else ""} compared with M1.'
            else:
                change = 'M1 and M2 marked the same comparisons with a star.'
            note = f'{change} The direction changed in {main["reversed"]} of {n} comparisons.'
        if main["significant"] and "retained_in_typical_same_sign" in main:
            note += (f' The typical-rat estimate retained the same sign and star in '
                     f'{main["retained_in_typical_same_sign"]} of {main["significant"]} M2 findings.')
        hist = []
        for variant in MODELS:
            row = by_scope.get((scope, variant))
            if row:
                count = row["significant"]
                hist.append(f'<div class="bar {variant}"><span>{variant}</span><i>'
                            f'<b style="width:{100 * count / n:.2f}%"></b></i><span>{count}</span></div>')
        cards.append(
            f'<article><small>{scope}</small><h3>{title}</h3><div class="bars">{"".join(hist)}</div>'
            f'<p>{note}</p><p class="risk">Flagged M2 estimates with a star · {main["flagged_significant"]}</p>'
            f'<button type="button" data-scope="{action}">Explore {n} comparisons →</button></article>'
        )
    return "".join(cards)


def _files(tables, root, baseline, preview):
    def file(name, label):
        return _link(name, label) if name in tables else ""

    cards = []
    for version, meaning in MODELS.items():
        if version == "M1":
            continue
        path = f"tables/{version}"
        files = [file(f"{path}/Table_{i}.csv", f"Table {i}") for i in range(1, 7)]
        files += [file(f"{path}/direct.csv", "All direct"), file(f"{path}/interactions.csv", "Interactions")]
        cards.append(f'<article class="{version}"><h3>{version} · {meaning}</h3>'
                     f'<div class="links">{"".join(files)}</div></article>')
    compare = {"Tables_1-6": "Tables 1–6", "Tables_3_and_5": "Tables 3 and 5", "direct": "All direct",
               "interactions": "Interactions", "summary": "Change counts"}
    exports = "".join(file(f"comparison/{k}.csv", v) for k, v in compare.items())
    paths = {"estimates.csv": "All estimates", "replication.csv": "Independent repeats",
             "chain_sensitivity.csv": "Chain sensitivity",
             "METHODS.md": "Reproduction guide", "run.json": "Run settings",
             "inputs.json": "Inputs", "validation.json": "Validation"}
    paths = {k: v for k, v in paths.items() if (root / k).is_file() or k == "validation.json" and not preview}
    paths[baseline / "index.html"] = "M1 report"
    resources = "".join(_link(k, v) for k, v in paths.items())
    return (f'<div class="cards">{"".join(cards)}</div><h3>Model comparisons</h3><div class="links">{exports}</div>'
            f'<h3>Reproducibility and diagnostics</h3><div class="links">{resources}</div>')


def render(root, comparisons, plots, tables, summary, preview):
    baseline = Path(relpath(RESULTS / "visualizations/statistics", root))
    result_html = "".join(_result(info, versions, plots, baseline) for info, versions in comparisons)
    n_jobs = len({info["job_id"] for info, _ in comparisons})
    n_paper = sum(bool(info["table"]) for info, _ in comparisons)
    n_plots = len({str(p) for paths in plots.values() for p in paths.values()})
    replacements = {
        "PREVIEW": '<b class="notice">Preview · Selected measurements only</b>' if preview else "",
        "FIGURES": f"{n_plots:,}",
        "FITS": str(3 * n_jobs),
        "PAPER": str(n_paper),
        "OVERVIEW": _overview(summary),
        "RESULTS": result_html,
        "FILES": _files(tables, root, baseline, preview),
    }
    doc = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    for key, value in replacements.items():
        doc = doc.replace("{{" + key + "}}", value)
    return doc
