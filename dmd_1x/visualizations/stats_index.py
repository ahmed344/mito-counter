"""Portable index for the corrected DMD comparison tables, figures and traces."""

from __future__ import annotations

import csv
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

from dmd_1x.pipeline.stats_tables import _estimate
from .statistics import _CONTRAST, _LEVEL, _SHORT, _factor, _quantity


_FIGURES = {
    "superviolin": "Violin",
    "superbeeswarm": "Beeswarm",
    "delta_median": "Median difference",
    "delta_mean": "Mean difference",
    "delta_expected": "Expected mean difference",
    "delta_image_variance": "Field variance",
    "delta_mito_variance": "Profile variance",
    "trace": "Trace",
    "rank": "Ranks",
    "forest_rhat": "Forest and R̂",
    "energy": "Energy",
    "ppc_density": "Predictive density",
    "ppc_density_by_condition": "Density by group",
    "ppc_quantiles": "Quantiles",
    "ppc_animal_mean": "Rat means",
}


def _url(path, output):
    return quote(os.path.relpath(path, output))


def _file_label(path):
    if path.stem.startswith("hierarchical_bayes"):
        axis = "Muscle" if "_muscle_" in path.stem else "Genotype"
        view = "pooled" if "_no_compartment" in path.stem else "by compartment"
        level = "fields" if "_image_summary" in path.stem else "profiles"
        return f"Bayesian · {axis} {view} · {level}"
    labels = {
        "extended_summary": "All comparisons",
        "README": "Column guide",
        "statistics_image_summary": "Ranks · Genotype by compartment",
        "statistics_image_summary_muscle": "Ranks · Muscle by compartment",
        "statistics_image_summary_no_compartment": "Ranks · Genotype pooled",
        "statistics_image_summary_muscle_no_compartment": "Ranks · Muscle pooled",
    }
    return escape(labels.get(path.stem, path.stem.replace("_", " ")))


def _gallery(paths, output, skew=False):
    # Render one figure on demand, even if a report contains thousands of PNGs.
    links = []
    for path in dict.fromkeys(map(Path, paths)):
        grouped = "grouped" in path.parts
        name = _FIGURES.get(path.stem, path.stem.replace("_", " "))
        if skew and path.stem == "delta_mean":
            name = "Location difference"
        title = ("Grouped " if grouped else "") + name
        order = list(_FIGURES).index(path.stem) if path.stem in _FIGURES else len(_FIGURES)
        if grouped or order >= 2:
            order += 2
        links.append((order, f'<a href="{_url(path, output)}">{escape(title)}</a>'))
    if not links:
        return ""
    return (
        '<div class="gallery"><nav aria-label="Figures">'
        + "".join(link for _, link in sorted(links))
        + '</nav><a class="full" target="_blank" rel="noopener" hidden>'
        '<img alt=""><span>Open full size ↗</span></a></div>'
    )


def _effect(row, metric, name):
    delta, low, high, probability = _estimate(row, name, _factor(metric))
    if delta is None:
        return "—", "—", "—", ""
    mark = "*" if low > 0 or high < 0 else "†" if probability >= 90 else "ns"
    return f"{delta:+.4g}", f"[{low:.4g}, {high:.4g}]", f"{probability:.1f}%", mark


def _diagnostics(row):
    status = row.get("fit_status", "missing")
    messages = []
    flags = []
    if status not in {"ok", "warn"}:
        flags.append("missing")
        messages.append(row.get("error_message") or "This fit has no usable estimate.")
    if row.get("engine_fit_status") == "warn":
        flags.append("sampler")
        messages.append("Sampler · " + (row.get("engine_warning_message") or "Review diagnostics"))
    if row.get("ppc_fit_status") == "warn":
        flags.append("predictive")
        messages.append("Predictive check · " + (row.get("ppc_warning_message") or "Review predictions"))
    if status == "warn" and not flags:
        flags.append("other")
        messages.append(row.get("warning_message") or "Review model diagnostics.")
    if row.get("ppc_fraction_over_one"):
        flags.append("bounds")
        messages.append(
            f'{row["ppc_fraction_over_one"]:,} of {row["ppc_fraction_total"]:,} '
            'model predictions exceeded 100% area coverage.'
        )
    if row.get("check_seed") is not None:
        effect, interval, pd, symbol = _effect(row, row["metric"], "check_delta_median")
        label = "Symbol changed with an independent seed" if row["symbol_changed"] else "Independent check"
        messages.append(f'{label} · Median difference {effect} {interval} · pd {pd} {symbol}'
                        f' · Seed {row["check_seed"]}')
    warning = "".join(f'<p class="notice">{escape(text)}</p>' for text in messages)
    return " ".join(flags) or "ok", warning


def _fit_html(job, row, paths, output, panel=""):
    metric = job["metric"]
    label, unit = _quantity(metric)
    if metric == "Area_fraction":
        unit = "pp"
    axis, level, view = job["axis"], job["level"], job["view"]
    contrast = _CONTRAST[axis]
    group = _SHORT[job["muscle"]] + " · " + _SHORT[job["compartment"]]
    fit_id = escape(job["id"])
    flags, warning = _diagnostics(row)
    valid = "missing" not in flags
    status = "Passed" if flags == "ok" else "Review" if valid else "Unavailable"
    delta, interval, pd, mark = _effect(row if valid else {}, metric, "delta_median")
    skew = job["likelihood"] == "skew_student_t"
    mean, mean_interval, mean_pd, _ = _effect(row if valid else {}, metric,
                                             "delta_expected" if skew else "delta_mean")
    location = ""
    if skew and valid:
        loc, loc_interval, loc_pd, _ = _effect(row, metric, "delta_mean")
        location = f'<p>Skew-t location <b>{loc} {unit}</b> {loc_interval} · {loc_pd}</p>'
    trace = row.get("trace_path")
    trace_link = f'<a href="{_url(trace, output)}" download>Trace · NetCDF ↓</a>' if trace else ""
    count_text = []
    for key in ("ko", "wt"):
        if row.get(key + "_label"):
            arm = _SHORT[row[key + "_label"]]
            fields = f'{row["n_images_" + key]:,} images'
            profiles = f'{row["n_obs_" + key]:,} profiles · ' if level == "instance" else ""
            count_text.append(f'<p><b>{arm}</b> {profiles}{fields} · {row["n_animals_" + key]} rats</p>')
    diagnostics = []
    for key, name, fmt in (
        ("divergences", "Divergences", ".0f"), ("rhat_max", "Max R̂", ".4f"),
        ("ess_bulk_min", "Min bulk ESS", ".0f"), ("ess_tail_min", "Min tail ESS", ".0f"),
    ):
        if row.get(key) is not None:
            diagnostics.append(f'<span>{name} <b>{row[key]:{fmt}}</b></span>')
    model = escape(job["likelihood"].replace("_", " "))
    restriction = " · positive observations only" if job["likelihood"] == "lognormal" else ""
    settings = ""
    if "seed" in job and "target_accept" in job:
        settings = f'<p>Target acceptance {job["target_accept"]} · Seed {job["seed"]}</p>'
    return f"""
<details class="fit" id="{fit_id}" data-axis="{axis}" data-level="{level}" data-view="{view}"
         data-check="{flags}">
  <summary class="grid">
    <span class="measure"><b>{escape(label)}</b><small>{_LEVEL[level]}{escape(panel)}</small></span>
    <span class="group"><b>{contrast}</b><small>{group}</small></span>
    <span class="effect"><b>{delta}</b> <small>{unit}</small></span>
    <span class="interval">{interval}</span>
    <span class="prob">{pd} <b>{mark}</b></span>
    <span class="state">{status}</span>
  </summary>
  <div class="body">
    {warning}
    <div class="info">
      <div><h3>Difference in means</h3><b>{mean} {unit}</b> {mean_interval} · {mean_pd}{location}</div>
      <div><h3>Included samples</h3>{"".join(count_text)}</div>
      <div><h3>Model</h3>{model}{restriction}
        <p>{job['chains']} chains · {job['draws']:,} draws · {job['tune']:,} warmup</p>{settings}</div>
    </div>
    <div class="checks">{"".join(diagnostics)}{trace_link}<a href="#{fit_id}">Fit link</a></div>
    {_gallery(paths, output, skew)}
  </div>
</details>"""


def write_index(jobs, rows, tables, plots, output: Path, *, preview: bool) -> Path:
    """Write a browsable, local-only report with links relative to its directory."""
    by_id = {row["id"]: row for row in rows}
    ids = {j["id"] for j in jobs}
    if len(by_id) != len(rows) or len(ids) != len(jobs) or by_id.keys() - ids:
        raise ValueError("Duplicate or unknown comparison identifier in report")
    ordered = sorted(jobs, key=lambda j: (
        j["level"], _quantity(j["metric"])[0], j["axis"], j["view"], j["muscle"], j["compartment"],
    ))
    tables = list(map(Path, tables))
    panels = {}
    for path in tables:
        if path.stem.startswith("Table_"):
            with path.open(encoding="utf-8") as file:
                for record in csv.DictReader(file):
                    panels[record["id"]] = f' · {_file_label(path)} · {record["panel"]}'
    entries = []
    num_review = 0
    for job in ordered:
        row = by_id.get(job["id"], {})
        num_review += _diagnostics(row)[0] != "ok"
        entries.append(_fit_html(job, row, plots.get(job["id"], []), output, panels.get(job["id"], "")))
    downloads = "".join(
        f'<a href="{_url(path, output)}" download>{_file_label(path)}</a>' for path in tables
    )
    fields_only = bool(jobs) and all(j["level"] == "image_summary" for j in jobs)
    sources = ""
    if tables:
        root = tables[0].parent.parent
        if preview:
            root = root.parent
        links = [(root / "manifest.json", "Input checksums and fit settings"),
                 (root / "pilot_replication.json", "Independent checks · first batch")]
        if not preview:
            links.append((root / "field_replication.json", "Independent checks · selected fields"))
            if not fields_only:
                links.append((root / "profile_replication.json", "Independent checks · selected profiles"))
        links.extend((p, p.name) for p in sorted((root / "inputs").glob("*.csv")))
        sources = "".join(f'<a href="{_url(p, output)}" download>{escape(title)}</a>'
                          for p, title in links if p.is_file())
        if sources:
            sources = f"<details><summary>Inputs and settings</summary><nav>{sources}</nav></details>"
    overlay = (output.parent if preview or fields_only else output) / "overlay_qc" / "index.html"
    if overlay.is_file():
        downloads = f'<a href="{_url(overlay, output)}">Inspect field overlays ↗</a>' + downloads
    stage = "First batch" if preview else "Image summaries" if fields_only else "All comparisons"
    page = (
        _HTML.replace("{{stage}}", stage)
        .replace("{{jobs}}", str(len(jobs)))
        .replace("{{review}}", str(num_review))
        .replace("{{files}}", downloads)
        .replace("{{sources}}", sources)
        .replace("{{entries}}", "".join(entries))
    )
    output.mkdir(parents=True, exist_ok=True)
    dest = output / "index.html"
    temp = output / "index.pending.html"
    temp.write_text(page, encoding="utf-8")
    temp.replace(dest)
    return dest


_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MitoCounter · DMD 1× · {{stage}}</title>
<style>
:root{--ink:#142739;--muted:#52697b;--green:#06685f;--line:#d5dfe6;--orange:#914210;
  font:14px/1.48 Inter,"Segoe UI",Arial,"Liberation Sans",sans-serif;color:var(--ink);background:#f3f6f8;font-variant-numeric:tabular-nums}
*{box-sizing:border-box}
[hidden]{display:none!important}
body,h1,h2,h3,p{margin:0}
.shell{width:min(100%,1440px);padding:0 clamp(14px,3vw,48px);margin:auto}
.bar,.brand,.checks,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.bar{justify-content:space-between}
header{background:#102434;color:white}
header .bar{padding-block:14px}
.brand{font-size:20px;letter-spacing:-.7px;font-weight:650}
.brand svg{height:36px;width:40px;color:#5ff4d1}
.study{color:#d1ede9;font-weight:600}
main{padding-block:25px 48px!important}
h1{font-size:clamp(23px,2.1vw,30px);letter-spacing:-.8px;line-height:1.2}
h2{font-size:17px}
h3{font-size:13px;color:var(--muted);margin-bottom:5px}
small,.muted,label,.note{font-size:13px;color:var(--muted)}
.muted{margin-top:5px}
a,button{color:var(--green);font-weight:600;text-underline-offset:3px}
button,select,input{font:inherit;min-width:0;color:inherit;background:white;border:1px solid #becfd9;
  padding:8px 10px;border-radius:7px;min-height:40px}
button,select,summary{cursor:pointer}
button{font-weight:600;color:var(--green)}
button:hover,a:hover,.fit summary:hover{background:#eff8f6}
:focus-visible{outline:3px solid #239d90;outline-offset:2px}
summary{list-style:none}summary::-webkit-details-marker{display:none}
.intro{margin-bottom:16px}
.tools{border-bottom:1px solid var(--line);padding-bottom:14px;margin-bottom:20px}
.tools summary{display:inline-block;font-weight:650;padding:4px 10px 4px 0;color:var(--green)}
.tools summary:before{content:"+ ";font-size:16px}
.tools details[open] summary:before{content:"− "}
.tools nav{padding:8px 0}
.tools a{border:1px solid #c2d6d4;border-radius:6px;padding:7px 10px;background:white;text-decoration:none;overflow-wrap:anywhere}
.note p{max-width:95ch;margin:5px 0}
.controls{display:grid;grid-template-columns:2fr repeat(4,1fr) auto;gap:12px;align-items:end;margin:15px 0}
label{display:grid;gap:5px;font-weight:600;min-width:0}
select,input{font-weight:400;font-size:14px;color:var(--ink);width:100%}
.list{background:white;border:1px solid var(--line);border-radius:11px;overflow:hidden}
.grid{display:grid;align-items:center;gap:9px;grid-template-columns:minmax(0,2fr) 1.1fr 1.3fr 1.45fr 1fr 105px;
  padding:12px 18px;font-size:14px}
.head{background:#e8eff3;font-weight:600;font-size:12px;color:#425969}
.fit{border-top:1px solid #e0e7ed;scroll-margin-top:12px}
.fit summary:focus-visible{outline-offset:-3px}
.measure,.group{display:grid;overflow-wrap:anywhere}
.measure{position:relative;padding-left:22px}
.measure:before{position:absolute;content:"›";font-size:21px;color:var(--green);align-self:center;left:2px}
.fit[open] .measure:before{transform:rotate(90deg)}
.fit[open] summary{background:#e5f4f0;box-shadow:inset 4px 0 var(--green)}
.effect b,.prob b{color:var(--green)}
.state{color:var(--orange);background:#fff0dd;border-radius:4px;padding:4px 8px;justify-self:start;font-size:12px;font-weight:600}
[data-check=ok] .state{color:var(--green);background:#e9f5f2}
.body{padding:14px 20px 20px}
.info{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:6px 0 15px}
.info,.checks,.gallery nav,.notice{font-size:13px}
.notice{padding:9px 13px;color:var(--orange);background:#fff6e8;border-left:3px solid #cb742f;overflow-wrap:anywhere;margin-bottom:10px}
.checks{border-block:1px solid var(--line);padding:12px 0;gap:10px 20px}
.gallery{display:grid;grid-template-columns:176px minmax(0,1fr);gap:18px;margin-top:16px}
.gallery nav{align-content:start;gap:2px}
.gallery nav a{width:100%;padding:7px 10px;text-decoration:none;border-radius:5px}
.gallery nav [aria-current=true]{background:var(--green);color:white}
.full{position:relative;display:block;text-align:center;align-self:start}
.full img{display:block;width:100%;max-height:82vh;object-fit:contain}
.full span{display:inline-block;margin-top:7px;font-size:13px}
#empty{text-align:center;padding:32px}
footer{margin-top:14px}
@media(max-width:1050px){
  .controls{grid-template-columns:repeat(3,minmax(0,1fr))}
  .grid{grid-template-columns:minmax(0,1.9fr) 1.1fr 1.3fr 1.5fr 1fr 93px;font-size:13px;padding:10px}
  .head{font-size:12px}.measure small,.group small,.effect small{font-size:12px}
}
@media(max-width:800px){
  .head{display:none}
  .controls{grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}
  .grid{grid-template-columns:1fr 1fr auto;grid-template-areas:"metric metric check" "group effect effect" "interval interval pd";gap:7px 5px;padding:13px}
  .measure{grid-area:metric}.group{grid-area:group}.effect{grid-area:effect;justify-self:end;text-align:right}
  .state{grid-area:check;justify-self:end}.interval{grid-area:interval}.prob{grid-area:pd;text-align:right}
  .interval:before{content:"95% HDI ";color:var(--muted)}.effect:before{content:"Δ median ";color:var(--muted)}
  .prob:before{content:"pd ";color:var(--muted)}
  .gallery,.info{grid-template-columns:1fr;gap:10px}
  .gallery nav a{width:auto;padding:7px}
  .body{padding:12px}.brand{font-size:18px}.study{font-size:12px}
}
</style></head>
<body>
<header><div class="shell bar">
<div class="brand">
<svg viewBox="0 0 42 36" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
<g transform="rotate(-32 21 18)"><rect x="2" y="6" width="38" height="24" rx="12"/><path d="M8 19c0-6 6-9 6-4v7c0 3 5 3 5 0v-8c0-4 5-4 5 0v7c0 6 8 2 9-5"/></g>
</svg>MitoCounter</div><span class="study">DMD 1× &nbsp; / &nbsp; {{stage}}</span>
</div></header>
<main class="shell">
<div class="bar intro"><div><h1>Mitochondrial comparisons</h1>
<p class="muted">Hierarchical Bayesian estimates · 3 WT and 3 DMD rats · {{jobs}} comparisons</p></div>
<button id="review">Review flagged fits ({{review}})</button></div>
<section class="tools">
<details id="files"><summary>Tables and downloads</summary><nav aria-label="Downloads">{{files}}</nav></details>
{{sources}}
<details class="note"><summary>Interpretation and limitations</summary>
<p>TA is tibialis anterior and EOM is extraocular muscle. The original model treats the muscles from one rat separately and ignores their pairing. The sample counts for those two arms include the same rats.</p>
<p>Primary comparisons separate subsarcolemmal (SS) and intermyofibrillar (IMF) profiles. The pooled view combines those compartments. Both views use the same nearest-centre assignment and share observations.</p>
<p>Profile count is per field. Density uses unique fibre area. Area fraction measures the share of fibre tissue covered by mitochondria, with differences in percentage points (pp). Positive fits exclude zeros separately for each metric. The lognormal model permits predictions above 100% area fraction.</p>
<p>HDI is the highest density interval. Probability of direction (pd) is the posterior probability of the more probable sign. Check sampler and predictive warnings before interpretation. These comparisons are exploratory.</p>
<p>For Ripley and pair correlation integrals, Location compares the original skew-t location parameters. Mean includes the effect of skewness and scale on expected values. Symbols use the median contrast.</p>
</details></section>
<div class="bar"><h2>Results</h2><span id="count" aria-live="polite"></span></div>
<form class="controls" id="filters">
<label>Search<input type="search" id="query" placeholder="Metric, panel, group or fit ID"></label>
<label>View<select id="view"><option value="">All views</option><option value="primary">Primary</option><option value="pooled">Pooled</option></select></label>
<label>Level<select id="level"><option value="">Both levels</option><option value="instance">Profiles</option><option value="image_summary">Fields</option></select></label>
<label>Comparison<select id="axis"><option value="">Both contrasts</option><option value="genotype">DMD − WT</option><option value="muscle">TA − EOM</option></select></label>
<label>Checks<select id="check"><option value="">All fits</option><option value="review">Flagged</option><option value="sampler">Sampler</option><option value="predictive">Predictive</option><option value="bounds">Above 100%</option><option value="missing">Unavailable</option><option value="ok">Passed</option></select></label>
<button type="reset">Reset</button></form>
<section class="list">
<div class="grid head"><span class="measureTitle">Metric</span><span>Contrast</span><span>Δ median</span><span>95% HDI</span><span>Direction (pd)</span><span>Checks</span></div>
<p hidden id="empty">No comparisons match these filters.</p>
{{entries}}
</section>
<footer class="note">* HDI excludes zero &nbsp; · &nbsp; † HDI includes zero and pd ≥ 90% &nbsp; · &nbsp; ns Remaining estimates &nbsp; · &nbsp; — Unavailable</footer>
</main>
<script>
const get = id => document.getElementById(id);
const form = get('filters'), fits = Array.from(document.querySelectorAll('.fit'));
const search = fits.map(f => f.querySelector('summary').textContent.toLowerCase());
function filter() {
  const words = get('query').value.toLowerCase().trim().split(/\s+/), check = get('check').value;
  let visible = 0;
  fits.forEach((fit, i) => {
    const data = fit.dataset;
    const status = !check || (check === 'review' ? data.check !== 'ok' : data.check.split(' ').includes(check));
    fit.hidden = !status || !words.every(w => search[i].includes(w) || (w.includes('_') && fit.id.includes(w)))
      || ['level','view','axis'].some(k => get(k).value && get(k).value !== data[k]);
    if (fit.hidden) fit.open = false;
    else visible++;
  });
  get('count').textContent = visible + ' of ' + fits.length + ' comparisons';
  get('empty').hidden = visible > 0;
}
form.oninput = filter;
form.onreset = () => setTimeout(filter,0);
form.onsubmit = e => e.preventDefault();
get('review').onclick = () => { form.reset(); get('check').value='review'; filter(); get('check').focus(); };
get('review').disabled = {{review}} === 0;
function showFigure(link) {
  const gallery = link.closest('.gallery'), full = gallery.querySelector('.full'), image = full.querySelector('img');
  gallery.querySelectorAll('nav a').forEach(a => a.setAttribute('aria-current',a===link ? 'true':'false'));
  full.href = link.href;
  image.alt = gallery.closest('.fit').querySelector('.measure b').textContent + ' · ' + link.textContent;
  image.src = link.href;
  full.hidden = false;
}
document.querySelector('.list').onclick = e => {
  const link = e.target.closest('nav a');
  if (!link || e.ctrlKey || e.metaKey || e.shiftKey) return;
  e.preventDefault(); showFigure(link);
};
for (const fit of fits) fit.ontoggle = () => {
  if (fit.open) {
    const first = fit.querySelector('nav a');
    if (first) showFigure(first);
  } else {
    const image=fit.querySelector('img');
    if (image) { image.parentElement.hidden=true; image.removeAttribute('src'); }
  }
};
function reveal() {
  const fit = get(location.hash.slice(1));
  if (!fit || !fit.matches('.fit')) return;
  if (fit.hidden) { form.reset(); filter(); }
  fit.open=true; fit.scrollIntoView();
}
window.onhashchange = reveal;
filter(); reveal();
</script></body></html>
"""
