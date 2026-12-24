"""Portable field previews that link to the cohort's lossless segmentation viewer."""

from __future__ import annotations

import json
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

import cv2 as cv
import numpy as np
import tifffile

from dmd_1x.pipeline import dataset as ds
from . import field_view
from .build_segmentation_overlay_qc import MITO_ALPHA


SIDE = 1024
THUMB = 320
COLOURS = ((161, 204, 19), (100, 113, 255))  # BGR, matching the cohort viewer


def _render(image, labels, profiles):
    """Keep the original overlay opacity, with an outline to identify small profiles."""
    gray = cv.resize(image, (SIDE, SIDE), interpolation=cv.INTER_AREA)
    canvas = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    ids = cv.resize(labels, (SIDE, SIDE), interpolation=cv.INTER_NEAREST_EXACT)
    edges = cv.morphologyEx(ids, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) != 0
    for rejected, colour in enumerate(COLOURS):
        selected = [p["id"] for p in profiles if bool(p["primary"]) == rejected]
        if not selected:
            continue
        inside = np.isin(ids, selected)
        canvas[inside] = canvas[inside] * (1 - MITO_ALPHA) + np.array(colour) * MITO_ALPHA
        canvas[edges & inside] = colour
    return canvas


def _save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def _write_image(path, image, options):
    ok, encoded = cv.imencode(path.suffix, image, options)
    if not ok or encoded.size > 4_000_000:
        raise ValueError(f"Unable to encode overlay within the size budget for {path}")
    _save(path, encoded.tobytes())
    check = cv.imread(str(path), cv.IMREAD_COLOR)
    if check is None or check.shape != image.shape or (path.suffix == ".png" and not np.array_equal(check, image)):
        raise ValueError(f"Unreadable overlay for {path}")


def _field(entry, viewer, output, profiles, views, saved):
    i = entry["id"]
    stem = f"{i:04d}"
    png, script = (viewer / "images" / f"{i}.{ext}" for ext in ("png", "js"))
    mask = ds.FIELDS / stem / "labels_4-2.tif"
    payload = json.loads(script.read_text().strip().removeprefix("fieldData(").removesuffix(");"))
    if payload["id"] != i or payload["views"] != views:
        raise ValueError(f"Stale field summaries for {i}")
    actual = [{k: p[k] for k in expected} for p, expected in zip(payload["profiles"], profiles, strict=True)]
    primary = views["primary"]
    if (actual != profiles or len(profiles) != primary["raw_count"]
            or sum(not p["primary"] for p in profiles) != primary["count"]):
        raise ValueError(f"Stale profile eligibility for {i}")

    overlay, thumb = output / f"{stem}_overlay.png", output / f"{stem}.jpg"
    inputs = [ds.sha(f) for f in (png, script, mask)]
    if (saved.get("inputs") == inputs and overlay.is_file() and thumb.is_file()
            and saved.get("outputs") == [ds.sha(overlay), ds.sha(thumb)]):
        return saved
    image = cv.imread(str(png), cv.IMREAD_UNCHANGED)
    labels = tifffile.imread(mask)
    if (image is None or image.shape != (ds.SIZE, ds.SIZE) or image.dtype != np.uint8
            or labels.shape != image.shape or field_view._runs(labels) != payload["labels"]):
        raise ValueError(f"Native image or corrected mask mismatch for {i}")
    if sorted(p["id"] for p in profiles) != np.flatnonzero(np.bincount(labels.ravel()))[1:].tolist():
        raise ValueError(f"Unknown profile in the mask of field {i}")
    rendered = _render(image, labels.astype(np.uint16, copy=False), profiles)
    _write_image(overlay, rendered, [cv.IMWRITE_PNG_COMPRESSION, 1])
    small = cv.resize(rendered, (THUMB, THUMB), interpolation=cv.INTER_AREA)
    _write_image(thumb, small, [cv.IMWRITE_JPEG_QUALITY, 90])
    return {"inputs": inputs, "outputs": [ds.sha(overlay), ds.sha(thumb)]}


def _tile(entry, summary, url):
    i = entry["id"]
    stem = f"{i:04d}"
    title = escape(entry["name"])
    kept, total = int(summary["count"]), int(summary["raw_count"])
    density, fraction = summary["density"], summary["fraction"]
    rate = "—" if density is None else f"{density:.3f}"
    pct = "—" if fraction is None else f"{100 * fraction:.2f}%"
    return f"""<article data-id="{i}" data-name="{title}" data-kept="{kept}">
<a href="{url}#{i}"><img width="{THUMB}" height="{THUMB}" loading="lazy"
src="{stem}.jpg" alt="View field {stem}, {title}"><b>#{stem} &nbsp; {title}</b></a>
<div>{kept} of {total} counted &nbsp; · &nbsp; <a href="{stem}_overlay.png">PNG ↗</a></div>
<small>{rate} profiles/µm² &nbsp; · &nbsp; {pct} area</small></article>"""


def run(output: Path) -> Path:
    """Verify all 498 existing field overlays and render only missing or changed previews."""
    cv.setNumThreads(1)
    viewer = ds.VIEW / "cohort" / "fields"
    page = viewer / "index.html"
    meta = json.loads((viewer / "fields.js").read_text().strip().removeprefix("const DATA=").removesuffix(";"))
    entries = meta["fields"]
    expected = list(range(1, 499))
    profiles, summaries = field_view._tables(ds.MEASUREMENTS, "4-2")
    if (not page.is_file() or meta["candidate"] != "4-2"
            or [e["id"] for e in entries] != expected or sorted(summaries) != expected
            or not profiles.keys() <= summaries.keys()):
        raise ValueError("The verified 498-field cohort viewer and corrected measurements are required")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "overlays.json"
    previous = json.loads(manifest.read_text()) if manifest.is_file() else {}
    version = ds.sha(Path(__file__))
    cache = previous.get("fields", {}) if previous.get("renderer") == version else {}
    url = quote(os.path.relpath(page, output))
    updated, cards = {}, []
    for entry in entries:
        i = entry["id"]
        updated[str(i)] = _field(entry, viewer, output, profiles[i], summaries[i], cache.get(str(i), {}))
        cards.append(_tile(entry, summaries[i]["primary"], url))
        if i % 50 == 0 or i == len(entries):
            ds.save_json(manifest, {"renderer": version, "fields": updated})
            print(f"Verified {i}/{len(entries)} fields", flush=True)
    total = sum(int(s["primary"]["count"]) for s in summaries.values())
    index = output / "index.html"
    html = HTML.replace("PROFILE_COUNT", f"{total:,}").replace("FIELD_CARDS", "\n".join(cards))
    _save(index, html.encode("utf-8"))
    return index


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DMD · Mitochondrial segmentation</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#173244;background:#f2f5f6;font:15px/1.5 system-ui,sans-serif}
header{background:#102839;color:white}header>div,main{max-width:1750px;margin:auto;padding:20px 3%}
h1{font-size:clamp(23px,3vw,34px);line-height:1.15;letter-spacing:-.03em;margin:4px 0}
header span{font-weight:550;color:#a6e3d8}p{margin:8px 0 0;max-width:1000px}
nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:10px 0;position:sticky;top:0;background:#f2f5f6}
input,select,button{background:white;color:inherit;font:inherit;border:1px solid #9aafba;padding:6px;border-radius:5px}
input[type=search]{max-width:130px}select,button{cursor:pointer}output{margin-left:auto;font-weight:650}
section{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,260px),1fr));gap:15px}
article{background:white;border:1px solid #d5e0e2;border-radius:7px;overflow:hidden;padding-bottom:12px}
img{display:block;width:100%;height:auto;margin-bottom:10px}a{color:#006e65;font-weight:600}
article>a{text-decoration:none;display:block;color:inherit}article>a:hover{color:#006e65;text-decoration:underline}
article>a:focus-visible{outline:3px solid #097f74;outline-offset:-3px}
article b,article div,article small{padding:0 12px}article small{color:#455d69}article div{margin-top:5px}
i{display:inline-block;width:11px;height:11px;border-radius:3px}
@media(max-width:750px){nav{position:static}output{margin:0}}
</style></head>
<body><header><div><span>DMD 1× &nbsp; / &nbsp; 498 fields &nbsp; / &nbsp; PROFILE_COUNT counted profiles</span>
<h1>Mitochondrial segmentation</h1>
<p><i style="background:#13cca1"></i> Teal marks profiles counted in the primary view.
<i style="background:#ff7164"></i> Coral marks profiles excluded from counts.
Area fraction includes partial profiles within the owned fibre area.</p></div></header>
<main><p>Choose an image to inspect the full 4096 × 4096 field, profile IDs and exclusions.
The 1024 × 1024 PNGs show the final masks on the original intensity plane with 28% fill and a solid inner edge.</p>
<nav><input type="search" aria-label="Field number" placeholder="Field no." inputmode="numeric">
<select aria-label="Muscle"><option value="">All muscles</option><option>TA</option><option>EOM</option></select>
<select aria-label="Genotype"><option value="">Both genotypes</option><option>WT</option><option>DMD</option></select>
<select aria-label="Rat number"><option value="">All rats</option><option>S1</option><option>S2</option><option>S3</option></select>
<select aria-label="Compartment"><option value="">SS and IMF</option><option>SS</option><option>IMF</option></select>
<label><input type="checkbox"> Zero counted</label><button>Reset</button><output aria-live="polite">498 fields</output></nav>
<section aria-label="Field overlays">FIELD_CARDS</section></main>
<script>
const filters=[...document.querySelectorAll('select')], cards=document.querySelectorAll('article');
const [field,zero]=document.querySelectorAll('input');
function update(){
  const q=field.value.trim().replace(/^#/,'');
  let count=0;
  for(const card of cards){
    const d=card.dataset;
    card.hidden=(q!==''&&Number(q)!==Number(d.id))||(zero.checked&&d.kept!=='0')
      ||filters.some(f=>!d.name.includes(f.value));
    if(!card.hidden) count++;
  }
  document.querySelector('output').textContent=count+' of '+cards.length+' fields';
}
document.querySelector('nav').oninput=update;
document.querySelector('button').onclick=()=>{field.value='';zero.checked=false;filters.forEach(f=>f.value='');update()};
update();
</script></body></html>"""
