"""Export DMD fibre-mask contact sheets for the 4× + 2× pipeline.

Run inside the project container with python -m dmd_1x.visualizations.margin_sheet.
Only processed native images and existing fibre masks supply pixels.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile

from dmd_1x.pipeline.dataset import SIZE, VIEW, inventory
from dmd_1x.pipeline.early_filter import ACTIVE, CONFIG

DESTINATION = VIEW / "cohort" / "qc"
COLS, PAGE = 6, 36
SIDE, WIDTH, HEIGHT = 320, 332, 396
FLAGS = {
    "ambiguous_border": "Unclear edge",
    "large_pale_interior": "Pale interior",
    "check_boundary": "Check rim",
    "large_exclusion": "Large cut",
    "low_texture": "Low texture",
}


def _tile(row, processed):
    fid = int(row["id"])
    folder = processed / f"{fid:04d}"
    source = json.loads((folder / "input.json").read_text())
    if source["sha256"] != row["sha256"] or int(source["id"]) != fid:
        raise ValueError(f"Different source for field {fid}")
    qc = json.loads((folder / "tissue.json").read_text())
    native = tifffile.imread(folder / "native.tif")
    mask = cv.imread(str(folder / "tissue.png"), cv.IMREAD_UNCHANGED)
    if (
        native.shape != (SIZE, SIZE)
        or native.dtype != np.uint8
        or mask is None
        or mask.shape != native.shape
        or mask.dtype != np.uint8
        or np.any((mask != 0) & (mask != 255))
    ):
        raise ValueError(f"Inconsistent original or fibre mask for field {fid}")
    omitted = 1 - cv.countNonZero(mask) / mask.size
    if not np.isclose(omitted, qc["excluded_fraction"], rtol=0, atol=1e-8):
        raise ValueError(f"Mask and QC area differ for field {fid}")

    # Contrast stretching is display-only, after area-averaging the native plane.
    gray = cv.resize(native, (SIDE, SIDE), interpolation=cv.INTER_AREA)
    lo, hi = np.percentile(gray, [0.5, 99.5])
    if hi > lo:
        gray = np.clip((gray - lo) * (245 / (hi - lo)) + 5, 0, 255).astype(np.uint8)
    image = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    outside = cv.resize(mask, (SIDE, SIDE), interpolation=cv.INTER_AREA) < 128
    image[outside] = image[outside] * 0.53 + np.array([14, 131, 255]) * 0.47
    border = cv.morphologyEx(outside.astype(np.uint8), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    image[border != 0] = (220, 235, 0)
    tile = np.full((HEIGHT, WIDTH, 3), (246, 243, 238), dtype=np.uint8)
    tile[30 : 30 + SIDE, 6 : 6 + SIDE] = image
    flags = [FLAGS.get(k, k.replace("_", " ")) for k in qc["flags"]]
    label = (
        f"#{fid:03d}   {row['group'].replace('_', '  ')}   S{row['number']}   {row['compartment']}"
    )
    status = "Reviewed mask" if qc.get("reviewed") else "No flag"
    note = " / ".join(flags) or status
    ink = (57, 39, 20)
    if flags:
        tile[350:391, 6:-6] = (215, 239, 255)
    for text, y, size, colour in (
        (label, 22, 0.58, ink),
        (f"{100 * omitted:.2f}% excluded", 367, 0.46, ink),
        (note, 385, 0.46, (10, 64, 144) if flags else (89, 107, 12)),
    ):
        font = cv.FONT_HERSHEY_SIMPLEX
        width = cv.getTextSize(text, font, size, 1)[0][0]
        cv.putText(
            tile, text, (10, y), font, size * min(1, (SIDE - 10) / width), colour, 1, cv.LINE_AA
        )
    return tile, {
        "id": fid,
        "name": label,
        "flags": flags,
        "status": note,
        "pct": round(100 * omitted, 2),
    }


def build_sheets(fields, processed=ACTIVE, destination=DESTINATION, candidate=CONFIG):
    """Render consecutive acquisition pages and a filterable, offline index."""
    fields = sorted(fields, key=lambda row: int(row["id"]))
    if not fields or len({int(row["id"]) for row in fields}) != len(fields):
        raise ValueError("Expected distinct field IDs")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    data = []
    for start in range(0, len(fields), PAGE):
        group = fields[start : start + PAGE]
        nrows = (len(group) + COLS - 1) // COLS
        sheet = np.full((nrows * HEIGHT, COLS * WIDTH, 3), (246, 243, 238), np.uint8)
        name = f"sheet-{start // PAGE + 1:02d}.jpg"
        for j, field in enumerate(group):
            tile, item = _tile(field, Path(processed))
            y, x = divmod(j, COLS)
            sheet[y * HEIGHT : (y + 1) * HEIGHT, x * WIDTH : (x + 1) * WIDTH] = tile
            data.append(dict(**item, sheet=name, x=x, y=y, rows=nrows))
        if not cv.imwrite(str(destination / name), sheet, [cv.IMWRITE_JPEG_QUALITY, 93]):
            raise OSError(name)
        print(f"{name} · {len(data)}/{len(fields)} fields", flush=True)
    title = " + ".join(f"{int(scale)}×" for scale in candidate.split("-"))
    content = INDEX.replace("4× + 2×", title).replace(
        "FIELD_DATA", json.dumps(data).replace("<", "\\u003c")
    )
    index = destination / "index.html"
    index.write_text(content, encoding="utf-8")
    return index


INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fibre mask review · MitoCounter</title>
<style>
*{box-sizing:border-box}body{margin:0;font:14px/1.5 Inter,system-ui,sans-serif;background:#f3f6f8;color:#142739}
header{background:#102434;color:white}header a{color:#5ff4d1}a{color:#086c64;font-weight:650}
header div,main{max-width:1700px;margin:auto;padding:16px clamp(12px,3vw,54px)}
header div,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header b{font-size:19px;margin-right:auto}h1{margin:0;font-size:24px;letter-spacing:-.7px}p{margin:5px 0 15px}
nav{background:white;border:1px solid #d5dfe6;padding:10px;border-radius:10px;position:sticky;top:0;z-index:2}
input,select,button{accent-color:#086c64;font:inherit;border:1px solid #b8c8d2;padding:6px;border-radius:6px;
 color:inherit;background:white}button,select{cursor:pointer}button:disabled{opacity:.45}input[type=search]{width:106px}
#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,245px),1fr));gap:7px;margin:12px 0}
.tile{background-repeat:no-repeat;display:block;aspect-ratio:332/396;border-radius:6px;max-width:440px;width:100%}
.tile:hover,.tile:focus-visible{outline:3px solid #107c71}#count{margin-left:auto;color:#51687a}
em{font-style:normal;font-weight:700;color:#9a4907}strong{color:#086c64}small{color:#51687a}
@media(max-width:600px){nav{gap:6px;position:static}#count{margin-left:0}}
</style></head>
<body><header><div><b>MitoCounter · 4× + 2×</b><a href="../index.html">← Cohort results</a></div></header>
<main><h1>Whole-fibre mask review</h1>
<p><em>Orange</em> marks excluded background and <strong>cyan</strong> traces the estimated boundary.
Each percentage refers to the original frame before overlap removal. Select a thumbnail for the full field.</p>
<nav><button id="prev" aria-label="Previous page">←</button><select id="page" aria-label="Page"></select>
<button id="next" aria-label="Next page">→</button>
<input type="search" id="search" placeholder="Field ID" aria-label="Field ID" inputmode="numeric">
<label><input id="flags" type="checkbox"> Flagged only</label>
<select id="comp" aria-label="Compartment"><option value="">SS and IMF</option><option>SS</option><option>IMF</option></select>
<a id="sheet" href="#">Open full sheet ↗</a><span id="count" aria-live="polite"></span></nav>
<section id="grid" aria-label="Fields"></section>
<small>These previews use a 0.5–99.5% contrast stretch on the native 8-bit conversion.
Check the fibre boundary near pale vacuoles, nuclei and dark margins. A flag invites review.
Full sheets retain the acquisition order and include all fields on that sheet.</small></main>
<script>
const data=FIELD_DATA, $=id=>document.getElementById(id);
function draw(page=0){
  const q=$('search').value.trim().replace(/^#/,'');
  const matches=data.filter(f=>(!q||f.id===Number(q))&&(!switchFlag()||f.flags.length)
    &&f.name.endsWith($('comp').value));
  const total=Math.ceil(matches.length/36);
  page=Math.max(0,Math.min(page,total-1));
  const rows=matches.slice(page*36,page*36+36);
  $('page').replaceChildren(...Array.from({length:total},(_,i)=>new Option('Page '+(i+1)+' of '+total,i)));
  $('page').value=page;$('page').disabled=!total;$('prev').disabled=!page;$('next').disabled=page+1>=total;
  $('grid').replaceChildren();
  $('count').textContent=matches.length+' of '+data.length+' fields';
  $('sheet').hidden=!rows.length||rows.some(f=>f.sheet!==rows[0].sheet);
  if(rows.length)$('sheet').href=rows[0].sheet;else $('grid').textContent='No matching fields.';
  for(const f of rows){
    const a=document.createElement('a');a.className='tile';a.href='../fields/index.html#'+f.id;
    a.title=f.name+' · '+f.pct+'% excluded · '+f.status;a.setAttribute('aria-label',a.title);
    a.style.backgroundImage='url('+f.sheet+')';a.style.backgroundSize='600% '+f.rows*100+'%';
    a.style.backgroundPosition=f.x*20+'% '+(f.rows>1?f.y*100/(f.rows-1):0)+'%';
    $('grid').append(a);
  }
}
function switchFlag(){return $('flags').checked}
$('page').onchange=()=>draw(+$('page').value);
$('prev').onclick=()=>draw(+$('page').value-1);$('next').onclick=()=>draw(+$('page').value+1);
for(const id of ['search','comp','flags'])$(id).oninput=()=>draw();
draw();
</script></body></html>"""


if __name__ == "__main__":
    cv.setNumThreads(1)
    rows, _ = inventory()
    print(build_sheets(rows))
