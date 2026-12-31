"""Rebuild Figures 1–4 and verify the plotted values against the article tables."""

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd
import pypdf

from dmd_1x.visualizations.manuscript.vector import MM, Page, W

from . import charts
from .checks import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("data/DMD_1X"))
    parser.add_argument(
        "--measurements", type=Path, help="Directory containing corrected measurement tables"
    )
    parser.add_argument("--tables", type=Path, help="Directory containing the two article CSVs")
    parser.add_argument("--output", type=Path, required=True, help="A new directory")
    parser.add_argument(
        "--artwork",
        type=Path,
        help="Figure 1 workflow source (PDF, SVG, article ZIP or Main folder)",
    )
    parser.add_argument(
        "--panels-only",
        action="store_true",
        help="Render all 14 quantitative panels without illustrations or TEM images",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires Python assertions. Remove -O.")
    if args.panels_only and args.artwork:
        parser.error("--artwork and --panels-only cannot be combined")
    bundle = args.study / "results" / "exact_feret"
    measurements = args.measurements or bundle / "measurements"
    tables = args.tables or bundle / "paper"
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("Figures", "Editable", "Sources"):
        (output / folder).mkdir()
    cv2.setNumThreads(1)
    raw, obs = charts.read_raw(measurements)
    grouped = raw.groupby(charts.CELL)
    animals = obs.set_index(charts.RAT).sort_index()
    cells = charts.read_estimates(tables)
    labels = charts.Labels(tables)
    if not args.panels_only:
        from .examples import draw_examples
        from .micrographs import Photos, montage, workflow

        photos = Photos(args.study, measurements)
    numbers = [1, 2, 3, 4] if args.artwork else [2, 3, 4]
    summary = []
    crops = []
    writer = pypdf.PdfWriter()
    for n in numbers:
        title = charts.TITLES[n]
        if args.panels_only and n == 2:
            title = "Mitochondrial width"
        p = Page(n, output, title, basename=f"Figure_{n}")
        if n == 1:
            checksum = workflow(p, photos, args.artwork)
            crops.append({"figure": 1, "metric": "workflow", "crop_sha256": checksum})
        else:
            if args.panels_only:
                charts.plot_without_examples(p, grouped, animals, cells, summary, labels)
            else:
                panels = charts.quant_panels(n, output, grouped, animals, cells, summary, labels)
                if n == 2:
                    p.h = 155 * MM
                    p.canvas.setPageSize((W, p.h))
                    p.xml[1] = (
                        p.xml[1].replace("185mm", "155mm").replace(f"{185 * MM:.5f}", f"{p.h:.5f}")
                    )
                    montage(p, photos)
                draw_examples(p, args.study, measurements, crops)
                charts.compose(p, panels)
        p.save()
        page = pypdf.PdfReader(p.pdf).pages[0]
        writer.add_page(page)
        writer.add_outline_item(f"Figure {n}. {title}", len(writer.pages) - 1)
    if not args.panels_only:
        crops.extend(dict(figure=int(r["panel"][0]), **r) for r in photos.records)
    source = output / "Sources"
    (source / "Examples.json").write_text(
        json.dumps(crops, default=lambda v: v.item(), ensure_ascii=False, indent=2) + "\n"
    )
    printed = pd.DataFrame(labels.printed)
    printed.to_csv(source / "Bracket_labels.csv", index=False)
    plotted = pd.DataFrame(summary, columns=["panel", *charts.RAT, "value", "lo", "hi"])
    plotted.to_csv(source / "Plotted_summaries.csv", index=False)
    raw.merge(plotted[["panel", *charts.RAT]], on=charts.RAT, validate="m:1").to_csv(
        source / "Plotted_observations.csv", index=False
    )
    combined = output / (
        "Quantitative_panels.pdf"
        if args.panels_only
        else "Main_figures.pdf"
        if args.artwork
        else "Figures_2-4.pdf"
    )
    writer.add_metadata(
        {"/Title": "Mitochondrial profiles in DMD and wild-type rat muscles", "/Author": "DMD 1×"}
    )
    writer.write(combined)
    writer.close()
    verify(combined, numbers, crops, printed, plotted, args.panels_only)
    print(combined)


if __name__ == "__main__":
    main()
