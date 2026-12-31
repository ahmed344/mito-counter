# Main article figures

Run the following commands at the repository root in the project Dev Container
with the [article dependencies](../requirements.txt). Choose a new output
directory each time. Verification uses Python assertions, so leave optimisation off.

## Quantitative panels only

This mode produces all 14 superviolin panels on three chart pages without
micrographs. It uses `Violin_estimates.csv` and `Supplementary_values.csv` from
the [article analysis](../), plus the corrected `measurements_cleaned.csv` and
`fields.csv` tables. Use `--tables` and `--measurements` to point to other
directories containing these same files.

```bash
bundle=data/DMD_1X/results/exact_feret
python -B -m dmd_1x.article.figures.main \
    --tables "$bundle/paper" --measurements "$bundle/measurements" \
    --panels-only --output outputs/article-panels
```

## Illustrated pages

```bash
python -B -m dmd_1x.article.figures.main \
    --study data/DMD_1X --tables "$bundle/paper" --measurements "$bundle/measurements" \
    --artwork DMD_manuscript_and_figures.zip --output outputs/article-main
```

Figures 2–4 can be generated without `--artwork`. To include Figure 1, supply
the study ZIP, its extracted `Main` folder, `Figure_1.svg`, `Main_figures.pdf`
or the original `Figure_1_corrected.pdf`. The builder reads only the composite
image of the early workflow on the left of Figure 1. It redraws the text,
quantitative workflow and scale bars, and generates the other 28 images from
native micrographs and reviewed masks.

Illustrated pages also require the following study files.

- `measurements.csv` and `tissue_qc.csv` in the corrected measurement directory.
- `Processed/filtered/<id>/native.tif` and `input.json` under the study root.
- `Processed/fields/<id>/labels_4-2.tif` and `input.json` under the study root,
  plus the `tissue.png` masks for the two density examples.

## Outputs and checks

Each run writes a combined PDF, individual PDFs in `Figures/` and SVGs in
`Editable/`. The `Sources/` directory records the observations, rat summaries,
fitted estimates, bracket labels, crop coordinates and verification results.
The checks cover the 56 S1/S2 bracket labels, 168 rat diamonds and 56 fitted
medians with their intervals. Illustrated runs also check the embedded image
pixels against the source crops and recompute example geometry, including the
minimum Feret widths. The separate article analysis checks the estimates
against the model draws. Figure legends remain in the manuscript package.
