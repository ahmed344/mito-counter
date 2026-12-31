# DMD visualizations

Open `data/DMD_1X/results/visualizations/cohort/index.html` in a browser to inspect
the current analysis. Keep the results tree together for offline downloads and
links to related viewers. In the Dev Container, `python -B -m dmd_1x report`
rebuilds the current cohort, component review and filtered parent report.

Use these optional **host** commands to serve the reports on loopback. Each
launcher mounts only the assets for its viewer, read-only. Start the related
viewers when following HTTP links between reports.

| Report | Host command | Address |
|---|---|---|
| Current cohort | `bash dmd_1x/visualizations/serve.sh` | [8772](http://127.0.0.1:8772/) |
| Component decisions | `bash dmd_1x/visualizations/serve.sh --components` | [8771](http://127.0.0.1:8771/#321/2) |
| Filtered parents | `bash dmd_1x/visualizations/serve.sh --filtered` | [8769](http://127.0.0.1:8769/) |
| Earlier split comparison | `bash dmd_1x/visualizations/serve.sh --split` | [8770](http://127.0.0.1:8770/) |
| False-positive screen | `bash dmd_1x/visualizations/serve.sh --triage` | [8768](http://127.0.0.1:8768/) |
| Original cohort | `bash dmd_1x/visualizations/serve.sh --cohort 4-2` | [8767](http://127.0.0.1:8767/) |
| Blinded pilot | `bash dmd_1x/visualizations/serve.sh --pilot` | [8766](http://127.0.0.1:8766/) |

Stop a viewer with `docker stop mito-repeat-review-8772`, substituting its port.
Restart after regenerating files so that the server reads the new versions.
Use the same browser and address to resume. Browser storage for offline files
and localhost is separate. Export any saved decisions before rebuilding a report.

## Reading the cohort report

- **Paired results** lets you select a metric and switch between pooled, SS and IMF. The two spatial integrals also show interactive curves for each rat at radii from 0.1 to 2.0 µm.
- **Review fibre masks** opens 14 contact sheets. Click any tile for a full-resolution view. Orange marks excluded background on these sheets. The displayed fraction excluded precedes overlap removal.
- **Fields** includes all images and lets you filter to possible missed profiles. The selected field opens with its numeric labels and ownership layers.
- **Methods & files** gives access to all measurement tables. The scale support breakdown refers to the primary view. In both profile tables, `scale_votes` lists the supporting factors separated by a vertical bar, `n_scales` counts them and `outline_scale` identifies the retained outline. A disconnected-mask audit links directly to individual profiles. The 99% threshold filters the inspection list only. It never restores an excluded detection.

## Blinded pilot

1. In **Blind review**, judge only the bracketed region. Hold Space to see the image without overlays. Choose Both, A only, B only, Neither or Unsure (1–5). Use **Flag issue** to identify specific false positives or other problems. Enter advances to the next unreviewed comparison.
2. Use **Export JSON** to back up decisions. **Import** restores an export for the same run. Decisions stay in that browser unless exported. No verdict automatically deletes a detection.
3. **Compare methods** reveals the scales. Opening this view is timestamped. First judgements remain distinguishable from later edits. The report hides the acquisition identities in both modes. Blinding is a viewing convention, and the local scripts contain the scale assignments.
4. Select an addition count to inspect that group across fields. Use **Check fibre masks** and the area overlay controls to inspect retained fibre, nearest-centre coverage and SS–IMF overlap. Hold Space for the unmarked image.

## Manuscript figures

Use the [article commands](../article/README.md#render-the-figures) to rebuild
[Figures 1–4](../article/figures/main.py) and the [supplementary forest plots](../article/figures/supplement/__main__.py).
The black dots and intervals use fitted group values from `Violin_estimates.csv`.
The brackets use contrasts from `Supplementary_values.csv`.

The scripts under [manuscript/](manuscript/) build earlier M1 figures. The
cohort viewer displays the measurement tables used when it was built. For the
revised widths, use the [corrected measurements](../article/feret/README.md).
