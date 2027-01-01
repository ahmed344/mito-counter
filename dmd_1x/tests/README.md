# DMD tests and comparisons

Run from the repository root in the project Dev Container.

```bash
python -B -m unittest discover -s dmd_1x/tests -t . -v
```

The suite uses synthetic fields and the local acquisition inventory. Browser tests
use Playwright and Chromium when available. Set `DMD_COHORT_BROWSER_TEST=1` to
include browser checks of the cohort charts and downloads.

## Verify the article counts

With the original `RAW/` tree, reviewed masks in `Processed/fields/` and
`results/exact_feret/measurements/`, run the optional integration test.

```bash
DMD_1X_COUNT_STUDY="$PWD/data/DMD_1X" python -B -m unittest dmd_1x.tests.test_prepare.ArticleCountTest
```

The test [regenerates both TSVs](../pipeline/README.md#prepare-the-counting-inputs)
from DM3s in a temporary directory, verifies their checksums and recounts the
saved masks. It checks 354 registered regions, 16,308 profiles before exclusions,
11,033 primary profiles and byte equality of the seven measurement tables.
It does not run segmentation or write to the study directory.

## Optional scale comparison

The [main run](../README.md) already has a selected protocol. These commands
reproduce the earlier comparisons.

```bash
python -B -m dmd_1x.tests.comparisons pilot
python -B -m dmd_1x.tests.comparisons review
```

- **pilot** checks the acquisition inventory, runs each required scale once, writes all masks, measurements and fibre estimates, then builds the pilot report. It reuses cached labels with the same study protocol. The shared model, conversion code, input inventory and registration hashes are recorded in `protocol.json`. Use a separate run directory for changed models, preprocessing or experimental protocols.
- **review** only rebuilds the report and comparison tables from existing pilot results. Export judgements before rebuilding. A changed review ID intentionally prevents applying old decisions to a different queue or set of outlines.

For the first pilot, set `DMD_1X_INPUTS` to the directory containing `inventory.tsv`
and `overlaps.tsv` if they are outside `data/DMD_1X/results/inputs/`. Once the
pilot saves the input snapshot, it takes precedence over `DMD_1X_INPUTS`.
The pilot also saves the protocol and review key there. Preserve the frozen inputs
when experimenting with a new acquisition.

### Interpreting the pilot

The pilot uses the original 48 fields, two per rat, muscle and compartment. `PILOT_IDS` in [dataset.py](../pipeline/dataset.py) preserves their order for the blinded review. The methods compared are `4`, `4-1`, `4-2`, `4-8` and `4-1-2-8`. Standalone 1×, 2× and 8× label maps are intermediate inputs.

- Fusion uses the shared study rule with one vote sufficient. Cross-scale links use IoU ≥ 0.40 or containment ≥ 0.75. The representative coverage threshold is 0.70. Each output label retains contributing IDs, scales and the chosen source. The raw comparison deliberately includes low-support and border profiles.
- For change detection, connect baseline and candidate masks at IoU ≥ 0.10 or containment ≥ 0.50. An isolated profile is added or lost. One-to-many, many-to-one and many-to-many components indicate splits, merges and complex changes. One-to-one IoU ≥ 0.80 counts as agreement. Consequently, added profiles and net count change can differ.
- In the 96-pair queue, each candidate has 24 comparisons. Half the queue samples additions, one quarter samples agreements and one quarter samples other changes. The first target has enough image context to orient the reviewer. Baseline side is randomised. The enriched sample cannot estimate population precision or recall.
- The interactive previews use native-size grayscale JPEGs and simplified contours. Measurements use the integer TIFF masks. Under `results/tests/processed/baseline/<field ID>/`, native and corrected TIFFs are 8-bit derivatives. The original DM3 retains its original intensity values. Each scale and configuration has a label TIFF and CSV. Lineage files identify source masks.
- Under `results/tests/segmentation_benchmark/`, the summary, comparisons, events and added support tables describe the scale comparisons. Keep the field and review keys, pilot manifest and source inventory separate from blinded review.

To run another selected configuration, use
`python -B -m dmd_1x.tests.comparisons full --config 4-8`, substituting the desired
configuration. Selecting `4-2` here recalculates the filtered intermediate stage only.
To check the original unfiltered cohort, use
`python -B -m dmd_1x.pipeline.validate_full --baseline`.

For the first full run, 48 fields used cached pilot corrections, 37 new fields used the original OpenCV path, and the optional GPU preprocessor staged a further 413 fields. The latter runs the same full-resolution separable Gaussian with the study kernel, reflection and float32 accumulation order, followed by the same normalisation. The corrected image was identical pixel by pixel on all 48 original references and five additional fields independently recomputed on CPU. The default CLI retains the CPU correction for uncached fields. After the pilot, `python -B -m dmd_1x.tests.comparisons.prefill --start 43` can optionally prepare missing inputs from field 43 onwards using this project's Triton and CUDA environment. It checks all pilot references before writing and only publishes complete, previously absent field directories.

## Verify the early filter

Run `python -B -m dmd_1x.tests.comparisons.verify_early` to compare all 1,494 mask
and measurement pairs with the original segmentation. The audit checks every pixel,
retained label, area and source lineage and writes `results/tests/checks/filtered/pixel_checks.json`.
If the frozen decision file needs reconstruction, `python -B -m dmd_1x.pipeline.expanded_review`
uses the original screen and segmentation and refuses to replace a different review.

## Earlier disconnected-mask comparisons

The [component review](http://127.0.0.1:8770/#1/19) compares two optional analyses with
the filtered baseline before the >20% rule. Start it on the host with `bash dmd_1x/visualizations/serve.sh --split`
or open `results/visualizations/comparisons/split/4-2/index.html` under the SSD study directory.
The full-field links use the filtered report on port 8769.

The existing count and shape checks exclude an entire ID when it contains two or more
8-connected regions, even if the second region is only a few pixels. Diagonal contact
counts as connected. The single-scale decoder assigns pixels to predicted centres.
Distinct islands can share a centre. Fusion can also cut a connected outline when
another label overwrites pixels. The foreground area measurement includes both kinds.

In the study acquisition, 4,634 labels are disconnected. Of the 3,216 excluded solely
for this reason, 2,949 already have islands in the selected single-scale mask and
267 first become disconnected during fusion. The viewer highlights the largest
piece in green and the others in orange. Choose an ID to zoom in, or press O to
hide outlines. Compare [a 24-pixel island](http://127.0.0.1:8770/#1/19),
[two large pieces](http://127.0.0.1:8770/#321/2) and
[a piece surrounded by another label](http://127.0.0.1:8770/#289/1).

Run the following in the project Dev Container **after** the filtered analysis.
These commands reuse the filtered TIFFs and the approved 293 removals. Each
comparison recalculates eligibility, shape, ownership and spatial measurements.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m dmd_1x.tests.comparisons.split_masks
python -B -m dmd_1x.tests.comparisons.split_masks --conservative
python -B -m dmd_1x.visualizations.split_review --comparison
```

| Cohort | Masks | Tables | Primary profiles |
|---|---|---|---:|
| Unfiltered | `results/tests/processed/baseline` | `results/tests/measurements/4-2` | 7,953 |
| Filtered parent | `Processed/filtered` | `results/intermediate/filtered` | 7,660 |
| Split all disconnected IDs | `results/tests/processed/split` | `results/tests/measurements/4-2-split` | 13,166 |
| Split selected IDs only | `results/tests/processed/main` | `results/tests/measurements/4-2-main` | 8,831 |
| Current component rule | `Processed/fields` | `results/measurements` | 11,033 |

The conservative comparison requires disconnection as the only original exclusion,
zero pixels lost during fusion, at least 99% of the mask in one piece and only that
piece passing the usual primary checks. The 99% cutoff is exploratory. Other
disconnected IDs remain excluded. Both comparisons preserve every filtered
foreground pixel. The largest piece keeps the original ID. Other pieces use new
IDs above all saved and rejected IDs in the field. The per-field lineage records
the original parent and the area rank. Scale votes apply to the original parent.
The viewer exports `components.csv` with the full split decisions, including
contact with another original label and complete enclosure by one such label
along the one-pixel rim. These flags help prioritise review.

Neither comparison changes the default analysis. Newly eligible pieces were outside
the original muscle false-positive screen. They require visual validation before use
as separate mitochondrial profiles.

## Exploratory muscle false-positive screen

See [methods and interpretation](../visualizations/triage_methods.md). Opening the repository's `dmd_1x/visualizations/triage.html` file forwards to the [local review](http://127.0.0.1:8768/). Start it with `bash dmd_1x/visualizations/serve.sh --triage` on the host if needed. For offline use, open `DMD_1X/results/visualizations/comparisons/triage/4-2/index.html` in the SSD data directory with its sibling files in place. The full-field links use the original cohort viewer at port 8767 or its sibling directory offline. Export browser decisions before rebuilding.

The following commands run as vscode from the project root in the Dev Container after the original 4-2 analysis. No new segmentation is required.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m dmd_1x.tests.comparisons.triage_crops
python -B -m dmd_1x.tests.comparisons.triage_features
python -B -m dmd_1x.tests.comparisons.triage_lines
python -B -m dmd_1x.tests.comparisons.triage
python -B -m dmd_1x.tests.comparisons.triage_followup
python -B -m dmd_1x.tests.comparisons.triage_residual
python -B -m dmd_1x.tests.comparisons.triage_screen
python -B -m dmd_1x.tests.comparisons.triage_screen --expanded
python -B -m dmd_1x.visualizations.triage_report
```

Run both screen commands before rebuilding the viewer. Under
`results/tests/false_positive_screen/4-2/`, the screen writes `screen_scores.csv`
and the viewer records its inputs in `screen_run.json`. Keep the original
`screen.csv` and `review_run.json` for reconstruction of the frozen decisions.

Blinded sheets are in `results/visualizations/comparisons/triage/4-2/sheets/`. Coded keys and features live under `results/tests/false_positive_screen/4-2/`. The two independent output directories are `conservative/` and `expanded/`. The `triage*_a.txt` and `triage*_b.txt` files contain provisional AI readings in row-major order by sheet. They apply only to this acquisition. The run verifies hashes of the source tables, field inputs, crop manifest and ordered sample keys. If any change, inspect the discrepancy and obtain new readings for changed material before reusing a decision. A separate review version protects browser exports.
