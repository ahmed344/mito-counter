# Remeasure minimum Feret diameter

Use this route to regenerate the corrected measurement tables from the original
reviewed masks. It runs on CPU and requires no raw micrographs or model weights.
If the corrected tables are already available, proceed to the [article models](../README.md).

## Inputs

Run from the repository root in the project Dev Container as `vscode`. The
`--study` directory must contain these files from the same **pre-correction** run.

- `Processed/fields/0001/` through `0498/`, each with `input.json`,
  `labels_4-2.tif` and `metrics_4-2.csv`
- `results/inputs/` with `inventory.tsv`, `overlaps.tsv`, `protocol.json` and
  `expanded_4-2.json`
- The complete original `results/measurements/` directory, including
  `validation.json` and `diagnostics.json`

The two TSVs can be [regenerated from the DM3 files](../../pipeline/README.md#prepare-the-counting-inputs).
The readers also accept the unmodified original inventory export.

## Run and verify

Choose a new destination outside the study. The command refuses an existing
directory. Adjust `--workers` to fit available memory.

```bash
study="$PWD/data/DMD_1X"
work=$(mktemp -d)
python -Bu -m dmd_1x.article.feret.measure \
  --study "$study" --out "$work/corrected" --workers 6 \
  --reference "$study/results/exact_feret"
```

Omit `--reference` when the separately distributed correction is unavailable.
With it, the command compares all 515 generated files byte for byte. The tested
environment uses Python 3.11, OpenCV 4.13.0, NumPy 2.3.4, pandas 3.0.1,
SciPy 1.17.1 and tifffile 2026.3.3. For small tests without study data, run
`python -B -m unittest dmd_1x.article.feret.test_measure`.

The program first reproduces the original rounded rectangle widths. It then
computes the [minimum caliper diameter](../../../minimum_feret.py) from pixel
centres and checks each result independently with SciPy Qhull. The calibration
converts unrounded pixels to micrometres. The code checks the exclusions,
shared-tissue assignments and non-width values against the original tables.

- Use `$work/corrected/measurements/` as the article model input. The primary
  view contains 11,033 profiles in 497 fields. Density includes all 498 fields.
  The exploratory `paired.csv` and `contrasts.csv` use EOM − TA. The article
  models report TA − EOM.
- `comparison/` contains the mask checksums, old and new widths for all
  16,308 profiles, eligible primary profiles and descriptive summaries.
- `per_field/` contains a corrected copy of each field's measurement CSV.

## Optional regeneration from raw images

If the original labels are missing, use the historical segmentation code in
a separate directory. Commit `d5bfa6accd39a779a068d53783f4ef22466254e8`
matches the three code checksums in the frozen protocol. The GPU, software,
weights, study settings and inputs also have to match. Keep the original
`protocol.json` unchanged, including when using the reviewed cache.

From the current checkout, choose a new workspace on a volume with enough
space for a second study. Use the historical inference and width calculations
with the current input readers so that the regenerated inventory works with
the original review. This example copies the weights, raw images and three
frozen JSON files, then generates and verifies the two counting tables.

```bash
legacy=$(mktemp -d)
git archive d5bfa6accd39a779a068d53783f4ef22466254e8 | tar -x -C "$legacy"
cp dmd_1x/pipeline/{dataset,expanded_review,segment,validate_full}.py "$legacy/dmd_1x/pipeline/"
mkdir -p "$legacy/models" "$legacy/data/DMD_1X/results"
cp models/MitoNet_v1.pth "$legacy/models/"
cp -a data/DMD_1X/RAW "$legacy/data/DMD_1X/"
inputs="$legacy/data/DMD_1X/results/inputs"
python -B -m dmd_1x prepare --raw "$legacy/data/DMD_1X/RAW" --out "$inputs" --verify
cp data/DMD_1X/results/inputs/{protocol,review_key,expanded_4-2}.json "$inputs/"
(cd "$legacy" && python -Bu -m dmd_1x run --no-reports)
```

Restore any study-specific fibre-mask corrections before segmentation, following
the [pipeline instructions](../../pipeline/README.md#fibre-area). A protocol
mismatch stops the run. Resolve it by restoring the matching environment or
obtaining the original saved masks. After a successful run, use the current
checkout's remeasurement command above with `--study "$legacy/data/DMD_1X"`
and point `--reference` at the original correction if available.
