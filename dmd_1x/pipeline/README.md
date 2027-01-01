# DMD 1× pipeline

The 498 fields come from three WT and three DMD rats. Use the corrected SS
and IMF folders. Matching TA and EOM numbers within genotype identify a pair
for statistical analysis. Each muscle is registered separately.

## Prepare the counting inputs

Run from the repository root in the project Dev Container. The command needs
only the raw DM3 files. Preserve the folder names, for example
`RAW/TA WT/S1/SS/ME DATA/<image>.dm3`. Use a new output directory. To
verify an existing study without writing to it, run

```bash
work=$(mktemp -d)
python -B -m dmd_1x prepare --raw data/DMD_1X/RAW --out "$work/inputs" --verify
```

For a fresh study, omit `--out` to create `data/DMD_1X/results/inputs/`.
The command refuses an existing destination. It uses four CPU workers by
default (`--workers`) and about 2 GiB of temporary disk space. It publishes
both files together after processing and removes the temporary frames.

- [inventory.py](inventory.py) orders the fields by acquisition time and
  saves `inventory.tsv` with 14 columns covering field identity, relative path,
  sample, compartment, calibration, microscope position and image checksums.
- [registration.py](registration.py) partitions fields by muscle, genotype
  and sample number **before** checking distances or matching images.
  SS and IMF fields in one sample can share tissue. For fields within 16 µm,
  it matches RootSIFT features, fits an affine transform and checks local
  patch correlations. Only accepted registrations go into `overlaps.tsv`.
  [coverage.py](coverage.py) uses these transforms to assign shared area and
  profiles once.

`--verify` checks the complete tables against the article checksums and
checks the 498 fields and 168 registrations against the RAW tree. The
reference run used RosettaSciIO 0.12.0 and OpenCV 4.13.0. The inventory
contains the counting columns from the original export. The readers also
recognise the unchanged full export by its checksum.

For segmentation, place the separately supplied `protocol.json`,
`review_key.json` and `expanded_4-2.json` beside the two tables.
See [regeneration from raw images](../article/feret/README.md#optional-regeneration-from-raw-images)
for the code and weights used in the original run.

## Profile width

Use the minimum Feret diameter in [minimum_feret.py](../../minimum_feret.py).
Project the convex hull of each profile’s boundary pixel centres onto the
normal of each hull edge. Take the smallest projection range and apply the
field pixel size without rounding the pixel measurement. The cohort reader
recomputes this value even when an older field CSV is present.

The original 4-2 run used the short side of a minimum-area rectangle.
The [article remeasurement command](../article/feret/README.md) recalculates
width from the original masks, preserves the other measurements and verifies
the corrected tables against the optional `results/exact_feret/` reference.
Use the [article models](../article/README.md) for the seven reported outcomes.
The standard pipeline writes to `results/measurements/`.

Keep the original segmentation protocol intact. It records the checksum of the
inference code used for the study. A changed checksum stops segmentation even
with `--from-reviewed-cache`. Use a separate study copy for a new run with its
own matching protocol and review inputs.

## Inputs and execution

Start with the [main commands and directory map](../README.md). Run from
`/workspaces/mito-counter` as `vscode` in the project Dev Container. The standard
run checks the MitoNet weights, study settings, CUDA environment and source code
against the recorded protocol before using the segmentation cache.

- `data/DMD_1X/RAW/` contains the corrected 498-field DM3 acquisition. The workflow never writes there.
- `data/DMD_1X/results/inputs/` contains `inventory.tsv`, `overlaps.tsv`, `protocol.json`,
  `review_key.json` and `expanded_4-2.json`. Keep them together. The standard run
  does not need the pilot images or earlier comparison tables.
- `models/MitoNet_v1.pth` and [mitonet_study.yaml](../mitonet_study.yaml) supply
  the weights and settings. The protocol binds the shared inference, DM3 conversion
  and background correction code to the acquisition.

[workflow.py](workflow.py) coordinates [segmentation](segment.py), [fusion](fusion.py),
[early filtering](early_filter.py), [component cleanup](cleanup.py),
[measurements](analysis.py) and [validation](validate_full.py). Each stage uses the
paths defined in [dataset.py](dataset.py). Reports are rendered after measurement.

## Early removal of muscle false positives

The expanded decision set covers 293 likely false positives in 168 fields. The decision file `results/inputs/expanded_4-2.json` binds these AI crop readings to the December inventory, protocol, pixel masks and source identities. A change to a reviewed outline stops processing for that field before any instance output. This decision set has no independent expert validation. Changed segmentation and other acquisitions need their own review.

For each image, the two predicted masks stay in memory until fusion establishes correspondence. The filter erases each rejected fused object and every contributing source label at both scales. All other pixels and IDs remain unchanged, so gaps in IDs are expected. Only then does the workflow write instance masks, compute per-image measurements and save lineage. The cohort analysis reads the cleaned files directly and recalculates ownership support, area fraction and spatial measurements. Each field's `screened.json` records the review and file hashes for safe reuse.

The standard run uses GPU inference for missing filtered masks. To reconstruct them
from the verified unfiltered scale masks in `results/tests/processed/baseline/`, use
`python -B -m dmd_1x run --from-reviewed-cache`. This optional route checks the
original field hashes in `results/tests/false_positive_screen/4-2/`. For a read-only
check of the filtered tables, run `python -B -m dmd_1x.pipeline.validate_full --filtered`.

## Component cleanup

The largest 8-connected piece keeps its ID. For every other piece, use the whole
filtered fused ID as the denominator, including all fragments. A piece receives
its own ID only if all of these conditions hold.

- Five times its pixel count exceeds the original label area. Exactly 20% fails.
- Solidity (area divided by convex hull area) is at least 0.95.
- Circularity (4π × area divided by squared perimeter) is at least 0.55.
- A single other label does not completely surround the piece on the one-pixel,
  8-neighbour rim. A piece touching the frame cannot be classified as fully enclosed.

The two shape measurements use unrounded native-resolution values. Discarded
pixels become background before writing the new mask and computing its metrics.
Recheck the main and retained extra pieces for size, border contact, fibre location
and ownership. A retained piece can contribute area without meeting the counting
criteria. Recalculate foreground, owner support and all spatial measurements.

The study acquisition retained 123 of 11,488 extras. The primary count includes
7,660 previously eligible profiles, 3,314 newly eligible main pieces and 59
eligible extras. The expanded screen did not assess the new profiles. The review
flags 17 newly eligible main pieces surrounded by a different label. The enclosure
rule applies only to extra pieces. Scale votes describe the original parent.

## Fibre area

Use all visible muscle within the sarcolemma, including nuclei, vacuoles and intracellular abnormalities. The automatic estimate uses bright, low-texture external margins on the original intensity plane. Check all boundaries, including dark extracellular material, border-touching vacuoles and possible preparation artefacts. QC flags prioritize inspection. A field without a flag can still have an incorrect estimated boundary.

For an adjudicated correction, place one `reviewed_tissue.png`, `.tif` or `.tiff` and a `reviewed_tissue.json` in the corresponding `Processed/filtered/<id>/` directory for the main run or `results/tests/processed/baseline/<id>/` for a pilot. Supply the entire native 4096 × 4096 single-channel binary mask with 0 for excluded pixels and 1 or 255 for retained fibre. An entirely zero mask excludes the whole field. The JSON must include all of these fields.

```json
{
  "reviewed": true,
  "dm3_sha256": "<the sha256 from input.json>",
  "mask_sha256": "<SHA-256 of the reviewed image file>",
  "reviewer": "<reviewer>",
  "reason": "<specific correction>"
}
```

The next segmentation run validates these inputs and writes the applied mask to `tissue.png`. The automatic QC and correction provenance remain in `tissue.json`. Editing the generated mask directly will not persist across reruns.

Use `run` after changing a fibre correction. The `clean` command starts from the already applied fibre masks.

## Measurement definitions

- `measurements.csv` contains all detections saved after early filtering and component cleanup, including profiles that fail later eligibility checks. The `raw_count` and `raw_profiles` fields refer to these saved detections. The cleaned table has a **view** column. Select one of primary, sensitivity or pooled before aggregation. Each view is a separate analysis.
- Register connected fields using the 168 accepted pair transforms. Each centroid goes to the closest centre among all fields covering that location. Exact ties favour the lower field ID. A farther detection is excluded even when there is no corresponding owner detection. Zero projected overlap with owner foreground flags a possible owner miss.
- Use intact masks for shape. Exclude native border contact, major axis ≤ 30 px, minor axis ≤ 5 px, disconnected profiles and centroids outside tissue. Density uses eligible counts per unique µm². Area fraction uses the owner's mitochondrial pixels within that tissue, including partial profiles.
- The primary view uses the nearest acquisition's corrected compartment. Sensitivity removes every SS–IMF shared region from both counts and tissue area, including triple coverage. The pooled view counts each region once. No tissue means an unavailable density or fraction.
- Recompute nearest-neighbour distances, clipped Voronoi areas, Ripley's L and annular pair correlation within connected tissue. Censor neighbours beyond the observed boundary. Curves use 0.1–2.0 µm. Summaries combine counts and areas by rat, muscle and compartment before division.
- Compare EOM minus TA within rat and DMD minus WT on those differences. The 95% Student and Welch intervals are exploratory with three animals per genotype. No adjustment for multiple outcomes is applied.

Registered components run independently, with up to 10 workers by default. Set `DMD_COMPONENT_WORKERS=1` for serial processing. When Numba is present the compiled raster operation uses the same pixel-centre coverage rule as the NumPy reference. If a component contains just one compartment, all three views have the same valid window and points, and reuse the same spatial measurements.
