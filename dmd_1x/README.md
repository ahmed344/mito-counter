# DMD 1× analysis

## Reproduce the DMD rat TEM study

*Ultrastructural characterisation of extraocular myofibre mitochondria reveals
distinct morphological and spatial remodelling in dystrophin-deficient rats*
— Giry, Abdelrahman et al.

The study covers **498 transmission electron micrographs** acquired at 4800×
and **11,033 eligible mitochondrial profiles**. Three wild-type (WT) and three
dystrophin-deficient (DMD) rats each contributed extraocular muscle (EOM) and
tibialis anterior (TA). The series includes 253 subsarcolemmal (SS) and
245 intermyofibrillar (IMF) fields.

### Choose a starting point

| Goal | What you need |
|---|---|
| [Check a panel or contrast](#read-the-figures-and-tables) | The two CSVs accompanying the article |
| [Replay the width analysis](#replay-the-width-analysis) | The separate `exact_feret/` package with the model inputs and saved draws. The replay runs on CPU without images |
| [Remeasure the profiles](#remeasure-the-profiles) | The package, original measurement tables, reviewed masks and study inputs |
| [Run the general pipeline](#general-dmd-workflow) | A working study directory with the acquisition, review files and model weights |

**Data and code availability.** This repository contains the measurement code,
tests and general analysis workflows. The study inputs, the `exact_feret/`
package and the final artwork are distributed separately. Contact the
corresponding authors for access to the materials you need. The repository
alone cannot refit all seven article models or rebuild the final figure pages.

### Read the figures and tables

Figure 1 shows segmentation and measurement. The quantitative series used
dedicated SS and IMF fields. MitoNet predictions at 4× and 2× downsampling
were combined at native resolution. Where fields share tissue, each profile
is counted once, in the covering field whose centre is closest. Each region
contributes once to the area. See the [measurement definitions](pipeline/README.md#measurement-definitions).

In each panel pair below, SS comes first and IMF second. The column names
refer to the corrected measurement tables in `exact_feret/measurements/`.

| Panels | Outcome | Source |
|---|---|---|
| 2I–J | Profile width (µm) | `feret_um`, the [minimum Feret diameter](../minimum_feret.py) |
| 3A–B | Normalised elongation | `1 - minor_um / major_um`. The stored `elongation` column is an axis ratio |
| 3C–D | Solidity | `solidity` |
| 3E–F | Circularity | `circularity` |
| 4A–B | Profile density (profiles/µm²) | Field `count` divided by `area_um2`, including the field with zero profiles |
| 4C–D | Nearest-neighbour distance (µm) | `nnd_um` for 8,180 profiles passing the boundary criterion |
| 4E–F | Voronoi cell area (µm²) | `voronoi_um2` |

Filter both `measurements_cleaned.csv` and `fields.csv` to `view == "primary"`.
Use `field_id` and `Id` together to identify a profile. The other views reuse
detections. Adding their rows would inflate the counts.

**Fitted values.** `Violin_estimates.csv` gives the 56 black dots and their
95% highest-density intervals (HDIs), four groups in each of 14 panels.
For example, filter `Panel` to `2I` to find the four SS width estimates.

**Differences.** `Supplementary_values.csv` gives the 133 contrasts plotted
in `Supplementary_forest_plots.pdf`, 19 per outcome. Use the `figure`,
`metric`, `contrast` and `stratum` columns to locate a result.

| Figure | Direction | Rows |
|---|---|---:|
| S1 | DMD − WT within muscle and compartment | 28 |
| S2 | TA − EOM within genotype and compartment | 28 |
| S3 | IMF − SS within genotype and muscle | 28 |
| S4 | Genotype × compartment in each muscle, then the difference between muscles | 21 |
| S5 | Genotype × muscle within compartment and muscle × compartment within genotype | 28 |

The 56 main brackets come from **S1 and S2**. From left to right, the two
lower brackets show DMD − WT in EOM and TA. The middle and top brackets
show TA − EOM in DMD and WT, respectively. To explore the mapping offline,
open `figures/superviolin-guide.html` in the study package.

For example, the lower left bracket in panel 2I corresponds to S1,
`Minimum_Feret_Diameter`, `genotype`, `EOM · SS`. The fitted difference is
**−0.060 µm** (95% HDI −0.084 to −0.035 µm). Read the contrast directly
from the table. Subtracting two plotted medians can give a different answer.
A star means the pointwise 95% HDI excludes zero. Otherwise † marks a
probability of direction of at least 90%, and `ns` marks a lower probability.

### How the article estimates were calculated

The rat is the biological replicate. Each outcome has a hierarchical Bayesian
model pairing both muscles and both compartments within rat. It includes
genotype, muscle, compartment and their interactions. The models account for
groups of fields sharing tissue and, for profile outcomes, variation among fields.

Width and nearest-neighbour distance use two-component gamma mixtures.
Normalised elongation, solidity and circularity use two-component logit-normal
mixtures, accounting for rounding in the latter two. Voronoi cell area uses a
lognormal distribution. Density uses negative binomial counts with log
examined area as an offset.

At each draw, the rat summary for a profile outcome is the lower weighted
median of fitted field medians, weighted by eligible profile counts. For
density it is the sum of expected counts divided by the total area examined.
Each rat contributes one third of its genotype summary. Differences are
computed within draws and describe the sampled rats. The intervals are
pointwise, without adjustment for multiple comparisons.

### Set up the study package

For either replay or remeasurement, mount the study at `data/DMD_1X/` and
extract the package so that `data/DMD_1X/results/exact_feret/model/replay.py`
exists. Adjust the host mount paths in the [Dev Container configuration](../.devcontainer/devcontainer.json)
before starting it. The default configuration requests a GPU for segmentation.
Run the commands below from `/workspaces/mito-counter` as `vscode`.

Verify the package first. If any checksum fails, stop and check the extraction.

```bash
bundle="$PWD/data/DMD_1X/results/exact_feret"
(cd "$bundle" && sha256sum --check --quiet SHA256SUMS)
```

### Replay the width analysis

After [setup](#set-up-the-study-package), use Python 3.11 with the dependencies
in `model/requirements.txt`. These commands create a temporary environment
and a new output directory. Run the comparisons in the same shell.

```bash
bundle="$PWD/data/DMD_1X/results/exact_feret"
work=$(mktemp -d)
echo "Replay directory $work"
python -m venv --system-site-packages "$work/env"
"$work/env/bin/python" -m pip install -r "$bundle/model/requirements.txt"
"$work/env/bin/python" -Bu "$bundle/model/replay.py" "$work/width"
```

The replay uses the selected four chains to regenerate **19 width contrasts**
and **eight group estimates**. It checks the regenerated summaries against
the supplied results and carries forward the other six outcomes. Compare the
two combined files against the article copies in `paper/`.

```bash
cmp "$work/width/Supplementary_values.csv" "$bundle/paper/Supplementary_values.csv"
cmp "$work/width/Violin_estimates.csv" "$bundle/paper/Violin_estimates.csv"
```

A successful `cmp` prints nothing. For an optional new width fit, append
`--refit` to the replay command and use a new destination such as
`"$work/refit"`. A new Monte Carlo fit can differ numerically. Review
`paper/diagnostics.csv` and `paper/predictive.csv` for the supplied fits.
The package's `model/README.md` records the width sampler settings.

### Remeasure the profiles

After [setup](#set-up-the-study-package), check that the study directory
contains the original `results/measurements/` and `results/inputs/` from the
same run. Each `Processed/fields/<id>/` must contain `input.json`,
`labels_4-2.tif` and `metrics_4-2.csv`. The scripts verify the original widths
and write a new copy using the [minimum Feret algorithm](pipeline/README.md#profile-width)
on the convex hull of boundary pixel centres.

```bash
bundle="$PWD/data/DMD_1X/results/exact_feret"
stage=$(mktemp -d)
echo "Measurement directory $stage"
cp "$bundle/code/measure.py" "$bundle/code/exact_feret.py" "$bundle/code/tables.py" "$stage/"
python -Bu "$stage/measure.py"
python -Bu "$stage/tables.py"
cmp "$stage/profiles.csv" "$bundle/comparison/profiles.csv"
cmp "$stage/measurements/measurements_cleaned.csv" "$bundle/measurements/measurements_cleaned.csv"
cmp "$stage/measurements/fields.csv" "$bundle/measurements/fields.csv"
```

The scripts remeasure all 16,308 saved instances and retain 11,033 eligible
profiles from 497 fields. All 498 fields contribute to density. The exploratory
`measurements/paired.csv` and `contrasts.csv` use EOM − TA. Use the article
tables in `paper/` for the Bayesian contrasts with TA − EOM.

## General DMD workflow

The commands below produce the standard pipeline outputs and comparison
models. For the article's fully paired seven-outcome analysis, use the
[article guide](#reproduce-the-dmd-rat-tem-study) above. The separate
[`reproduce` launcher](reproduce) supports an earlier image-summary workflow.

Use a separate writable study copy when regenerating outputs. In particular,
`run` checks the original inference code against the recorded protocol even
when reusing masks. A mismatch stops the run. Keep the frozen protocol intact
and use the [remeasurement steps](#remeasure-the-profiles) for saved study masks.

With matching [inputs](pipeline/README.md#inputs-and-execution) and CUDA,
run this command from the repository root in the Dev Container.

```bash
python -B -m dmd_1x run
```

This runs MitoNet at 4× and 2× downsampling, applies the frozen review before saving
instances, cleans disconnected masks, recalculates morphology and spatial statistics,
validates the tables and builds the reports. Completed source masks are verified and reused.
See the [pipeline guide](pipeline/README.md) for inputs and measurement definitions.

| Task | Command in the Dev Container |
|---|---|
| Verify the standard tables in `results/measurements/` without rewriting them | `python -B -m dmd_1x validate` |
| Recompute from the filtered parent masks and tables | `python -B -m dmd_1x clean` |
| Rebuild linked reports from saved masks and tables | `python -B -m dmd_1x report` |
| Fit the M1 comparison models and draw annotated superplots | `python -Bu -m dmd_1x stats` |
| Run the automated tests | `python -B -m unittest discover -s dmd_1x/tests -t .` |

Use `--no-reports` with `run` or `clean` to skip rendering. The earlier command
`python -B -m dmd_1x.repeat regular` still calls `clean`.

## Where to find the standard pipeline results

The Dev Container mounts the study directory at `data/DMD_1X/`. All paths below
are relative to that directory. For profile counts, select `view == "primary"` from
`measurements_cleaned.csv`. The other views reuse some of the same detections.

| Directory | Contents |
|---|---|
| `Processed/fields/<id>/` | Final mask, metrics, lineage, component decisions and fibre mask for each four-digit field ID |
| `results/measurements/` | Standard pipeline profile, field, animal, paired, contrast and spatial tables, diagnostics and validation |
| `results/statistics_scaled/` | M1 inputs, run manifest, per-fit traces, diagnostics, tables and verification records |
| `results/visualizations/statistics_scaled/` | Open `index.html` for the comparisons, superplots, posterior checks and links to the field overlays |
| `results/joint_statistics_scaled/` | Paired M2 analysis, M3a and M3b sensitivity fits, tables, interactions and plots |
| `results/comparison_scaled/` | Comparison with the earlier M1 run and across all four models |
| `results/visualizations/` | Open `cohort/index.html` for the main report or `components/index.html` for split decisions |
| `results/inputs/` | Corrected inventory, registrations, protocol, review key and frozen exclusions |
| `Processed/filtered/<id>/` and `results/intermediate/filtered/` | Native and corrected TIFFs, filtered source scales, parent masks and their tables |
| `results/tests/` | Original unfiltered data, alternate splits, pilot comparisons, screening experiments and QA checks |

The December run retained **11,033 primary profiles**. The 293 exclusions apply only
to the reviewed acquisition. Newly eligible components still need false-positive review.

The [visualizations guide](visualizations/README.md) lists the read-only local viewers.
The [tests guide](tests/README.md) covers the optional comparisons.

## M1 comparison models

Run `python -Bu -m dmd_1x stats` inside the Dev Container after validating the
measurements. This CPU stage reads the registered, cleaned data. It leaves the
measurements, sensitivity analysis and archived study unchanged.

The earlier results remain in `statistics/`, `visualizations/statistics/` and
`joint_statistics/`. The current run writes to separate directories. M1 uses
the original observations, priors, likelihoods, seeds and sampling settings.
For 384 fits, [the change of variables](pipeline/rat_coordinates.py) maps a
standardised rat deviation to the log of a Gamma rat mean or the logit of a
Beta rat mean. The full density includes the change of scale in the Jacobian.
Image means help choose a fixed reference for the Beta coordinates and for
Gamma coordinates in the profile models. All eligible observations and the
latent image layer remain in those models. The 24 signed skew-t models
already use rat offsets. Their sampling coordinates stay unchanged.

The first 20 comparisons use full sampling settings. The command checks trace
integrity, group counts, response-scale estimates, warnings, tables and figure
files before moving on. For sampler warnings in the initial batch, it checks
the reported effects with an independent seed and retains the original result.
The checks and matched seeds are in `statistics_scaled/pilot_replication.json`. Warnings
stay visible even when the estimates agree. Use `--preview` to stop after the
initial comparisons or `--reports-only` to rebuild from verified fits without
sampling. Both flags can be combined.

The full run also used independent checks on selected later fits. To reproduce
them, run `python -Bu -m dmd_1x stats --check-flagged`. This selects R̂ above
1.01, bulk or tail ESS below 400, or at least 0.1% divergent draws. The 0.1%
cutoff prioritizes replication only. **Any** divergence still earns a warning.
The checks use the same observations, priors, likelihood and sampling settings
with seed + 100000. They never replace the original draws. See
`statistics_scaled/field_replication.json` and `statistics_scaled/profile_replication.json`.
All three replication files retain raw model units.

On a 32-thread workstation the command uses seven workers with four chains
each and up to two concurrent figure workers. It leaves two CPUs available to
other tasks and limits nested numerical libraries to one thread. Keep the SSD
mounted throughout. Sampling and compression can take several hours. Rerun
the same command after an interruption. Only complete traces with matching
measurements, model code, environment, settings, seed and checksum are reused.
The run lock prevents concurrent writers. Follow `statistics_scaled/progress.json`
after the preview. The initial subset has its own `preview/` directories.

### Reading the results

Open `results/visualizations/statistics_scaled/index.html` locally. Under
`results/statistics_scaled/tables/`, the numbered files follow the original 84 panels.
`extended_summary.csv` covers all 408 comparisons, with one row per fit.
The eight detailed Bayesian files keep model units. The four Mann–Whitney
summaries use observed image values and ignore animal clustering. The latter
are exploratory and do not determine the annotations.

- Use the primary view for separate SS and IMF comparisons and the pooled view
  for the combined tissue window. Each uses the same nearest-centre assignment.
  Adding views would double-count profiles. Spatial neighbours can differ.
- Effects are DMD minus WT or TA minus EOM. Three rats per genotype contributed
  both muscles. The original Bayesian model assigns distinct effects to the
  two muscles from each rat. The separate paired analysis under
  `results/measurements/` uses EOM minus TA.
- The legacy `Density` key counts profiles per image. `Instance_count` is an
  alias. `Profile_density` is profiles per unique µm² of tissue.
  `Area_fraction` is a proportion in model inputs, a percentage on superplots
  and a difference in percentage points in the extended table. The lognormal
  likelihood can predict more than 100% coverage. Check the predictive counts.
- Positive models exclude nonpositive observations separately for each metric.
  Observed summaries retain zeros. For profile 16 in field 0206 the saved axes
  recover the elongation ratio rounded to 1.000 at the model boundary.
- For the two spatial integrals the historical skew-t `delta_mean` contrast
  measures a difference in location parameters. The detailed Bayesian files
  keep this name and include `delta_expected` from the same draws. The plots
  and extended table distinguish locations and expected means. Medians use
  the original conditional median calculation throughout.
- A star indicates that the 95% highest density interval for the difference
  in medians excludes zero. Otherwise † marks at least 90% probability of
  direction and `ns` covers the remaining estimates. Inspect sampler and
  predictive warnings before interpreting any symbol. There is no adjustment
  for multiple comparisons. `statistics_scaled/validation.json` includes chain
  diagnostics for the mean and median differences.

Run `python -B -m dmd_1x.pipeline.verify_scaled` to check the saved traces
again. It reconstructs the sampling coordinates, checks the response-scale
means and a subset of the conditional medians, and writes extra rat-level
mixing, energy and tree-depth diagnostics to `statistics_scaled/rat_diagnostics.csv`.
These checks are separate from the original study warning criteria.

## Paired muscle comparisons

The [M2 and M3 guide](joint/METHODS.md) covers the joint genotype × muscle
model, both sensitivity fits and the isolated CPU sampler environment in the
Dev Container. M2 pairs muscles within each compartment. The article model
pairs both muscles and both compartments.

After all 408 M1 fits are complete, run `python -Bu -m dmd_1x.joint` in the
sampler environment. The driver validates the saved observations and M1
traces before it uses them.

Open `data/DMD_1X/results/joint_statistics_scaled/index.html` for the six primary
tables, comparisons with M1 and the two sensitivity fits, interactions,
and annotated plots. These conditional median summaries describe
the sampled rats. Check the additional typical-rat estimates before drawing
conclusions about other rats.

After both runs finish, compare the M1 exports before and after the sampler
change and the direct and interaction estimates across models.

```bash
python -B -m dmd_1x.pipeline.compare_rerun --output data/DMD_1X/results/comparison_scaled
```

## Optional napari environment

For interactive use of napari, the development target creates the separate
`empanada` Conda environment from [empanada_env.yml](../.devcontainer/empanada_env.yml).
To build the image manually, run this from the repository root on the Docker host.

```bash
docker build --target development -t mito-counter:dev .devcontainer
```
