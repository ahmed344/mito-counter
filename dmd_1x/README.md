# DMD 1× analysis

The current analysis uses the corrected 498-field acquisition. From the repository root
in the mito-counter Dev Container, run the following command as `vscode`.

```bash
python -B -m dmd_1x run
```

This runs MitoNet at 4× and 2× downsampling, applies the frozen review before saving
instances, cleans disconnected masks, recalculates morphology and spatial statistics,
validates the tables and builds the reports. Completed source masks are verified and reused.
See the [pipeline guide](pipeline/README.md) for inputs and measurement definitions.

| Task | Command in the Dev Container |
|---|---|
| Verify existing final tables without rewriting them | `python -B -m dmd_1x validate` |
| Recompute from the filtered parent masks and tables | `python -B -m dmd_1x clean` |
| Rebuild linked reports from saved masks and tables | `python -B -m dmd_1x report` |
| Fit the corrected cohort, rebuild Tables 1–6 and draw annotated superplots | `python -Bu -m dmd_1x stats` |
| Run the automated tests | `python -B -m unittest discover -s dmd_1x/tests -t .` |

Use `--no-reports` with `run` or `clean` to skip rendering. The earlier command
`python -B -m dmd_1x.repeat regular` still calls `clean`.

## Where to find the results

The Dev Container mounts the SSD study directory at `data/DMD_1X/`. All paths below
are relative to that directory. For profile counts, select `view == "primary"` from
`measurements_cleaned.csv`. The other views reuse some of the same detections.

| Directory | Contents |
|---|---|
| `Processed/fields/<id>/` | Final mask, metrics, lineage, component decisions and fibre mask for each four-digit field ID |
| `results/measurements/` | Final profile, field, animal, paired, contrast and spatial tables, diagnostics and validation |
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

## Fit the corrected 498-field cohort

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

## Paired Bayesian analysis

The [paired analysis and reproduction guide](joint/METHODS.md) covers the
joint genotype × muscle model, both sensitivity fits, and the isolated CPU
sampler environment in the Dev Container. Run `python -Bu -m dmd_1x.joint`
there after the current 408 separate fits are complete. The driver validates
the saved observations and M1 traces before it uses them.

Open `data/DMD_1X/results/joint_statistics_scaled/index.html` for the six primary
tables, comparisons with M1 and the two sensitivity fits, interactions,
and annotated plots. The manuscript's conditional median summaries describe
the sampled rats. Check the additional typical-rat estimates before drawing
conclusions about other rats.

After both runs finish, compare the M1 exports before and after the sampler
change and the direct and interaction estimates across models.

```bash
python -B -m dmd_1x.pipeline.compare_rerun --output data/DMD_1X/results/comparison_scaled
```

## Reproduce the DMD rat TEM study

The separate manuscript workflow below uses the original study settings and 488 fields.

*Ultrastructure characterisation of extraocular myofiber mitochondria reveals distinct morphological and spatial remodeling in dystrophin-deficient condition* — Estelle Giry, Ahmed Abdelrahman and colleagues.

The sample workflow starts with one raw micrograph. The cohort workflow starts with measurements from all 488 fields at 4800× (242 SS and 246 IMF, from six rats). It rebuilds Tables 1–6 and the source plots for Figures 2–5 and Additional files 1–4.

## 1. Build the environment once

Download the whole repository and run this command from its top-level directory in a Linux terminal with Bash and Docker installed.

```bash
./dmd_1x/reproduce build
```

This builds the `tem` target in the [Dockerfile](../.devcontainer/Dockerfile) with the [study package versions](../.devcontainer/tem-constraints.txt). The sample also needs an NVIDIA GPU accessible to Docker and a driver compatible with CUDA 13.0. The cohort plots and Bayesian refits run on CPU.

The raw sample, cohort CSVs and final figure PDFs are separate from the code repository. The examples use `release/` for the data and `work/` for generated outputs. Substitute your own paths if you keep them elsewhere. The launcher mounts the inputs read-only.

## 2. Process one raw micrograph

Keep the sample's original two parent folders. In this example, `EOM_WT` identifies the muscle and genotype, and `IMF_1` identifies the compartment and animal. Use a separate output folder for each sample.

```bash
./dmd_1x/reproduce sample "release/RAW/EOM_WT/IMF_1/EOM WT - IMF-4800X-0001.dm3" work/sample
```

The command converts DM3 to TIFF, corrects illumination with a full-resolution Gaussian flat field (σ = 400 pixels), stretches the 1st to 99.8th percentiles to 8-bit, and segments with MitoNet at fourfold downsampling. It uses the [study inference settings](mitonet_study.yaml) and checks the pretrained weights against their SHA-256. If `models/MitoNet_v1.pth` is missing, it downloads the weights to the sample output folder. [MitoNet v1 on Zenodo](https://zenodo.org/records/6861565)

- **Inspect the steps.** Under `work/sample/Processed/EOM_WT/IMF_1/`, look for the converted TIFF, metadata JSON, corrected TIFF, segmentation TIFF and per-profile metrics CSV. The PNG under `work/sample/results/overlay_qc/` overlays the segmentation on the original converted image.
- **Check the result.** For this micrograph, the pixel size is 2.1811 nm. Expect 19 detected profiles, 8 rows in `results/measurements_cleaned.csv`, and one image in `results/measurements_cleaned_imf_summary.csv`. The per-profile `*_segmented_metrics.csv` has SHA-256 `2ae045ed56f5aebef44018293c223ac0f580b5e5b957ddf564945cc17bb184d6`.

## 3. Reproduce the six tables and the source plots

Place these six full-cohort CSVs together in `release/results/`. The measurement files have one row per image. Keep the `Block` column, which identifies animals within each genotype. The posterior summaries supply the full-precision estimates used for the tables and plot annotations.

```text
measurements_cleaned_ss_summary.csv
measurements_cleaned_imf_summary.csv
measurements_cleaned_no_compartment_summary.csv
hierarchical_bayes_statistics_image_summary.csv
hierarchical_bayes_muscle_statistics_image_summary.csv
hierarchical_bayes_muscle_no_compartment_statistics_image_summary.csv
```

```bash
./dmd_1x/reproduce results release/results work/cohort
```

Open `work/cohort/paper_tables/Table_1.csv` through `Table_6.csv`. The six files have **10, 20, 20, 10, 16 and 8 comparisons**, respectively. Each row gives the manuscript panel, contrast direction, effect in manuscript units, 95% highest-density interval, probability of direction and annotation. For example, Table 1 / Figure 2E gives a WT minimum Feret diameter difference (TA − EOM) of **−0.0662 µm**, with a 95% interval of **[−0.0983, −0.0363] µm**.

The following folders under `work/cohort/` contain 21 metric plots each. Match the `metric` and `panel` columns in the table exports to the paper.

- **Figure 2 and Additional file 1** use pooled WT muscle comparisons from `figures_image_summary_no_compartment/super_violins_muscle/`.
- **Figure 3 and Additional file 2** use WT muscle comparisons by compartment from `figures_image_summary/super_violins_muscle/`.
- **Figures 4–5 and Additional files 3–4** use genotype comparisons from `figures_image_summary/super_violins/` and muscle comparisons within DMD from `figures_image_summary/super_violins_muscle/`.

The final figure pages were assembled manually from plots, selected micrographs, scale bars, labels and edited annotations. Figure 1 illustrates the workflow and includes mixed-magnification images. The figure PDFs accompanying the study preserve these layouts.

## 4. Optional Bayesian refit

To estimate the effects again, start with the three `measurements_*_summary.csv` files listed above. The first command runs all 210 configured image-level models with four chains and writes posterior summaries, NetCDF traces and six tables. Allow substantial CPU time and disk space. The second command draws the plots using those new summaries.

```bash
./dmd_1x/reproduce refit release/results work/refit
./dmd_1x/reproduce results release/results work/refitted --fits work/refit
```

A fresh Monte Carlo run can change the last digits. For the published estimates use the archived posterior summaries in step 3. For a refit, inspect `divergences`, `rhat_max`, `ess_bulk_min` and `fit_status` in its CSVs. The repository records the model choices and sampling settings for the [genotype](hierarchical_bayes_image_summary_config.yaml), [muscle by compartment](hierarchical_bayes_muscle_image_summary_config.yaml) and [pooled muscle](hierarchical_bayes_muscle_no_compartment_image_summary_config.yaml) contrasts.

## Optional napari environment

The study commands above use the headless Docker target. For interactive use of napari, build the development target, which creates the separate `empanada` Conda environment from [empanada_env.yml](../.devcontainer/empanada_env.yml).

```bash
docker build --target development -t mito-counter:dev .devcontainer
```

If you already use Conda locally, you can create that same GUI environment directly.

```bash
conda env create -f .devcontainer/empanada_env.yml
conda activate empanada
```
