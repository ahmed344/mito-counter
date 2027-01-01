# Reproduce the DMD TEM article

This workflow pairs both muscles and both compartments within each rat.
The [study guide](../README.md#read-the-figures-and-tables) maps the seven
outcomes to Figures 2–4 and S1–S5. The article uses the corrected minimum
Feret diameter. The earlier `dmd_1x/reproduce` launcher and the M1, M2 and
M3 comparisons have separate inputs and outputs.

| Starting material | What you can reproduce |
|---|---|
| [Seven posterior draw files](#replay-the-article-tables) | All 133 contrasts, 56 fitted estimates and five supplementary figures |
| [Two corrected measurement tables](#replay-or-refit-the-models) | New fits for all seven outcomes, diagnostics and the two article tables |
| The same tables with seven archived chain files | The selected fits, posterior summaries and predictive checks without sampling again |
| [Original masks and measurements](feret/README.md) | Corrected field and profile tables, including the field with zero profiles |
| [Raw DM3 files in their sample folders](../pipeline/README.md#prepare-the-counting-inputs) | Inventory of 498 fields and 168 within-sample registrations for counting shared tissue once |
| [Study images, tables and Figure 1 artwork](#render-the-figures) | Main figure pages with examples, fitted values and annotations |

The study data, posterior files and original artwork are available separately
from the corresponding authors. Keep these files outside the source tree or
under the ignored `data/` mount. Use a new output directory for each run.

## Environment

In the [Dev Container configuration](../../.devcontainer/devcontainer.json),
adjust the host bind mounts to match your system. Start the development
container, then run these examples as `vscode` from `/workspaces/mito-counter`.
The container requests a GPU for segmentation. Article modeling, table
generation and plotting run on CPU. Keep Python assertions enabled.

```bash
work=$(mktemp -d)
echo "Results directory $work"
python -m venv --system-site-packages "$work/env"
source "$work/env/bin/activate"
python -m pip install -r dmd_1x/article/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
study="$PWD/data/DMD_1X"
bundle="$study/results/exact_feret"
measurements="$bundle/measurements"
release="$PWD/data/article"
```

These examples use Python 3.11 and the [study versions](requirements.txt).
Keep the same shell open. The example `release` directory holds separately
supplied archives or their extracted contents. Set `measurements` to the
folder created by [remeasurement](feret/README.md) if working from masks.

## Replay the article tables

Use `--draws` with a directory containing a corrected `.npz` file per
outcome. For the original `DMD_adopted/draws` archive, use `--width` to
replace its earlier width fit with the recalculated one as shown here.

```bash
python -B -m dmd_1x.article \
  --draws "$release/DMD_adopted/draws" \
  --width "$bundle/model/results/Minimum_Feret_Diameter.npz" \
  --verify --supplement --out "$work/paper"
```

`--verify` checks both CSVs byte for byte against the corrected manuscript
using the digests in [tables.py](tables.py). It needs no reference CSVs.
The tables come directly from the posterior draws for **all seven outcomes**.

- `Violin_estimates.csv` gives the four fitted groups and 95% highest-density
  intervals in each of 14 panels.
- `Supplementary_values.csv` gives the signed contrasts, intervals,
  probabilities of direction, figure numbers and labels for S1–S5.
- `supplement/` contains `Supplementary_forest_plots.pdf`, editable SVGs
  and legends. The renderer checks the output PDF against the table.

Each draw file has four chains. The `rats` array has dimensions
`(chain, draw, 6, 4)`. Rat order is WT S1–S3, then DMD S1–S3. Within a rat
the order is EOM SS, EOM IMF, TA SS, TA IMF. Compact files may instead supply
`sample` with eight group values per draw in that same condition order for
WT then DMD. The export checks equal weighting when both arrays are present.

## Replay or refit the models

The [model implementation](models/METHODS.md) reads `fields.csv` and
`measurements_cleaned.csv`. Use the corrected tables under `exact_feret/`.
Run the design and gradient checks first. To fit new chains, allow time for
four chains per outcome and enough disk space for the retained draws.

```bash
python -B -m dmd_1x.article.models --measurements "$measurements" --check
python -Bu -m dmd_1x.article --measurements "$measurements" \
  --refit --supplement --out "$work/refit"
```

For an exact replay, put the following seven files together in
`$release/chains/`. The [archive manifest](models/archive.json) identifies
the original chains and their measurement inputs.

| Draw filename | Selected chain file | Source |
|---|---|---|
| `Minimum_Feret_Diameter.npz` | `w_gmix_-1_1.npz` | `exact_feret/model/runs/` |
| `Elongation.npz` | `Elongation_mixture_repeat.npz` | `DMD_retained_traces.zip` |
| `Solidity.npz` | `Solidity_main.npz` | `DMD_retained_traces.zip` |
| `Circularity.npz` | `Circularity_main.npz` | `DMD_retained_traces.zip` |
| `Profile_density.npz` | `Profile_density_main.npz` | `DMD_retained_traces.zip` |
| `NND.npz` | `n_gmix_-1_0.npz` | `DMD_likelihood_chains.zip` |
| `Voronoi_Cell_Area.npz` | `Voronoi_Cell_Area_main.npz` | `DMD_retained_traces.zip` |

```bash
python -Bu -m dmd_1x.article --measurements "$measurements" \
  --chains "$release/chains" --verify --supplement --out "$work/replay"
```

Both routes save `models/design.json`, `models/draws/`, `models/diagnostics.csv`
and `models/predictive.csv`. Inspect convergence and predictive checks before
interpreting the estimates. A new Monte Carlo fit can differ numerically, so
`--verify` is for archived results. See the [width-only example](../README.md#replay-the-width-analysis)
to run just one outcome.

## Render the figures

For all main pages and the supplement in a single run, use the
complete command below.

```bash
python -Bu -m dmd_1x.article --measurements "$measurements" \
  --chains "$release/chains" --verify --supplement --main \
  --study "$study" --artwork "$release/DMD_manuscript_and_figures.zip" \
  --out "$work/complete"
```

The [main figure renderer](figures/README.md) uses the study's processed
fields and the full corrected measurement directory for the illustrated
examples. Figure 1 reuses a historical workflow composite from the supplied
artwork. Omit `--artwork` to render Figures 2–4 only. To draw just the 14
quantitative panels from the two measurement CSVs and the two article CSVs
without the images, use the following command after table replay.

```bash
python -B -m dmd_1x.article.figures.main --panels-only \
  --measurements "$measurements" --tables "$work/paper" --output "$work/panels"
```

## Tests

Run the article tests without study data in the same environment.

```bash
python -B -m unittest dmd_1x.tests.test_article \
  dmd_1x.article.models.test_models dmd_1x.article.feret.test_measure
```

With the original DMD inputs and general pipeline outputs mounted, run
`python -B -m unittest discover -s dmd_1x -t .` for the whole DMD suite.
