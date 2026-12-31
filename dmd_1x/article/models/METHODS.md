# Paired Bayesian models

Use the [article environment and input layout](../README.md#environment) from
the repository root. Fresh fits need only the corrected `fields.csv` and
`measurements_cleaned.csv`. The two files must describe the same run.
The model uses the primary view, including the zero-count field for density.
It expects 498 fields, 11,033 primary profiles and 8,180 eligible nearest
neighbours. The corrected width column uses round-trip decimal parsing.
Other columns retain the original pandas parsing for numerical replay.

## Check, fit or replay

```bash
python -B -m unittest dmd_1x.article.models.test_models
python -B -m dmd_1x.article.models --measurements "$measurements" --check
python -Bu -m dmd_1x.article.models --measurements "$measurements" \
  --metric NND --out "$work/nnd"
```

Omit `--metric` to fit all seven outcomes sequentially. The sampler uses four
CPU cores for four NUTS chains per outcome with nutpie 0.16.8. Each output
directory must be new. For the article tables and figures in the same run,
use the [article command](../README.md#replay-or-refit-the-models).
The model output then goes into its `models/` subdirectory.

| Metric | Likelihood | Seed | Warmup per chain | Retained per chain | Target acceptance | Max depth |
|---|---|---:|---:|---:|---:|---:|
| `Minimum_Feret_Diameter` | Two gammas | 418389 | 3500 | 4200 | 0.97 | 12 |
| `Elongation` | Two logit-normals | 129442 | 3000 | 3500 | 0.97 | Default |
| `Solidity` | Two rounded logit-normals | 128431 | 1800 | 1800 | 0.93 | Default |
| `Circularity` | Two rounded logit-normals | 128432 | 1800 | 1800 | 0.93 | Default |
| `Profile_density` | Negative binomial (NB2) | 128433 | 1800 | 1800 | 0.93 | Default |
| `NND` | Two gammas | 417369 | 2150 | 2400 | 0.945 | 11 |
| `Voronoi_Cell_Area` | Lognormal | 128437 | 1800 | 1800 | 0.93 | Default |

`--check` validates the design and compares analytic gradients with central
differences for all shared parameters and a sample of random effects.
With `--chains`, it also checks the saved fits without running NUTS.
The [archive manifest](archive.json) binds the original chain files to
their ordered measurements and assignments. A new fit writes full chains
under `chains/<metric>.npz` with an embedded design digest. For both sources,
replay verifies settings, dimensions, finite values and log densities at
three positions per chain. `design.json` records the input file digests,
observation and parameter counts, design digests and gradient errors.

## Design and estimand

Each outcome has a separate fit. Every rat has four latent locations in
the order EOM SS, EOM IMF, TA SS, TA IMF. An orthonormal transform gives
level, compartment, muscle and interaction coordinates. After centring on
the transformed reference value, genotype means have independent Gaussian
priors with SD `3s` and are integrated out. Between-rat SDs have lognormal
priors with medians `s × (1, 0.75, 0.75, 0.65)` and log SD 0.70.
The shared component effect and the additional field effect for profiles
have scale priors with medians `0.45s` and `0.65s` and log SD 0.85.
[design.py](design.py) gives each outcome's reference, scale `s` and
dispersion priors for the eight genotype-by-muscle-by-compartment cells.

Gamma components have means `exp(η)` and `exp(η − shift)`.
Logit-normal components use locations `η` and `η − shift` on the logit
scale. The second component has the larger coefficient of variation for
gammas or the larger logit SD for logit-normals. Elongation is
`1 − minor_um / major_um`. Solidity and circularity integrate the probability
over each 0.001 rounding bin. Density uses counts with a log tissue-area
offset. The [likelihood](likelihood.py) supplies analytic derivatives.

For profiles, each draw gives the fitted median in each field. The rat
estimate is the lower weighted median across fields, with eligible profile
counts as weights. For density, the rat estimate is the sum of expected
counts divided by the sum of tissue areas. Each genotype estimate averages
its three rats equally on the response scale. `draws/<metric>.npz` holds
`rats` (chain, draw, 6, 4) and `sample` (chain, draw, 8), WT before DMD.
These summaries suffice for the article tables. Predictive checks require
the full chains.

## Diagnostics

`diagnostics.csv` checks rank-normalized R-hat ≤ 1.01 and both bulk and
tail effective sample sizes ≥ 400 for all parameters, eight group estimates
and 19 contrasts per outcome. It also checks for divergences, depth-limit
hits and energy BFMI below 0.30. A convergence flag stops table generation
and retains the model output for inspection.

`predictive.csv` compares observations with 7,200 conditional replicates
per outcome, 1,800 draws per chain, retaining the fitted random effects.
The core checks are mean, SD and median in each cell. Additional checks
cover the 10th and 90th percentiles and, for profiles, the SD of field
medians and mean field interquartile range among fields with at least
eight eligible profiles. A flag marks an observation outside the central
95% predictive interval. Review these 376 checks separately from chain
convergence. They describe fit to the measured sample.
