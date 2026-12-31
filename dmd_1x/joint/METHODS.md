# DMD 1× paired Bayesian analysis

## Reading the results

Use the M2 tables for the primary analysis. M1 contains the existing separate fits on the same corrected cohort. M3a and M3b check sensitivity to the interaction prior. The results are exploratory. Each genotype has three rats, each with a TA and an EOM sample. The inventory assigns muscles to rats using genotype and sample number. That check cannot establish identity independently of the source records.

Within each genotype, the paired contrast is TA minus EOM. Within each muscle, the genotype contrast is DMD minus WT. The interaction equals the DMD effect in TA minus the DMD effect in EOM. An interaction below zero means the DMD estimate is more negative in TA. It can reflect a decrease in TA, an increase in EOM, or both. The separate animal summaries in the measurements directory use the opposite muscle order.

Each fit uses all four cells and yields these five contrasts from the same posterior draws. A difference in significance between two muscles by itself does not establish an interaction. Read the interaction interval directly.

**The principal summaries describe the sampled rats.** To maintain comparability with the previous manuscript tables, take the conditional median for every eligible image at each draw and then the weighted median of those values within each cell. Each field has weight one in the image analysis. Each image in a profile analysis has weight equal to its number of eligible profiles. Subtract the cell values within each draw. These estimates condition on the sampled rats and their data. They can look precise even when there is substantial uncertainty about other rats.

**Check the typical-rat estimates before generalising.** The added `delta_typical` and `typical_HDI_*` columns set rat and field deviations to zero and include uncertainty in the population parameters. This estimates a conditional median at the centre of the random effects. It differs from a prediction for a new individual. A change of sign or symbol is flagged in the report. The mean contrast uses the group mean at zero rat deviation, integrating lognormal image variation for profiles. For a profile beta model the mean uses zero field deviation. For signed outcomes the mean includes the Jones–Faddy skew correction. The `delta_link` column gives the change in the model's linear predictor.

The point estimate is the posterior median of the contrast. A star means the shortest empirical 95% highest density interval (HDI) excludes zero. Otherwise † marks at least 90% probability of direction, and ns means less than 90%. Probability of direction is the larger of the posterior probabilities of a positive and a negative contrast. These labels are unadjusted for multiplicity. A star can coexist with a warning. A change of sign can accompany a gain or loss of a star.

## Cohort and measurements

The analysis uses the corrected 498 fields and 11,033 primary profiles after the 4× and 2× segmentation workflow. SS and IMF use the primary view. The pooled view reuses detections and can change spatial neighbours. Each view is modelled separately. The 22 field summaries and 12 profile measures give 102 fits per joint model, spanning 408 direct contrasts and 102 interactions. Each of the 84 manuscript rows comes from an image summary.

The M1 verification matches the file hashes, cohort inventory, per-fit ordering, eligibility, observed data, sample sizes, settings and median summaries to the existing results. Each model retains the M1 measurement rules. Positive models exclude zeros. Elongation uses its excess above 1 and adds the offset back on reporting. Beta likelihoods move exact endpoints to 0.000001 and 0.999999. Profile count per image, called Density in legacy code, is distinct from profile density per unique square micrometre. Area fraction is fitted as a proportion and displayed as a percentage. Its contrasts are in percentage points.

## Joint hierarchy

Fit the paired models in the same four cells, ordered WT EOM, WT TA, DMD EOM and DMD TA. The genotype and muscle codes are −0.5 and +0.5 in the order WT to DMD and EOM to TA. For genotype g, muscle m and rat r the linear predictor is

    A + g D + m B + g m I + u[r] + m v[r]

A and B describe the centre and the average muscle difference. D is the average genotype effect. I is the interaction on the model scale. Independent zero-centred Gaussian rat intercepts u and muscle slopes v allow the muscle difference to vary among rats. Their two standard deviations are shared between genotypes. WT and DMD rat effects are independent. Distinct image effects are nested within each rat and muscle for profile analyses.

- **Positive outcomes.** Use a lognormal observation with cell-specific log SD σ and log mean given by the predictor. For profile analyses include a normal field effect of SD ω on the log scale. Subtract (σ² + ω²)/2 from the predictor for the log location, with ω zero for field summaries. Integrate the field effect analytically and restore it from its exact conditional Gaussian distribution for the reported medians.
- **Circularity and solidity.** Use a beta observation with a logit mean and a cell-specific concentration. For profiles add a normal field effect to the logit mean. Sample the standardised field effects to improve mixing when their SD is small.
- **Signed spatial integrals.** Use a Jones–Faddy skewed Student t with the predictor as its location. Each cell has its own scale and shapes 1 + νp and 1 + ν(1 − p), with ν − 2 exponential of mean 10 and logit(p) normal with SD 3 and mean zero.

The likelihood families, data and reporting conventions follow M1. The joint models use Gaussian effects on the link scale and cell-specific dispersions. They also change the random effect distributions and variance structure from M1, including the treatment of variation among fields. A difference between M1 and M2 cannot be attributed solely to pairing. Only the prior on I changes between M2, M3a and M3b.

## Prior calibration

For each measurement and view, calculate the six equally weighted rat summaries for each muscle. Transform the arithmetic mean within each rat and muscle by the log, logit or identity link. The log transform uses the offset-adjusted measurements. Centre these summaries within muscle across genotypes. The reference SD s is the square root of the residual sum of squares divided by 10. This empirical calibration uses the study data, so it is important to check sensitivity. It does not reflect external biological limits.

The grand intercept and muscle effect have independent normal priors centred at the two-muscle average and TA minus EOM difference of the link-scale centres, with SDs 3s and 4s respectively. D has prior mean zero and SD √2 s. The SDs of u and v have independent lognormal priors with log-scale SD 0.8 and medians 0.65s and s respectively. I has an independent zero-centred normal prior.

| Model | Prior SD of I | Interpretation |
| --- | ---: | --- |
| M2 | √8 s | Independent genotype effects with SD 2s in each muscle |
| M3a | s / 1.959964 | Moderate pooling, central 95% prior range ±s |
| M3b | 2s / 1.959964 | Weaker pooling, central 95% prior range ±2s |

In all models, log residual SD has SD 1, log beta concentration has SD 1.6 and log field SD has SD 0.9. The centres use the same pooled dispersion rule in every cell. The full numeric values are in each sample record. Residual scales use within-rat spread at field level, or within-image spread for profiles. The beta concentration centre uses the within-unit variance and the variance implied by rat means. See `design` in `model.py` for the formulas. Each job simulates 4,096 prior draws of typical cell medians and saves their implied interaction range in `sample.json` in input units. These checks do not truncate the predictions.

## Sampling and validation

The CPU sampler is nutpie 0.16.8 (NUTS). A compiled Numba log posterior and analytic gradient use the nutpie compiled callback interface. The normal population coefficients are integrated out during sampling. Independent conditional draws of the four coefficients are restored given the six pairs and their variance components. The Gaussian field intercepts for lognormal profiles are also integrated out and restored. Sufficient statistics speed up computation. The sampler still uses every eligible observation. The beta profile effects use independent standard normal coordinates. Tests compare log-density differences with raw SciPy likelihoods and gradients with central differences.

| Likelihood | Chains | Tuning per chain | Retained per chain | Target acceptance |
| --- | ---: | ---: | ---: | ---: |
| Lognormal and skewed Student t | 4 | 7,000 | 5,000 | 0.995 |
| Beta | 4 | 2,500 | 1,500 | 0.990 |

The job seeds start at 20261224 in sorted measurement order. Add 1,000 for M3a and 2,000 for M3b. The run manifest records every seed and setting. Add 100,000 for independent diagnostic repeats, 200,000 for conditional reconstruction and posterior checks, and 400,000 for prior simulations. The CPU affinity cap leaves two logical CPUs free on a 32-thread workstation.

- Each fit retains the split rank-normalised R̂ and bulk and tail effective sample sizes (ESS) for all sampled parameters and the four sets of contrasts. Report any divergent transition, maximum tree depth hit, R̂ above 1.01, ESS below 400 or energy BFMI below 0.3. Independently repeat sampler flags and retain the original result. Differences in the repeated symbols remain visible.
- As a supplementary numerical check, `chain_sensitivity.csv` recomputes the median contrast after leaving out each chain in turn. The four subsets overlap and are not independent replications. A change of star or direction is a reason for caution near a threshold. Independently repeat any fit whose manuscript star changes in this check. See `replication.csv` for the selection reason, new seed and all five contrasts of each repeated fit. This checks Monte Carlo sensitivity only. All six rats remain in each fit.
- For each fit, take 250 evenly spaced retained draws from each chain. Simulate all eligible observations conditional on fitted rat and field effects. Flag any cell whose observed mean, SD or median lies outside the central 95% of the replicated statistic. A warning applies to all five rows of that fit. Such a flag can indicate likelihood misspecification despite excellent sampling. A replicate check uses the same cohort and does not measure out-of-sample performance.
- Keep the original positive-only lognormal model for area fraction. This distribution can generate values above one. The report flags any such result and counts predictions above 100%. For each joint model, count the predictions once per fit, not five times across its contrasts. The pooled and compartment-specific views overlap.
- The gallery shows observed rat means and eligible measurements. Lines join same-rat TA and EOM means only. For long tails the labelled logarithmic axis preserves all points. The interval annotations remain in the original measurement units. The reported medians and raw rat means are different summaries.

## Reproducing the run

Run as vscode at `/workspaces/mito-counter` inside the project Dev Container with the study mounted under `data/DMD_1X`. First finish the 408 reparameterized M1 fits, tables and annotated plots in `results/statistics_scaled` and `results/visualizations/statistics_scaled`. The joint workflow verifies those fits and compares them with 306 new M2, M3a and M3b fits in `results/joint_statistics_scaled`. It leaves the earlier `results/statistics`, `results/visualizations/statistics` and `results/joint_statistics` directories intact.

The joint models retain their previous likelihoods, priors, seeds and sampling settings. Their calibration uses the same measured observations. M1 supplies the direct comparisons and their diagnostic flags. A change to the verified M1 baseline stops a restart so that the comparisons cannot mix versions.

Reuse the isolated environment with the pinned CPU sampler. Create it inside the container on first use.

```bash
if [ ! -x /tmp/mito-joint-env/bin/python ]; then
    python -m venv --system-site-packages /tmp/mito-joint-env
    /tmp/mito-joint-env/bin/python -m pip install --only-binary=:all: nutpie==0.16.8
fi
source /tmp/mito-joint-env/bin/activate
export NUMBA_CACHE_DIR=/tmp/mito-joint-numba
python -B -m unittest discover -s dmd_1x/tests -t . -p 'test_joint*.py'
python -Bu -m dmd_1x.joint
```

Use `--preview` to stop after the 18 pilot fits and their checks. A full run includes these fits and proceeds automatically after the pilot. Restarting verifies the saved job, code, environment and input fingerprints and checks the raw trace hashes before reusing completed fits. Use `--reports-only` to rebuild from fitted traces or `--index-only` to reuse completed figures. Keep the working tree and the existing M1 software intact during a run.

The local report is `data/DMD_1X/results/joint_statistics_scaled/index.html`. Use `inputs.json` for cohort and M1 provenance, `run.json` for the job grid and sampling source, `validation.json` for output coverage, and `figures.json` for the mapping from plots to posterior rows. The comparison files align variants by the original comparison IDs. Refer to the paths recorded in the current tables, since earlier pilot checkpoints can also remain on disk.

Each joint CSV row identifies a trace relative to the report directory. The NumPy archives contain arrays with axes chain, draw and cell or contrast. Cells are WT EOM, WT TA, DMD EOM, DMD TA. The five contrast columns are DMD − WT in EOM, DMD − WT in TA, TA − EOM in WT, TA − EOM in DMD and the interaction. The tables include zero-based indices. The sibling `nuts.npz` contains raw coordinates and sampler statistics. The sibling `diagnostics.json` gives the posterior summaries, sampler diagnostics, prior simulations and cell-specific predictive checks.
