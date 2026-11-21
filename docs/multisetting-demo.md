# Multi-setting calibration demo

A synthetic demonstration of calibrating several TB *settings* at once with summer4's
calibration workflow, with the natural history shared through the Stage 1 cohort fit. It is
meant to run fairly quickly and show the pipeline and the multi-setting method. It is not
meant to be publication ready. Every number here was measured on the Mac mini (4 chains,
one CPU device each) and is written after the run that produced it.

Code: [`src/tb_acf/tb_acf/multisetting.py`](../src/tb_acf/tb_acf/multisetting.py) (designs,
synthetic data, models) and [`tools/run_multisetting.py`](../tools/run_multisetting.py) (the
pipeline, stage by stage). Results are written to `results/multisetting/<stage>/`, which is
not committed.

## 1. What a setting is

A setting is one population with its own transmission (`contact_rate`) and its own natural
history (`extent_drift_high`, the drift towards far-advanced disease at the top of the
pulmonary-focus axis; see [`active-tb-landscape.md`](active-tb-landscape.md)). Like real
settings, each has its own time window and its own targets. Each setting therefore gets its
own model build and its own `BayesianModel`, and the joint numpyro model adds their
log-likelihoods. There is no `vmap` across settings, because real settings will differ in
period and targets.

## 2. The two stages

- **Stage 1** fits the Ragonnet untreated cohorts (41 smear-positive cohorts, 177
  observations) with a hierarchical model. Its posterior gives the mean of
  `extent_drift_high` across cohorts (`v_high_mean`) and the between-cohort SD
  (`v_high_between_sd`). The current fit (`results/stage1/sg_1000x2500`, written by
  `tools/run_stage1.py`, which is not committed yet) has 1000 warm-up and 2500 draws × 4
  chains. It took 29 s, with 0 divergences, max R-hat 1.0005 and min bulk ESS 7300:
  - `v_high_mean` 0.0743 ± 0.0229;
  - `v_high_between_sd` median 0.138 (log-scale SD 0.129).
- **Stage 2** is the multi-setting model. `Stage1Summary` summarises those two
  hyperparameters as Normal and log-Normal, and they become the priors on the joint model's
  `v_high_mean` and `v_high_between_sd`. Each setting `s` has its own `contact_rate_s`
  (log-Normal, median 60, log-scale SD 0.6) and a non-centred offset `v_high_z_s ~ N(0, 1)`,
  with `extent_drift_high_s = v_high_mean + v_high_between_sd × v_high_z_s`.

For single-setting fits, `Stage1Summary.new_setting_prior()` gives the prior of one new draw
from the between-cohort distribution, about Normal(0.074, 0.142).

## 3. Synthetic settings and targets

Each setting's truth is simulated with the population model from the same seed, and its
observations get log-Normal noise. All targets are fitted on the log scale with a Normal
likelihood (relative survey error). They are:

- `prevalence_per_100k`, a prevalence survey (log SD 0.15);
- `tb_mortality_per_100k`, annual TB deaths per 100k, as from vital registration (log SD 0.20);
- `far_advanced_share`, the share of prevalent TB that is far-advanced on CXR (log SD 0.12).

| Setting | Truth: contact, drift | Window | Targets | Noise seed |
|---|---|---|---|---|
| A | 50, −0.07 | 0–100 y | prevalence at 100; mortality 96–100 | 1 |
| B | 40, 0.08 | 0–80 y | prevalence at 70 and 80; mortality 76–80 | 2 |
| C | 38, 0.23 | 0–110 y | prevalence and far-advanced share at 110 | 3 |

The drifts sit near the 15th, 50th and 85th percentiles of a new cohort under Stage 1. The
contact rates give true prevalence of about 400 per 100k at the end of each window (391,
421 and 435). Prevalence alone cannot separate transmission from natural history. The
mortality-to-prevalence ratio and the far-advanced share depend almost only on the drift, so
either one breaks the tie.

C's noise draw is unlucky: its observed prevalence is +2.0 SD and its far-advanced share
−2.6 SD from the truth (590 against 435, and 0.119 against 0.162). It was kept on purpose,
to show what the posterior and the pooling do when one setting's data mislead.

## 4. Changes to the model on the way

- **Smooth extent drift (Scharfetter–Gummel).** The first geometry runs had NUTS divergences
  at drift values where a row's drift changed sign. The upwind rates `max(v, 0)` put kinks
  in the likelihood there: finite differences disagreed with the autodiff gradient by up to
  135. The extent moves now use Scharfetter–Gummel rates, which are smooth, keep the drift
  exact, and make a single row's death probability exactly σ(v/D) at any grid size. The
  worst gradient disagreement is now 0.01. The derivation and the new numbers are in
  [`active-tb-landscape.md`](active-tb-landscape.md), sections 4, 5, 10 and 11. Healing
  is slower than under upwind, so prevalence is higher at the same parameters (the
  population parity value in `tests/test_population.py` moved from 257.87 to 439.63).
- **Stage 1 re-fitted** under the new rates. `v_high_mean` moved from 0.0788 to 0.0743 and
  the between-cohort SD from 0.144 to 0.139. Mean log-likelihood fell from 83.5 to 75.6.
- **Designs re-tuned.** With the same contact rates the new model gave prevalence of
  700–1550 per 100k, so the true contact rates were lowered to 50, 40 and 38 (from 70, 45
  and 55).
- **Solver.** summer4's default adaptive solver (Tsit5, rtol 1e-6, atol 1e-9) with `dt` 0.2,
  not Euler. Its step count is set by stability, about 780 steps per 100 years on the 6 × 6
  grid, so looser tolerances buy nothing. The project sets
  `XLA_FLAGS=--xla_cpu_use_thunk_runtime=false` in `pixi.toml`, which cut a reverse-mode
  gradient from 41 ms to 9 ms.
- **Laplace step.** `jax.hessian` cannot go through diffrax's default reverse-only adjoint,
  so `hessian_solver()` gives a twin of each posterior with `DirectAdjoint`, used only for
  `laplace_metric`.
- The population model's unused `stages` output was removed, because
  `BayesianModel.posterior_runs` only accepts scalar time series.

## 5. The pipeline and its results

```bash
pixi run python tools/run_multisetting.py geometry
pixi run python tools/run_multisetting.py recovery --settings B C
pixi run python tools/run_multisetting.py tune
pixi run python tools/run_multisetting.py fit --rhat 1.01 --ess 400
pixi run python tools/run_multisetting.py runs    # posterior runs from a saved fit
```

Run them through devq on the shared machine (`devq build -- pixi run python ...`).

### 5.1 Geometry

Each stage runs summer4's mode-finding pipeline: `lhs` (256 points) → `evaluate` →
`optimize` from the best 16 (8 for the joint model) → `laplace_metric`. Every design point
solved and had a finite gradient.

| Model | Optimiser | MAP (contact, drift) | Laplace condition number | Gradient |
|---|---|---|---|---|
| A | 16/16 converged, 15 within 0.1 of best | 47.35, −0.042 | 678 (correlation −0.988) | 13 ms |
| B | 16/16, 15 | 39.89, 0.0795 | 116 (−0.981) | 9 ms |
| C | 15/16, 16 | 50.38, −0.024 | 84 (−0.966) | 13 ms |
| Joint (8 parameters) | 6/8 converged, 3 within 0.1 of best | as the single fits; z_A −0.80, z_B 0.07, z_C −0.67 | 11,629 | 51 ms |

Contact rate and drift trade off strongly within each setting (correlation −0.92 to −0.93
between `contact_rate_s` and `v_high_z_s` in the joint model). The joint optimiser's ends
ranged from −22.2 to 3.83 in log density, so the multi-start matters.

### 5.2 Single-setting recovery (B and C)

Dense NUTS started from the Laplace metric, with `warmup_until` from 200 warm-up iterations
and `StopRule(rhat=1.05, ess=200)`.

| Setting | Contact: median (90% interval) | Drift: median (90% interval) | Max R-hat | Min ESS | Divergences | Gradients per draw |
|---|---|---|---|---|---|---|
| B | 40.0 (36.4–47.8) | 0.077 (−0.026–0.202) | 1.006 | 289 | 1 in 3000 | 6.8 |
| C | 50.2 (41.8–64.0) | −0.022 (−0.131–0.109) | 1.014 | 278 | 0 in 1000 | 5.4 |

B recovers its truth. C's posterior follows its misleading data (section 3). In both,
`WarmupRule` failed at every warm-up length up to 800, with 2–6% divergences in the second
half of warm-up, while sampling had almost none.

### 5.3 Tuning

`NutsTuning` with Laplace-started metrics only. The plain diag and dense starts use the
identity metric, which on this condition number runs to maximum tree depth; the first such
pilot had not finished after 20 minutes. Each Laplace pilot took about 20 minutes, so the
screen was stopped after the first one, diag+laplace: warm-up passed at 100, max R-hat
1.009, min ESS 637 from 4 × 200 draws. `results/multisetting/tune/recommended.json` was
written by hand from it, with `num_warmup` raised to 200.

### 5.4 Joint fit

diag+laplace, 4 chains, `warmup_until` from 200 to at most 800, then
`sample_until(StopRule(rhat=1.01, ess=400, per_element=True))`.

- **Warm-up** failed `WarmupRule` at 200, 400 and 800 iterations, with 10.8%, 6.0% and 3.6%
  divergences in the second half (the rule allows 1%). The step size settled at about
  0.065. It took 2462 s, because each round restarts.
- **Sampling** stopped at the first check, 250 draws per chain: max R-hat 1.0067, min ESS
  533 bulk and 524 tail, 0 divergences, mean acceptance 0.93, 58.5 gradients per draw on
  average (127 at most). It took 398 s.

| Setting | Truth (contact, drift) | Contact: median (90% interval) | Drift: median (90% interval) | Truth inside? |
|---|---|---|---|---|
| A | 50, −0.07 | 47.3 (38.2–64.4) | −0.041 (−0.155–0.082) | yes, both |
| B | 40, 0.08 | 39.9 (36.4–46.8) | 0.080 (−0.017–0.192) | yes, both |
| C | 38, 0.23 | 49.6 (42.1–66.1) | −0.013 (−0.141–0.121) | no, neither |

- **Hyperparameters:** `v_high_mean` median 0.068 (90% 0.034–0.107, SD 0.023), against the
  Stage 1 prior 0.074 ± 0.023. `v_high_between_sd` median 0.135 (0.110–0.166), against
  the prior median 0.138. Three settings add little to what 41 cohorts already say.
- **Shrinkage:** C's drift median moved from −0.022 alone to −0.013 jointly, slightly towards
  the population mean. Two other settings say little about the between-setting spread, so
  pooling cannot overrule C's own data.
- **Posterior runs** (200 draws per setting) reproduce the observations. A's prevalence
  median is 390 (observed 412, true 391); B's at year 80 is 416 (observed 389, true 421);
  C's is 599 (observed 590, true 435), with far-advanced share 0.125 (observed 0.119, true
  0.162). TB mortality medians are about 69 for A (true 65) and 94 for B (true 95).

## 6. Known problems

- **Slow warm-up.** The joint fit spent 41 of its 47 minutes in warm-up that never passed
  `WarmupRule`, while the sampling that followed had no divergences. The diagonal metric
  also cannot represent the −0.93 correlations, which costs about 58 gradients per draw
  against about 6 for the dense metric in the single-setting fits.
- **summer4 `Candidates.save`/`load` mismatch.** `save(path)` writes `path.npz` and
  `path.json`, but `load(path)` reads `path` and `path.json`. They only agree when the path
  already ends in `.npz`, so the runner saves to `joint_mode_candidates.npz`.
- **Tuning was cut short** (section 5.3), so the metric choice rests on one pilot.
- Section 10.2 of `active-tb-landscape.md` still has illustrative numbers measured under
  the upwind rates.
