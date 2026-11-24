# Multi-setting calibration demo

A synthetic demonstration of calibrating several TB *settings* at once with summer4's
calibration workflow, with the natural history shared through the Stage 1 cohort fit. It is
meant to run fairly quickly and show the pipeline and the multi-setting method. It is not
meant to be publication ready. Every number here was measured on the Mac mini (4 chains,
one CPU device each) and is written after the run that produced it.

An illustrated overview of the workflow, the changes and the results is in
[`multisetting-overview.html`](multisetting-overview.html). The demo itself, run step by step with the
`dev_eq` configuration, is [`notebooks/04-SimStage.ipynb`](../notebooks/04-SimStage.ipynb).

Code: [`src/tb_acf/tb_acf/sim_stage/`](../src/tb_acf/tb_acf/sim_stage/) (the population model,
settings, synthetic designs, the joint model and the end-to-end pipeline),
[`src/tb_acf/tb_acf/calibration/`](../src/tb_acf/tb_acf/calibration/) (mode, Laplace metric, NUTS)
and [`tools/run_sim_stage.py`](../tools/run_sim_stage.py) (the pipeline from the command line,
stage by stage). Parameter and module names changed in the restructure of November 2026 and
are given here in their current form; the measurements below were made before it. Results are written to `results/sim_stage/<stage>/`, which is
not committed.

## 1. What a setting is

A setting is one population with its own transmission (`contact_rate`) and its own natural
history (`extent_drift_airway`, the drift towards far-advanced disease at the top of the
pulmonary-focus axis; see [`active-tb-landscape.md`](active-tb-landscape.md)). Like real
settings, each has its own time window and its own targets. Each setting therefore gets its
own model build and its own `BayesianModel`, and the joint numpyro model adds their
log-likelihoods. There is no `vmap` across settings, because real settings will differ in
period and targets.

## 2. The two stages

- **Stage 1** fits the Ragonnet untreated cohorts (41 smear-positive cohorts, 177
  observations) with a hierarchical model. Its posterior gives the mean of
  `extent_drift_airway` across cohorts (`airway_drift_mean`) and the between-cohort SD
  (`airway_drift_between_sd`). The current fit (`results/cohort_stage/sg_1000x2500`, written by
  `tools/run_cohort_stage.py`) has 1000 warm-up and 2500 draws × 4
  chains. It took 29 s, with 0 divergences, max R-hat 1.0005 and min bulk ESS 7300:
  - `airway_drift_mean` 0.0743 ± 0.0229;
  - `airway_drift_between_sd` median 0.138 (log-scale SD 0.129).
- **Stage 2** is the multi-setting model. `CohortStageSummary` summarises those two
  hyperparameters as Normal and log-Normal, and they become the priors on the joint model's
  `airway_drift_mean` and `airway_drift_between_sd`. Each setting `s` has its own `contact_rate_s`
  (log-Normal, median 60, log-scale SD 0.6) and a non-centred offset `airway_drift_z_s ~ N(0, 1)`,
  with `extent_drift_airway_s = airway_drift_mean + airway_drift_between_sd × airway_drift_z_s`.

For single-setting fits, `CohortStageSummary.new_setting_prior()` gives the prior of one new draw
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
- **Stage 1 re-fitted** under the new rates. `airway_drift_mean` moved from 0.0788 to 0.0743 and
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
pixi run python tools/run_sim_stage.py geometry
pixi run python tools/run_sim_stage.py recovery --settings B C
pixi run python tools/run_sim_stage.py tune
pixi run python tools/run_sim_stage.py fit --rhat 1.01 --ess 400
pixi run python tools/run_sim_stage.py runs    # posterior runs from a saved fit
```

Run them through devq on the shared machine (`devq build -- pixi run python ...`).

### 5.1 Geometry

Each stage runs summer4's mode-finding pipeline: `lhs` (256 points) → `evaluate` →
`optimize` from the best 16 (8 for the joint model) → `laplace_metric`. The steps come
from summer4 (`summer4.epi.calibration.workflow`; `pixi run api <name>` shows each one's
docstring). The approach is a standard one: find the posterior mode from several starting
points, fit a Gaussian at the mode, and use that Gaussian to start NUTS.

- **`lhs`**: a Latin hypercube over the priors. Each parameter's prior is cut into 256
  equal-probability strata, and the points are mapped through the prior's inverse CDF. The
  points therefore spread over the prior rather than over a box. They are then converted to
  the unconstrained space that NUTS works in (for example, the log of the contact rate).
- **`evaluate`**: computes the log posterior at every point and
  flags any point where the ODE solve failed. This is done just to obtain the scores to rank the points identified by LHS, so that the optimiser starts from the best ones.
- **`optimize`**: a short multi-start climb (Adam, through Optax) from the best points.
  Different starts can end at different heights, which shows whether there is more than one
  mode. The `dev` configuration uses damped Newton instead (section 6.1).
- **`laplace_metric`**: the Hessian (the matrix of second derivatives) of the log posterior
  at the best mode, in unconstrained space. The inverse of the negative Hessian is the
  covariance of the Gaussian that matches the posterior at its peak: the Laplace
  approximation. Directions that are flat or curve the wrong way are clipped to variances
  between 1e-4 and 25.

**How NUTS uses the Laplace covariance.** NUTS rescales the parameter space with a *mass
matrix* (its metric) so that one step size suits every direction. The sampler works best
when the inverse mass matrix is close to the posterior covariance. numpyro and Stan start
by default from the identity matrix and learn the covariance during warm-up. Here contact
rate and drift are correlated at about −0.99 and the condition number reaches about 10⁴.
From the identity, NUTS has to take tiny steps and runs to its maximum tree depth
(section 5.3). Starting from the Laplace covariance, warm-up begins with a good metric and
only refines it. A *dense* metric keeps the correlations; a *diag* metric keeps only the
variances.

Using the mode's Gaussian to start NUTS isn't numpyro's or Stan's default, but the idea is
well established (Stan's Pathfinder initialisation is a close relative). It helps most when
the posterior is strongly correlated and gradients are expensive, as here. The Hessian
serves two other purposes in this workflow. Its condition numbers and correlations in the
table below describe the posterior's shape. In the `dev` configuration, Newton's steps use
it too, and its last Hessian becomes the metric.

The chains start from the optimiser's end points with small jitter (`Candidates.init_params`,
noise SD 0.05 in unconstrained space). When every start ends at the same mode, the chains
start close together, which makes R-hat less able to detect a second mode. The multi-start
optimiser is the main guard against a missed mode.

Every design point solved and had a finite gradient.

| Model | Optimiser | MAP (contact, drift) | Laplace condition number | Gradient |
|---|---|---|---|---|
| A | 16/16 converged, 15 within 0.1 of best | 47.35, −0.042 | 678 (correlation −0.988) | 13 ms |
| B | 16/16, 15 | 39.89, 0.0795 | 116 (−0.981) | 9 ms |
| C | 15/16, 16 | 50.38, −0.024 | 84 (−0.966) | 13 ms |
| Joint (8 parameters) | 6/8 converged, 3 within 0.1 of best | as the single fits; z_A −0.80, z_B 0.07, z_C −0.67 | 11,629 | 51 ms |

Contact rate and drift trade off strongly within each setting (correlation −0.92 to −0.93
between `contact_rate_s` and `airway_drift_z_s` in the joint model). The joint optimiser's ends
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
1.009, min ESS 637 from 4 × 200 draws. `results/sim_stage/tune/recommended.json` was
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

- **Hyperparameters:** `airway_drift_mean` median 0.068 (90% 0.034–0.107, SD 0.023), against the
  Stage 1 prior 0.074 ± 0.023. `airway_drift_between_sd` median 0.135 (0.110–0.166), against
  the prior median 0.138. Three settings add little to what 41 cohorts already say.
- **Shrinkage:** C's drift median moved from −0.022 alone to −0.013 jointly, slightly towards
  the population mean. Two other settings say little about the between-setting spread, so
  pooling cannot overrule C's own data.
- **Posterior runs** (200 draws per setting) reproduce the observations. A's prevalence
  median is 390 (observed 412, true 391); B's at year 80 is 416 (observed 389, true 421);
  C's is 599 (observed 590, true 435), with far-advanced share 0.125 (observed 0.119, true
  0.162). TB mortality medians are about 69 for A (true 65) and 94 for B (true 95).

## 6. Development and reporting configurations

`tools/run_sim_stage.py all` runs the whole joint calibration in one process under a
named configuration (`Config` in the runner): `dev` for fast iteration, `report` for results
to report. Nothing is read from earlier stages, so a model change is picked up.

```bash
pixi run python tools/run_sim_stage.py all --config dev                  # results/sim_stage/dev
pixi run python tools/run_sim_stage.py all --config dev --init dev       # start from dev's saved mode
pixi run python tools/run_sim_stage.py all --config dev --set grid=4 nuts.target_accept_prob=0.95 --out try1
pixi run python tools/run_sim_stage.py all --config dev --set start=equilibrium --out dev_eq   # section 6.3
```

`--set KEY=VALUE` overrides any field (`nuts.<name>` for a NUTS option), `--out` names the
output folder, and `--init RUN` starts the optimiser from the mode a previous run saved
(`mode.npz`) and skips the Latin hypercube; it falls back to the hypercube if the sites
differ (for example after adding a setting).

| | dev | report |
|---|---|---|
| Grid | 6 × 6 | 6 × 6 |
| Mode | 64-point lhs, Newton from the best 4 | 256-point lhs, Adam (`wf.optimize`) from the best 8, 1500 steps |
| Starting metric | Laplace, finite-difference Hessian from Newton's last step | Laplace, exact (`jax.hessian` through DirectAdjoint) |
| NUTS | dense, target acceptance 0.9 | dense, target acceptance 0.9 |
| Warm-up | one round of 150 | `warmup_until` from 200, doubling to 800 |
| Stop | R-hat ≤ 1.05, ESS ≥ 100, checked every 25 draws | R-hat ≤ 1.01, ESS ≥ 400, every 100 draws |
| Posterior runs | 50 per setting | 200 per setting |
| Start | seed (`start=equilibrium` available, section 6.3) | seed |

The `report` configuration has not been run yet.

### 6.1 What made dev fast

Each row was measured on a full dev run unless it says otherwise. The machine was shared
with other projects' builds, so times vary by perhaps 10%.

- **Recompiling every chunk.** numpyro's `chain_method="parallel"` wraps a new function in
  `jax.pmap` on every `MCMC.run`, so every `sample_until` chunk re-traced and recompiled the
  sampler: about 27 s per chunk on the 6 × 6 model, whether it drew 2 draws or 50.
  `CachedPmap` (now in `tb_acf._jax_helpers`) is a `chain_method` callable that keeps one pmapped function
  per MCMC object and per everything numpyro reads while tracing. Repeat chunks now cost
  nothing extra, and the draws are identical. Every stage of the runner uses it.
- **Mode finding.** Adam took 244 s for 4 starts × 500 steps and left 2 unconverged (the
  joint posterior's condition number is about 1e4). A damped Newton method with a
  finite-difference Hessian (`newton_modes`, 2 × 8 gradients per step for the 8 parameters) converged all 4
  starts to the same mode in 79 s. From a saved mode (`--init`) it takes about 20 s, mostly
  compiling the gradient.
- **Laplace metric.** The finite-difference Hessian matches the exact one: condition
  number 11,627 against 11,629, standard deviations equal to 4 digits. It comes free from
  Newton's last step, against about 11 s through the DirectAdjoint twin (and minutes in the
  geometry stage).
- **Warm-up.** One round of 150 instead of rounds doubling from 200 to 800 that never pass
  `WarmupRule` (section 5.4). The rule still reports 1.7–2.7% divergences in the second half
  of warm-up, but sampling had 0–1 divergences in every dev run.
- **Dense metric.** A dense metric started from Laplace needs about 27 gradients per draw,
  against 58 for the diagonal one.

Tried and rejected:
- the fixed Laplace metric (step size only): 6 divergences in sampling;
- a 100-iteration warm-up: the step size came out smaller, so 40 gradients per draw, and
  the run was slower overall (323 s against 288 s);
- implicit solvers (Kvaerno3 and 5): 40–100 times slower per gradient;
- looser tolerances, and a save spacing of 1 year instead of 0.2: no change;
- vectorised chains: 7 times slower per gradient;
- JAX's persistent compilation cache: it stored nothing for these programs.

### 6.2 Dev timings

| Run | Total | Setup + lhs | Mode | Warm-up | Sampling | Draws per chain | Max R-hat | Min ESS |
|---|---|---|---|---|---|---|---|---|
| Before (diagonal metric, Adam, warm-up doubling, stop 1.01/400) | 48 min | — | — | 41 min | 7 min | 250 | 1.007 | 533 |
| dev, first version (Adam, 50-draw chunks) | 13.0 min | 40 s | 244 s | 215 s | 262 s | 200 | 1.023 | 190 |
| dev, 6 × 6, fresh | 6.4 min | 45 s | 79 s | 146 s | 109 s | 100 | 1.023 | 133 |
| dev, 6 × 6, `--init` | 4.8 min | 8 s | 21 s | 145 s | 108 s | 100 | 1.023 | 133 |
| dev, 4 × 4, fresh | 2.9 min | 26 s | 30 s | 62 s | 51 s | 175 | 1.026 | 112 |
| dev, 4 × 4, `--init` | 2.2 min | 7 s | 16 s | 53 s | 51 s | 175 | 1.026 | 112 |

Every dev run recovers A and B and misses C, as the long fit does. Of the 6 × 6 run's 4.8
minutes, about 55 s is two NUTS compiles (warm-up and sampling are different programs). The
rest is gradients: about 30 ms each inside NUTS against 25 ms called directly.

**The 4 × 4 grid is a different model.** A gradient costs 5.7 ms on 4 × 4, 12.1 ms on 5 × 5
and 24.6 ms on 6 × 6, because the extent rates scale with n² and the solver's steps are
limited by stability. But the population outputs have not settled with the grid: setting
A's true prevalence is 651, 487 and 391 per 100k on 4 × 4, 5 × 5 and 6 × 6. `--set grid=4`
regenerates the synthetic data on the same grid, so recovery stays self-consistent, which
makes it good for pipeline and settings work. Model changes should be checked on the grid
you mean to use. The Stage 1 prior is unchanged by `grid`, so on 4 × 4 it comes from a
cohort model of a different resolution.

### 6.3 Equilibrium start (`start=equilibrium`)

By default each setting starts from the seed at time 0 (100 active cases in 10,000, which is
1,000 per 100k) and is solved to the end of its window. The seed is above equilibrium, so
prevalence decays towards it with a relaxation time of about 25 years, and most of the
80–110-year solve is that transient. At the survey times the truth is within 1% of
equilibrium for A and C, and 4–7% above it for B (431 against 405 per 100k at year 70).

With `start=equilibrium` (`build_setting(..., start="equilibrium")`, `Config.start`), each
setting is at its own endemic equilibrium one year before its first observation, and only
the window is solved: A 95–100, B 69–80, C 109–110.
- **How the equilibrium is found.** `equilibrium_state` (`tb_acf.sim_stage.equilibrium`) takes 25 implicit-Euler steps
  from the seed, with the step doubling from half a year (pseudo-transient continuation).
  It follows the dynamics, so it lands on the endemic equilibrium where TB persists and on
  the disease-free state where it dies out, as a long solve does.
  - The gradient comes from the implicit function theorem (`lax.custom_root`).
  - Over contact rate 20–150 × drift −0.4 to 0.4 it converged everywhere to
    |dy/dt| < 1e-11. With 15 steps it reaches only 7e-5.
  - The tests check it against a 300-year solve and the gradient against finite
    differences.
- **The model runs.** `EquilibriumStartModel` is a `BayesianModel` whose `_resolve_y0`
  returns that equilibrium for each draw. summer4 has no public hook for a y0 that depends
  on the parameters, and its `posterior_runs` doesn't call this one, so the runner does its
  own posterior runs for this start.
- **The data change.** The synthetic observations are simulated with the same start, so
  they differ from the seed-start data, and B's log-likelihood at the truth moves from
  34.86 to 34.53. Fits under the two starts aren't comparable.

Gradient cost, on 6 × 6:

| | Seed | Equilibrium |
|---|---|---|
| Per setting, value and gradient (A, B, C) | 8.3, 6.6, 9.1 ms | 2.9, 3.2, 2.6 ms |
| Joint, called directly | 26.7 ms | 8.3 ms |
| Joint, 4 devices in parallel (one round) | 27.7 ms | 6.6 ms |
| Inside NUTS, after compiling | 24 ms | 6 ms |
| Compiling the joint gradient | 17 s | 26 s |

**Inlined in NUTS, the equilibrium start is slower end to end, because compiling
dominates.** In the warm-up, about 4,000 gradients per chain cost 25 s at 6 ms each; the
other 140 s or so is compiling. Sampling is the same: 12–33 s of computing, the rest
compiling. With the seed start, compiling is about 50 s of each phase.

**Why the compile is slow.** Compiled on its own, one setting's value and gradient takes
4.1 s with the equilibrium start against 2.7 s from the seed (`lower` 2.5 against 1.7 s;
17,000 StableHLO lines against 10,000). The equilibrium itself is the smaller part (6,900
lines). The window solve with its adjoint is the larger (10,000 lines), as it is for the
seed run. NUTS then inlines the gradient in several places (the initial point, the
step-size search, the tree-building loop, the step-size resets at each window), for each
of the 3 settings. That multiplies the difference to about 140 s against 50 s per phase.

**The fix: the likelihood behind a host callback** (`likelihood="callback"`,
`CallbackLikelihood`). Each setting's value and gradient is compiled once, on its own
(about 8 s each). Inside NUTS, Newton and the lhs, the likelihood is a `pure_callback` with
a custom VJP that returns the stored gradient, so those programs no longer contain the
model and compile in seconds. Each call costs a host round trip, and every call runs on
CPU device 0:

| | Seed, inlined | Seed, callbacks | Equilibrium, inlined | Equilibrium, callbacks |
|---|---|---|---|---|
| Warm-up of 150, with compile | about 146 s | about 185 s | about 165 s | 38–45 s |
| First sampling chunk's compile | about 50 s | seconds | about 120 s | seconds |
| Per gradient in NUTS | 24 ms | 35 ms | 6 ms | 8–10 ms |

With the seed start, the callbacks save the compile but slow each gradient by half, as
the 4 chains' calls queue on one device. Pinning each calling thread to its own device
didn't help: calls come from 6–7 threads, and each new device recompiles the gradient. So
callbacks only pay off where the gradient is slow to compile and quick to run.

**`dev_eq`** (`--config dev_eq`) is dev with the equilibrium start and callbacks. Dev runs
(6 × 6):

| Run | Total | Setup | lhs | Mode | Warm-up | Sampling | Draws per chain | Max R-hat | Min ESS |
|---|---|---|---|---|---|---|---|---|---|
| seed, fresh | 6.4 min | 45 s (with lhs) | — | 79 s | 146 s | 109 s | 100 | 1.023 | 133 |
| seed, `--init` | 4.8 min | 8 s (with lhs) | — | 21 s | 145 s | 108 s | 100 | 1.023 | 133 |
| equilibrium, inlined, fresh | 8.3 min | 31 s | 82 s | 79 s | 165 s | 130 s | 75 | 1.028 | 135 |
| equilibrium, inlined, `--init` | 7.0 min | 32 s | 14 s | 47 s | 170 s | 148 s | 200 | 1.047 | 113 |
| `dev_eq`, fresh | 3.1 min | 56 s | 2 s | 35 s | 45 s | 35 s | 125 | 1.036 | 149 |
| `dev_eq`, `--init` | 2.3 min | 59 s | 0.3 s | 0.4 s | 36 s | 28 s | 125 | 1.036 | 149 |

Setup is now the largest part. It's mostly compiling each setting's gradient (about 8 s
each) and the equilibrium used to simulate its truth. Recovery is the same as with the
seed start: A and B inside their 90% intervals, C outside. Both `dev_eq` runs reached the
same posterior: 0 divergences in sampling, 27.5 gradients per draw.

## 7. Known problems

- **Warm-up never passes `WarmupRule`, mostly because of an adaptation artefact.** Every
  fit has 1.7–10% divergences in the second half of warm-up, against the rule's 1%, while
  sampling has almost none. The long fit in section 5.4 spent 41 of its 47 minutes doubling
  its warm-up because of this, so the dev configuration runs one fixed round (section 6). A
  per-iteration trace (4×4 grid, dev settings, warm-ups of 150 and 300;
  `tools/warmup_trace.py`) shows where they come from:
  - **Step-size restarts.** At the end of every slow adaptation window (iterations 100, 150
    and 250), numpyro installs the new mass matrix and re-runs its step-size search. The
    search picks about 2–3.6 against a working step of about 0.3, and the next transition
    diverges on its first leapfrog step in every chain. The same happens at iterations 0–1.
    In a 150-iteration warm-up the restart at 100 falls in the half `WarmupRule` checks, and
    its 4 divergences out of 300 draws already make 1.3%, so a short warm-up fails the rule
    by construction. In longer warm-ups the windows grow, so the restarts weigh less.
  - **Dual-averaging overshoot.** The rest come at about 1 per 100 iterations per chain,
    where the step size jumps (0.05–0.6 between neighbouring iterations) before it settles.
    Several land in the same place, A's tail with a high contact rate (57–62) and low drift
    (−0.12 to −0.16), so A's curved contact-rate/drift ridge contributes. That's about 0.9%
    of the warm-up draws, close to the rule's 1% threshold.

  None of this points to a pathology in the posterior. Possible fixes: count divergences in
  `WarmupRule` without the first draw after each window boundary (a summer4 change); use a
  report-config rule with `max_divergence_frac` of about 0.02; reparameterise A's ridge.
- **summer4 `Candidates.save`/`load` mismatch.** `save(path)` writes `path.npz` and
  `path.json`, but `load(path)` reads `path` and `path.json`. They only agree when the path
  already ends in `.npz`, so the runner saves to `joint_mode_candidates.npz`.
- **Tuning was cut short** (section 5.3), so the metric choice rests on one pilot.
- Section 10.2 of `active-tb-landscape.md` still has illustrative numbers measured under
  the upwind rates.
- **The setup phase now dominates `dev_eq`** (about 56 s of 3.1 min): compiling each
  setting's gradient for the callbacks and the equilibrium used for its synthetic truth.
- **The extent grid isn't converged.** At the same parameters the 10×10 grid's equilibrium
  prevalence is 20–25% below the 6×6 grid's (for example 1,504 against 1,952 per 100k at
  contact rate 60, drift 0.2). The 6×6 grid is a modelling choice, not a converged
  discretisation. On 10×10 the equilibrium start costs 12–45 ms per setting against 77–106 ms
  from the seed (prototype, `tools/equilibrium_prototype.py`), with the window solve
  now the larger part.
