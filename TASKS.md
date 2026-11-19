# Development tasks

A catalogue of the work this project needs, grouped by theme. It is not an ordered plan: the
**Current focus** section says what we are working on now, and each task lists what it
depends on. Mark tasks done (`[x]`) when they are finished and checked (see AGENTS.md).

**Project aim:** explain why some TB interventions (especially case-finding) look much more
effective than others, using one data-driven framework calibrated to several settings at once.

## Current focus

- Multi-setting structure for the population model (A1), with dummy targets.
- Then age stratification (A2), so the population models show where the project is heading.

---

## A. Population model structure

- [ ] **A1. Multiple settings.** Calibrate to 2–3 settings at once. Each setting has its own
  population size, time window, demography, targets and setting-specific parameters (such
  as contact rate). Natural-history parameters are shared. Each setting's log-likelihood is a
  separate function, summed in the joint model. Start with two dummy settings and dummy
  targets.
  - Decide which parameters are shared and which are setting-specific (and whether
    setting-specific ones are hierarchical, like the cohort `mu_tb`).
  - Each setting runs over its own time window, so runs can't be batched by simply
    stacking settings.
- [ ] **A2. Age stratification.** Age bands with ageing flows, age-specific death rates and
  age-specific natural history (children vs adults: progression, infectiousness). Templates
  exist.
- [ ] **A3. Heterogeneous mixing.** Age-structured contact matrices by setting; later
  perhaps household or risk-group mixing. Depends on A2.
- [ ] **A4. Demography.** Births and age-specific mortality over time, population growth,
  each setting's real population size. Depends on A1, A2.
- [ ] **A5. Burn-in / starting state.** Run to equilibrium (or use a historical burn-in)
  before each setting's analysis window, so that starting values don't drive the results.
- [ ] **A6. Passive case detection and treatment.** There is no diagnosis or treatment yet.
  Add detection rates that depend on the active-state cell (such as symptoms), treatment
  outcomes and notifications. Without this, notifications can't be used as a target.
- [ ] **A7. Richer outputs.** Prevalence by age and by active-state category (such as smear,
  culture, CXR-abnormal, symptomatic), incidence, notifications, TB deaths, and case-finding
  yield. The outputs need to match what prevalence surveys and case-finding programmes
  actually measured.

## B. Active-state structure (focus × extent grid)

This needs design thinking before code. Write a short design note first.

- [ ] **B1. What the dimensions mean.** Say what pulmonary focus and extent stand for, and
  how each grid cell maps to things we can observe (smear, culture/Xpert, CXR, symptoms,
  subclinical TB). Choose the grid size.
- [ ] **B2. Parameterisation.** Decide how transitions within the active state are
  parameterised: do rates vary by cell, how many free parameters are there, which can the
  data identify? Decide whether death and recovery depend on both dimensions. (At present
  focus affects only infectiousness: death comes only from high extent and recovery only
  from low extent.)
- [ ] **B3. Entry and exit cells.** Decide which cells progression from infection lands in
  (currently low extent, split between low and high focus), and what "diagnosed"
  corresponds to in the grid.
- [ ] **B4. How screening tools see the grid.** Give each case-finding tool a sensitivity
  for each cell (CXR probably follows extent, sputum tests follow focus, symptom screening
  follows ...). This is probably the core of the intervention question.

## C. Natural history from closed cohorts (untreated TB)

- [x] C1. Hierarchical fit to the 41 smear-positive Ragonnet cohorts, with cohort-level
  `mu_tb` integrated out on a grid.
- [ ] **C2. Smear-negative cohorts** (19 in the data). Depends on B1/B3: they differ from
  smear-positive cohorts only in where they start in the grid.
- [ ] **C3. Free more natural-history parameters** (self-recovery, transitions within the
  grid). Depends on B2.
- [x] **C4. Cohort starting state.** Cohorts start from steady-state prevalence of untreated
  TB restricted to a focus band (`occupancy_start`): open (smear-positive) at y >= 0.6,
  closed (smear-negative) at 0.2 <= y < 0.6, extrapulmonary below 0.2 dropped. Thresholds
  arbitrary; the implied open share (56-66% of pulmonary) is close to the three studies
  reporting both (47-68%).

## D. Progression from infection to active TB

- [ ] **D1. Data.** Collect cohort data on progression after infection (such as studies of
  household contacts).
- [ ] **D2. Hierarchical fit.** Fit the latency parameters (containment, breakdown,
  clearance, progression) with the same per-source likelihood and grid-integration approach
  as C1, between-study heterogeneity included.
- [ ] **D3. Link to the population model** through the two-stage prior or the joint model,
  as for `mu_tb`.

## E. Settings and data

- [ ] **E1. Choose the 2–3 settings.** Places where case-finding was done and has good data.
- [ ] **E2. Collect targets for each setting**: prevalence surveys (by age and by
  smear/symptom/CXR category), notifications, case-finding yield over rounds, population
  and demography.
- [ ] **E3. Intervention implementation.** Describe each setting's case-finding as
  time-varying screening flows: coverage, tools, rounds, linkage to treatment. Depends on
  B4, A6.

## F. Calibration workflow and runtime

- [ ] **F1. Development vs report settings.** One switch for MCMC length, `dt`, grid size,
  and running a subset of settings, so the notebook stays fast while developing.
- [ ] **F2. Cache stage-1 posteriors.** Save cohort fits (idata) to disk and reload them
  unless their inputs change, so work on the population model doesn't refit the cohorts.
- [ ] **F3. Mass matrix and warm start for the joint fit** (noted in the notebook, not yet
  used).
- [ ] **F4. Report-quality runs**: R-hat ≤ 1.01, enough effective samples.
- [ ] **F5. Profile runtime** as structure is added (age × grid × settings), and decide
  where batching or a coarser solver step is needed.

## G. Code organisation

- [ ] **G1. Move population-model construction into `src/tb_acf/`** (for example
  `build_population_model(setting)`) with a test that compiles and runs it. Needed for A1.
- [ ] **G2. Keep the notebook explicit** for collaborators: algorithm steps stay visible, and
  helpers move out only when they hide no modelling decision.
- [ ] **G3. Tests for structural checks**: flow edges, population conservation, first-step
  flow values, for each new piece of structure.

## H. Synthesis

- [ ] **H1. Counterfactual comparisons.** With all settings calibrated, swap case-finding
  strategies, setting features and natural history between settings, to find what
  explains the differences in effectiveness.
