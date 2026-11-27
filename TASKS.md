# Development tasks

A catalogue of the work this project needs, grouped by theme. It is not an ordered plan: the
**Current focus** section says what we are working on now, and each task lists what it
depends on. Mark tasks done (`[x]`) when they are finished and checked (see AGENTS.md).

**Project aim:** explain why some TB interventions (especially case-finding) look much more
effective than others, using one data-driven framework calibrated to several settings at once.

## Current focus

- **Pause point.** The active-TB landscape (drift-diffusion, Scharfetter-Gummel rates) and
  the two-stage calibration workflow (cohort stage → multi-setting sim stage, mode finding,
  Laplace-started NUTS, dev/report configurations) are settled. See
  `docs/active-tb-landscape.md` and `docs/multisetting-demo.md`.
- Next: age stratification (A2), so the population models show where the project is
  heading.
- Self-documenting report (G4): template to come.

---

## A. Population model structure

- [x] **A1. Multiple settings.** Three synthetic settings (A, B, C), each with its own
  model build, time window, targets and `BayesianModel`; the joint model sums their
  log-likelihoods (`tb_acf.sim_stage`, `docs/multisetting-demo.md`). Decided: `contact_rate`
  is setting-specific (independent log-Normal priors); `extent_drift_airway` is
  setting-specific but hierarchical, drawn from the between-cohort distribution whose
  hyperparameters come from the cohort stage; the other landscape parameters are shared and
  fixed. Real settings replace the synthetic ones under E1–E2.
- [ ] **A2. Age stratification.** Age bands with ageing flows, age-specific death rates and
  age-specific natural history (children vs adults: progression, infectiousness). Templates
  exist (`../tb_macroeconomics`). Step 1 done: optional `age_breakpoints` (0, 5, 15) in
  `build_population_model`, with ageing via `TraitChain.from_breakpoints`, births into
  Mtb-naive age 0, background death the same in every band. It reproduces the model
  without age (tests). Available to the settings and
  the calibration (`age_breakpoints`, config `dev_age`). Next: age-specific TB behaviour, outputs by age, and a dev fit to
  measure runtime.
- [ ] **A3. Heterogeneous mixing.** Age-structured contact matrices by setting; later
  perhaps household or risk-group mixing. Depends on A2.
- [ ] **A4. Demography.** Births and age-specific mortality over time, population growth,
  each setting's real population size. Depends on A1, A2. Done for the death rates and the
  population size (`tb_acf.sim_stage.demography`, ported from `../tb_macroeconomics`): UN WPP
  2024 population and deaths by single age (`pixi run download-demography`,
  `data/un_demography_<stamp>.csv`); age-specific, time-varying death rates; births = the
  model's deaths + dP/dt of the UN 1 January totals (backcast geometrically before 1950), so
  the population follows the data; `Demography.from_un` raises if the data would need negative
  births (`build_population_model(..., demography=)`, config `dev_demog`, notebook 05). Still
  open: the oldest band's death rate (tb_macroeconomics doubles it); births by age of mother and
  migration by age (the age structure is close to the UN's by 2025 but not before); each real
  setting's country and start year (E1).
- [ ] **A5. Burn-in / starting state.** Every setting runs from a seed at time 0 to the
  end of its window. An equilibrium start (each setting at its endemic equilibrium just
  before its observations) was tried and removed: it assumes a constant population, which
  demography (A4) breaks, and seeding several years into the epidemic is planned instead.
  It is in git history (`tb_acf.sim_stage.equilibrium`, before the `demographics` branch
  removed it).
- [ ] **A6. Passive case detection and treatment.** Done (`tb_acf.sim_stage.health_system`,
  `docs/case-detection.md`): detection at r(t) x^k (a + (1 - a) y) with tb_macroeconomics'
  historical scale-up, treatment outcomes as in tb_macroeconomics, and a `notifications` output.
  Remaining: priors or estimation for k and the rates, outcomes that change over time,
  notifications as a target, each setting's own scale-up, and re-measuring the numbers quoted in
  `docs/multisetting-demo.md` and `04-SimStage.ipynb` (measured before detection).
- [ ] **A7. Richer outputs.** So far: prevalence, TB mortality and far-advanced share. Still
  needed: prevalence by age and by active-state category (such as smear, culture,
  CXR-abnormal, symptomatic), incidence, notifications and case-finding yield. The outputs
  need to match what prevalence surveys and case-finding programmes actually measured.
  Depends on B1 for the categories.

## B. Active-state structure (focus × extent grid)

Design note: `docs/active-tb-landscape.md` (section 13 lists the open questions).

- [ ] **B1. What the dimensions mean.** Done: extent (load) and focus (airway proximity),
  defined as a continuous landscape with the grid as a numerical device. Remaining: map
  cells to observables (smear, culture/Xpert, CXR, symptoms, subclinical TB), and choose the
  grid size for reported results (population outputs have not converged with the grid:
  setting A's prevalence is 651, 487 and 391 per 100k on 4 × 4, 5 × 5 and 6 × 6).
- [x] **B2. Parameterisation.** Drift-diffusion with five parameters (`extent_drift_extrapul`,
  `extent_drift_airway`, `extent_diffusion`, `focus_diffusion`, `airway_pull`), entry and
  healing at column 1, death as the rightward move out of the last column, focus edges as
  walls. Possible extensions, only if the data require them, are in the design note §13.6.
- [ ] **B3. Entry and exit cells.** Entry decided (column 1, uniform across focus).
  Remaining: what "diagnosed" corresponds to in the grid, and where people go after healing
  (recovered stage or back to incipient).
- [ ] **B4. How screening tools see the grid.** Give each case-finding tool a sensitivity
  for each cell (CXR probably follows extent, sputum tests follow focus, symptom screening
  follows ...). This is probably the core of the intervention question.
  Form decided in `docs/case-detection.md`: sensitivity $s\,x^k\,(a + (1-a)\,y)$ per
  algorithm; mapping to observables still needed to estimate it.

## C. Natural history from closed cohorts (untreated TB)

- [x] C1. Hierarchical fit to the 41 smear-positive Ragonnet cohorts, with cohort-level
  `extent_drift_airway` integrated out on a grid (replacing the earlier cohort-level
  `mu_tb`). Current fit: `results/cohort_stage/sg_1000x2500`.
- [ ] **C2. Smear-negative cohorts** (19 in the data). Depends on B1/B3: they differ from
  smear-positive cohorts only in where they start in the grid (closed band,
  0.2 <= y < 0.6, already available from `occupancy_start`).
- [ ] **C3. Free more natural-history parameters.** `extent_diffusion` is fixed at 0.13
  from a profile likelihood; `extent_drift_extrapul`, `focus_diffusion` and `airway_pull`
  are fixed at illustrative values. Freeing `extent_diffusion` costs about ten times more
  per likelihood evaluation. Depends on C2 and prevalence-survey data (E2).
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
- [ ] **D3. Link to the population model** through the cohort-stage summary, as for
  `extent_drift_airway` (`CohortStageSummary`).

## E. Settings and data

- [ ] **E1. Choose the 2–3 settings.** Places where case-finding was done and has good data.
- [ ] **E2. Collect targets for each setting**: prevalence surveys (by age and by
  smear/symptom/CXR category), notifications, case-finding yield over rounds, population
  and demography.
- [ ] **E3. Intervention implementation.** Describe each setting's case-finding as
  time-varying screening flows: coverage, tools, rounds, linkage to treatment. Depends on
  B4, A6.

## F. Calibration workflow and runtime

- [x] **F1. Development vs report settings.** `Config` with `dev`, `dev_age` and `report`
  configurations, `--set KEY=VALUE` overrides and `--init` warm starts
  (`tools/run_sim_stage.py`; `docs/multisetting-demo.md` §6). `dev` (4 × 4 grid, stop at
  R-hat < 1.2 and ESS ≥ 40) runs the joint fit in about 3 minutes, `dev_age` in about 7.
- [ ] **F2. Cache stage-1 posteriors.** The cohort fit is saved by
  `tools/run_cohort_stage.py` and read by the sim stage. Remaining: detect when its inputs
  (data, model, grid) have changed and refit, rather than silently reusing a stale fit.
- [x] **F3. Mass matrix and warm start for the joint fit.** Multi-start mode finding (Adam
  or damped Newton), Laplace metric at the mode as NUTS's starting mass matrix, chains
  started from the optimiser's end points.
- [ ] **F4. Report-quality runs**: R-hat ≤ 1.01, enough effective samples. The `report`
  configuration exists but has not been run.
- [ ] **F5. Profile runtime** as structure is added (age × grid × settings), and decide
  where batching or a coarser solver step is needed. Timings are in
  `docs/multisetting-demo.md` §6. With the seed start on 4 × 4, three age groups (0, 5, 15;
  TB the same at every age) take the dev joint fit from 187 s to 412 s (warm-up 66 → 177 s,
  sampling 43 → 92 s). Compiling, not gradients, is most of the dev runtime.

## G. Code organisation and documentation

- [x] **G1. Move population-model construction into `src/tb_acf/`**
  (`build_population_model`, `build_setting`), with tests in `tests/test_population.py`.
- [ ] **G2. Keep the notebook explicit** for collaborators: algorithm steps stay visible, and
  helpers move out only when they hide no modelling decision. (Ongoing.)
- [ ] **G3. Tests for structural checks**: flow edges, population conservation, first-step
  flow values, for each new piece of structure. In place for the landscape, the population
  model and the settings; extend with each new piece (A2 next). (Ongoing.)
- [ ] **G4. Self-documenting report.** Generate a PDF with Quarto, through the notebooks,
  from the docstrings of the functions that make up the code, so the method document is
  the code's own documentation and cannot drift from it. Builds on the parameter registry
  (`parameters.py`) and the tier-1 docstrings. Follow the existing template (to be
  shared) rather than designing one.

## H. Synthesis

- [ ] **H1. Counterfactual comparisons.** With all settings calibrated, swap case-finding
  strategies, setting features and natural history between settings, to find what
  explains the differences in effectiveness.
