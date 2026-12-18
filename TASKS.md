# Development tasks

A catalogue of the work this project needs, grouped by theme. It is not an ordered plan: the
**Current focus** section says what we are working on now, and each task lists what it
depends on. Mark tasks done (`[x]`) when they are finished and checked (see AGENTS.md).

**Project aim:** explain why some TB interventions (especially case-finding) look much more
effective than others, using one data-driven framework calibrated to several settings at once.

**This branch is paper 1**, natural history from infection to outcome (`docs/paper-plan.md`).
Tasks for the population model, settings and case-finding (sections A, E and H, D3, and parts of B
and F) are for paper 2 and are kept here for reference; their code is on `main`.

## Current focus

- **Pause point.** The active-TB landscape (drift-diffusion, Scharfetter-Gummel rates) and
  the cohort stage's calibration are settled. See `docs/active-tb-landscape.md` and
  `docs/cohort-stage.md`. The plan for the papers is `docs/paper-plan.md`.
- **Finishing the cohort stage**, in this order:
  1. Review the algorithm as the one to run for this part of the project (C6;
     `docs/cohort-stage.md` is the method in one place). Done so far: beta-binomial likelihood,
     extrapulmonary disease as its own row (B5), threshold re-set on the pulmonary axis.
  2. Cohort background mortality as Ragonnet et al. did it (C5): done.
  3. A long calibration run overnight on a remote machine (F6).
  4. Switch the documentation to the approach used previously (G4).
  5. Terminology: symbols and names reconciled (G5): done.
  6. Anchor the focus axis: the three studies' O shares in the likelihood (C8), then a test fit,
     checking the O cohorts' early deaths, before the long run (3).
- Then: the progression stage's fit (D2), natural history from infection to outcome under each
  position on progression (D4), and the Horton et al. sources (D5).
- Self-documenting report (G4): template to come.

---

## A. Population model structure

*Paper 2: the simulation stage is on `main`, not on this branch.*

- [x] **A1. Multiple settings.** Three synthetic settings (A, B, C), each with its own
  model build, time window, targets and `BayesianModel`; the joint model sums their
  log-likelihoods (`tb_acf.sim_stage`, `docs/multisetting-demo.md`). Decided: `contact_rate`
  is setting-specific (independent log-Normal priors); `extent_drift_open` is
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
- [ ] **A7. Richer outputs.** So far: prevalence, TB mortality and far-advanced share. Note:
  `prevalence_per_100k` counts every active compartment, extrapulmonary included, which a
  prevalence survey would not find; survey targets should count pulmonary disease only. Still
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
- [x] **B2. Parameterisation.** Drift-diffusion with five parameters (`extent_drift_extrapulmonary`,
  `extent_drift_open`, `extent_diffusion`, `focus_diffusion`, `focus_drift`), entry and
  healing at column 1, death as the rightward move out of the last column, focus edges as
  walls. Possible extensions, only if the data require them, are in the design note §13.6.
- [ ] **B3. Entry and exit cells.** Entry decided (column 1, uniform across focus).
  Remaining: what "diagnosed" corresponds to in the grid, and where people go after healing
  (recovered stage or back to incipient).
- [x] **B5. Extrapulmonary disease as its own focus row** (`docs/active-tb-landscape.md` section
  3.1): the focus axis is pulmonary only; the extrapulmonary row has its own extent drift
  (`extent_drift_extrapulmonary`, fixed so that it is about 17% of passive detections in the demo
  settings) and share of incidence, and exchanges with the first pulmonary row by focus
  diffusion. Remaining: refine its drift per setting from notifications by site (E2); untreated
  extrapulmonary case fatality and duration have no data behind them.
- [ ] **B4. How screening tools see the grid.** Give each case-finding tool a sensitivity
  for each cell (CXR probably follows extent, sputum tests follow focus, symptom screening
  follows ...). This is probably the core of the intervention question.
  Form decided in `docs/case-detection.md`: sensitivity $s\,x^k\,(a + (1-a)\,y)$ per
  algorithm; mapping to observables still needed to estimate it.

## C. Natural history from closed cohorts (untreated TB)

Method: `docs/cohort-stage.md`.

- [x] C1. Hierarchical fit to the Ragonnet cohorts, replacing the earlier cohort-level
  `mu_tb`. Now: each cohort at its own two extent drifts, moved by one shared cohort effect,
  sampled by NUTS (the earlier grid integration over `extent_drift_open` is gone). Current
  fit: `results/cohort_stage/nuts_200x200` (development quality, R-hat <= 1.09).
- [x] **C2. C cohorts** (19). They differ from O cohorts only in
  where they start (the closed focus band).
- [x] **C3. Free the natural-history parameters.** All five landscape parameters are
  estimated (`extent_diffusion` with a lognormal prior, because the grid hides values below
  about 0.01). Remaining: the simulation stage takes only `extent_drift_open`'s hyperparameters as
  priors and fixes the rest at cohort-stage posterior means; it should take their joint posterior.
- [x] **C5. Cohort background mortality as in Ragonnet et al.** Done
  (`tb_acf.cohort_stage.background_mortality`, `docs/cohort-stage.md` section 7): each cohort's
  rate fixed at all-cause mortality (the centre of their prior: age- and sex-weighted England
  and Wales life tables, or 0.01) minus population TB mortality (their exponential decline,
  averaged over the recruitment years), their quirks included; it replaces the single
  single rate shared by every cohort. Refitted with the long run (F6).
- [ ] **C7. Baart de la Faille's cohorts (open question; kept as they are for now).** Tiemersma et
  al. (PLoS ONE 2011) describe three groups by sputum smear at admission and before discharge:
  positive/positive (534), positive/negative (597), negative/negative (2,484; 30% of these were
  culture-positive in 1936). Ragonnet et al.'s four "smear-positive" Baart cohorts total 534 and
  their four "smear-negative (smear_unsure)" ones 597: the latter were smear-positive at
  admission and became negative during their sanatorium stay. So (i) we start those four in the
  closed band although they were open at diagnosis; (ii) both groups are defined by smear status
  at discharge, i.e. by their later course; (iii) the threshold check's 47% open for Baart is
  534 / (534 + 597), whereas the open share at admission was about 1,131 / 3,615 = 31% (Magnusson
  48% and Fuerth 68% look right). Kept as Ragonnet et al. used them, for consistency with their
  analysis (CID 2021; and the Epidemics paper). To resolve properly: Baart de la Faille RL (1939),
  Onderzoek naar de resultaten der tuberculosebehandeling in het sanatorium "Berg en Bosch",
  thesis, Utrecht (does follow-up start at admission or discharge?), and a conversation with
  Romain Ragonnet. Options then: start the positive/negative cohorts in the open band, drop all
  eight, or keep them with the caveat.
- [ ] **C6. Review the cohort-stage algorithm** as final for this part of the project. Done: the
  likelihood is beta-binomial on the deaths between reports (as Ragonnet et al., with a shared
  overdispersion); `OPEN_FOCUS_MIN` re-set (0.7 on the pulmonary axis) to match the
  open share of the three studies; extrapulmonary disease is its own row (B5). Remaining: check
  the test fit, then the long run (F6). Still open (`docs/cohort-stage.md` section 11): correlated
  drifts, grid resolution (the simulation stage should use the cohort stage's grid for reported runs).
- [x] **C4. Cohort starting state.** Cohorts start from steady-state prevalence of untreated
  TB restricted to a focus band (`occupancy_start`): open (smear-positive) at y >= 0.6,
  closed (smear-negative) at 0.2 <= y < 0.6, extrapulmonary below 0.2 dropped. Thresholds
  arbitrary; with the current fit the implied open share is 75-88% of pulmonary prevalence,
  against 47-68% in the three studies reporting both (C6).
- [ ] **C8. Anchor the focus axis with the studies' O shares.** The development fit to the cohort
  curves alone (`results/cohort_stage/dev_100x100`, 2026-12-01) left the focus axis unidentified:
  `focus_diffusion` at the bottom of its prior (median 0.0009), `focus_drift` 0.36-0.98, and 79-82%
  of pulmonary prevalence O (25-31% of all prevalence extrapulmonary) against 47-68% in the three
  studies. It also had the typical O cohort dying too slowly early (28% dead by 2 years against 41%
  observed; 14 of 177 O reports above the predictive band). Done: the three studies' O and C patient
  counts are in the likelihood (`CohortLikelihood.open_share_loglik`, beta-binomial at the typical
  cohort, own overdispersion `open_share_overdispersion` with a flat prior; `docs/cohort-stage.md`
  section 6). Next: a development fit, then check the O share, `focus_diffusion`, `focus_drift`, the
  extrapulmonary share, and the O cohorts' early deaths. If the early deaths are still too slow,
  consider starting O cohorts from people newly in the O band rather than the band's long-run mix.

## D. Progression from infection to active TB

- [ ] **D1. Data.** Collect cohort data on progression after infection: modern contact cohorts
  (Trauer et al., Sloot et al.; Reichler et al. supporting), not historical converter cohorts.
  Reasons: `docs/progression-from-infection-data.md`.
- [ ] **D1b. Structure.** General latent structure; everyone enters the highest-risk state; two
  latent states; late route by breakdown (beta), not direct late progression; clearance from contained only. This
  is the structure already in the model:
  `docs/progression-from-infection-structure.md`.
- [ ] **D2. Progression stage.** Fit the progression parameters (sampled as $\pi$, $\kappa$, $h$,
  $\omega$) to the contact cohorts through the cohort stage's landscape and detection specific to
  contact cohorts, with one likelihood per source. Method and open decisions (detection, children
  and the adult landscape, time from infection to time zero, age): `docs/progression-stage.md`.
- [ ] **D3. Link to the population model** (paper 2, on `main`) through the cohort-stage
  summary, as for `extent_drift_open` (`CohortStageSummary`, removed on this branch).
- [ ] **D4. Natural history from infection to outcome.** Run the two stages together on a
  cohort of newly infected people: trajectories through every infection state and the
  landscape, under each position on progression that fits the contact cohorts
  (`docs/paper-plan.md`, sections 3 and 4).
- [ ] **D5. Horton et al.'s sources on early disease** (Daniels, Madsen, National Tuberculosis
  Institute): read and record them, then check the fitted natural history against them;
  calibrate to them only if that check fails (`docs/paper-plan.md`, section 5).

## E. Settings and data

*Paper 2. Decided: one setting, Ca Mau (the ACT3 trial site), with Vietnam's national
calibration targets (`docs/paper-plan.md`).*

- [ ] **E1. Choose the 2–3 settings.** Places where case-finding was done and has good data.
- [ ] **E2. Collect targets for each setting**: prevalence surveys (by age and by
  smear/symptom/CXR category), notifications, case-finding yield over rounds, population
  and demography.
- [ ] **E3. Intervention implementation.** Describe each setting's case-finding as
  time-varying screening flows: coverage, tools, rounds, linkage to treatment. Depends on
  B4, A6.

## F. Calibration workflow and runtime

- [x] **F1. Development vs report settings** (simulation stage, on `main`). `Config` with `dev`, `dev_age` and `report`
  configurations, `--set KEY=VALUE` overrides and `--init` warm starts
  (`tools/run_sim_stage.py`; `docs/multisetting-demo.md` §6). `dev` (4 × 4 grid, stop at
  R-hat < 1.2 and ESS ≥ 40) runs the joint fit in about 3 minutes, `dev_age` in about 7.
- [ ] **F2. Cache cohort-stage posteriors.** The cohort fit is saved by
  `tools/run_cohort_stage.py` and read by notebook 03 and the progression stage. Remaining: detect when its inputs
  (data, model, grid) have changed and refit, rather than silently reusing a stale fit.
- [x] **F3. Mass matrix and warm start for the joint fit** (simulation stage, on `main`). Multi-start mode finding (Adam
  or damped Newton), Laplace metric at the mode as NUTS's starting mass matrix, chains
  started from the optimiser's end points.
- [ ] **F6. Remote overnight runs.** Run long calibrations (first the cohort-stage fit, to R-hat
  <= 1.01) on a remote machine overnight, using the chunked, resumable runner
  (`tools/run_cohort_stage.py --extend`), and bring the results back.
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
- [x] **G5. Terminology: one word per concept, symbols built from it, code names spelling out the
  symbols.** Agreed with the user (2026-12-01); done 2026-12-02 (code, tests, golden-value keys,
  docs, notebooks, the test fit's saved draws). The cohort type is `CohortData.cohort_type`
  (`"O"`/`"C"`, from `smear_status` by `COHORT_TYPES`). Prose introduces the two pulmonary ends once, conceptually: what Tiemersma et al. map to
  smear-positive and smear-negative, historically mostly called "open" and "closed", then uses
  **O** and **C** throughout (do not keep repeating "open"/"closed" or "smear-positive/negative"
  in prose; O looking like zero is fine). Code names spell the words out where a bare letter
  would be unreadable. Mapping (current -> new):

  | Concept | Current | Symbol | Code |
  |---|---|---|---|
  | extent drift, airway end (y = 1) | $v_\text{high}$, `extent_drift_airway` | $v_O$ | `extent_drift_open` |
  | extent drift, other pulmonary end (y = 0) | $v_\text{low}$, `extent_drift_parenchyma` | $v_C$ | `extent_drift_closed` |
  | extent drift, extrapulmonary row | $v_\text{EP}$, `extent_drift_extrapul` | $v_E$ | `extent_drift_extrapulmonary` |
  | pull towards the airways | $c$, `airway_pull` | $v_F$ ($v_y = v_F x$) | `focus_drift` |
  | diffusions | $D_x$, $D_y$ | unchanged | unchanged |
  | extrapulmonary share of incidence | `extrapulmonary_share` | $s_E$ | unchanged |
  | extrapulmonary row trait and width | `ep`, `EP_TRAIT`, `EP_WIDTH` | $w_E$ | `extrapulmonary`, `EXTRAPULMONARY_TRAIT`, `extrapulmonary_width()` (from the share) |
  | "extrapulmonary" generally | extrapul, EP, ep | $E$ | `extrapulmonary` |
  | between-cohort means | $\mu_\text{high}$, `airway_drift_mean`; `parenchyma_drift_mean` | $\bar v_O$, $\bar v_C$ | `extent_drift_open_mean`, `extent_drift_closed_mean` |
  | between-cohort SDs | $\sigma_\text{high}$, `airway_drift_between_sd`; `parenchyma_drift_between_sd` | $\sigma_O$, $\sigma_C$ | `extent_drift_open_sd`, `extent_drift_closed_sd` |
  | each cohort's drifts (deterministic sites) | `airway_drift`, `parenchyma_drift` | $v_{O,i}$, $v_{C,i}$ | `extent_drift_open`, `extent_drift_closed` (one per cohort) |
  | cohort effect | `cohort_z`; the simulation stage `airway_drift_z_<s>` | $z_i$ | `z`; `z_<s>` |
  | overdispersion | `cohort_overdispersion` | $\rho$ | `overdispersion` |
  | background mortality | $\mu_i$, `BACKGROUND`, `cohort_background_mortality_rate`, "non-TB mortality" | $\mu_i$ (free once means are $\bar v$) | `background_mortality_rate` (the simulation stage's name) |
  | all-cause, population TB mortality | $\psi_i$, $\pi_i$; `all_cause`, `population_tb` | unchanged | `all_cause_mortality_rate`, `population_tb_mortality_rate` |
  | cohort types | smear-positive/negative, open/closed | O, C cohorts | data column `smear_status` stays (Ragonnet's label: positive = O, negative = C); `SMEAR_FOCUS_BANDS` keyed O/C |
  | threshold between them | `SMEAR_POSITIVE_FOCUS_MIN` | $y_O$ | `OPEN_FOCUS_MIN` |
  | the stages | cohort stage, progression stage, simulation stage (no stage numbers: the sequence may change) | | in prose; module names (`cohort_stage`, `sim_stage`) unchanged |
  | the landscape | landscape, active course | | "landscape" in prose; module name unchanged |

  Also rename `CohortStageSummary`'s fields to match (`airway_drift_mean_loc` -> `extent_drift_open_mean_loc`, ...),
  and the sim stage's sites (`extent_drift_airway_<s>` -> `extent_drift_open_<s>`).
- [ ] **G4. Self-documenting report** (also: switch the documentation to this approach,
  starting with the cohort stage's `docs/cohort-stage.md`). Generate a PDF with Quarto, through the notebooks,
  from the docstrings of the functions that make up the code, so the method document is
  the code's own documentation and cannot drift from it. Builds on the parameter registry
  (`parameters.py`) and the tier-1 docstrings. Follow the existing template (to be
  shared) rather than designing one.
- [ ] **G6. Terminology: "latency" becomes "progression" (from infection)**, in code, docs,
  notebooks and parameter descriptions, with the next round of code changes (the `latency`
  branch's `latency_data.py`, `extract_latency_cohorts.py` and `04-LatencyCohorts.ipynb` included).
  "Active" stays: it means macroscopic pathology. In papers, say "infection states" and "TB
  disease", and avoid "latent TB infection" (`docs/progression-from-infection-structure.md`).

## H. Synthesis

*Paper 2 and beyond.*

- [ ] **H1. Counterfactual comparisons.** With all settings calibrated, swap case-finding
  strategies, setting features and natural history between settings, to find what
  explains the differences in effectiveness.
