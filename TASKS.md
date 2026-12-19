# Development tasks

A catalogue of the work this project needs, grouped by theme. The **Current focus** section is the
ordered path; each task lists what it depends on. Mark tasks done (`[x]`) when they are finished
and checked (see AGENTS.md).

**Project aim:** explain why some TB interventions (especially case-finding) look much more
effective than others, using one data-driven framework calibrated to several settings at once.

**This branch is the natural history stage**: the cohort stage and the progression stage, and
natural history from infection to outcome (`docs/natural-history-stage.md`). The simulation stage
(population model, settings, case-finding) is left for later; its code and tasks are on `main`,
summarised under **Deferred to the simulation stage** below.

## Current focus

1. **The whole pipeline, end to end, on Trauer and Sloot** (development quality, fast runs):
   1. the cohort stage's landscape, at its current fixed values (posterior means);
   2. the progression stage fitted to Trauer and Sloot (D2a), Reichler left out for now;
   3. natural history from infection to outcome from that fit (D4).

   First version running (2026-12-19, `05-ProgressionStage.ipynb`, about a minute): see D2a for what
   it shows.
2. **Finish the cohort stage**: check the fit with the O shares (C8), review (C6), then the long
   run on a remote machine (F6). The long run can go while step 3 is worked on.
3. **Settle the progression stage** (D2b): the decisions in `docs/progression-stage.md` section 8,
   then Reichler (D2c).
4. **Positions on progression** (D6) and how the landscape's uncertainty is carried (D7).
5. **The comparison with Horton et al. and Schwalb et al.**: their structures (D8), then their
   early-disease sources (D5).
6. **Report-quality runs** (F4), figures and the write-up (W1); the self-documenting report (G4).

---

## B. Active-state structure (focus × extent grid)

Design note: `docs/active-tb-landscape.md` (section 13 lists the open questions).

- [ ] **B1. What the dimensions mean.** Done: extent (load) and focus (airway proximity),
  defined as a continuous landscape with the grid as a numerical device. Remaining: choose the
  grid size for reported results, the same for both stages (in the simulation stage, prevalence
  had not converged with the grid: 651, 487 and 391 per 100k on 4 × 4, 5 × 5 and 6 × 6). Mapping
  cells to observables (smear, culture/Xpert, CXR, symptoms) is deferred to the simulation stage,
  except as detection in contact cohorts needs it (D2b).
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
  diffusion. Kept as it is in the natural history stage (drift and share fixed, not estimated); untreated
  extrapulmonary case fatality and duration have no data behind them.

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
  about 0.01). The progression stage fixes the landscape at the cohort stage's posterior means; how its
  uncertainty is carried through is D7.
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
  drifts, grid resolution (the progression stage must use the cohort stage's grid; B1).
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

Method: `docs/progression-stage.md`; structure: `docs/progression-from-infection-structure.md`.

- [ ] **D1. Data.** Collect cohort data on progression after infection: modern contact cohorts
  (Trauer et al. and Sloot et al., the core; Reichler et al. supporting), not historical converter
  cohorts. Reasons: `docs/progression-from-infection-data.md`. Extracted (`tb_acf.latency_data`,
  `04-LatencyCohorts.ipynb`).
- [ ] **D1b. Structure.** General latent structure; everyone enters the highest-risk state; two
  latent states; late route by breakdown (beta), not direct late progression; clearance from
  contained only. This is the structure already in the model.
- [ ] **D2a. Progression stage fit, Trauer and Sloot.** Fit $\pi$ and $\kappa$ (by age), $h$ and
  $\omega$ to the two core studies through the cohort stage's landscape and detection specific to
  contact cohorts, one likelihood per source, with the placeholders as they stand
  (`docs/progression-stage.md` section 9). First version (2026-12-19): `tb_acf.progression_stage.fit`
  (flat priors, NUTS, dense mass matrix) and `tb_acf.natural_history`, run in
  `05-ProgressionStage.ipynb` (4 x 4 grid, 4 x 300 draws, about 40 s). Found: the likelihood has two
  maxima for adults (log-likelihood -511.2 at omega 0.025, a late hazard that decays within about
  two years; -513.8 with slow adult progression and a persistent late hazard, at any omega), and
  omega spreads over most of [0, 1] (adult R-hat 1.14). Children fit both studies closely; adults
  do not: the one adult curve sits between Trauer (2.8% diagnosed by 4.5 years) and Sloot (6.8% by
  2 years), at about 5%. Next: whether the placeholders (D2b; Trauer's censoring and preventive
  therapy especially) explain the adult conflict. Still to add: a command-line runner and saved
  draws, for longer runs.
- [ ] **D2b. Progression stage decisions** (`docs/progression-stage.md` section 8): no offset or an
  offset with baseline screening; preventive therapy (censoring or a protected fraction); Trauer's
  censoring; binomial or beta-binomial; the contact detection rate (one level or one per study).
- [ ] **D2c. Reichler.** Its age mix and selection (TST of 5 mm or more, no preventive treatment)
  represented, then added to the fit. The first maximum-likelihood fit (2026-12-10) showed that
  treating it as adult conflicts with Trauer and Sloot.
- [ ] **D4. Natural history from infection to outcome.** Run the two stages together on a
  cohort of newly infected people: trajectories through every infection state and the
  landscape, under each position on progression that fits the contact cohorts
  (`docs/natural-history-stage.md`, sections 3 and 4).
- [ ] **D5. Horton et al.'s sources on early disease** (Daniels, Madsen, National Tuberculosis
  Institute): read and record them, then check the fitted natural history against them;
  calibrate to them only if that check fails (`docs/natural-history-stage.md`, section 5).
- [ ] **D6. Positions on progression.** Fit with $\omega$ free (flat prior, posterior against
  prior) and at fixed values, 1 (no clearance) and values towards 0 (no late reactivation, the
  limit $h = 0$), each refitted (`docs/progression-stage.md` section 7).
- [ ] **D7. Landscape uncertainty in the progression stage.** Now: the cohort stage's posterior
  means. Options: posterior draws, a summary prior, or a joint fit warm-started from the two
  stages (the reported fit; `docs/natural-history-stage.md` section 6).
- [ ] **D8. Comparison with Horton et al. and Schwalb et al.** Map their states and transitions onto
  this structure and the landscape: which of their positions it contains, which it approximates.

## F. Calibration workflow and runtime

- [ ] **F2. Cache cohort-stage posteriors.** The cohort fit is saved by
  `tools/run_cohort_stage.py` and read by notebook 03 and the progression stage. Remaining: detect when its inputs
  (data, model, grid) have changed and refit, rather than silently reusing a stale fit.
- [ ] **F6. Remote overnight runs.** Run long calibrations (first the cohort-stage fit, to R-hat
  <= 1.01) on a remote machine overnight, using the chunked, resumable runner
  (`tools/run_cohort_stage.py --extend`), and bring the results back.
- [ ] **F4. Report-quality runs**: R-hat ≤ 1.01, enough effective samples, for both stages.

## G. Code organisation and documentation

- [x] **G1. Move model construction into `src/tb_acf/`** (done for the population model, now on
  `main`; the cohort and progression models are built there too).
- [ ] **G2. Keep the notebook explicit** for collaborators: algorithm steps stay visible, and
  helpers move out only when they hide no modelling decision. (Ongoing.)
- [ ] **G3. Tests for structural checks**: flow edges, population conservation, first-step
  flow values, for each new piece of structure. In place for the landscape and the cohort and
  progression models; extend with each new piece. (Ongoing.)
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
  | the stages | cohort stage, progression stage, simulation stage (no stage numbers: the sequence may change); the cohort and progression stages together are the natural history stage | | in prose; module names (`cohort_stage`, `sim_stage`) unchanged |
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

## W. Write-up

- [ ] **W1. Figures and text** for the natural history stage: the outputs listed in
  `docs/natural-history-stage.md` section 4, with findings written after the runs.

## Deferred to the simulation stage

On `main` (code and full task descriptions there). Decided: one setting, Ca Mau (the ACT3 trial
site), with Vietnam's national calibration targets.

- **Population model** (A1-A7): multiple settings (done, to be reduced to one), age stratification,
  mixing, demography, starting state, passive detection and treatment (done), richer outputs.
- **Screening** (B4): how each case-finding tool sees the landscape (`docs/case-detection.md`).
- **Settings and data** (E1-E3): Ca Mau's targets and the ACT3 intervention.
- **Calibration** (F1, F3, F5): the joint fit's configurations, warm start and runtime.
- **Link to the natural history stage** (D3): the landscape's and progression's posteriors as the
  simulation stage's priors.
- **Synthesis** (H1): counterfactual comparisons of case-finding.
