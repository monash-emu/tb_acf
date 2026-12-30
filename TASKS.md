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
2. **Finish the cohort stage**: structure settled (C6); the intermediate run (R-hat < 1.05, both
   main analyses), then the long run (F6), locally or on a remote machine. The long run can go while step 3 is worked on.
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
  3.1): the focus axis is pulmonary only; the extrapulmonary row has its own extent drift and
  diffusion, its share of incidence, and becomes pulmonary at a constant rate (2026-12-29; it used
  to exchange with the first pulmonary row by focus diffusion, which the cohorts put near zero).
  All four fixed in the natural history stage, as placeholders: an extrapulmonary entrant has a
  20% chance of TB death (as smear-negative pulmonary TB), a 10% chance of becoming pulmonary,
  and it is 20% of prevalence, its share of entry (v_E -0.38, D_E 0.30, k_E 0.16 per year). There
  are no cohort data on untreated extrapulmonary TB; to revisit in the progression and simulation
  stages. Pulmonary TB after resolved pleurisy (Roper and Waring 1955) is relapse after recovery,
  for the simulation stage.

## C. Natural history from closed cohorts (untreated TB)

Method: `docs/cohort-stage.md`.

- [x] C1. Hierarchical fit to the Ragonnet cohorts, replacing the earlier cohort-level
  `mu_tb`. Now: each cohort at its own two extent drifts, its cohort effect moving the drift at its own
  end (2026-12-27; moving both by one effect left a ridge between the two SDs),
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
- [ ] **C7. Baart de la Faille's cohorts.** Tiemersma et al. (PLoS ONE 2011) describe three groups
  by sputum smear at admission and before discharge: positive/positive (534), positive/negative
  (597), negative/negative (2,484; 30% of these were culture-positive in 1936). Ragonnet et al.'s
  four "smear-positive" Baart cohorts are the first group and their four "smear-negative
  (smear_unsure)" ones the second, so the split is by later course (two-year deaths 43-55% against
  2-13%). Decided (2026-12-26): each period's two cohorts pooled into one O cohort, the patients as
  at admission (`tb_acf.cohort_stage.data.pool_baart`); negative/negative not used (no mortality
  series in Ragonnet et al.'s data); no O share from Baart. A departure from Ragonnet et al., to
  mention to Romain Ragonnet. Still open: does follow-up start at admission or discharge? (Baart de
  la Faille RL (1939), Onderzoek naar de resultaten der tuberculosebehandeling in het sanatorium
  "Berg en Bosch", thesis, Utrecht.)
- [ ] **C6. Review the cohort-stage algorithm** as final for this part of the project. Done: the
  likelihood is beta-binomial on the deaths between reports (as Ragonnet et al., with a shared
  overdispersion); extrapulmonary disease is its own row (B5); structure settled (2026-12-26, from
  pooled-optimisation checks): pulmonary entry into the first row (C end), cohorts start as patients
  at diagnosis (hazard r x, r = 0 and r estimated as the two main analyses), `OPEN_FOCUS_MIN` 0.5 as
  a convention (0.6-0.8 checked), `focus_drift` prior Uniform(0, 5) (Uniform(0, 2) cut into the posterior), Baart pooled (C7), 6 x 6 grid
  (8 x 8 checked). Remaining: the intermediate run (R-hat < 1.05), then the long run (F6), with the
  landscape figure (Coussens orientation: low focus at the top) at each. Still open (`docs/cohort-stage.md` section 11): correlated
  drifts, grid resolution (the progression stage must use the cohort stage's grid; B1).
- [ ] **C9. Coarser grids, for simpler models** (`docs/cohort-stage.md` section 11): the same model on 2 x 2
  and 4 x 4 pulmonary grids, reported as compartment rates. The drifts estimated are now at the middles of the C and O
  halves, on every grid. Done (2026-12-29): 2 x 2 with and
  without extrapulmonary disease, 4 x 4 without. Planned: 4 x 4 with extrapulmonary disease; both 6 x 6 runs
  again, with the new drifts. To decide: which grid to offer as the simple version (4 x 4 is close to 6 x 6;
  on 2 x 2 the C row's rates are barely identified and the O share is too high).
  Then the progression stage on at least 2 x 2, for its entry rates.
- [ ] **C10. Separate extent diffusion for O and C disease** (`docs/active-tb-landscape.md` section 7).
  - [x] $D_C$ and $D_O$ in the landscape and the cohort stage (2026-12-29).
  - [x] Fit to mortality alone, 4 x 4 without extrapulmonary disease: the deaths inform $D_C$, but the duration of C
    disease depends on the priors (`docs/cohort-stage.md` section 8).
  - [x] Flat priors on Pe (drift over diffusion) at the middles of the halves, instead of on the drifts (2026-12-30).
  - [x] Frimodt-Moller 1965's conversions in the likelihood, from the counts in Sossen et al. (2026-12-30).
  - [x] Loophole in the between-cohort SDs closed: one SD of Pe for O and C cohorts (2026-12-30).
  - [x] Two solutions (`docs/cohort-stage.md` section 8). They differed most in reversion from O to C.
    Done: Raj Narain 1966's outcomes in the likelihood, and chains started in both: the 4 x 4 fit agrees on one, with little focus drift and more focus
    diffusion (2026-12-30, development run).
  - [ ] Check that solution: $D_C$ is below what the 4 x 4 grid resolves and $\text{Pe}_C$ reaches its lower bound; repeat on 6 x 6.
  - [ ] Check Raj Narain 1966's original paper: counts, losses, smear apart from culture at follow-up.
  - [ ] Both solutions underestimate the O cohorts' early deaths.
  - [ ] Check Frimodt-Moller's original paper: smear apart from culture, deaths, losses.
  - [ ] Conversion from C to O, to identify $D_C$. Include a study only if it needs no new observation
    parameters: (1) untreated, active on X-ray, bacteriologically negative at baseline; (2) the same test repeated on
    everyone on a schedule; (3) counts at two or more times, with denominators and losses. Of the nine active,
    negative cohorts in Sossen et al. 2023, get the full texts of Frimodt-Moller 1965, the Hong Kong Chest Service
    trial (1979, 1981 x 2, 1984), Aneja 1979 and the National Tuberculosis Institute reports (Gothi 1978 first).
    Extract smear and culture separately: the review combines them, and O means smear-positive here.
- [x] **C4. Cohort starting state.** Cohorts start as patients at diagnosis (`diagnosed_start`;
  `docs/active-tb-landscape.md` section 8.2): the flux of diagnoses at hazard r x out of the
  undiagnosed steady state, restricted to the cohort's focus band (O: y >= 0.5). Replaced the
  steady-state prevalence start (`occupancy_start`), which with entry at the C end fitted worse by
  about 36 log-likelihood units in pooled fits.
- [ ] **C8. Anchor the focus axis with the studies' O shares.** The development fit to the cohort
  curves alone (`results/cohort_stage/dev_100x100`, 2026-12-01) left the focus axis unidentified:
  `focus_diffusion` at the bottom of its prior (median 0.0009), `focus_drift` 0.36-0.98, and 79-82%
  of pulmonary prevalence O (25-31% of all prevalence extrapulmonary) against 47-68% in the three
  studies. It also had the typical O cohort dying too slowly early (28% dead by 2 years against 41%
  observed; 14 of 177 O reports above the predictive band). Done: the three studies' O and C patient
  counts are in the likelihood (`CohortLikelihood.open_share_loglik`, beta-binomial at the typical
  cohort, own overdispersion `open_share_overdispersion` with a flat prior; `docs/cohort-stage.md`
  section 6). Pooled optimisation (2026-12-25) showed that with uniform entry the O share was
  0.8-0.97 whatever the start; entry at the C end and the diagnosed start (C4) brought it to about
  0.55. Next: check the O share, `focus_diffusion`, `focus_drift` and the O cohorts' early deaths
  in the intermediate run.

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
  | diffusions | $D_x$, $D_y$ | unchanged; $D_x$ split into $D_C$, $D_O$ (2026-12-29) | `extent_diffusion_closed`, `extent_diffusion_open`, `focus_diffusion` |
  | extrapulmonary share of incidence | `extrapulmonary_share` | $s_E$ | unchanged |
  | extrapulmonary row trait (width removed 2026-12-29) | `ep`, `EP_TRAIT`, `EP_WIDTH` | $w_E$ | `extrapulmonary`, `EXTRAPULMONARY_TRAIT` (from the share) |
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
