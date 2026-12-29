# The natural history stage: scope and plan

Agreed 19 December 2026. The project is in two parts:

- the **natural history stage** (this branch, `natural-history`): how people move from *Mtb*
  infection through disease to death or recovery, estimated from cohort data. It is made of the
  **cohort stage** (the active-TB landscape, from historical cohorts of untreated TB) and the
  **progression stage** (progression from infection, from contact cohorts), and what follows
  from the two together;
- the **simulation stage**: that natural history inside a population model with transmission,
  passive detection, treatment and active case-finding (ACF), in one setting. Its code is on
  `main`; it is left for later, in this repository or another.

## 1. Why the work is divided this way

The project as it stood combined two new structures (the active-TB landscape and the progression
structure), a two-stage calibration on three kinds of data, a multi-setting population model and
ACF. That is too much to present and review at once, and the most interesting results would be
buried.

Progression from infection could not be presented on its own either. Recent models of infection
and disease (Horton et al., PNAS 2023; Schwalb et al., PLOS Glob Public Health 2025) deliberately
blur the boundary between infection and disease. Some of what shapes their progression curves
happens after infection has become early disease: slow movement through minimal and subclinical
disease, and regression back towards infection. A latency-only model draws a sharp line (one flow
from incipient infection into active TB), so it cannot include those models. It also cannot tell
whether the slow part of an observed progression curve comes from latency or from early disease,
because contact cohorts record only diagnosed disease.

In this project, early disease lives in the active-TB landscape: low extent, drift and diffusion,
the reflecting floor and healing. The progression stage is fitted through the landscape and through
detection in the contact cohorts. So progression is overlaid on an empirically driven model of
active TB, and the two stages belong together.

The landscape is also meant to outlast this analysis: a general framework, fitted here to mortality,
to which data on tests and symptoms can later be mapped through observation models
(`docs/active-tb-landscape.md`, section 2).

## 2. The two parts

| | Natural history stage | Simulation stage |
|---|---|---|
| Question | How do people move from *Mtb* infection through disease to death or recovery, and what can the cohort data tell apart? | What does ACF achieve in a setting, under each position on progression that the data allow? |
| Structures | The active-TB landscape (full focus × extent, with the extrapulmonary row); the progression structure overlaid on it | The natural history stage's model inside a population model with transmission, passive detection, treatment and ACF |
| Data | Historical untreated cohorts (Tiemersma et al., as compiled by Ragonnet et al.); contact cohorts (Trauer 2016 and Sloot 2014; Reichler 2018 supporting) | Vietnam's national calibration targets, applied to Ca Mau; the ACT3 trial |
| Settings | None (cohorts only) | One: Ca Mau |
| Code | This branch | `main`'s `tb_acf.sim_stage`, to be reduced to one setting |

The landscape is kept as designed, including the extrapulmonary row: it is the structure intended for
later TB models, and the main analysis is on a 6 x 6 pulmonary grid. The same landscape is also fitted
on 2 x 2 and 4 x 4 grids (decided 29 December 2026; `docs/cohort-stage.md` section 11), so that people
building simpler models can take compartment rates directly. These are coarser versions of one model,
not different structures.

The natural history stage makes no claims about ACF. Whether natural history alone can say
anything useful about screening, without empirical data on screening, is doubtful, so ACF is left
to the simulation stage.

## 3. What the natural history stage contains

1. **The active-TB landscape** (`docs/active-tb-landscape.md`): untreated disease as drift and
   diffusion over extent of pathology and focus (proximity to the airways), with healing at minimal
   extent and death at far-advanced extent.
2. **The cohort stage** (`docs/cohort-stage.md`): the landscape fitted to the historical cohorts'
   cumulative TB deaths, O and C cohorts together, each cohort at its own drift towards
   far-advanced disease drawn from a between-cohort distribution.
3. **The progression structure** (`docs/progression-from-infection-structure.md`): a general
   structure of latent states, reduced one decision at a time to incipient and contained infection
   with breakdown, containment, clearance and progression. Classic early/late latency, a late hazard
   of zero (the Horton et al. and Schwalb et al. position) and lifelong risk are all parameter
   values of this one structure.
4. **The progression stage** (`docs/progression-stage.md`): the progression parameters fitted to
   the contact cohorts' cumulative diagnoses by age, through the landscape (with the cohort stage's
   parameters fixed) and detection specific to contact cohorts. Trauer and Sloot are the core
   data; Reichler is added once the pipeline runs on those two.
5. **Natural history from infection to outcome**: the two stages combined, run on a cohort of newly
   infected people, under each position on progression that fits the contact cohorts.

## 4. The results it will produce

These are the outputs, not findings: the findings are written after the runs.

**From the cohort stage**

- Fits to the cumulative TB deaths of each O and C cohort.
- The posterior of the landscape parameters: extent drift at each end of the focus axis and its
  variation between cohorts, extent and focus diffusion, focus drift.
- What the posterior implies about untreated disease: duration, the split between death and
  healing, time to death, for O and C disease.
- Where people with prevalent untreated disease sit on the landscape (the steady-state
  distribution over extent and focus), and how much they move: how often disease waxes and wanes
  in extent, and how much moves towards the airways.

**From the progression stage**

- Fits to each contact cohort's cumulative diagnoses, by age group.
- The posterior of the sampled progression parameters (`docs/progression-from-infection-structure.md`,
  section 10), including how weakly the fate of contained infection (reactivation versus clearance)
  is identified.
- What the posterior implies about progression: lifetime risk, the share of it in the first two
  years, the late hazard.

**From the two together**

- Trajectories of a cohort of newly infected people through every state: incipient, contained and
  cleared infection, active TB by extent and focus, diagnosis, recovery, death. These answer where
  people sit in their course through infection and disease under natural history alone.
- The same trajectories under each position on progression that fits the contact cohorts (a late
  hazard of zero, lifelong risk with no clearance, and intermediate values): where the positions
  agree within the follow-up of the cohorts, and where they diverge beyond it.
- How the structures of Horton et al. and Schwalb et al. relate to this one: which of their
  positions it contains, and which it approximates.
- What the cohort data can and cannot identify, stated as a result (principle 4 of the structure
  doc).

## 5. Data

**Calibration**

- Historical untreated cohorts: Tiemersma et al. (2011), as compiled by Ragonnet et al.
  (`tb_acf.cohort_stage.data`).
- Contact cohorts (`tb_acf.latency_data`; `docs/progression-from-infection-data.md`): Trauer 2016
  and Sloot 2014, the core; Reichler 2018, supporting, added once its age mix is represented.

**Candidates for validation, or calibration if needed**

The studies Horton et al. used for transitions within early disease: Daniels, Madsen and the
National Tuberculosis Institute. They inform the stage where the boundary problem (section 1)
sits: early disease and whether it regresses. The intended order:

1. validation: the fitted natural history checked against them, not fitted to them;
2. calibration data only if the check fails, or if early-disease dynamics are not identified
   without them.

They need to be read and recorded (sources, outcomes and how they map to the landscape) before
either use, as was done for the contact cohorts.

## 6. Open decisions

- **Reported fit.** Whether the reported results come from the two stages in sequence or from a
  joint fit warm-started from them, and meanwhile how the landscape's uncertainty enters the
  progression stage (now: fixed at posterior means).
- **Early-disease dynamics.** What constrains movement at low extent (healing, waxing and waning)
  beyond the historical cohorts, and whether the Horton et al. sources (section 5) are needed for it.
- **Detection in contact cohorts.** The placeholders in `docs/progression-stage.md`, section 8:
  one detection rate for every study, no baseline screening, the adult landscape at every age.
- **Focus anchoring** (TASKS C8): the studies' O shares in the cohort likelihood.
- **All TB or pulmonary only.** The model covers all TB, with extrapulmonary disease as its own
  row, kept as it is (its drift and share fixed, not estimated). Whether results are reported for
  all TB, for pulmonary TB, or both, is to be decided.
- **Reinfection.** It barely matters in contact cohorts from low-incidence settings; whether the
  natural history stage needs it at all.

## 7. What was removed on this branch

The simulation stage and everything only it used: `tb_acf.sim_stage` (population model, passive
detection and treatment, demography, mixing, settings, joint calibration), `tb_acf.calibration`,
`tb_acf.constants`, `tb_acf._jax_helpers`, notebooks `04-SimStage`, `05-AgeStructure` and
`06-PassiveDetection`, their tests and regression reference values, `tools/run_sim_stage.py`,
`tools/warmup_trace.py`, the UN demography download and its data, `docs/multisetting-demo.md` and
`docs/multisetting-overview.html`, and the transmission, passive detection and treatment parameters.
The latency cohort notebook was renumbered from 07 to 04. All of it is on `main`.

The detection weights by extent, which the progression stage uses, moved to `tb_acf.detection`.
`docs/case-detection.md` stays, as the design of detection on the landscape that both stages use.

## 8. The path

TASKS.md, **Current focus**, keeps the ordered path and its progress. In outline:

1. **The whole pipeline, end to end, on Trauer and Sloot**: the cohort stage's landscape, the
   progression stage fitted to the two core studies, and natural history from infection to outcome,
   at development quality.
2. **Finish the cohort stage**: check the fit with the O shares (C8), review (C6), the long run (F6).
3. **Settle the progression stage**: the decisions in `docs/progression-stage.md` section 8, then
   Reichler.
4. **Positions on progression**: fits at fixed values of ω, and how the landscape's uncertainty is
   carried through.
5. **The comparison with Horton et al. and Schwalb et al.**: their structures, then their early-disease
   sources (D5).
6. **Report-quality runs, figures and the write-up.**
