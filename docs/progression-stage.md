# Progression stage: method (draft)

How progression from infection is estimated from the contact cohorts. It sits between the cohort
stage (natural history of active disease, `docs/cohort-stage.md`) and the simulation stage (the
population model), and is fitted after the cohort stage, taking its landscape as given. The
structure is decided in [`progression-from-infection-structure.md`](progression-from-infection-structure.md)
and the data sources in [`progression-from-infection-data.md`](progression-from-infection-data.md).
This is a draft: the decisions still open are marked.

## 1. Data

The three contact cohorts in `tb_acf.latency_data` (`pixi run extract-latency`): Trauer et al.
2016 (Kaplan-Meier steps by age, 0-4, 5-14, 15+), Sloot et al. 2014 (life table by age, and steps
for the two younger groups) and Reichler et al. 2018 (life table, all ages together). That module
documents each study's time zero, inclusion, preventive therapy and censoring.

In all three the event is **diagnosis**, mostly by contact screening and follow-up rather than by
passive detection, and cases include those found at baseline screening (co-prevalent cases).

## 2. The cohort model

A fixed group of people infected at the start, with no transmission and no reinfection
(low-incidence settings):

- **Progression from infection**: incipient, contained and cleared, with the rates $\pi$,
  $\kappa$, $\beta$, $\gamma$, sampled as $\pi$, $\kappa$, $h$, $\omega$ (structure doc, section
  10).
- **The active landscape** (`tb_acf.active_course`), entered at minimal extent as in the
  simulation stage, with its natural history fixed at the cohort stage's estimates (posterior
  means first; the joint posterior later, as for the simulation stage).
- **Detection specific to contact cohorts** (section 3), moving people from the landscape to
  "diagnosed", the observed event.
- **Censoring** (section 4).

The cohort model is linear, so each run is one matrix exponential or ODE solve, as in the cohort
stage (`cohort_stage.model.linear_generator`).

## 3. Detection in contact cohorts

The simulation stage's detection (on `main`; `docs/case-detection.md`) is
passive detection in a high-burden setting, scaled up over calendar time. It does not apply here:
contacts in low-burden settings are screened at baseline and followed up, and are found far
faster. So the progression stage has its own detection, with its own parameters:

- **Baseline screening** at the study's time zero: each person with active disease is found with
  a probability that may rise with extent. This produces the co-prevalent cases.
- **Detection during follow-up**: the simulation stage's form, a maximum rate $r_c$ for the
  most extensive disease times $g(x) = x^{k_c}$, with its own level and its own power. **Decided for
  now: $k_c = 0$** (detection independent of extent), because contact screening by chest X-ray and
  sputum finds minimal disease. With the simulation stage's power ($k = 1$) and $r_c = 12$ per
  year, only 8% of new disease is diagnosed within a month and 56% ever (the rest heals first);
  with $k_c = 0$, 59% within a month and 87% ever (6 x 6 grid, 2026-12-10).
- **Decided for now: one fixed level, shared by all three studies**
  (`contact_detection_rate`, a placeholder in `tb_acf.progression_stage.model`). It is unlikely to
  be identifiable: it trades off against $\pi$ and the landscape's healing, and the cohort curves
  barely separate them. Per-study levels, estimated or fixed, remain options to revisit.

Detection matters for the progression estimates because it trades off against $\pi$: slower
detection delays diagnoses, and lets some disease heal before it is found. The landscape's
healing makes that second effect explicit rather than hidden in $\pi$.

## 4. Time zero, co-prevalent cases and censoring

- **Time zero precedes infection's observation.** Infection happens before each study's time zero
  (Trauer: exposure, the index case's first specimen; Sloot: the index case's diagnosis;
  Reichler: the start of the index case's treatment). **Decided for now: no offset** (infection
  at time zero), because the curves are steepest at time zero and an offset may fit worse. **To
  revisit:** with no offset nobody has active TB at time zero, so baseline screening finds no
  one, yet the studies report diagnoses at or before time zero (Reichler: 13 before day 0). A
  steep start can also come from disease already present and found at screening all at once,
  which an offset (with baseline screening) produces. Comparing the two is an early check.
- **Co-prevalent cases are kept.** The direction of transmission between index and contact is
  never known for certain, but co-prevalent cases cannot be ignored. Misattributing direction
  matters mainly if it differs by subgroup: attributed wrongly by age, it would raise the early
  rate in one age group and lower it in another, while leaving the total right. Because the
  estimates are age-specific, this is noted as a limitation.
- **Censoring** as each study reports it (`tb_acf.latency_data`): preventive therapy as censoring
  or a protected fraction (Trauer and Sloot give cohort-wide counts only), administrative
  censoring at the end of follow-up, and registry matching ending (Reichler). Modelled inside the
  cohort model rather than using the studies' imputed curves.

## 5. Age

Trauer and Sloot report three age groups (0-4, 5-14, 15+), and the progression profiles differ
completely between them.

- **Decided: $\pi$ and $\kappa$ vary by age; $h$ and $\omega$ are shared.** Young children's curves
  stop early, which $\pi$ and $\kappa$ capture, and the late tail is seen mostly in adults.
- **Reichler: the untreated TST-positive contacts, all ages** (Table 3, as extracted). It reports
  by age or by TST status, not both, so its curve is a mixture over age groups. Its age mix is
  still needed; for now it is treated as adult (15+), and the first fit shows that this does not
  work (section 9);
- **Children and the landscape. Decided for now: the adult landscape for every age, stated as a
  limitation.** The cohort stage's landscape comes from historical cohorts of adults, and
  children's disease is more often paucibacillary and self-limiting. Revisit (faster healing for
  children, or an entry distribution that varies by age) if the children's curves fit badly.

## 6. Likelihood

One likelihood per source, as in the cohort stage (two-stage calibration, per-source
likelihoods):

- **Trauer**: events between the Kaplan-Meier steps, by age;
- **Sloot**: cases among those at risk in each life-table interval, by age;
- **Reichler**: cases among those observed in each interval (monthly to 12 months, then yearly).

Binomial in each interval, given those at risk at its start; open whether a beta-binomial is
needed for overdispersion, as in the cohort stage.

## 7. How $\omega$ is used

As in the structure doc (section 10): estimated with a flat prior on $[0, 1]$, posterior shown
against prior; and fixed at stated values, including 0 and 1, with the other parameters refitted
under each and each fit carried through to natural history from infection to outcome (and later
to the simulation stage).

## 8. Decisions still open (in suggested order)

1. Reichler's age mix (section 5): the first fit shows it matters most.
2. No offset versus an offset with baseline screening (section 4).
3. Preventive therapy: censoring or a protected fraction (section 4).
4. Trauer's censoring, which is not in its figure (`tb_acf.progression_stage.likelihood`).
5. Likelihood details: binomial or beta-binomial (section 6).

## 9. Code so far, and a first fit

- `tb_acf.progression_stage.model`: the cohort model of section 2, with detection as in section 3
  and no offset, parameterised by $\pi$, $\kappa$, $h$ and $\omega$ ($\beta$ and $\gamma$ computed
  from them). `ProgressionCohortModel.cumulative_diagnosed_many` gives the cumulative proportion
  diagnosed for several parameter sets, solved exactly with weekly matrix-exponential steps.
  It uses its own matrix exponential (`expm_scaled_taylor`): `jax.scipy.linalg.expm` returned
  wrong matrices under `jax.jit` in this model (entries of order 1e7 where at most 1 is possible),
  while matching SciPy uncompiled. The cohort stage's use of it was checked and matches SciPy
  compiled (to 2e-15).
- `tb_acf.progression_stage.likelihood`: each source as intervals (at risk, cases), binomial per
  interval, $\pi$ and $\kappa$ by age, $h$ and $\omega$ shared; approximations listed in its docstring.
- `tb_acf.progression_stage.fit`: the sources (`SOURCES`; Trauer and Sloot are `CORE_SOURCES`), flat
  priors (log scale for $\pi$, $\kappa$, $h$; $[0, 1]$ for $\omega$), the numpyro model (one factor per
  source; $\omega$ optionally fixed) and NUTS. Run in `notebooks/05-ProgressionStage.ipynb`, with
  natural history from infection to outcome (`tb_acf.natural_history`). First results: TASKS D2a.
- Tests (`tests/test_progression_stage.py`): every flow's edges; the long-run share cleared is
  $(1-q)(1-\omega)$; the matrix exponential matches SciPy compiled; the likelihood is finite and
  the same compiled and not.

**First maximum-likelihood fit** (development check only: 4 x 4 grid, $\omega$ fixed at 0.5,
placeholder detection, Reichler as adults; 2026-12-10). It converges, and the children's curves
look right: cumulative diagnosed at 6 months 36% for 0-4 (Sloot 11 of 36 in the first 6 months;
Trauer 36% by day 144) and 18% for 5-14 (Sloot 14 of 84; Trauer 21% by day 906, model 19% at 2
years). Adults show the conflict: Trauer (3.4%) and Sloot (about 5% in the first 6 months) against
Reichler (about 20% at a year), so the adult curve settles between them, at 8.5% by a year. Reichler's
TST-positive contacts cannot be treated as adults like Trauer's and Sloot's; its age mix, and
possibly its selection (TST of 5 mm or more, no preventive treatment), have to be represented.
