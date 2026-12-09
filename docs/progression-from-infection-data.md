# Progression from infection: which cohorts to fit

The data choice for TASKS D (progression from infection to active TB, sometimes called latency
or reactivation). Recorded after reviewing Horton et al. (PNAS 2023), who estimate the same
transition from historical tuberculin-converter cohorts. This note covers only the choice of
data source; the critique of Horton et al.'s model and inference is separate.

## Decision

Progression from infection is fitted to **modern contact cohorts in which preventive treatment
was not given or can be accounted for**: Trauer et al. (CHEST 2016) and Sloot et al. (AJRCCM
2014) as the main sources, with Reichler et al. (JID 2018) as a supporting source (it is not
disaggregated by age in the way the other two are). Historical cohorts are used only for the
natural history of active disease (the cohort stage, `docs/cohort-stage.md`), which cannot be observed
today because it would mean withholding treatment.

## Why modern cohorts

- **Timing of disease.** Notification registers record a date of diagnosis for every case,
  continuously. Historical cohorts screened every 12 to 24 months, so the onset of disease has to
  be imputed between screens (Horton et al. sample it from a Cauchy distribution between the last
  negative and first positive screen). Because this project models detection explicitly, the
  date of diagnosis is the endpoint we want: the delay from onset to diagnosis is produced by the
  model, not a bias in the data.
- **Timing of infection.** Contacts are identified at a known exposure. In low-incidence settings
  a large share of contacts were born where infection prevalence is close to zero, so a positive
  test there almost certainly marks infection by the index case; many contacts born in
  high-burden settings will also have been uninfected before exposure. Remote infection is
  therefore confined to an identifiable subgroup that can be stratified by place of birth, and
  Trauer et al. used additional methods to restrict to the point of infection. The historical
  converter cohorts bracket infection between tuberculin tests one or more years apart.
- **A clear, reproducible signal.** The cumulative-progression profiles are sharp and agree
  closely between Trauer et al. and Sloot et al., two independent settings.
- **Age.** A major finding of both Trauer et al. and Sloot et al. is that the progression profile
  differs completely by age group (in young children progression is concentrated in the first
  months). Only these cohorts resolve this. Two of Horton et al.'s three cohorts are young adults
  (nursing, medical and high-school students), and none of the three is reported by age.
- **Relevance.** Endpoints are defined bacteriologically or clinically, as they are today, rather
  than by 1930s–40s radiography (which may count primary-complex changes as disease), and the
  hosts are closer to present-day populations. The cohorts are also larger and followed for longer.

## What must be handled in the likelihood

- Preventive treatment, migration and death as censoring, modelled inside the cohort model.
- Baseline screening of contacts removes co-prevalent cases, so the early curve starts after it.
- The endpoint is diagnosis, so the cohort likelihood should pass through the detection model
  rather than equate diagnosis with entry to active disease.
- Contacts born in high-burden settings, where a positive test may reflect remote infection.

The one advantage left to the historical cohorts is that no one received preventive treatment;
in the modern cohorts this is measured and can be modelled.
