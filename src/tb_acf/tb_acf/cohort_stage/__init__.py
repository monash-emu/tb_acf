"""The cohort stage (Stage 1): natural history of untreated TB from the historical cohorts.

- ``data``: the Ragonnet cohorts and their observations (``load_cohorts``).
- ``model``: the cohort model (a closed group with the active-TB landscape) and the cohort
  likelihood, each cohort at its own two extent drifts (``CohortLikelihood``).
- ``fit``: priors, the hierarchical numpyro model, chunked NUTS, and the saved summaries of a fit.
- ``summary``: where the fit is saved, and what the sim stage takes from it (``CohortStageSummary``).
"""
