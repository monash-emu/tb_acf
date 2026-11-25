"""The cohort stage (Stage 1): natural history of untreated TB from the historical cohorts.

- ``data``: the Ragonnet cohorts and their observations (``load_cohorts``).
- ``model``: the cohort model (a closed group with the active-TB landscape) and the
  hierarchical cohort likelihood (``CohortLikelihood``).
- ``fit``: priors, the numpyro models, NUTS, and the saved summaries of a fit.
- ``summary``: what the sim stage takes from a cohort-stage fit (``CohortStageSummary``).
"""
