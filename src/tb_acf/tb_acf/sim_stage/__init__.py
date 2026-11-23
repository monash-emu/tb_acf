"""The sim stage (Stage 2): calibrating the population model to each setting's data.

- ``model``: the population model (transmission, latency, the active-TB landscape).
- ``equilibrium``: starting a setting at its endemic equilibrium for each parameter draw.
- ``settings``: what a setting is (its model build, time window, targets and observations)
  and its single-setting ``BayesianModel``.
- ``joint``: the joint model across settings, with natural history linked to the cohort stage.
- ``demo``: the synthetic demo settings A, B and C, with known truths.
- ``posterior_runs``: model runs from posterior draws.
- ``calibrate``: the end-to-end calibration pipeline (``tools/run_sim_stage.py all``).
"""
