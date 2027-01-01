"""Re-record the regression reference values from the current code.

Run from the repo root: pixi run python tests/golden/make_reference_values.py

Rewrites tests/golden/reference_values.json in place. Its inputs (the points at which likelihoods
and gradients are evaluated, and the frozen landscape-stage summary) are set here, and every model
output is recomputed from the current code, through the same calls that
tests/test_regression.py makes. Names and vector layouts are the current ones, so the test's
renaming and reordering are the identity on the new file.

Run it only after a deliberate model change, and say why in the commit message. The previous
baseline (bd2f213, before the restructure, written by make_reference_values_bd2f213.py) and the
simulation stage's values are in git history (the tag ``simulation-stage``).
"""

import json
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tb_landscape.active_course import grid
from numpyro.infer.util import log_density
from tb_landscape.landscape_stage.data import load_cohorts
from tb_landscape.landscape_stage.fit import INIT_VALUES, hierarchical_model
from tb_landscape.landscape_stage.model import CohortLikelihood, build_cohort_model

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "tests" / "golden" / "reference_values.json"


def arr(x):
    return np.asarray(x, dtype=float).tolist()


def describe():
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return run("describe", "--always", "--dirty")


# --- Stage 1 -------------------------------------------------------------------------
# Inputs (chosen when Stage 1 became the hierarchical per-cohort model): shared natural
# history for the curves, drifts at which to record them, and points of the hierarchical model
cohort = CohortLikelihood(build_cohort_model(*grid(6, 6)), load_cohorts())
data = cohort.data
n = data.cohort_ids.size
COHORT_NH = {"extent_diffusion_closed": 0.04, "extent_diffusion_open": 0.04, "focus_diffusion": 0.016, "focus_drift": 0.038, "extent_drift_closed": -1.3,
             "background_mortality_rate": 0.0085}
DRIFTS = [-0.5, 0.0, 0.5, 0.7, 1.0, 1.5]
POINTS = [
    {**INIT_VALUES, "z": np.linspace(-1.5, 1.5, n)},
    {"extent_peclet_open_mean": 0.2075 / 0.038, "extent_peclet_closed_mean": -0.7975 / 0.02, "extent_peclet_sd": 0.16 / 0.038,
     "overdispersion": 0.005, "open_share_overdispersion": 0.1, "log_extent_diffusion_open": np.log(0.038), "log_extent_diffusion_closed": np.log(0.02), "log_focus_diffusion": np.log(0.016), "focus_drift": 0.038,
     "z": np.cos(np.arange(n))},
]
model = hierarchical_model(cohort)
log_density_cases = []
for point in POINTS:
    params = {k: jnp.asarray(v, dtype=float) for k, v in point.items()}
    v, g = jax.value_and_grad(lambda q: log_density(model, (), {}, q)[0])(params)
    log_density_cases.append({"params": {k: arr(x) if np.ndim(x) else float(x) for k, x in point.items()},
                              "value": float(v), "grad": {k: arr(x) if np.ndim(x) else float(x) for k, x in g.items()}})
landscape_stage = {
    "cohort_ids": [int(i) for i in data.cohort_ids],
    "n_observations": int(data.n_observations),
    "deaths_sum": float(data.deaths.sum()),
    "at_risk_sum": float(data.at_risk.sum()),
    "background_mortality": arr(data.background_mortality),
    "nh": COHORT_NH,
    "drifts": DRIFTS,
    "curves": {s: arr(cohort.curves(jnp.asarray(DRIFTS), s, COHORT_NH)) for s in cohort.cohort_types},
    "start_0.71": {s: arr(cohort.model.start(cohort.model.params(0.71, COHORT_NH), s)) for s in cohort.cohort_types},
    "log_density": log_density_cases,
}

PATH.write_text(json.dumps({"commit": describe(), "landscape_stage": landscape_stage}, indent=1) + "\n")
print("wrote", PATH)
