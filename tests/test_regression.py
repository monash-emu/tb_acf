"""Regression tests: the code reproduces recorded reference values.

``tests/golden/reference_values.json`` was first written from commit bd2f213 (the last commit
before the code was reorganised into the landscape stage and the simulation stage), to show that the
restructure changed no results. It has since been re-recorded from the current code by
``tests/golden/make_reference_values.py`` after deliberate model changes: focus moves switched
from upwind to Scharfetter-Gummel rates; and the landscape stage became a hierarchical model with
each cohort at its own two drifts, fitted to the O and C cohorts; each cohort got its own background death rate, as Ragonnet et al. set it;
extrapulmonary disease became its own focus row, outside a purely pulmonary focus axis; and the
cohort likelihood became beta-binomial on the deaths between reports. Then entry moved to the first pulmonary row, the cohorts started as
patients at diagnosis, the O/C threshold moved to 0.5, and Baart De La Faille's cohorts were pooled. Then the drifts estimated
became those at the middles of the O and C halves of the focus axis (the likelihood given each cohort's drifts did not change). Then extent diffusion was split into one for O and one for C disease (the curves, recorded with the two
equal, did not change). Then the drifts were sampled as Pe times diffusion
(only the priors changed), with one between-cohort SD of Pe for O and C cohorts. Then focus drift's prior became Uniform(-5, 5), from
Uniform(0, 5) (only the log density changed, by -log 2). The simulation stage's
reference values were removed with it (they are at the tag ``simulation-stage``). Refactoring must leave the values unchanged. If a
deliberate model change moves them, re-run that script and say so in the commit message.

Names: some names changed after bd2f213 (``RENAMES``), so reference names are translated, and
vectors laid out in alphabetical order of site names are reordered before comparing. The
re-recorded file uses the current names, for which both steps do nothing.

Tolerances: deterministic model quantities (curves, likelihoods, gradients) to
``RTOL``; the Newton optimiser and the Laplace covariance to looser ones, since a change in the
last floating-point digit can grow along a trajectory.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tb_landscape.active_course import grid
from tb_landscape.landscape_stage.data import load_cohorts
from tb_landscape.landscape_stage.fit import hierarchical_model
from tb_landscape.landscape_stage.model import CohortLikelihood, build_cohort_model

ROOT = Path(__file__).resolve().parents[1]
REF = json.loads((ROOT / "tests" / "golden" / "reference_values.json").read_text())
RTOL = 1e-9
ATOL = 1e-12


# Names changed after bd2f213 (the renames agreed for the restructure): old -> new
RENAMES = {
    "v_high_mean": "extent_drift_open_mean",
    "v_high_between_sd": "extent_drift_open_sd",
    "v_high_z": "z",
    "extent_drift_high": "extent_drift_open",
    "cohort_sd": "cohort_obs_log_sd",
    "stage=": "state=",
}


def renamed(name: str) -> str:
    """A name in the reference file, as the current code spells it."""
    for old, new in RENAMES.items():
        name = name.replace(old, new)
    return name


def close(actual, expected, rtol=RTOL, atol=ATOL):
    np.testing.assert_allclose(np.asarray(actual, float), np.asarray(expected, float), rtol=rtol, atol=atol)


# --- The landscape stage -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cohort():
    return CohortLikelihood(build_cohort_model(*grid(6, 6)), load_cohorts())


def test_cohort_data(cohort):
    ref = REF["landscape_stage"]
    data = cohort.data
    assert [int(i) for i in data.cohort_ids] == ref["cohort_ids"]
    assert data.n_observations == ref["n_observations"]
    close(data.deaths.sum(), ref["deaths_sum"])
    close(data.at_risk.sum(), ref["at_risk_sum"])
    close(data.background_mortality, ref["background_mortality"])


def test_cohort_curves_and_start(cohort):
    ref = REF["landscape_stage"]
    for s in cohort.cohort_types:
        close(cohort.curves(jnp.asarray(ref["drifts"]), s, ref["nh"]), ref["curves"][s])
        close(cohort.model.start(cohort.model.params(0.71, ref["nh"]), s), ref["start_0.71"][s])


def test_cohort_log_density_and_gradient(cohort):
    """The hierarchical model's log density (priors plus likelihood), the density NUTS samples, and its gradient."""
    from numpyro.infer.util import log_density

    model = hierarchical_model(cohort)
    for case in REF["landscape_stage"]["log_density"]:
        params = {k: jnp.asarray(v, dtype=float) for k, v in case["params"].items()}
        v, g = jax.value_and_grad(lambda q: log_density(model, (), {}, q)[0])(params)
        close(v, case["value"])
        for k, expected in case["grad"].items():
            close(g[k], expected, rtol=1e-7, atol=1e-9)
