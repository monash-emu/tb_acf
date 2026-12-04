"""Regression tests: the code reproduces recorded reference values.

``tests/golden/reference_values.json`` was first written from commit bd2f213 (the last commit
before the code was reorganised into Stage 1 and Stage 2), to show that the
restructure changed no results. It has since been re-recorded from the current code by
``tests/golden/make_reference_values.py`` after deliberate model changes: focus moves switched
from upwind to Scharfetter-Gummel rates; and Stage 1 became a hierarchical model with
each cohort at its own two drifts, fitted to the O and C cohorts, whose
posterior means are now the natural history's fixed values in Stage 2 (with new demo
settings to match); each cohort got its own background death rate, as Ragonnet et al. set it;
extrapulmonary disease became its own focus row, outside a purely pulmonary focus axis; and the
cohort likelihood became beta-binomial on the deaths between reports; and TB in the population
model emerged by a seeding pulse in calendar time instead of from 100 active cases at time 0
(``seed_run_45_0`` keeps its name). Refactoring must leave the values unchanged. If a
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

from summer4.epi.calibration import workflow as wf
from tb_acf.active_course import grid
from tb_acf.calibration.mode import newton_modes
from tb_acf.cohort_stage.summary import CohortStageSummary
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.demo import DESIGNS, truth_sites
from tb_acf.sim_stage.joint import joint_posterior
from tb_acf.sim_stage.model import build_population_model
from tb_acf.sim_stage.settings import build_setting, setting_model
from tb_acf.cohort_stage.data import load_cohorts
from tb_acf.cohort_stage.fit import hierarchical_model
from tb_acf.cohort_stage.model import CohortLikelihood, build_cohort_model
from tb_acf.inspect import flow_edge_label_pairs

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


# --- Stage 1 -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cohort():
    return CohortLikelihood(build_cohort_model(*grid(6, 6)), load_cohorts())


def test_cohort_data(cohort):
    ref = REF["cohort_stage"]
    data = cohort.data
    assert [int(i) for i in data.cohort_ids] == ref["cohort_ids"]
    assert data.n_observations == ref["n_observations"]
    close(data.deaths.sum(), ref["deaths_sum"])
    close(data.at_risk.sum(), ref["at_risk_sum"])
    close(data.background_mortality, ref["background_mortality"])


def test_cohort_curves_and_start(cohort):
    ref = REF["cohort_stage"]
    for s in cohort.cohort_types:
        close(cohort.curves(jnp.asarray(ref["drifts"]), s, ref["nh"]), ref["curves"][s])
        close(cohort.model.start(cohort.model.params(0.71, ref["nh"]), s), ref["start_0.71"][s])


def test_cohort_log_density_and_gradient(cohort):
    """The hierarchical model's log density (priors plus likelihood), the density NUTS samples, and its gradient."""
    from numpyro.infer.util import log_density

    model = hierarchical_model(cohort)
    for case in REF["cohort_stage"]["log_density"]:
        params = {k: jnp.asarray(v, dtype=float) for k, v in case["params"].items()}
        v, g = jax.value_and_grad(lambda q: log_density(model, (), {}, q)[0])(params)
        close(v, case["value"])
        for k, expected in case["grad"].items():
            close(g[k], expected, rtol=1e-7, atol=1e-9)


# --- Stage 2 ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def population_model():
    return build_population_model(*grid(6, 6))


def test_compartments_and_flow_edges(population_model):
    ref = REF["sim_stage"]
    compiled = population_model.compiled
    assert list(compiled.pmap.labels()) == [renamed(label) for label in ref["labels_6x6"]]
    assert sorted(compiled.flows) == sorted(ref["edges_6x6"])
    for name, edges in ref["edges_6x6"].items():
        expected = [[renamed(src), renamed(dest)] for src, dest in edges]
        assert [list(e) for e in flow_edge_label_pairs(compiled, name)] == expected, name


def test_seed_run_and_vector_field(population_model):
    ref = REF["sim_stage"]
    compiled, outputs = population_model.compiled, population_model.outputs
    p = {**FIXED_PARAMS, "contact_rate": 45.0, "extent_drift_open": 0.0}
    res = outputs.evaluate(compiled.run(p, save=outputs.plan(), t0=0.0, t1=100.0, dt=0.2), p)
    times = np.array([0.2, 10.0, 50.0, 100.0])
    for name, values in ref["seed_run_45_0"].items():
        close(np.asarray(res[name].at_times(times).values).ravel(), values, rtol=1e-8)
    close(compiled.vector_field(0.0, compiled.initial_state(p), p).data, ref["vector_field_initial_45_0"])


def reference_cohort_stage_summary():
    v = REF["sim_stage"]["stage1_summary"]
    return CohortStageSummary(*v, "golden")


def test_cohort_stage_summary_prior():
    prior = reference_cohort_stage_summary().new_setting_prior()
    close([prior.loc, prior.scale], REF["sim_stage"]["new_setting_prior"])


@pytest.mark.parametrize("key", sorted(REF["sim_stage"]["settings"]))
def test_setting_observations_and_likelihood(key):
    ref = REF["sim_stage"]["settings"][key]
    size, name = key.split("/")
    k = int(size.split("x")[0])
    design = next(d for d in DESIGNS if d.name == name)
    setting = build_setting(design, *grid(k, k))
    assert {kk: float(vv) for kk, vv in setting.run_kwargs.items() if kk != "solver"} == ref["run_kwargs"]
    close(setting.observations["true"], ref["true"], rtol=1e-8)
    close(setting.observations["observed"], ref["observed"], rtol=1e-8)
    bayesian_model = setting_model(setting, reference_cohort_stage_summary().new_setting_prior())
    f = jax.jit(jax.value_and_grad(lambda x: bayesian_model.log_likelihood({"contact_rate": x[0], "extent_drift_open": x[1]})))
    for case in ref["loglik"]:
        v, g = f(jnp.asarray(case["point"]))
        close(v, case["value"], rtol=1e-8, atol=1e-8)
        close(g, case["grad"], rtol=1e-6, atol=1e-8)


def test_joint_posterior_mode_and_metric():
    """The dev path on a 4 x 4 grid: joint density, lhs, Newton and the Laplace metric."""
    ref = REF["sim_stage"]["joint_4x4"]
    cohort_stage_summary = reference_cohort_stage_summary()
    settings = {d.name: build_setting(d, *grid(4, 4)) for d in DESIGNS}
    post, _ = joint_posterior(cohort_stage_summary, settings)
    truth = truth_sites(cohort_stage_summary, settings)
    for name, value in ref["truth_sites"].items():
        close(truth[renamed(name)], value)
    ld, grad = jax.value_and_grad(post.log_density)(post.unconstrain(truth))
    close(ld, ref["log_density_at_truth"], rtol=1e-8)
    for name, value in ref["grad_at_truth"].items():
        close(grad[renamed(name)], value, rtol=1e-6, atol=1e-8)
    design = wf.evaluate(post, wf.lhs(post, 16, seed=0))
    close(design.log_density, ref["lhs16_log_density"], rtol=1e-8)
    ends, laplace, _ = newton_modes(post, design.best(2), max_iter=30)
    # The flat parameter vector is in alphabetical order of site names, which the renames changed
    sites = list(laplace.element_names)
    order = [sites.index(renamed(name)) for name in ref["laplace_sites"]]
    # The reordering also permutes the finite-difference Hessian's columns, which changes its
    # rounding, so Newton stops at a slightly different point of the same mode: compare to the
    # optimiser's own tolerance (Newton decrement 1e-4), not to floating-point precision.
    for end, expected in zip(ends, ref["newton_best2"]):
        assert end["converged"] and expected["converged"]
        close(end["log_density"], expected["log_density"], rtol=0.0, atol=1e-4)
        close(np.asarray(end["x"])[order], expected["x"], rtol=0.0, atol=5e-3)
    assert sorted(sites) == sorted(renamed(name) for name in ref["laplace_sites"])
    ref_cov = np.asarray(ref["laplace_cov"])
    close(np.asarray(laplace.covariance)[np.ix_(order, order)], ref_cov, rtol=0.0, atol=3e-3 * np.abs(ref_cov).max())
