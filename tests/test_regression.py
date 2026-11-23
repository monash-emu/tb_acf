"""Regression tests: the code reproduces reference values recorded before the restructure.

``tests/golden/reference_values.json`` was written from commit bd2f213 (the last commit before the
code was reorganised into the cohort stage and the sim stage). Every value here is a number the
model or the calibration produced then; refactoring must leave them unchanged. If a deliberate
model change moves them, regenerate the file and say so in the commit message.

Tolerances: deterministic model quantities (curves, likelihoods, gradients, equilibria) to
``RTOL``; the short MCMC run and the Newton optimiser to looser ones, since a change in the last
floating-point digit can grow along a trajectory.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import nbformat
import numpy as np
import numpyro
import pytest
from numpyro.infer import MCMC, NUTS

from summer4.epi.calibration import workflow as wf
from tb_acf import multisetting as ms
from tb_acf.inspect import flow_edge_label_pairs
from tb_acf.population import FIXED_PARAMS, build_population_model, grid

ROOT = Path(__file__).resolve().parents[1]
REF = json.loads((ROOT / "tests" / "golden" / "reference_values.json").read_text())
RTOL = 1e-9
ATOL = 1e-12


def close(actual, expected, rtol=RTOL, atol=ATOL):
    np.testing.assert_allclose(np.asarray(actual, float), np.asarray(expected, float), rtol=rtol, atol=atol)


# --- cohort stage -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cohort():
    """The cohort-stage namespace (temporary: notebook 01's cells, as tools/run_stage1.py runs them)."""
    nb = nbformat.read(ROOT / "notebooks" / "01-TBModel.ipynb", as_version=4)
    ns = {"display": print}
    cwd = os.getcwd()
    os.chdir(ROOT / "notebooks")
    try:
        for i in (1, 3, 5, 9, 11):
            exec(compile(nb.cells[i].source, f"cell[{i}]", "exec"), ns)
    finally:
        os.chdir(cwd)
    return ns


def test_cohort_data(cohort):
    ref = REF["cohort_stage"]
    assert [int(i) for i in cohort["cohort_ids"]] == ref["cohort_ids"]
    assert int(cohort["observed_mask"].sum()) == ref["n_observations"]
    close(np.where(cohort["observed_mask"], cohort["log_observed"], 0.0).sum(), ref["log_observed_masked_sum"])


def test_cohort_curves_and_start(cohort):
    ref = REF["cohort_stage"]
    close(cohort["grid_log_curves"](), ref["grid_log_curves"])
    close(cohort["cohort_curve"](0.08), ref["cohort_curve_0.08"])
    close(cohort["open_cohort_start"]({**cohort["nh_fixed"], "extent_drift_high": 0.08}), ref["open_start_0.08"])


def test_cohort_loglik_and_gradient(cohort):
    for case in REF["cohort_stage"]["loglik"]:
        f = lambda x: cohort["cohort_loglik"]({"v_high_mean": x[0], "v_high_between_sd": x[1], "cohort_sd": x[2]})
        v, g = jax.value_and_grad(f)(jnp.asarray(case["point"]))
        close(v, case["value"])
        close(g, case["grad"], rtol=1e-7)


def test_cohort_short_nuts(cohort):
    def model():
        p = cohort["sample_cohort_hyperparameters"]()
        numpyro.factor("cohorts", cohort["cohort_loglik"](p))

    mcmc = MCMC(NUTS(model), num_warmup=30, num_samples=30, num_chains=1, chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(0))
    samples = mcmc.get_samples()
    for name, values in REF["cohort_stage"]["short_nuts_seed0_30x30"].items():
        close(samples[name], values, rtol=1e-6, atol=1e-9)


# --- sim stage ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def population_model():
    return build_population_model(*grid(6, 6))


def test_compartments_and_flow_edges(population_model):
    ref = REF["sim_stage"]
    compiled = population_model.compiled
    assert list(compiled.pmap.labels()) == ref["labels_6x6"]
    assert sorted(compiled.flows) == sorted(ref["edges_6x6"])
    for name, edges in ref["edges_6x6"].items():
        assert [list(e) for e in flow_edge_label_pairs(compiled, name)] == edges, name


def test_seed_run_and_vector_field(population_model):
    ref = REF["sim_stage"]
    compiled, outputs = population_model.compiled, population_model.outputs
    p = {**FIXED_PARAMS, "contact_rate": 45.0, "extent_drift_high": 0.0}
    res = outputs.evaluate(compiled.run(p, save=outputs.plan(), t0=0.0, t1=100.0, dt=0.2), p)
    times = np.array([0.2, 10.0, 50.0, 100.0])
    for name, values in ref["seed_run_45_0"].items():
        close(np.asarray(res[name].at_times(times).values).ravel(), values, rtol=1e-8)
    close(compiled.vector_field(0.0, compiled.initial_state(p), p).data, ref["vector_field_initial_45_0"])


def test_equilibrium_state(population_model):
    ref = REF["sim_stage"]
    compiled = population_model.compiled
    p = {**FIXED_PARAMS, "contact_rate": 50.0, "extent_drift_high": -0.07}
    eq = ms.equilibrium_state(compiled, p)
    close(eq.data, ref["equilibrium_50_-0.07"], rtol=1e-8, atol=1e-10)
    other = {**p, "contact_rate": 60.0, "extent_drift_high": 0.1}
    close(compiled.vector_field(0.0, eq, other).data, ref["vector_field_at_eq_other_params"], rtol=1e-7, atol=1e-9)


def reference_stage1():
    v = REF["sim_stage"]["stage1_summary"]
    return ms.Stage1Summary(*v, "golden")


def test_stage1_summary_prior():
    prior = reference_stage1().new_setting_prior()
    close([prior.loc, prior.scale], REF["sim_stage"]["new_setting_prior"])


@pytest.mark.parametrize("key", sorted(REF["sim_stage"]["settings"]))
def test_setting_observations_and_likelihood(key):
    ref = REF["sim_stage"]["settings"][key]
    size, start, name = key.split("/")
    k = int(size.split("x")[0])
    design = next(d for d in ms.DESIGNS if d.name == name)
    setting = ms.build_setting(design, *grid(k, k), start)
    assert {kk: float(vv) for kk, vv in setting.run_kwargs.items()} == ref["run_kwargs"]
    close(setting.observations["true"], ref["true"], rtol=1e-8)
    close(setting.observations["observed"], ref["observed"], rtol=1e-8)
    bm = ms.setting_model(setting, reference_stage1().new_setting_prior())
    f = jax.jit(jax.value_and_grad(lambda x: bm.log_likelihood({"contact_rate": x[0], "extent_drift_high": x[1]})))
    for case in ref["loglik"]:
        v, g = f(jnp.asarray(case["point"]))
        close(v, case["value"], rtol=1e-8, atol=1e-8)
        close(g, case["grad"], rtol=1e-6, atol=1e-8)


def test_joint_posterior_mode_and_metric():
    """The dev_eq path on a 4 x 4 grid: joint density, lhs, Newton and the Laplace metric."""
    sys.path.insert(0, str(ROOT / "tools"))
    import run_multisetting as rm

    ref = REF["sim_stage"]["joint_4x4_eq"]
    stage1 = reference_stage1()
    settings = {d.name: ms.build_setting(d, *grid(4, 4), "equilibrium") for d in ms.DESIGNS}
    post, _ = rm.joint_posterior(stage1, settings, likelihood="callback")
    truth = rm.truth_sites(stage1, settings)
    for name, value in ref["truth_sites"].items():
        close(truth[name], value)
    ld, grad = jax.value_and_grad(post.log_density)(post.unconstrain(truth))
    close(ld, ref["log_density_at_truth"], rtol=1e-8)
    for name, value in ref["grad_at_truth"].items():
        close(grad[name], value, rtol=1e-6, atol=1e-8)
    design = wf.evaluate(post, wf.lhs(post, 16, seed=0))
    close(design.log_density, ref["lhs16_log_density"], rtol=1e-8)
    ends, laplace, _ = rm.newton_modes(post, design.best(2), max_iter=30)
    for end, expected in zip(ends, ref["newton_best2"]):
        close(end["log_density"], expected["log_density"], rtol=1e-6)
        close(end["x"], expected["x"], rtol=1e-4, atol=1e-6)
    assert list(laplace.element_names) == ref["laplace_sites"]
    close(laplace.covariance, ref["laplace_cov"], rtol=1e-3, atol=1e-8)
