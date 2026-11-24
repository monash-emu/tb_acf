"""The population model (tb_acf.population) and the multi-setting helpers built on it."""

import numpy as np
import pytest

from summer4.epi import NormalPrior
from summer4.jax.propertydata import PropertyData
from tb_acf._jax_helpers import CallbackLikelihood
from tb_acf.active_course import grid
from tb_acf.cohort_stage.summary import CohortStageSummary
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.demo import DESIGNS
from tb_acf.sim_stage.equilibrium import EquilibriumStartModel, equilibrium_state
from tb_acf.constants import AGE_BREAKPOINTS
from tb_acf.sim_stage.model import age_group_labels, build_population_model
from tb_acf.sim_stage.settings import EQUILIBRIUM_LEAD, build_setting, setting_model, simulate
from tb_acf import infectiousness_pairs, infectiousness_weights
from tb_acf.inspect import flow_edge_label_pairs


@pytest.fixture(scope="module")
def population_model():
    focus, extent = grid()
    return build_population_model(focus, extent)


def run(population_model, params, **kw):
    p = {**FIXED_PARAMS, **params}
    r = population_model.compiled.run(p, save=population_model.outputs.plan(), **{**dict(t0=0.0, t1=100.0, dt=0.2), **kw})
    assert bool(r.solver.ok)
    return population_model.outputs.evaluate(r, p)


def test_matches_notebook_and_conserves_population(population_model):
    res = run(population_model, {"contact_rate": 45.0, "extent_drift_airway": 0.0})
    pop = np.asarray(res["population"].values)
    np.testing.assert_allclose(pop, 10100.0, rtol=1e-9)  # births replace all deaths
    # Same structure as the population model of notebook 01 at bd2f213, cells 17-19 (257.87 measured there under the
    # upwind scheme; 439.63 after the Scharfetter-Gummel change on extent; 458.90 with it on focus too)
    assert float(res["prevalence_per_100k"].values[-1]) == pytest.approx(458.90, rel=1e-3)


def test_flow_edges(population_model):
    # Progression: incipient -> active, minimal extent, one edge per focus row
    pairs = flow_edge_label_pairs(population_model.compiled, "progression")
    assert len(pairs) == len(population_model.focus.traits)
    for src, dest in pairs:
        assert src == "state=incipient"
        assert "state=active" in dest and "extent=1" in dest
    # Infection: each infectable state -> incipient, one edge each
    for comp in ("mtb_naive", "contained", "cleared", "recovered"):
        assert flow_edge_label_pairs(population_model.compiled, f"infect_{comp}") == [(f"state={comp}", "state=incipient")]
    # Births enter only mtb_naive
    assert flow_edge_label_pairs(population_model.compiled, "birth") == [("IN", "state=mtb_naive")]


def test_first_step_progression_flow(population_model):
    # Progression is rate x incipient stock; at t=0 incipient is empty, so the flow is 0
    res = run(population_model, {"contact_rate": 45.0, "extent_drift_airway": 0.0})
    assert float(res["incidence"].values[0]) == pytest.approx(0.0, abs=1e-12)


def test_survey_outputs(population_model):
    res = run(population_model, {"contact_rate": 60.0, "extent_drift_airway": 0.1})
    prev = np.asarray(res["prevalence_per_100k"].values)
    np.testing.assert_allclose(np.asarray(res["log_prevalence_per_100k"].values), np.log(prev), rtol=1e-12)
    share = np.asarray(res["far_advanced_share"].values)
    assert share[0] == 0.0  # the seed cases start at minimal extent
    assert np.all((share[1:] > 0) & (share[1:] < 1))


def test_settings_have_own_models_and_targets():
    focus, extent = grid()
    a, b = (build_setting(d, focus, extent) for d in DESIGNS[:2])
    assert a.population_model is not b.population_model and a.population_model.compiled is not b.population_model.compiled
    assert a.run_kwargs["t1"] == 100.0 and b.run_kwargs["t1"] == 80.0
    assert a.targets.keys() == ("log_prevalence_per_100k", "log_tb_mortality_per_100k")
    # Observations are reproducible from the design's seed
    again = build_setting(DESIGNS[0], focus, extent)
    np.testing.assert_array_equal(a.observations["observed"], again.observations["observed"])
    # True values are the model's outputs at the truth
    res = simulate(a.population_model, a.design.truth, a.run_kwargs)
    prev = a.observations.query("output == 'prevalence_per_100k'")
    assert float(prev["true"].iloc[0]) == pytest.approx(float(res["prevalence_per_100k"].values[-1]), rel=1e-9)
    # The single-setting model's likelihood is finite at the truth
    cohort_stage_summary = CohortStageSummary(0.079, 0.024, -1.95, 0.13, 0.0, "test")
    bayesian_model = setting_model(a, cohort_stage_summary.new_setting_prior())
    assert np.isfinite(float(bayesian_model.log_likelihood(a.design.truth)))


def test_infectiousness_pairs_reproduce_cell_weights():
    focus, extent = grid()
    pairs = infectiousness_pairs(focus, extent)
    row = {sel: w for sel, w in pairs[: len(focus.traits)]}
    col = {sel: w for sel, w in pairs[len(focus.traits):]}
    for (f, e), w in infectiousness_weights(focus, extent).items():
        assert row[focus[f]] * col[extent[e]] == pytest.approx(w, rel=1e-15)


# --- equilibrium start -------------------------------------------------------------------

def _flat(population_model, params):
    return {**FIXED_PARAMS, **params}


def _final(population_model, p, t1):
    r = population_model.compiled.run(p, t0=0.0, t1=t1, dt=t1)
    return np.asarray(getattr(r.final_state, "data", r.final_state))


def test_equilibrium_state_endemic_matches_long_solve(population_model):
    p = _flat(population_model, {"contact_rate": 50.0, "extent_drift_airway": -0.07})
    eq = equilibrium_state(population_model.compiled, p)
    assert np.abs(np.asarray(population_model.compiled.vector_field(0.0, eq, p).data)).max() < 1e-8
    y, y300 = np.asarray(eq.data), _final(population_model, p, 300.0)
    np.testing.assert_allclose(y.sum(), y300.sum(), rtol=1e-9)  # births replace deaths: total kept
    np.testing.assert_allclose(y, y300, atol=0.1)


def test_equilibrium_state_disease_free_where_tb_dies_out(population_model):
    """Contact rate 10: the root is the disease-free state. A long solve approaches it only slowly
    (0.26 people still infected after 1000 years), so check it is shrinking towards it."""
    p = _flat(population_model, {"contact_rate": 10.0, "extent_drift_airway": 0.0})
    eq = equilibrium_state(population_model.compiled, p)
    assert np.abs(np.asarray(population_model.compiled.vector_field(0.0, eq, p).data)).max() < 1e-8
    y = np.asarray(eq.data)
    naive = np.asarray(eq.keep(population_model.state["mtb_naive"], 0.0).data) != 0
    assert y[~naive].sum() < 1e-6 and np.isclose(y.sum(), 10100.0)
    infected = [_final(population_model, p, t)[~naive].sum() for t in (250.0, 500.0, 1000.0)]
    assert infected[0] > infected[1] > infected[2]


def test_equilibrium_gradient_matches_finite_difference(population_model):
    import jax
    import jax.numpy as jnp
    ones = PropertyData(population_model.compiled.pmap, jnp.ones(population_model.compiled.pmap.size))
    active = np.asarray(ones.keep(population_model.state["active"]).data) != 0

    def prev(c, v):
        y = equilibrium_state(population_model.compiled, _flat(population_model, {"contact_rate": c, "extent_drift_airway": v})).data
        return jnp.sum(jnp.where(active, y, 0.0)) / jnp.sum(y)

    g = jax.grad(prev, argnums=(0, 1))(50.0, 0.0)
    h = 1e-4
    fd_c = (prev(50.0 + h, 0.0) - prev(50.0 - h, 0.0)) / (2 * h)
    fd_v = (prev(50.0, h) - prev(50.0, -h)) / (2 * h)
    np.testing.assert_allclose([float(g[0]), float(g[1])], [float(fd_c), float(fd_v)], rtol=1e-4)


def test_equilibrium_start_setting():
    focus, extent = grid(4, 4)
    d = DESIGNS[0]
    setting = build_setting(d, focus, extent, "equilibrium")
    assert setting.start == "equilibrium"
    assert setting.run_kwargs["t0"] == min(d.targets[0].times + d.targets[1].times) - EQUILIBRIUM_LEAD
    assert setting.run_kwargs["t1"] == d.t1
    bayesian_model = setting_model(setting, NormalPrior("extent_drift_airway", 0.07, 0.15))
    assert isinstance(bayesian_model, EquilibriumStartModel)
    ll = float(bayesian_model.log_likelihood(d.truth))
    assert np.isfinite(ll)
    # The model's own run at the truth reproduces the noiseless values behind the observations
    res = simulate(setting.population_model, d.truth, setting.run_kwargs, "equilibrium")
    obs = setting.observations
    for _, row in obs.iterrows():
        v = float(np.asarray(res[row["output"]].at_times(np.array([row["time"]])).values).ravel()[0])
        np.testing.assert_allclose(v, row["true"], rtol=1e-9)
    with pytest.raises(ValueError):
        build_setting(d, focus, extent, "bogus")


def test_callback_likelihood_matches_model():
    """Value and gradient through the host callback equal the BayesianModel's, inside jit and vmap."""
    import jax
    import jax.numpy as jnp
    focus, extent = grid(4, 4)
    setting = build_setting(DESIGNS[1], focus, extent, "equilibrium")
    bayesian_model = setting_model(setting, NormalPrior("extent_drift_airway", 0.07, 0.15))
    cb = CallbackLikelihood(bayesian_model)

    def f(model):
        return lambda c, v: model.log_likelihood({"contact_rate": c, "extent_drift_airway": v})

    a = (jnp.float64(42.0), jnp.float64(0.05))
    v0, g0 = jax.jit(jax.value_and_grad(f(bayesian_model), argnums=(0, 1)))(*a)
    v1, g1 = jax.jit(jax.value_and_grad(f(cb), argnums=(0, 1)))(*a)
    np.testing.assert_allclose(float(v1), float(v0), rtol=1e-12)
    np.testing.assert_allclose([float(g) for g in g1], [float(g) for g in g0], rtol=1e-10)
    cs = jnp.array([38.0, 42.0, 46.0])
    # vmap runs the callback point by point; compare with single evaluations (a vmapped inline
    # solve shares adaptive steps across the batch and differs by about 1e-6)
    single = jax.jit(f(bayesian_model))
    np.testing.assert_allclose(jax.jit(jax.vmap(f(cb), in_axes=(0, None)))(cs, a[1]),
                               [float(single(c, a[1])) for c in cs], rtol=1e-12)


# --- age groups ----------------------------------------------------------------------------



@pytest.fixture(scope="module")
def aged_model():
    focus, extent = grid()
    return build_population_model(focus, extent, age_breakpoints=AGE_BREAKPOINTS)


def test_age_group_labels():
    assert age_group_labels((0, 5, 15)) == {"0": "0–4", "5": "5–14", "15": "15+"}
    assert age_group_labels((0, 15, 65)) == {"0": "0–14", "15": "15–64", "65": "65+"}


def test_age_flow_edges(aged_model):
    c = aged_model.compiled
    ageing = flow_edge_label_pairs(c, "ageing")
    assert len(ageing) == 2 * c.pmap.size // 3  # every compartment of the two younger bands
    for src, dest in ageing:
        s_cell, s_age = src.rsplit("_age=", 1)
        d_cell, d_age = dest.rsplit("_age=", 1)
        assert s_cell == d_cell and (s_age, d_age) in {("0", "5"), ("5", "15")}
    assert flow_edge_label_pairs(c, "birth") == [("IN", "state=mtb_naive_age=0")]
    assert len(flow_edge_label_pairs(c, "death")) == c.pmap.size
    # Infection and progression stay within an age band
    for src, dest in flow_edge_label_pairs(c, "infect_mtb_naive") + flow_edge_label_pairs(c, "progression"):
        assert src.rsplit("_age=", 1)[1] == dest.rsplit("_age=", 1)[1]
    assert len(flow_edge_label_pairs(c, "progression")) == 3 * len(aged_model.focus.traits)


def test_age_groups_reproduce_model_without_age(population_model, aged_model):
    """Ageing only moves people between bands and every band has the same rates, so the totals are unchanged."""
    params = {"contact_rate": 45.0, "extent_drift_airway": 0.0}
    base, aged = run(population_model, params), run(aged_model, params)
    np.testing.assert_allclose(np.asarray(aged["population"].values), 10100.0, rtol=1e-9)
    for k in ("prevalence_per_100k", "tb_mortality_per_100k", "far_advanced_share", "incidence"):
        np.testing.assert_allclose(np.asarray(aged[k].values)[1:], np.asarray(base[k].values)[1:], rtol=1e-5)


def test_ageing_first_step_and_stable_distribution(aged_model):
    from summer4 import Compartments, FlowMass, OutputSet
    from tb_acf.sim_stage.model import stable_age_distribution
    share = stable_age_distribution(AGE_BREAKPOINTS, 1 / 70)
    # n_0 = 5B / (1 + 5 mu), n_5 = n_0 (1/5) / (1/10 + mu), n_15 = n_5 (1/10) / mu
    assert share["0"] == pytest.approx(0.4 / 6, rel=1e-12) and share["5"] == pytest.approx(0.7 / 6, rel=1e-12)
    outs = OutputSet()
    outs["ageing"] = FlowMass("ageing").sum_by(aged_model.age, side="source")
    for a in aged_model.age.traits:
        outs[f"pop_{a}"] = Compartments(where=aged_model.age[a]).sum_by()
    p = {**FIXED_PARAMS, "contact_rate": 45.0, "extent_drift_airway": 0.0}
    res = outs.evaluate(aged_model.compiled.run(p, save=outs.plan(), t0=0.0, t1=1.0, dt=0.2), p)
    first = res["ageing"].to_pandas().iloc[0]
    n0, n5 = (float(np.asarray(res[f"pop_{a}"].values)[0]) for a in ("0", "5"))
    assert n0 == pytest.approx(10000.0 * share["0"], rel=1e-12)  # seed cases are all 15+
    assert first["age=0"] == pytest.approx(n0 / 5, rel=1e-12)
    assert first["age=5"] == pytest.approx(n5 / 10, rel=1e-12)
    assert first["age=15"] == 0.0


def test_equilibrium_state_with_age_groups():
    """The equilibrium start works on the age-stratified model and its totals match the model without age."""
    focus, extent = grid(4, 4)
    base = build_population_model(focus, extent)
    aged = build_population_model(focus, extent, age_breakpoints=AGE_BREAKPOINTS)
    p = {**FIXED_PARAMS, "contact_rate": 45.0, "extent_drift_airway": 0.0}
    yb = np.asarray(equilibrium_state(base.compiled, p).data)
    ya = np.asarray(equilibrium_state(aged.compiled, p).data).reshape(-1, 3).sum(axis=1)
    np.testing.assert_allclose(ya, yb, rtol=1e-8, atol=1e-8)
