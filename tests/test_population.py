"""The population model (tb_acf.population) and the multi-setting helpers built on it."""

import numpy as np
import pytest

from tb_acf import multisetting as ms
from tb_acf import infectiousness_pairs, infectiousness_weights
from tb_acf.inspect import flow_edge_label_pairs
from tb_acf.population import FIXED_PARAMS, build_population_model, grid


@pytest.fixture(scope="module")
def pm():
    focus, extent = grid()
    return build_population_model(focus, extent)


def run(pm, params, **kw):
    p = {**FIXED_PARAMS, **params}
    r = pm.compiled.run(p, save=pm.outputs.plan(), **{**dict(t0=0.0, t1=100.0, dt=0.2), **kw})
    assert bool(r.solver.ok)
    return pm.outputs.evaluate(r, p)


def test_matches_notebook_and_conserves_population(pm):
    res = run(pm, {"contact_rate": 45.0, "extent_drift_high": 0.0})
    pop = np.asarray(res["population"].values)
    np.testing.assert_allclose(pop, 10100.0, rtol=1e-9)  # births replace all deaths
    # Same structure as notebooks/01-TBModel.ipynb cells 17-19 (257.87 measured there under the
    # upwind scheme; 439.63 measured here after the Scharfetter-Gummel change)
    assert float(res["prevalence_per_100k"].values[-1]) == pytest.approx(439.63, rel=1e-3)


def test_flow_edges(pm):
    # Progression: incipient -> active, minimal extent, one edge per focus row
    pairs = flow_edge_label_pairs(pm.compiled, "progression")
    assert len(pairs) == len(pm.focus.traits)
    for src, dest in pairs:
        assert src == "stage=incipient"
        assert "stage=active" in dest and "extent=1" in dest
    # Infection: each infectable stage -> incipient, one edge each
    for comp in ("mtb_naive", "contained", "cleared", "recovered"):
        assert flow_edge_label_pairs(pm.compiled, f"infect_{comp}") == [(f"stage={comp}", "stage=incipient")]
    # Births enter only mtb_naive
    assert flow_edge_label_pairs(pm.compiled, "birth") == [("IN", "stage=mtb_naive")]


def test_first_step_progression_flow(pm):
    # Progression is rate x incipient stock; at t=0 incipient is empty, so the flow is 0
    res = run(pm, {"contact_rate": 45.0, "extent_drift_high": 0.0})
    assert float(res["incidence"].values[0]) == pytest.approx(0.0, abs=1e-12)


def test_survey_outputs(pm):
    res = run(pm, {"contact_rate": 60.0, "extent_drift_high": 0.1})
    prev = np.asarray(res["prevalence_per_100k"].values)
    np.testing.assert_allclose(np.asarray(res["log_prevalence_per_100k"].values), np.log(prev), rtol=1e-12)
    share = np.asarray(res["far_advanced_share"].values)
    assert share[0] == 0.0  # the seed cases start at minimal extent
    assert np.all((share[1:] > 0) & (share[1:] < 1))


def test_settings_have_own_models_and_targets():
    focus, extent = grid()
    a, b = (ms.build_setting(d, focus, extent) for d in ms.DESIGNS[:2])
    assert a.pm is not b.pm and a.pm.compiled is not b.pm.compiled
    assert a.run_kwargs["t1"] == 100.0 and b.run_kwargs["t1"] == 80.0
    assert a.targets.keys() == ("log_prevalence_per_100k", "log_tb_mortality_per_100k")
    # Observations are reproducible from the design's seed
    again = ms.build_setting(ms.DESIGNS[0], focus, extent)
    np.testing.assert_array_equal(a.observations["observed"], again.observations["observed"])
    # True values are the model's outputs at the truth
    res = ms.simulate(a.pm, a.design.truth, a.run_kwargs)
    prev = a.observations.query("output == 'prevalence_per_100k'")
    assert float(prev["true"].iloc[0]) == pytest.approx(float(res["prevalence_per_100k"].values[-1]), rel=1e-9)
    # The single-setting model's likelihood is finite at the truth
    s1 = ms.Stage1Summary(0.079, 0.024, -1.95, 0.13, 0.0, "test")
    bm = ms.setting_model(a, s1.new_setting_prior())
    assert np.isfinite(float(bm.log_likelihood(a.design.truth)))


def test_infectiousness_pairs_reproduce_cell_weights():
    focus, extent = grid()
    pairs = infectiousness_pairs(focus, extent)
    row = {sel: w for sel, w in pairs[: len(focus.traits)]}
    col = {sel: w for sel, w in pairs[len(focus.traits):]}
    for (f, e), w in infectiousness_weights(focus, extent).items():
        assert row[focus[f]] * col[extent[e]] == pytest.approx(w, rel=1e-15)
