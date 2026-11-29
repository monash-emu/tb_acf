"""The cohort stage: where cohorts start, the per-cohort likelihood, the hierarchical model and the chunked run."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro.infer.util import log_density

from tb_acf.active_course import focus_band_weights, grid
from tb_acf.cohort_stage.data import load_cohorts
from tb_acf.cohort_stage.fit import INIT_VALUES, PRIORS, hierarchical_model, load_fit, run_nuts_chunked
from tb_acf.cohort_stage.model import SMEAR_FOCUS_BANDS, CohortLikelihood, build_cohort_model

NH = {"extent_diffusion": 0.04, "focus_diffusion": 0.01, "airway_pull": 0.03}


@pytest.fixture(scope="module")
def likelihood():
    return CohortLikelihood(build_cohort_model(*grid(6, 6)), load_cohorts())


def test_data_has_both_statuses_and_finite_logs(likelihood):
    data = likelihood.data
    assert likelihood.statuses == ("positive", "negative")
    assert {s: int((data.smear_status == s).sum()) for s in likelihood.statuses} == {"positive": 41, "negative": 19}
    assert np.isfinite(data.log_observed).all()  # reported zeros count as half a death


@pytest.mark.parametrize("status", ["positive", "negative"])
def test_start_is_one_person_in_its_band(likelihood, status):
    m = likelihood.model
    y0 = np.asarray(m.start(m.params(0.3), status))
    assert y0.sum() == pytest.approx(1.0)
    assert y0[m.compiled.pmap.select(m.state["recovered"])].sum() == 0.0
    weights = focus_band_weights(m.focus, *SMEAR_FOCUS_BANDS[status])
    for f, w in weights.items():
        row = y0[m.compiled.pmap.select(m.state["active"] & m.focus[f])].sum()
        assert (row > 0) == (w > 0), (status, f)


def test_each_cohort_uses_its_own_status_and_drifts(likelihood):
    n = likelihood.data.cohort_ids.size
    status = likelihood.data.smear_status
    v_high, v_low = np.full(n, 0.7), np.full(n, -1.8)
    curves = np.asarray(likelihood.cohort_log_curves(v_high, v_low, NH))  # cohort x year
    for s in likelihood.statuses:
        assert np.allclose(curves[status == s], curves[status == s][:1])  # identical within a status at equal drifts
    assert (curves[status == "negative"][0] < curves[status == "positive"][0]).all()  # closed disease dies more slowly
    # Changing one cohort's drifts changes only its own curve, and faster drift means more deaths
    i = int(np.flatnonzero(status == "negative")[0])
    v_high[i], v_low[i] = 0.9, -1.4
    moved = np.asarray(likelihood.cohort_log_curves(v_high, v_low, NH))
    others = np.arange(n) != i
    assert np.array_equal(moved[others], curves[others])
    assert (moved[i] > curves[i]).all()


def test_hierarchical_model_density_and_drifts(likelihood):
    n = likelihood.data.cohort_ids.size
    z = jnp.linspace(-1.5, 1.5, n)
    params = {**{k: jnp.asarray(v) for k, v in INIT_VALUES.items()}, "cohort_z": z}
    model = hierarchical_model(likelihood)
    value, trace = log_density(model, (), {}, params)
    grad = jax.grad(lambda p: log_density(model, (), {}, p)[0])(params)
    assert np.isfinite(float(value)) and all(np.isfinite(np.asarray(g)).all() for g in grad.values())
    assert np.allclose(trace["airway_drift"]["value"], INIT_VALUES["airway_drift_mean"] + INIT_VALUES["airway_drift_between_sd"] * z)
    assert np.allclose(trace["extrapul_drift"]["value"], INIT_VALUES["extrapul_drift_mean"] + INIT_VALUES["extrapul_drift_between_sd"] * z)
    # The density is the priors plus the likelihood at those drifts
    nh = {"extent_diffusion": np.exp(INIT_VALUES["log_extent_diffusion"]), "focus_diffusion": np.exp(INIT_VALUES["log_focus_diffusion"]),
          "airway_pull": INIT_VALUES["airway_pull"]}
    loglik = likelihood.loglik(trace["airway_drift"]["value"], trace["extrapul_drift"]["value"], INIT_VALUES["cohort_obs_log_sd"], nh)
    log_prior = sum(float(p.make().log_prob(INIT_VALUES[k])) for k, p in PRIORS.items()) + float(
        jax.scipy.stats.norm.logpdf(z).sum())
    assert float(value) == pytest.approx(float(loglik) + log_prior, rel=1e-10)


def test_chunked_run_saves_and_extends(likelihood, tmp_path):
    """A tiny run (1 chain, trees of depth 1): draws saved per chunk, and an extension appends to them."""
    kw = dict(chains=1, chunk=1, nuts_settings={"max_tree_depth": 1}, log=lambda s: None)
    draws = run_nuts_chunked(likelihood, tmp_path, warmup=2, samples=2, **kw)
    assert draws["airway_pull"].shape == (1, 2) and draws["cohort_z"].shape == (1, 2, likelihood.data.cohort_ids.size)
    more = run_nuts_chunked(likelihood, tmp_path, warmup=0, samples=1, extend=True, **kw)
    assert more["airway_pull"].shape == (1, 3)
    np.testing.assert_array_equal(more["airway_pull"][:, :2], draws["airway_pull"])
    assert load_fit(tmp_path)["posterior"]["airway_drift"].shape == (1, 3, likelihood.data.cohort_ids.size)
