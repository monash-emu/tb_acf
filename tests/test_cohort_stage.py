"""The cohort stage: where cohorts start, the per-cohort likelihood, the hierarchical model and the chunked run."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro.infer.util import log_density

from tb_acf.active_course import focus_band_weights, grid
from tb_acf.cohort_stage.data import load_cohorts
from tb_acf.cohort_stage.fit import INIT_VALUES, PRIORS, hierarchical_model, load_fit, run_nuts_chunked
from tb_acf.cohort_stage.model import BACKGROUND, SMEAR_FOCUS_BANDS, CohortLikelihood, build_cohort_model

NH = {"extent_diffusion": 0.04, "focus_diffusion": 0.01, "airway_pull": 0.03}


@pytest.fixture(scope="module")
def likelihood():
    return CohortLikelihood(build_cohort_model(*grid(6, 6)), load_cohorts())


def test_data_has_both_statuses_and_finite_logs(likelihood):
    data = likelihood.data
    assert likelihood.statuses == ("positive", "negative")
    assert {s: int((data.smear_status == s).sum()) for s in likelihood.statuses} == {"positive": 41, "negative": 19}
    # Interval deaths and numbers at risk, reconstructed from the cumulative percentages
    assert int(data.deaths.sum()) == 20480 and ((data.deaths == 0) & data.observed_mask).sum() == 72
    assert (data.deaths <= data.at_risk).all() and (data.previous_year < data.years[None]).all()


@pytest.mark.parametrize("status", ["positive", "negative"])
def test_start_is_one_person_in_its_band(likelihood, status):
    m = likelihood.model
    y0 = np.asarray(m.start(m.params(0.3, {BACKGROUND: 0.0085}), status))
    assert y0.sum() == pytest.approx(1.0)
    assert y0[m.compiled.pmap.select(m.state["recovered"])].sum() == 0.0
    weights = focus_band_weights(m.focus, *SMEAR_FOCUS_BANDS[status])
    for f, w in weights.items():
        row = y0[m.compiled.pmap.select(m.state["active"] & m.focus[f])].sum()
        assert (row > 0) == (w > 0), (status, f)


def test_each_cohort_uses_its_own_status_and_drifts(likelihood):
    n = likelihood.data.cohort_ids.size
    status = likelihood.data.smear_status
    v_high, v_low = np.full(n, 0.7), np.full(n, -1.3)
    curves = np.asarray(likelihood.cohort_curves(v_high, v_low, NH))[:, 1:]  # cohort x year
    # Identical for cohorts with the same smear status, drifts and background death rate
    # (Backer's two cohorts, say), different when only the status differs
    groups = {}
    for i, key in enumerate(zip(status, likelihood.data.background_mortality)):
        groups.setdefault(key, []).append(i)
    shared = [g for g in groups.values() if len(g) > 1]
    assert shared
    for g in shared:
        assert np.allclose(curves[g], curves[g[:1]])
    neg, pos = (likelihood.curve(0.7, s, {**NH, "extent_drift_parenchyma": -1.3, BACKGROUND: 0.0085}) for s in ("negative", "positive"))
    assert (np.asarray(neg)[1:] < np.asarray(pos)[1:]).all()  # closed disease dies more slowly
    # Changing one cohort's drifts changes only its own curve, and faster drift means more deaths
    i = int(np.flatnonzero(status == "negative")[0])
    v_high[i], v_low[i] = 0.9, -1.4
    moved = np.asarray(likelihood.cohort_curves(v_high, v_low, NH))[:, 1:]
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
    assert np.allclose(trace["parenchyma_drift"]["value"], INIT_VALUES["parenchyma_drift_mean"] + INIT_VALUES["parenchyma_drift_between_sd"] * z)
    # The density is the priors plus the likelihood at those drifts
    nh = {"extent_diffusion": np.exp(INIT_VALUES["log_extent_diffusion"]), "focus_diffusion": np.exp(INIT_VALUES["log_focus_diffusion"]),
          "airway_pull": INIT_VALUES["airway_pull"]}
    loglik = likelihood.loglik(trace["airway_drift"]["value"], trace["parenchyma_drift"]["value"], INIT_VALUES["cohort_overdispersion"], nh)
    log_prior = sum(float(p.make().log_prob(INIT_VALUES[k])) for k, p in PRIORS.items()) + float(
        jax.scipy.stats.norm.logpdf(z).sum())
    assert float(value) == pytest.approx(float(loglik) + log_prior, rel=1e-10)


def test_beta_binomial_likelihood(likelihood):
    """Each report's deaths are beta-binomial given survival to the previous report; rho -> 0 is the binomial."""
    from scipy.stats import betabinom, binom

    data = likelihood.data
    n = data.cohort_ids.size
    v_high, v_low = np.full(n, 0.7), np.full(n, -1.3)
    p = np.asarray(likelihood.interval_death_probabilities(v_high, v_low, NH))
    curves = np.asarray(likelihood.cohort_curves(v_high, v_low, NH))
    i = int(np.argmax(data.observed_mask.sum(1)))  # a cohort with many reports
    for j in np.flatnonzero(data.observed_mask[i])[:3]:
        f_prev, f_now = curves[i, data.previous_year[i, j]], curves[i, j + 1]
        assert p[i, j] == pytest.approx((f_now - f_prev) / (1 - f_prev), rel=1e-12)
    rho = 0.02
    ll = np.asarray(likelihood.cohort_loglik(v_high, v_low, rho, NH))
    c = (1 - rho) / rho
    expected = sum(betabinom.logpmf(data.deaths[i, j], data.at_risk[i, j], p[i, j] * c, (1 - p[i, j]) * c)
                   for j in np.flatnonzero(data.observed_mask[i]))
    assert ll[i] == pytest.approx(expected, rel=1e-9)
    near_binomial = float(np.asarray(likelihood.cohort_loglik(v_high, v_low, 1e-9, NH))[i])
    binomial = sum(binom.logpmf(data.deaths[i, j], data.at_risk[i, j], p[i, j]) for j in np.flatnonzero(data.observed_mask[i]))
    assert near_binomial == pytest.approx(binomial, rel=1e-4)


def test_chunked_run_saves_and_extends(likelihood, tmp_path):
    """A tiny run (1 chain, trees of depth 1): draws saved per chunk, and an extension appends to them."""
    kw = dict(chains=1, chunk=1, nuts_settings={"max_tree_depth": 1}, log=lambda s: None)
    draws = run_nuts_chunked(likelihood, tmp_path, warmup=2, samples=2, **kw)
    assert draws["airway_pull"].shape == (1, 2) and draws["cohort_z"].shape == (1, 2, likelihood.data.cohort_ids.size)
    more = run_nuts_chunked(likelihood, tmp_path, warmup=0, samples=1, extend=True, **kw)
    assert more["airway_pull"].shape == (1, 3)
    np.testing.assert_array_equal(more["airway_pull"][:, :2], draws["airway_pull"])
    assert load_fit(tmp_path)["posterior"]["airway_drift"].shape == (1, 3, likelihood.data.cohort_ids.size)
