"""Landscape stage: where cohorts start, the per-cohort likelihood, the hierarchical model and the chunked run."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro.infer.util import log_density

from tb_landscape.active_course import DIAGNOSIS_RATE, axis_traits, diagnosed_distribution, focus_band_weights, grid, steady_state_prevalence
from tb_landscape.landscape_stage.conversion import FRIMODT_MOLLER, RAJ_NARAIN
from tb_landscape.landscape_stage.data import BAART, load_cohorts
from tb_landscape.landscape_stage.fit import (
    CHAIN_STARTS, DIAGNOSIS_RATE_INIT, EXTENT_DIFFUSIONS, INIT_VALUES, MID_DRIFTS, PRIORS, chain_starts, cohort_end_drifts, draws_to_idata, flat_posterior,
    hierarchical_model, load_fit, run_nuts_chunked, shared_sites,
)
from tb_landscape.landscape_stage.model import (
    BACKGROUND_MORTALITY_RATE, FIT_DT, FOCUS_BANDS, OPEN_FOCUS_MIN, CohortLikelihood, build_cohort_model, end_drifts,
)
from tb_landscape.parameters import FIXED_PARAMS

NH = {"extent_diffusion_closed": 0.04, "extent_diffusion_open": 0.04, "focus_diffusion": 0.01, "focus_drift": 0.03}


@pytest.fixture(scope="module")
def likelihood():
    return CohortLikelihood(build_cohort_model(*grid(6, 6)), load_cohorts())


def test_data_has_both_statuses_and_finite_logs(likelihood):
    data = likelihood.data
    assert likelihood.cohort_types == ("O", "C")
    assert {s: int((data.cohort_type == s).sum()) for s in likelihood.cohort_types} == {"O": 41, "C": 15}
    # Interval deaths and numbers at risk, reconstructed from the cumulative percentages
    assert int(data.deaths.sum()) == 20481 and ((data.deaths == 0) & data.observed_mask).sum() == 72
    assert (data.deaths <= data.at_risk).all() and (data.previous_year < data.years[None]).all()


def test_baart_cohorts_are_pooled_by_period():
    """Each period's smear-positive and smear-negative-at-discharge Baart De La Faille cohorts are one O
    cohort, of their summed size, dying at their size-weighted percentages (TASKS C7)."""
    data = load_cohorts()
    baart = data.cohorts[data.cohorts["author"] == BAART]
    assert list(baart.index) == [1, 2, 3, 4] and (baart["cohort_type"] == "O").all()
    assert list(baart["cohort_size"]) == [177 + 103, 149 + 110, 125 + 220, 83 + 164]
    first = data.observations[data.observations["cohort_id"] == 1].set_index("time_years")["perc_death"]
    assert first[2] == pytest.approx((43 * 177 + 13 * 103) / 280)
    assert first[10] == pytest.approx((71 * 177 + 34 * 103) / 280)


@pytest.mark.parametrize("status", ["O", "C"])
def test_start_is_one_person_in_its_band(likelihood, status):
    m = likelihood.model
    y0 = np.asarray(m.start(m.params(0.3, {BACKGROUND_MORTALITY_RATE: 0.0085}), status))
    assert y0.sum() == pytest.approx(1.0)
    assert y0[m.compiled.pmap.select(m.state["recovered"])].sum() == 0.0
    weights = focus_band_weights(m.focus, *FOCUS_BANDS[status])
    for f, w in weights.items():
        row = y0[m.compiled.pmap.select(m.state["active"] & m.focus[f])].sum()
        assert (row > 0) == (w > 0), (status, f)


def test_each_cohort_uses_its_own_status_and_drifts(likelihood):
    n = likelihood.data.cohort_ids.size
    status = likelihood.data.cohort_type
    v_o, v_c = np.full(n, 0.7), np.full(n, -1.3)
    curves = np.asarray(likelihood.cohort_curves(v_o, v_c, NH))[:, 1:]  # cohort x year
    # Identical for cohorts with the same smear status, drifts and background death rate
    # (Backer's two cohorts, say), different when only the status differs
    groups = {}
    for i, key in enumerate(zip(status, likelihood.data.background_mortality)):
        groups.setdefault(key, []).append(i)
    shared = [g for g in groups.values() if len(g) > 1]
    assert shared
    for g in shared:
        assert np.allclose(curves[g], curves[g[:1]])
    neg, pos = (likelihood.curve(0.7, s, {**NH, "extent_drift_closed": -1.3, BACKGROUND_MORTALITY_RATE: 0.0085}) for s in ("C", "O"))
    assert (np.asarray(neg)[1:] < np.asarray(pos)[1:]).all()  # C cohorts die more slowly
    # Changing one cohort's drifts changes only its own curve, and faster drift means more deaths
    i = int(np.flatnonzero(status == "C")[0])
    v_o[i], v_c[i] = 0.9, -1.4
    moved = np.asarray(likelihood.cohort_curves(v_o, v_c, NH))[:, 1:]
    others = np.arange(n) != i
    assert np.array_equal(moved[others], curves[others])
    assert (moved[i] > curves[i]).all()


def test_hierarchical_model_density_and_drifts(likelihood):
    n = likelihood.data.cohort_ids.size
    z = jnp.linspace(-1.5, 1.5, n)
    params = {**{k: jnp.asarray(v) for k, v in INIT_VALUES.items()}, "z": z}
    model = hierarchical_model(likelihood)
    value, trace = log_density(model, (), {}, params)
    grad = jax.grad(lambda p: log_density(model, (), {}, p)[0])(params)
    assert np.isfinite(float(value)) and all(np.isfinite(np.asarray(g)).all() for g in grad.values())
    # Each cohort's effect moves the drift at the middle of its own half only (y = 0.75 or 0.25 on the line between its ends)
    is_open = likelihood.data.cohort_type == "O"
    v_o, v_c = (np.asarray(trace[k]["value"]) for k in ("extent_drift_open", "extent_drift_closed"))
    mid = {k: float(trace[k]["value"]) for k in MID_DRIFTS}
    assert mid["extent_drift_closed_mid_sd"] == pytest.approx(INIT_VALUES["extent_peclet_sd"] * np.exp(INIT_VALUES["log_extent_diffusion_closed"]))
    assert np.allclose(0.75 * v_o + 0.25 * v_c, mid["extent_drift_open_mid_mean"] + mid["extent_drift_open_mid_sd"] * z * is_open)
    assert np.allclose(0.25 * v_o + 0.75 * v_c, mid["extent_drift_closed_mid_mean"] + mid["extent_drift_closed_mid_sd"] * z * ~is_open)
    typical = [float(trace[k]["value"]) for k in ("extent_drift_open_mean", "extent_drift_closed_mean")]
    assert typical == pytest.approx([0.06, -0.49]) and cohort_end_drifts(mid, "O") == pytest.approx(typical)
    # The density is the priors plus the likelihood at those drifts
    nh = {**{k: np.exp(INIT_VALUES[f"log_{k}"]) for k in EXTENT_DIFFUSIONS}, "focus_diffusion": np.exp(INIT_VALUES["log_focus_diffusion"]),
          "focus_drift": INIT_VALUES["focus_drift"]}
    loglik = likelihood.loglik(trace["extent_drift_open"]["value"], trace["extent_drift_closed"]["value"], INIT_VALUES["overdispersion"], nh)
    loglik += likelihood.open_share_loglik(*typical,
                                           INIT_VALUES["open_share_overdispersion"], nh)
    log_prior = sum(float(p.make().log_prob(INIT_VALUES[k])) for k, p in PRIORS.items()) + float(
        jax.scipy.stats.norm.logpdf(z).sum())
    assert float(value) == pytest.approx(float(loglik) + log_prior, rel=1e-10)


def test_beta_binomial_likelihood(likelihood):
    """Each report's deaths are beta-binomial given survival to the previous report; rho -> 0 is the binomial."""
    from scipy.stats import betabinom, binom

    data = likelihood.data
    n = data.cohort_ids.size
    v_o, v_c = np.full(n, 0.7), np.full(n, -1.3)
    p = np.asarray(likelihood.interval_death_probabilities(v_o, v_c, NH))
    curves = np.asarray(likelihood.cohort_curves(v_o, v_c, NH))
    i = int(np.argmax(data.observed_mask.sum(1)))  # a cohort with many reports
    for j in np.flatnonzero(data.observed_mask[i])[:3]:
        f_prev, f_now = curves[i, data.previous_year[i, j]], curves[i, j + 1]
        assert p[i, j] == pytest.approx((f_now - f_prev) / (1 - f_prev), rel=1e-12)
    rho = 0.02
    ll = np.asarray(likelihood.cohort_loglik(v_o, v_c, rho, NH))
    c = (1 - rho) / rho
    expected = sum(betabinom.logpmf(data.deaths[i, j], data.at_risk[i, j], p[i, j] * c, (1 - p[i, j]) * c)
                   for j in np.flatnonzero(data.observed_mask[i]))
    assert ll[i] == pytest.approx(expected, rel=1e-9)
    near_binomial = float(np.asarray(likelihood.cohort_loglik(v_o, v_c, 1e-9, NH))[i])
    binomial = sum(binom.logpmf(data.deaths[i, j], data.at_risk[i, j], p[i, j]) for j in np.flatnonzero(data.observed_mask[i]))
    assert near_binomial == pytest.approx(binomial, rel=1e-4)


def test_open_share_likelihood(likelihood):
    """The studies with both cohort types; the O share of pulmonary patients at diagnosis; its beta-binomial."""
    from scipy.stats import betabinom

    counts = likelihood.open_share_counts
    assert counts.to_dict("index") == {"Furth": {"O": 996, "C": 469}, "Magnusson": {"O": 379, "C": 413}}
    m = likelihood.model
    p = m.params(0.7, {**NH, "extent_drift_closed": -1.3, BACKGROUND_MORTALITY_RATE: likelihood.typical_background_mortality})
    q = float(m.open_share(p))
    # Direct from the distribution at diagnosis: pulmonary rows weighted by their share above the threshold
    prev = np.asarray(diagnosed_distribution(m.compiled, p, m.state, m.focus, m.extent))
    rows = {f: prev[m.compiled.pmap.select(m.state["active"] & m.focus[f])].sum() for f in m.focus.traits}
    above = sum(rows[f] * w for f, w in focus_band_weights(m.focus, OPEN_FOCUS_MIN, 1.0).items())
    assert q == pytest.approx(above / sum(rows[f] for f in axis_traits(m.focus)), rel=1e-10)
    assert 0.0 < q < 1.0
    rho = 0.05
    c = (1 - rho) / rho
    expected = betabinom.logpmf(counts["O"].to_numpy(), counts.sum(axis=1).to_numpy(), q * c, (1 - q) * c).sum()
    assert float(likelihood.open_share_loglik(0.7, -1.3, rho, NH)) == pytest.approx(expected, rel=1e-6)  # numpyro vs scipy beta functions
    # Only one cohort type: no study has both, so no term
    o_only = CohortLikelihood(likelihood.model, load_cohorts("O"))
    assert o_only.open_share_counts.empty and float(o_only.open_share_loglik(0.7, -1.3, rho, NH)) == 0.0


def test_conversion_likelihood():
    """The conversion study: first passage from negative to positive focus, its multinomial, and one more C cohort."""
    from dataclasses import replace

    from scipy.integrate import solve_ivp
    from scipy.stats import multinomial

    fixed = {**FIXED_PARAMS, "extrapulmonary_share": 0.0}
    model = build_cohort_model(*grid(4, 4, extrapulmonary=False), fixed)
    lik = CohortLikelihood(model, load_cohorts(), dt=FIT_DT, conversion=FRIMODT_MOLLER)
    assert list(FRIMODT_MOLLER.outcome_counts) == [11, 7, 7, 61]
    curve = np.asarray(lik.conversion_curve(0.1, -0.6, NH))
    assert (np.diff([0.0, *curve, 1.0]) > 0).all()
    # Independently: integrate the flow over the threshold among the never-positive (start: prevalence below it)
    p = model.params(0.1, {**NH, "extent_drift_closed": -0.6, BACKGROUND_MORTALITY_RATE: lik.typical_background_mortality})
    q = np.asarray(jax.jacfwd(lambda y: jnp.asarray(model.compiled.vector_field(0.0, y, p)))(jnp.zeros(model.compiled.pmap.size)))
    rows = [model.compiled.pmap.select(model.state["active"] & model.focus[f]) for f in model.focus.traits]
    negative, active = np.concatenate(rows[:2]), np.concatenate(rows)
    entry = np.isin(active, rows[0][:1]).astype(float)
    start = np.linalg.solve(-q[np.ix_(active, active)], entry)[:negative.size]
    out = q[np.ix_(np.concatenate(rows[2:]), negative)].sum(0)
    field = lambda t, y: np.append(q[np.ix_(negative, negative)] @ y[:-1], out @ y[:-1])
    solved = solve_ivp(field, (0, 3), np.append(start / start.sum(), 0.0), t_eval=(1, 2, 3), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(curve, solved.y[-1], rtol=1e-6)
    expected = multinomial.logpmf([11, 7, 7, 61], 86, np.diff([0.0, *curve, 1.0]))
    assert float(lik.conversion_loglik(0.1, -0.6, NH)) == pytest.approx(expected, rel=1e-6)
    # In the model it adds its likelihood and its own standard normal effect
    params = {**{k: jnp.asarray(v) for k, v in INIT_VALUES.items()}, "z": jnp.zeros(lik.data.cohort_ids.size)}
    without, _ = log_density(hierarchical_model(CohortLikelihood(model, lik.data, dt=FIT_DT)), (), {}, params)
    with_, trace = log_density(hierarchical_model(lik), (), {}, {**params, "z_conversion": jnp.asarray(0.7)})
    added = float(lik.conversion_loglik_at(trace["conversion_curve"]["value"])) + float(jax.scipy.stats.norm.logpdf(0.7))
    assert float(with_ - without) == pytest.approx(added, rel=1e-6)
    with pytest.raises(ValueError, match="row boundary"):
        CohortLikelihood(model, lik.data, conversion=replace(FRIMODT_MOLLER, positive_focus_min=0.4)).conversion_curve(0.1, -0.6, NH)


def test_reversion_likelihood():
    """The reversion study: state at the second examination, its multinomial, and one more O cohort."""
    from scipy.integrate import solve_ivp
    from scipy.stats import multinomial

    model = build_cohort_model(*grid(4, 4, extrapulmonary=False), {**FIXED_PARAMS, "extrapulmonary_share": 0.0})
    lik = CohortLikelihood(model, load_cohorts(), dt=FIT_DT, reversion=RAJ_NARAIN)
    counts = RAJ_NARAIN.outcome_counts
    assert counts.sum() == 62 and list(np.round(100 * counts / 62)) == [34, 35, 31]  # as published
    outcome = np.asarray(lik.reversion_outcome(0.1, -0.6, NH))
    assert outcome.sum() == pytest.approx(1.0) and (outcome > 0).all()
    # Independently: integrate the whole model from prevalence in the O rows
    p = model.params(0.1, {**NH, "extent_drift_closed": -0.6, BACKGROUND_MORTALITY_RATE: lik.typical_background_mortality})
    rows = [model.compiled.pmap.select(model.state["active"] & model.focus[f]) for f in model.focus.traits]
    prevalence = np.asarray(steady_state_prevalence(model.compiled, p, model.state, model.focus, model.extent))
    start = np.zeros(prevalence.size)
    open_cells = np.concatenate(rows[2:])
    start[open_cells] = prevalence[open_cells] / prevalence[open_cells].sum()
    field = jax.jit(lambda t, y: model.compiled.vector_field(0.0, y, p))
    end = solve_ivp(lambda t, y: np.asarray(field(t, y)), (0, 1.5), start, rtol=1e-9, atol=1e-11).y[:, -1]
    expected = [1.0 - end.sum(), end[open_cells].sum(), end.sum() - end[open_cells].sum()]
    np.testing.assert_allclose(outcome, expected, rtol=1e-6)
    ll = multinomial.logpmf(counts, 62, expected)
    assert float(lik.reversion_loglik(0.1, -0.6, NH)) == pytest.approx(ll, rel=1e-5)
    # In the model it adds its likelihood and its own standard normal effect
    params = {**{k: jnp.asarray(v) for k, v in INIT_VALUES.items()}, "z": jnp.zeros(lik.data.cohort_ids.size)}
    without, _ = log_density(hierarchical_model(CohortLikelihood(model, lik.data, dt=FIT_DT)), (), {}, params)
    with_, trace = log_density(hierarchical_model(lik), (), {}, {**params, "z_reversion": jnp.asarray(0.7)})
    added = float(lik.reversion_loglik_at(trace["reversion_outcome"]["value"])) + float(jax.scipy.stats.norm.logpdf(0.7))
    assert float(with_ - without) == pytest.approx(added, rel=1e-6)


def test_chains_start_alternately_in_each_solution(likelihood):
    """Each chain's start, read back on the natural scale, is one of ``CHAIN_STARTS`` in turn."""
    from numpyro.distributions import biject_to

    starts = chain_starts(likelihood, 4)
    for k, prior in PRIORS.items():
        natural = biject_to(prior.make().support)(starts[k])
        np.testing.assert_allclose(natural, [CHAIN_STARTS[c % 2][k] for c in range(4)], rtol=1e-6)
    assert starts["z"].shape == (4, likelihood.data.cohort_ids.size) and not starts["z"].any()


@pytest.mark.parametrize("size", [2, 4, 6])
def test_compiled_distributions_match_uncompiled(size):
    """Prevalence, the O share at diagnosis, conversion and reversion are the same compiled as not, and prevalence solves its
    equation (jax 0.6.2 compiles them to wrong numbers unless a compiler pass is off, tb_landscape/__init__.py)."""
    model = build_cohort_model(*grid(size, size, extrapulmonary=False), {**FIXED_PARAMS, "extrapulmonary_share": 0.0})
    lik = CohortLikelihood(model, load_cohorts(), dt=FIT_DT, conversion=FRIMODT_MOLLER, reversion=RAJ_NARAIN)
    params = lambda v: model.params(v, {**NH, "extent_drift_closed": -0.6, BACKGROUND_MORTALITY_RATE: 0.0085})
    prevalence = lambda v: steady_state_prevalence(model.compiled, params(v), model.state, model.focus, model.extent)
    for f in (prevalence, lambda v: model.open_share(params(v)), lambda v: model.start(params(v), "C"),
              lambda v: lik.conversion_curve(v, -0.6, NH), lambda v: lik.conversion_loglik(v, -0.6, NH),
              lambda v: lik.reversion_outcome(v, -0.6, NH), lambda v: lik.reversion_loglik(v, -0.6, NH)):
        np.testing.assert_allclose(jax.jit(f)(0.1), f(0.1), rtol=1e-9)
    active = np.asarray(model.compiled.pmap.select(model.state["active"]))
    change = np.asarray(model.compiled.vector_field(0.0, jax.jit(prevalence)(0.1), params(0.1)))[active]
    entry = np.zeros(active.size)
    entry[0] = 1.0
    np.testing.assert_allclose(change, -entry, atol=1e-10)


def test_chunked_run_saves_and_extends(tmp_path):
    """A tiny run (1 chain, trees of depth 1, a 2 x 2 grid for speed): draws saved per chunk, and an extension
    appends to them."""
    likelihood = CohortLikelihood(build_cohort_model(*grid(2, 2)), load_cohorts(), dt=FIT_DT)
    kw = dict(chains=1, chunk=1, nuts_settings={"max_tree_depth": 1}, log=lambda s: None)
    draws = run_nuts_chunked(likelihood, tmp_path, warmup=2, samples=2, **kw)
    assert draws["focus_drift"].shape == (1, 2) and draws["z"].shape == (1, 2, likelihood.data.cohort_ids.size)
    more = run_nuts_chunked(likelihood, tmp_path, warmup=0, samples=1, extend=True, **kw)
    assert more["focus_drift"].shape == (1, 3)
    np.testing.assert_array_equal(more["focus_drift"][:, :2], draws["focus_drift"])
    assert load_fit(tmp_path)["posterior"]["extent_drift_open"].shape == (1, 3, likelihood.data.cohort_ids.size)


def test_estimated_diagnosis_rate_is_a_shared_site(likelihood):
    """The second main analysis samples diagnosis_rate, which moves where the cohorts start."""
    assert shared_sites(True) == (*PRIORS, DIAGNOSIS_RATE) and shared_sites(False) == tuple(PRIORS)
    params = {**{k: jnp.asarray(v) for k, v in INIT_VALUES.items()}, "z": jnp.zeros(likelihood.data.cohort_ids.size)}
    fixed = hierarchical_model(likelihood)
    estimated = hierarchical_model(likelihood, estimate_diagnosis_rate=True)
    at = lambda r: float(log_density(estimated, (), {}, {**params, DIAGNOSIS_RATE: jnp.asarray(r)})[0])
    assert np.isfinite(at(DIAGNOSIS_RATE_INIT))
    # Flat prior on [0, 2] (log density -log 2), so at r = 0 the two analyses differ only by it
    assert at(0.0) == pytest.approx(float(log_density(fixed, (), {}, params)[0]) - np.log(2.0), rel=1e-9)
    assert at(1.0) != pytest.approx(at(0.0))


def test_whole_year_steps_give_the_same_likelihood():
    """The fit saves curves at whole years (FIT_DT): the same likelihood and gradient as every 0.1 years
    (on a 2 x 2 grid, for speed)."""
    likelihood = CohortLikelihood(build_cohort_model(*grid(2, 2)), load_cohorts())
    n = likelihood.data.cohort_ids.size
    yearly = CohortLikelihood(likelihood.model, likelihood.data, dt=FIT_DT)
    f = lambda lik: jax.value_and_grad(lambda v: lik.loglik(jnp.full(n, v[0]), jnp.full(n, v[1]), 0.03, NH))(jnp.array([0.1, -0.6]))
    (value, grad), (value_yearly, grad_yearly) = f(likelihood), f(yearly)
    assert float(value_yearly) == pytest.approx(float(value), rel=1e-9)
    np.testing.assert_allclose(grad_yearly, grad, rtol=1e-7)


def test_leaving_out_the_extrapulmonary_row_is_the_same_as_leaving_it_empty():
    data, fixed = load_cohorts(), {**FIXED_PARAMS, "extrapulmonary_share": 0.0}
    n = data.cohort_ids.size
    empty, absent = (CohortLikelihood(build_cohort_model(*grid(2, 2, extrapulmonary=ep), fixed), data, dt=FIT_DT) for ep in (True, False))
    a, b = (float(lik.loglik(np.full(n, 0.2), np.full(n, -0.6), 0.03, NH) + lik.open_share_loglik(0.2, -0.6, 0.1, NH)) for lik in (empty, absent))
    assert a == pytest.approx(b, rel=1e-9)


def test_2x2_rows_have_the_estimated_drifts():
    """On the 2 x 2 grid the C and O rows are at y = 0.25 and 0.75, so their extent drifts (right rate minus
    left rate, over the number of columns) are the two the landscape stage estimates."""
    m = build_cohort_model(*grid(2, 2, extrapulmonary=False), {**FIXED_PARAMS, "extrapulmonary_share": 0.0})
    v_o, v_c = end_drifts(0.04, -0.41)
    p = m.params(v_o, {**NH, "extent_drift_closed": v_c, BACKGROUND_MORTALITY_RATE: 0.0})
    q = np.asarray(jax.jacfwd(lambda y: jnp.asarray(m.compiled.vector_field(0.0, y, p)))(jnp.zeros(m.compiled.pmap.size)))
    cell = lambda f, e: int(m.compiled.pmap.select(m.state["active"] & m.focus[f] & m.extent[e])[0])
    for row, drift in (("1", -0.41), ("2", 0.04)):
        low, high = cell(row, "1"), cell(row, "2")
        assert (q[high, low] - q[low, high]) / 2 == pytest.approx(drift)


def test_fits_with_one_extent_diffusion_can_still_be_read():
    """A fit from before D_O and D_C were separate reads as one with the two equal."""
    shape = (2, 5)
    draws = {"extent_diffusion": np.random.default_rng(0).uniform(0.05, 0.1, shape),
             **{f"extra_{k}": np.zeros(shape) for k in ("diverging", "num_steps", "accept_prob")}}
    post = flat_posterior(draws_to_idata(draws))
    assert set(post) == set(EXTENT_DIFFUSIONS)
    for k in EXTENT_DIFFUSIONS:
        np.testing.assert_array_equal(post[k], draws["extent_diffusion"].reshape(-1))
