"""Progression stage: the progression cohort model's flows, fates and diagnosis curve."""

import jax
import numpy as np
import pytest

from tb_acf.active_course import grid
from tb_acf.cohort_stage.model import linear_generator
from tb_acf.progression_stage.model import build_progression_cohort_model


@pytest.fixture(scope="module")
def model():
    focus, extent = grid(4, 4)
    return build_progression_cohort_model(focus, extent)


def test_infection_flows_connect_the_intended_states(model):
    edges = {name: model.compiled.edges(name).labels() for name in ("containment", "breakdown", "clearance")}
    assert edges == {
        "containment": ("state=incipient -> state=contained",),
        "breakdown": ("state=contained -> state=incipient",),
        "clearance": ("state=contained -> state=cleared",),
    }
    # progression enters the minimal-extent column of every focus row (4 pulmonary + extrapulmonary)
    progression = model.compiled.edges("progression").labels()
    assert len(progression) == 5 and all(e.startswith("state=incipient -> ") and e.endswith("_extent=1") for e in progression)
    assert all(e.endswith("-> state=diagnosed") for e in model.compiled.edges("detection").labels())


@pytest.mark.parametrize("omega", [0.1, 0.5, 1.0])
def test_lifetime_fates_follow_from_h_and_omega(model, omega):
    """Eventually a share (1 - q)(1 - omega) has cleared, q = pi / (pi + kappa): everyone else
    progressed (structure doc, section 10). Checks the formulas for beta and gamma."""
    p = model.params({"reactivation_share": omega})
    q = p["progression_rate"] / (p["progression_rate"] + p["containment_rate"])
    y = np.asarray(jax.scipy.linalg.expm(linear_generator(model.compiled, p) * 5000.0) @ model.start())
    sel = model.compiled.pmap.select
    assert y[sel(model.state["cleared"])].sum() == pytest.approx((1 - q) * (1 - omega), abs=1e-6)
    assert y[sel(model.state["incipient"])].sum() + y[sel(model.state["contained"])].sum() == pytest.approx(0.0, abs=1e-6)


def test_cumulative_diagnosed_starts_at_zero_and_rises(model):
    cum = np.asarray(model.cumulative_diagnosed(model.params(), t_end=10.0, dt=0.1))
    assert cum[0] == 0.0
    assert np.all(np.diff(cum) >= -1e-12)
    # some, but far from all, are diagnosed within 10 years
    assert 0.0 < cum[-1] < 0.5


def test_matrix_exponential_matches_scipy_when_compiled(model):
    """The progression stage's own matrix exponential, under jax.jit, against SciPy's, for each
    age group's one-week step (jax.scipy.linalg.expm failed this compiled)."""
    import jax.numpy as jnp
    import scipy.linalg

    from tb_acf.progression_stage.model import expm_scaled_taylor

    dt = 7.0 / 365.25
    sets = [model.params({"progression_rate": pi, "containment_rate": kappa}) for pi, kappa in ((2.0, 4.0), (0.5, 4.0), (0.1, 70.0))]
    compiled = jax.jit(lambda: jnp.stack([expm_scaled_taylor(linear_generator(model.compiled, p) * dt) for p in sets]))()
    for p, got in zip(sets, compiled):
        expected = scipy.linalg.expm(np.asarray(linear_generator(model.compiled, p)) * dt)
        np.testing.assert_allclose(np.asarray(got), expected, atol=1e-12)


def test_likelihood_is_finite_compiled():
    from tb_acf.progression_stage.likelihood import AGE_GROUPS, ProgressionLikelihood, all_intervals

    focus, extent = grid(4, 4)
    lik = ProgressionLikelihood(build_progression_cohort_model(focus, extent), all_intervals())
    theta = {**{f"progression_rate[{g}]": v for g, v in zip(AGE_GROUPS, (2.0, 0.5, 0.1))},
             **{f"containment_rate[{g}]": v for g, v in zip(AGE_GROUPS, (4.0, 4.0, 2.0))},
             "late_reactivation_rate": 0.005, "reactivation_share": 0.5}
    compiled = float(jax.jit(lik.loglik)(theta))
    assert np.isfinite(compiled)
    assert compiled == pytest.approx(float(lik.loglik(theta)), rel=1e-9)


def test_fit_model_density_is_the_likelihood_plus_flat_priors(model):
    """The numpyro model's log density at the starting values is the summed likelihood plus the
    flat priors' constant log densities; fixing omega removes its site."""
    from numpyro.infer.util import log_density

    from tb_acf.progression_stage.fit import INIT_VALUES, PRIORS, build_likelihood, progression_model, theta_from_sites

    lik = build_likelihood(model)
    params = {k: np.asarray(v, float) for k, v in INIT_VALUES.items()}
    density, trace = log_density(progression_model(lik), (), {}, params)
    priors = sum(float(np.sum(trace[k]["fn"].log_prob(params[k]))) for k in PRIORS)
    assert float(density) == pytest.approx(float(lik.loglik(theta_from_sites(params))) + priors, rel=1e-10)
    assert set(trace) >= {"trauer2016", "sloot2014"} and "reichler2018" not in trace

    fixed = {k: v for k, v in params.items() if k != "reactivation_share"}
    _, trace_fixed = log_density(progression_model(lik, fixed_omega=0.5), (), {}, fixed)
    assert "reactivation_share" not in trace_fixed


@pytest.mark.parametrize("omega", [0.1, 1.0])
def test_infection_course_conserves_and_ends_in_its_fates(model, omega):
    """Untreated, a newly infected person ends cleared, recovered or dead of TB, in the shares the
    structure implies: cleared (1 - q)(1 - omega), the rest progressed (and then healed or died)."""
    from tb_acf.natural_history import INFECTION_STATES, infection_course

    p = model.params({"reactivation_share": omega})
    course = infection_course(model, p, years=3000.0, dt=1.0)
    totals = course[[*INFECTION_STATES, "active", "recovered", "tb_death"]].sum(axis=1)
    np.testing.assert_allclose(totals, 1.0, atol=1e-12)
    by_extent = course[[c for c in course if c.startswith("active_extent=")]].sum(axis=1)
    np.testing.assert_allclose(by_extent, course["active"], atol=1e-12)
    q = p["progression_rate"] / (p["progression_rate"] + p["containment_rate"])
    end = course.iloc[-1]
    assert end["cleared"] == pytest.approx((1 - q) * (1 - omega), abs=1e-6)
    assert end["recovered"] + end["tb_death"] == pytest.approx(1 - (1 - q) * (1 - omega), abs=1e-6)
