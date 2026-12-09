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
