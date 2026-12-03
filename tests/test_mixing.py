"""Age mixing (tb_acf.sim_stage.mixing) and the population model's age-structured force of infection."""

import jax
import numpy as np
import pytest

from tb_acf.active_course import grid, infectiousness_weights
from tb_acf.constants import AGE_BREAKPOINTS
from tb_acf.inspect import flow_edge_label_pairs
from tb_acf._jax_helpers import model_solver
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.demography import Demography
from tb_acf.sim_stage.mixing import c_matrix, flat_s_matrix, within_age_s_matrix
from tb_acf.sim_stage.model import build_population_model

POPULATION = np.array([700.0, 1200.0, 8100.0])
SHARES = POPULATION / POPULATION.sum()
# A symmetric, assortative per-pair matrix S
ASSORTATIVE_S = np.array([[3.0, 1.0, 0.5], [1.0, 2.0, 0.8], [0.5, 0.8, 1.5]])


def test_flat_matrix_gives_homogeneous_mixing():
    """Flat S: C = 1 p^T, so every group sees the population-wide prevalence."""
    c = np.asarray(c_matrix(POPULATION, flat_s_matrix(3)))
    np.testing.assert_allclose(c, np.tile(SHARES, (3, 1)), rtol=1e-12)


def test_symmetric_matrix_gives_reciprocal_contacts():
    """A symmetric S gives c_ij N_i = c_ji N_j (contacts of i with j equal those of j with i)."""
    c = np.asarray(c_matrix(POPULATION, ASSORTATIVE_S))
    np.testing.assert_allclose(c * POPULATION[:, None], (c * POPULATION[:, None]).T, rtol=1e-12)


# --- in the population model -----------------------------------------------------------------

# TB emerges in 1935, within the runs that start in 1925 (UN demography) and in 1900 (the default);
# the capped step (model_solver) keeps the solver from stepping over the seeding pulse
PARAMS = {**FIXED_PARAMS, "contact_rate": 180.0, "extent_drift_open": 0.71, "seed_peak_time": 1935.0}
RUN = dict(t0=0.0, t1=100.0, dt=0.2, solver=model_solver())


def _evaluate(model):
    r = model.compiled.run(PARAMS, save=model.outputs.plan(), **RUN)
    assert bool(r.solver.ok)
    return model.outputs.evaluate(r, PARAMS)


@pytest.mark.parametrize("with_demography", [False, True])
def test_flat_mixing_matches_homogeneous(with_demography):
    """With a flat S the age-mixed model reproduces homogeneous mixing: the same totals as the
    model without age (stable population), and the same force of infection in every age group,
    equal to contact_rate times infectiousness-weighted prevalence (also under UN demography,
    where the age distribution, and so C(t), changes over the run)."""
    focus, extent = grid(4, 4)
    demography = Demography.from_un("VNM", 1925, AGE_BREAKPOINTS) if with_demography else None
    aged = build_population_model(focus, extent, age_breakpoints=AGE_BREAKPOINTS, demography=demography)
    if not with_demography:
        base, res = _evaluate(build_population_model(focus, extent)), _evaluate(aged)
        for k in ("prevalence_per_100k", "incidence", "tb_mortality_per_100k", "far_advanced_share"):
            # rtol: the two models take different adaptive steps over the seeding pulse's corners
            np.testing.assert_allclose(np.asarray(res[k].values)[1:], np.asarray(base[k].values)[1:], rtol=1e-4, atol=1e-7)
    # A full run saves "foi" (one column per age group) and the compartments
    raw = aged.compiled.run(PARAMS, **RUN)
    foi = raw["foi"].to_pandas().to_numpy()
    np.testing.assert_allclose(foi, np.repeat(foi[:, :1], foi.shape[1], axis=1), rtol=1e-12)
    # ... and that common value is the homogeneous one, contact_rate * sum(w * I) / N
    comp = raw["compartments"].to_pandas()
    weights = infectiousness_weights(focus, extent)
    pairs = [(c, weights[(c.split("focus=")[1].split("_")[0], c.split("extent=")[1].split("_")[0])])
             for c in comp.columns if "state=active" in c]
    weighted_active = sum(comp[c] * w for c, w in pairs)
    expected = PARAMS["contact_rate"] * weighted_active / comp.sum(axis=1)
    np.testing.assert_allclose(foi[:, 0], expected.to_numpy(), rtol=1e-9)
    # Infection stays within each age band
    for src, dest in flow_edge_label_pairs(aged.compiled, "infect_mtb_naive"):
        assert src.rsplit("_age=", 1)[1] == dest.rsplit("_age=", 1)[1]


def test_within_age_s_matrix():
    s = within_age_s_matrix(3, 1.5)
    np.testing.assert_array_equal(s, [[1.5, 1.0, 1.0], [1.0, 1.5, 1.0], [1.0, 1.0, 1.5]])
    np.testing.assert_array_equal(within_age_s_matrix(3, 1.0), flat_s_matrix(3))


@pytest.mark.parametrize("case", ["s_matrix", "within_age_mixing"])
def test_heterogeneous_mixing_matches_c_matrix(case):
    """A non-flat symmetric S, given directly or as the default with within_age_mixing = 1.5: each
    group's force of infection is contact_rate * sum_j c_ij I_j / N_j with C(t) = S diag(p(t)),
    computed here independently from the saved compartments, under changing UN demography."""
    focus, extent = grid(4, 4)
    demography = Demography.from_un("VNM", 1925, AGE_BREAKPOINTS)
    if case == "s_matrix":
        s, params, kw = ASSORTATIVE_S, PARAMS, {"s_matrix": ASSORTATIVE_S}
    else:
        s, params, kw = within_age_s_matrix(3, 1.5), {**PARAMS, "within_age_mixing": 1.5}, {}
    model = build_population_model(focus, extent, age_breakpoints=AGE_BREAKPOINTS, demography=demography, **kw)
    raw = model.compiled.run(params, **RUN)
    foi = raw["foi"].to_pandas()
    comp = raw["compartments"].to_pandas()
    weights = infectiousness_weights(focus, extent)
    ages = model.age.traits
    n_age = np.column_stack([comp[[c for c in comp.columns if c.endswith(f"_age={a}")]].sum(axis=1) for a in ages])
    i_age = np.column_stack([
        sum(comp[c] * weights[(c.split("focus=")[1].split("_")[0], c.split("extent=")[1].split("_")[0])]
            for c in comp.columns if "state=active" in c and c.endswith(f"_age={a}"))
        for a in ages
    ])
    expected = np.stack([
        params["contact_rate"] * np.asarray(c_matrix(n, s)) @ (i / n)
        for n, i in zip(n_age, i_age)
    ])
    np.testing.assert_allclose(foi[[f"age={a}" for a in ages]].to_numpy(), expected, rtol=1e-9)
    assert not np.allclose(expected[:, 0], expected[:, 2])  # the groups really differ
    if case == "within_age_mixing":
        # The closed form lambda_i = (beta / N) * (I + (d - 1) * I_i)
        closed = params["contact_rate"] * (i_age.sum(axis=1, keepdims=True) + 0.5 * i_age) / n_age.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(expected, closed, rtol=1e-12)


def test_within_age_mixing_gradient():
    """Prevalence responds smoothly to within_age_mixing, with a finite gradient at d = 1 (for NUTS)."""
    focus, extent = grid(4, 4)
    model = build_population_model(focus, extent, age_breakpoints=AGE_BREAKPOINTS)
    plan = model.outputs.plan()

    def log_prev(d):
        p = {**PARAMS, "within_age_mixing": d}
        return model.outputs.evaluate(model.compiled.run(p, save=plan, **RUN), p)["log_prevalence_per_100k"].values[-1]

    grad = float(jax.grad(log_prev)(1.0))
    step = 1e-3  # large enough that the adaptive solver's step-size noise doesn't swamp the difference
    fd = (float(log_prev(1.0 + step)) - float(log_prev(1.0 - step))) / (2 * step)
    assert np.isfinite(grad) and grad == pytest.approx(fd, rel=1e-4)
