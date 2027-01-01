"""The active-TB landscape (docs/active-tb-landscape.md) and its shared grid."""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from summer4 import Compartments, ExitFlow, FlowMass, FlowModel, OutputSet, Param, Property

from tb_landscape import (
    add_active_course,
    focus_band_weights,
    infectiousness_weights,
    diagnosed_start,
    point_start,
    stratify_active,
    entry_focus_split,
)
from tb_landscape.active_course import (
    EXTRAPULMONARY_TRAIT,
    EXTENT_DIFFUSION_CLOSED,
    EXTENT_DIFFUSION_OPEN,
    EXTENT_DRIFT_OPEN,
    EXTENT_DRIFT_EXTRAPULMONARY,
    EXTENT_DRIFT_CLOSED,
    EXTRAPULMONARY_SHARE,
    FOCUS_DIFFUSION,
    FOCUS_DRIFT,
    DIAGNOSIS_RATE,
    diagnosed_distribution,
    diagnosis_weights,
    steady_state_prevalence,
)
from tb_landscape.active_course import grid as project_grid
from tb_landscape.inspect import flow_edge_label_pairs

PARAMS = {
    EXTENT_DRIFT_CLOSED: -0.15,
    EXTENT_DRIFT_OPEN: 0.45,
    EXTENT_DIFFUSION_CLOSED: 0.05,
    EXTENT_DIFFUSION_OPEN: 0.05,
    FOCUS_DIFFUSION: 0.003,
    FOCUS_DRIFT: 0.3,
}


def grid(m, n):
    focus = Property("pulmonary_focus", [str(i) for i in range(1, m + 1)])
    extent = Property("extent", [str(j) for j in range(1, n + 1)])
    return focus, extent


def active_model(m, n):
    focus, extent = grid(m, n)
    state = Property("state", ["active", "recovered"])
    model = FlowModel(stratify_active(state, focus, extent))
    add_active_course(model, state, focus, extent)
    return model, state, focus, extent


def cell(label):
    """(focus row, extent column) from a compartment label, or None for other stages."""
    if "active" not in label:
        return None
    return int(label.split("pulmonary_focus=")[1].split("_")[0]), int(label.split("extent=")[1])


def test_population_and_cohort_share_active_grid():
    focus, extent = grid(3, 3)
    population = Property(
        "state", ["mtb_naive", "incipient", "contained", "cleared", "active", "recovered"]
    )
    cohort = Property("state", ["active", "recovered"])
    labels = lambda s: [lab for lab in stratify_active(s, focus, extent).labels() if "active" in lab]
    assert len(labels(population)) == 9
    assert labels(population) == labels(cohort)


def test_flow_edges_move_one_cell_along_one_axis():
    model, *_ = active_model(3, 4)
    compiled = model.compile()
    moves = {
        "extent_right": (0, 1),
        "extent_left": (0, -1),
        "focus_down": (1, 0),
        "focus_up": (-1, 0),
    }
    for name, (d_row, d_col) in moves.items():
        pairs = flow_edge_label_pairs(compiled, name)
        expected = 3 * 3 if "extent" in name else 2 * 4
        assert len(pairs) == expected, name
        for src, dest in pairs:
            (r0, c0), (r1, c1) = cell(src), cell(dest)
            assert (r1 - r0, c1 - c0) == (d_row, d_col), (name, src, dest)
    assert [cell(s) for s, d in flow_edge_label_pairs(compiled, "healing")] == [(1, 1), (2, 1), (3, 1)]
    assert {d for _, d in flow_edge_label_pairs(compiled, "healing")} == {"state=recovered"}
    assert [cell(s) for s, d in flow_edge_label_pairs(compiled, "tb_death")] == [(1, 4), (2, 4), (3, 4)]


def test_first_flow_values_are_hand_computed_rates():
    """One person per cell, so each edge's flow equals its rate (3 rows x 4 columns)."""
    model, state, *_ = active_model(3, 4)
    model.set_initial_population({state["active"]: 12.0})
    run = model.compile().run(PARAMS, t0=0.0, t1=0.01, dt=0.01)
    first = lambda name: np.asarray(run[name].values.data)[0]
    # Rows at y = 1/6, 1/2, 5/6 have extent drift -0.05, 0.15, 0.35; D_x n^2 = 0.05 * 16 = 0.8
    # Scharfetter-Gummel: D n^2 B(-/+Pe), Pe = v / (D n), over one cell; healing D n B(v / D)
    v = np.array([-0.05, 0.15, 0.35])
    bern = lambda z: z / np.expm1(z)
    right = 0.8 * bern(-v / 0.2)
    left = 0.8 * bern(v / 0.2)
    assert np.allclose(right - left, v * 4)  # the drift is exact
    # Extent edges are ordered column by column, with rows inside
    assert np.allclose(first("extent_right"), np.tile(right, 3))
    assert np.allclose(first("extent_left"), np.tile(left, 3))
    assert np.allclose(first("healing"), 0.05 * 4 * bern(v / 0.05))
    assert np.allclose(first("tb_death"), right)
    # Focus moves, also Scharfetter-Gummel: D_y m^2 = 0.027, focus drift c x at x = 1/8 ... 7/8,
    # Pe_y / m = v_F x / (D_y m) with D_y m = 0.009
    x = (np.arange(4) + 0.5) / 4
    down = 0.027 * bern(-0.3 * x / 0.009)
    up = 0.027 * bern(0.3 * x / 0.009)
    assert np.allclose(down - up, 0.3 * x * 3)  # the drift is exact
    assert np.allclose(first("focus_down"), np.tile(down, 2))
    assert np.allclose(first("focus_up"), np.tile(up, 2))


def test_focus_rates_at_zero_diffusion_are_the_upwind_limit():
    """With D_y = 0 focus moves are pure drift: c x m down, 0 up."""
    model, state, *_ = active_model(3, 4)
    model.set_initial_population({state["active"]: 12.0})
    run = model.compile().run({**PARAMS, "focus_diffusion": 0.0}, t0=0.0, t1=0.01, dt=0.01)
    first = lambda name: np.asarray(run[name].values.data)[0]
    x = (np.arange(4) + 0.5) / 4
    assert np.allclose(first("focus_down"), np.tile(0.3 * x * 3, 2))
    assert np.allclose(first("focus_up"), 0.0, atol=1e-9)


def test_population_changes_only_by_tb_death():
    model, state, focus, extent = active_model(4, 5)
    model.set_initial_population(point_start(state, focus, extent, x0=0.4, y0=0.6))
    outputs = OutputSet()
    outputs["total"] = Compartments().sum_by()
    outputs["cum_tb_deaths"] = FlowMass("tb_death").sum_by().cumulative_integral()
    run = model.compile().run(PARAMS, save=outputs.plan(), t0=0.0, t1=20.0, dt=0.05)
    res = outputs.evaluate(run, PARAMS)
    total = np.asarray(res["total"].values) + np.asarray(res["cum_tb_deaths"].values)
    assert np.allclose(total, 1.0, atol=2e-3)


def p_death_formula(pe):
    """Scharfetter-Gummel is exact for constant drift: P(death) = 1 / (1 + exp(-Pe)) at any n."""
    return 1.0 / (1.0 + np.exp(-pe))


@pytest.mark.parametrize("v, d", [(0.3, 0.03), (0.1, 0.05), (0.0, 0.1), (-0.1, 0.1)])
def test_single_row_fate_matches_peclet_formula(v, d):
    """One focus row, entry into column 1: P(death) depends only on Pe = v / D, at any n.

    A fine extent grid is stiff (rates scale with n^2), so this uses an implicit solver;
    the default explicit one runs out of steps.
    """
    model, state, focus, extent = active_model(1, 48)
    model.set_initial_population({state["active"] & extent["1"]: 1.0})
    params = {**PARAMS, EXTENT_DRIFT_CLOSED: v, EXTENT_DRIFT_OPEN: v, EXTENT_DIFFUSION_CLOSED: d, EXTENT_DIFFUSION_OPEN: d}
    run = model.compile().run(
        params, t0=0.0, t1=80.0, dt=1.0, solver=diffrax.Kvaerno5(), rtol=1e-6, atol=1e-9
    )
    assert run.solver.ok
    left = float(np.asarray(run["compartments"].sum_by().values)[-1])
    recovered = float(np.asarray(run["compartments"].select(state["recovered"]).sum_by().values)[-1])
    assert left - recovered < 1e-4  # everyone has healed or died
    assert abs((1.0 - left) - p_death_formula(v / d)) < 0.005


def test_cohort_curve_barely_depends_on_grid_size():
    """Cumulative TB deaths from the same starting point on 6 x 6 and 12 x 12 grids."""
    curves = []
    for k in (6, 12):
        model, state, focus, extent = active_model(k, k)
        model.set_initial_population(point_start(state, focus, extent, x0=0.5, y0=0.75))
        run = model.compile().run(PARAMS, t0=0.0, t1=10.0, dt=1.0)
        curves.append(1.0 - np.asarray(run["compartments"].sum_by().values))
    # Measured 0.058 (0.046 under the earlier upwind scheme); it halves with each doubling
    assert np.abs(curves[0] - curves[1]).max() < 0.07


def test_point_start_and_entry_split():
    focus, extent = grid(4, 6)
    state = Property("state", ["active", "recovered"])
    start = point_start(state, focus, extent, x0=0.5, y0=0.625, total=2.0)
    assert abs(sum(start.values()) - 2.0) < 1e-12
    # y0 = 0.625 is the centre of row 3 of 4; x0 = 0.5 is halfway between columns 3 and 4 of 6
    assert sorted(start.values()) == [1.0, 1.0]
    corner = point_start(state, focus, extent, x0=0.0, y0=1.0)
    assert list(corner.values()) == [1.0]  # clamped to the outermost centre
    split = entry_focus_split(focus)[focus.name]
    assert set(split) == set(focus.traits) and abs(sum(split.values()) - 1.0) < 1e-12
    assert split == {"1": 1.0, "2": 0.0, "3": 0.0, "4": 0.0}  # all into the first row, at the C end
    weights = infectiousness_weights(focus, extent)
    assert len(weights) == 24
    assert weights[("4", "6")] == (3.5 / 4) * (5.5 / 6)


def test_focus_band_weights_count_straddling_rows_in_proportion():
    focus, _ = grid(5, 1)
    w = focus_band_weights(focus, 0.2, 0.7)  # rows cover [0, 0.2], [0.2, 0.4], ...
    assert np.allclose(list(w.values()), [0.0, 1.0, 1.0, 0.5, 0.0])


def cohort_model(k):
    """k x k cohort model with background death, as in the notebook."""
    model, state, focus, extent = active_model(k, k)
    model.add_flow(ExitFlow("death", state.present(), Param("background_mortality_rate")))
    return model.compile(), state, focus, extent


def test_diagnosed_start_matches_extent_weighted_time_integral_of_an_entry_cohort():
    """With no depletion, patients at diagnosis are the person-time an entry cohort spends in each
    cell times the cell's extent (docs/landscape-stage.md, "Where each cohort starts")."""
    params = {**PARAMS, "background_mortality_rate": 1.0 / 70.0}
    compiled, state, focus, extent = cohort_model(4)
    y0 = np.asarray(diagnosed_start(compiled, params, state, focus, extent, 0.0, 1.0))
    assert abs(y0.sum() - 1.0) < 1e-9 and y0.min() >= 0.0

    start = np.zeros(compiled.pmap.size)
    start[compiled.pmap.select(state["active"] & focus["1"] & extent["1"])] = 1.0  # entry: row 1, column 1
    outputs = OutputSet()
    for e in extent.traits:
        outputs[f"column_{e}"] = Compartments(where=state["active"] & extent[e]).sum_by(focus)
    run = compiled.run(params, start, save=outputs.plan(), t0=0.0, t1=500.0, dt=0.05)
    res = outputs.evaluate(run, params)
    by_row = np.zeros(len(focus.traits))
    for e in extent.traits:
        rows = res[f"column_{e}"].to_pandas().to_numpy()
        by_row += (rows[:-1] + rows[1:]).sum(0) * 0.025 * (int(e) - 0.5) / 4  # person-time times x
    model_by_row = [y0[compiled.pmap.select(state["active"] & focus[f])].sum() for f in focus.traits]
    assert np.allclose(model_by_row, by_row / by_row.sum(), atol=1e-4)


def test_diagnosis_depletes_and_shifts_diagnoses_towards_entry():
    """Diagnosis at rate r x: the probability of being diagnosed (r times the diagnosed
    distribution, summed) is below 1 and rises with r, and diagnoses move to lower extent."""
    params = {**PARAMS, "background_mortality_rate": 1.0 / 70.0}
    compiled, state, focus, extent = cohort_model(5)
    w = diagnosis_weights(compiled, state, extent)
    assert sorted(set(w[compiled.pmap.select(state["active"])])) == pytest.approx([0.1, 0.3, 0.5, 0.7, 0.9])
    p_diagnosed, mean_extent = [], []
    for r in (0.1, 1.0, 10.0):
        d = np.asarray(diagnosed_distribution(compiled, {**params, DIAGNOSIS_RATE: r}, state, focus, extent))
        p_diagnosed.append(r * d.sum())
        mean_extent.append(float((d * w).sum() / d.sum()))
    assert 0.0 < p_diagnosed[0] < p_diagnosed[1] < p_diagnosed[2] < 1.0
    assert mean_extent[0] > mean_extent[1] > mean_extent[2]
    # r = 0 is the limit of small r
    d0 = np.asarray(diagnosed_distribution(compiled, params, state, focus, extent))
    d_small = np.asarray(diagnosed_distribution(compiled, {**params, DIAGNOSIS_RATE: 1e-8}, state, focus, extent))
    assert np.allclose(d_small, d0, rtol=1e-6)


def test_diagnosed_start_excludes_rows_outside_the_band_and_is_grid_stable():
    params = {**PARAMS, "background_mortality_rate": 1.0 / 70.0}
    mean_extent = []
    for k in (5, 10):
        compiled, state, focus, extent = cohort_model(k)
        y0 = np.asarray(diagnosed_start(compiled, params, state, focus, extent, 0.6, 1.0))
        below = [f for f, y in zip(focus.traits, np.arange(k) / k) if y + 1.0 / k <= 0.6]
        for f in below:
            assert y0[compiled.pmap.select(state["active"] & focus[f])].sum() == 0.0
        assert y0[compiled.pmap.select(state["recovered"])].sum() == 0.0
        x = np.array([(int(e) - 0.5) / k for e in compiled.pmap.to_frame()["extent"].fill_null("0")])
        mean_extent.append(float((y0 * x).sum()))  # mean extent at the start
    assert abs(mean_extent[0] - mean_extent[1]) < 0.03


# --- the extrapulmonary row ------------------------------------------------------------------

EP_PARAMS = {**PARAMS, EXTENT_DRIFT_EXTRAPULMONARY: -0.1, "extent_diffusion_extrapulmonary": 0.3,
             "extrapulmonary_to_pulmonary": 0.16, EXTRAPULMONARY_SHARE: 0.2, "background_mortality_rate": 1.0 / 70.0}


def extrapulmonary_cohort_model(m, n):
    """The project grid (extrapulmonary row first, then m pulmonary rows) by n columns, with background death."""
    focus, extent = project_grid(m, n)
    state = Property("state", ["active", "recovered"])
    model = FlowModel(stratify_active(state, focus, extent))
    add_active_course(model, state, focus, extent)
    model.add_flow(ExitFlow("death", state.present(), Param("background_mortality_rate")))
    return model.compile(), state, focus, extent


def test_ep_row_edges_and_rates():
    compiled, state, focus, extent = extrapulmonary_cohort_model(4, 3)
    assert focus.traits == (EXTRAPULMONARY_TRAIT, "1", "2", "3", "4")
    # One way only: from the extrapulmonary row into the first pulmonary row, in the same column
    assert flow_edge_label_pairs(compiled, "extrapulmonary_to_pulmonary") == [
        (f"state=active_focus={EXTRAPULMONARY_TRAIT}_extent={e}", f"state=active_focus=1_extent={e}") for e in extent.traits]
    # No focus drift or diffusion between pulmonary rows reaches the extrapulmonary row
    for name in ("focus_down", "focus_up"):
        assert all(EXTRAPULMONARY_TRAIT not in a + b for a, b in flow_edge_label_pairs(compiled, name))
    # Extent moves, healing and TB death happen in the extrapulmonary row too
    assert any(f"focus={EXTRAPULMONARY_TRAIT}_" in a for a, _ in flow_edge_label_pairs(compiled, "healing"))
    assert any(f"focus={EXTRAPULMONARY_TRAIT}_" in a for a, _ in flow_edge_label_pairs(compiled, "tb_death"))
    # The extrapulmonary row's extent moves use its own drift and diffusion: changing them changes that
    # row's rates and nothing else
    def generator(params):
        return np.asarray(jax.jacfwd(lambda y: jnp.asarray(compiled.vector_field(0.0, y, params)))(jnp.zeros(compiled.pmap.size)))

    ep = compiled.pmap.select(state["active"] & focus[EXTRAPULMONARY_TRAIT])
    changed = generator({**EP_PARAMS, "extent_diffusion_extrapulmonary": 0.05, EXTENT_DRIFT_EXTRAPULMONARY: -0.5}) != generator(EP_PARAMS)
    assert changed[np.ix_(ep, ep)].any() and not np.delete(np.delete(changed, ep, 0), ep, 1).any()


def test_ep_first_step_flow_and_conservation():
    """The first saved exchange flow (per year) is rate x stock, and people are conserved apart from deaths."""
    compiled, state, focus, extent = extrapulmonary_cohort_model(4, 3)
    start = np.zeros(compiled.pmap.size)
    start[compiled.pmap.select(state["active"] & focus[EXTRAPULMONARY_TRAIT] & extent["2"])] = 1.0
    outputs = OutputSet()
    outputs["from_extrapulmonary"] = FlowMass("extrapulmonary_to_pulmonary").sum_by()
    outputs["alive"] = Compartments().sum_by()
    outputs["dead"] = FlowMass("tb_death").sum_by() + FlowMass("death").sum_by()
    res = outputs.evaluate(compiled.run(EP_PARAMS, start, save=outputs.plan(), t0=0.0, t1=5.0, dt=0.01), EP_PARAMS)
    rate = EP_PARAMS["extrapulmonary_to_pulmonary"]
    assert float(res["from_extrapulmonary"].values[0]) == pytest.approx(rate * 1.0, rel=1e-9)
    alive, dead_rate = np.asarray(res["alive"].values), np.asarray(res["dead"].values)
    # d(alive)/dt = -(deaths per year), up to the error of the finite-difference derivative (larger with
    # the extrapulmonary row's faster extent moves)
    np.testing.assert_allclose(np.gradient(alive, 0.01)[5:-5], -dead_rate[5:-5], rtol=5e-3, atol=1e-6)


def test_ep_entry_infectiousness_bands_and_start():
    focus, extent = project_grid(4, 3)
    shares = entry_focus_split(focus)[focus.name]
    assert set(shares) == set(focus.traits)
    assert [shares[f] for f in ("2", "3", "4")] == [0.0, 0.0, 0.0]  # pulmonary entry only into row 1
    weights = infectiousness_weights(focus, extent)
    assert all(weights[(EXTRAPULMONARY_TRAIT, e)] == 0.0 for e in extent.traits)
    assert weights[("4", "3")] == (3.5 / 4) * (2.5 / 3)  # pulmonary centres are on the pulmonary axis
    assert focus_band_weights(focus, 0.0, 1.0) == {EXTRAPULMONARY_TRAIT: 0.0, "1": 1.0, "2": 1.0, "3": 1.0, "4": 1.0}
    compiled, state, focus, extent = extrapulmonary_cohort_model(4, 3)
    prev = np.asarray(steady_state_prevalence(compiled, EP_PARAMS, state, focus, extent))
    extrapulmonary_prev = prev[compiled.pmap.select(state["active"] & focus[EXTRAPULMONARY_TRAIT])].sum()
    assert 0.0 < extrapulmonary_prev < prev.sum()
    y0 = np.asarray(diagnosed_start(compiled, EP_PARAMS, state, focus, extent, 0.0, 1.0))
    assert y0[compiled.pmap.select(state["active"] & focus[EXTRAPULMONARY_TRAIT])].sum() == 0.0  # cohorts start pulmonary
    assert y0.sum() == pytest.approx(1.0)


def test_extent_diffusion_is_log_linear_between_the_c_and_o_halves():
    """Each pulmonary row's extent diffusion lies on the log-scale line through D_C (y = 0.25) and D_O (y = 0.75);
    in the rates, D_x = (right + left) / 2n^2 when there is no drift."""
    d_c, d_o = 0.01, 0.08
    for size in (2, 4, 6):
        model, state, *_ = active_model(size, size)
        model.set_initial_population({state["active"]: float(size**2)})  # one person per cell
        params = {**PARAMS, EXTENT_DRIFT_CLOSED: 0.0, EXTENT_DRIFT_OPEN: 0.0,
                  EXTENT_DIFFUSION_CLOSED: d_c, EXTENT_DIFFUSION_OPEN: d_o}
        run = model.compile().run(params, t0=0.0, t1=0.01, dt=0.01)
        death, healing = (np.asarray(run[k].values.data)[0] for k in ("tb_death", "healing"))
        y = (np.arange(size) + 0.5) / size
        expected = d_c * (d_o / d_c) ** ((y - 0.25) / 0.5)
        np.testing.assert_allclose(death, expected * size**2, rtol=1e-6)
        np.testing.assert_allclose(healing, expected * size, rtol=1e-6)
        if size == 2:
            np.testing.assert_allclose(expected, [d_c, d_o])
