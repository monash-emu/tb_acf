"""The active-TB landscape (docs/active-tb-landscape.md) and its shared grid."""

import diffrax
import numpy as np
import pytest
from summer4 import Compartments, FlowMass, FlowModel, OutputSet, Property

from tb_acf import (
    add_active_course,
    infectiousness_weights,
    point_start,
    stratify_active,
    uniform_focus_split,
)
from tb_acf.active_course import (
    EXTENT_DIFFUSION,
    EXTENT_DRIFT_HIGH,
    EXTENT_DRIFT_LOW,
    FOCUS_DIFFUSION,
    FOCUS_PULL,
)
from tb_acf.inspect import flow_edge_label_pairs

PARAMS = {
    EXTENT_DRIFT_LOW: -0.15,
    EXTENT_DRIFT_HIGH: 0.45,
    EXTENT_DIFFUSION: 0.05,
    FOCUS_DIFFUSION: 0.003,
    FOCUS_PULL: 0.3,
}


def grid(m, n):
    focus = Property("pulmonary_focus", [str(i) for i in range(1, m + 1)])
    extent = Property("extent", [str(j) for j in range(1, n + 1)])
    return focus, extent


def active_model(m, n):
    focus, extent = grid(m, n)
    stage = Property("stage", ["active", "recovered"])
    model = FlowModel(stratify_active(stage, focus, extent))
    add_active_course(model, stage, focus, extent)
    return model, stage, focus, extent


def cell(label):
    """(focus row, extent column) from a compartment label, or None for other stages."""
    if "active" not in label:
        return None
    return int(label.split("pulmonary_focus=")[1].split("_")[0]), int(label.split("extent=")[1])


def test_population_and_cohort_share_active_grid():
    focus, extent = grid(3, 3)
    population = Property(
        "stage", ["mtb_naive", "incipient", "contained", "cleared", "active", "recovered"]
    )
    cohort = Property("stage", ["active", "recovered"])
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
    assert {d for _, d in flow_edge_label_pairs(compiled, "healing")} == {"stage=recovered"}
    assert [cell(s) for s, d in flow_edge_label_pairs(compiled, "tb_death")] == [(1, 4), (2, 4), (3, 4)]


def test_first_flow_values_are_hand_computed_rates():
    """One person per cell, so each edge's flow equals its rate (3 rows x 4 columns)."""
    model, stage, *_ = active_model(3, 4)
    model.set_initial_population({stage["active"]: 12.0})
    run = model.compile().run(PARAMS, t0=0.0, t1=0.01, dt=0.01)
    first = lambda name: np.round(np.asarray(run[name].values.data)[0], 6)
    # Rows at y = 1/6, 1/2, 5/6 have extent drift -0.05, 0.15, 0.35; D_x n^2 = 0.05 * 16 = 0.8
    v = np.array([-0.05, 0.15, 0.35])
    right = 0.8 + np.maximum(v, 0) * 4
    left = 0.8 + np.maximum(-v, 0) * 4
    # Extent edges are ordered column by column, with rows inside
    assert np.allclose(first("extent_right"), np.tile(right, 3))
    assert np.allclose(first("extent_left"), np.tile(left, 3))
    assert np.allclose(first("healing"), (0.05 + np.maximum(-v, 0)) * 4)
    assert np.allclose(first("tb_death"), right)
    # Focus moves: D_y m^2 = 0.027; pull c * x * m at x = 1/8, 3/8, 5/8, 7/8
    x = (np.arange(4) + 0.5) / 4
    assert np.allclose(first("focus_down"), np.tile(0.027 + 0.3 * x * 3, 2))
    assert np.allclose(first("focus_up"), 0.027)


def test_population_changes_only_by_tb_death():
    model, stage, focus, extent = active_model(4, 5)
    model.set_initial_population(point_start(stage, focus, extent, x0=0.4, y0=0.6))
    outputs = OutputSet()
    outputs["total"] = Compartments().sum_by()
    outputs["cum_tb_deaths"] = FlowMass("tb_death").sum_by().cumulative_integral()
    run = model.compile().run(PARAMS, save=outputs.plan(), t0=0.0, t1=20.0, dt=0.05)
    res = outputs.evaluate(run, PARAMS)
    total = np.asarray(res["total"].values) + np.asarray(res["cum_tb_deaths"].values)
    assert np.allclose(total, 1.0, atol=2e-3)


def p_death_formula(pe):
    if abs(pe) < 1e-12:
        return 0.5
    if pe > 0:
        return pe / (pe + 1.0 - np.exp(-pe))
    return pe / (1.0 - (1.0 - pe) * np.exp(-pe))


@pytest.mark.parametrize("v, d", [(0.3, 0.03), (0.1, 0.05), (0.0, 0.1), (-0.1, 0.1)])
def test_single_row_fate_matches_peclet_formula(v, d):
    """One focus row, entry into column 1: P(death) depends only on Pe = v / D.

    A fine extent grid is stiff (rates scale with n^2), so this uses an implicit solver;
    the default explicit one runs out of steps.
    """
    model, stage, focus, extent = active_model(1, 48)
    model.set_initial_population({stage["active"] & extent["1"]: 1.0})
    params = {**PARAMS, EXTENT_DRIFT_LOW: v, EXTENT_DRIFT_HIGH: v, EXTENT_DIFFUSION: d}
    run = model.compile().run(
        params, t0=0.0, t1=80.0, dt=1.0, solver=diffrax.Kvaerno5(), rtol=1e-6, atol=1e-9
    )
    assert run.solver.ok
    left = float(np.asarray(run["compartments"].sum_by().values)[-1])
    recovered = float(np.asarray(run["compartments"].select(stage["recovered"]).sum_by().values)[-1])
    assert left - recovered < 1e-4  # everyone has healed or died
    assert abs((1.0 - left) - p_death_formula(v / d)) < 0.005


def test_cohort_curve_barely_depends_on_grid_size():
    """Cumulative TB deaths from the same starting point on 6 x 6 and 12 x 12 grids."""
    curves = []
    for k in (6, 12):
        model, stage, focus, extent = active_model(k, k)
        model.set_initial_population(point_start(stage, focus, extent, x0=0.5, y0=0.75))
        run = model.compile().run(PARAMS, t0=0.0, t1=10.0, dt=1.0)
        curves.append(1.0 - np.asarray(run["compartments"].sum_by().values))
    assert np.abs(curves[0] - curves[1]).max() < 0.05


def test_point_start_and_entry_split():
    focus, extent = grid(4, 6)
    stage = Property("stage", ["active", "recovered"])
    start = point_start(stage, focus, extent, x0=0.5, y0=0.625, total=2.0)
    assert abs(sum(start.values()) - 2.0) < 1e-12
    # y0 = 0.625 is the centre of row 3 of 4; x0 = 0.5 is halfway between columns 3 and 4 of 6
    assert sorted(start.values()) == [1.0, 1.0]
    corner = point_start(stage, focus, extent, x0=0.0, y0=1.0)
    assert list(corner.values()) == [1.0]  # clamped to the outermost centre
    split = uniform_focus_split(focus)[focus.name]
    assert set(split) == set(focus.traits) and abs(sum(split.values()) - 1.0) < 1e-12
    weights = infectiousness_weights(focus, extent)
    assert len(weights) == 24
    assert weights[("4", "6")] == (3.5 / 4) * (5.5 / 6)
