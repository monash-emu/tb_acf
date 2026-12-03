"""Passive case detection and treatment (tb_acf.sim_stage.health_system, docs/case-detection.md)."""

import numpy as np
import pytest

from tb_acf.active_course import EXTRAPULMONARY_TRAIT, grid
from tb_acf.constants import AGE_BREAKPOINTS
from tb_acf.inspect import flow_edge_label_pairs
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.health_system import DETECTION_YEARS, treatment_outcome_proportions
from tb_acf.sim_stage.model import build_population_model

START_YEAR = 1950.0
PARAMS = {
    **FIXED_PARAMS,
    "contact_rate": 60.0,
    "extent_drift_open": 0.05,
    "detect_extent_power": 2.5,
    "detect_focus_floor": 0.3,
    "seed_peak_time": START_YEAR + 10.0,  # TB emerges as the run starts
}


@pytest.fixture(scope="module")
def model():
    return build_population_model(*grid(4, 5), start_year=START_YEAR)


@pytest.fixture(scope="module")
def frames(model):
    run = model.compiled.run(PARAMS, t0=0.0, t1=75.0, dt=0.1)
    assert bool(run.solver.ok)
    return {name: run[name].to_pandas() for name in ("compartments", "detection", "relapse")}


def reference_detection_rate(year: float, p: dict) -> float:
    """tb_macroeconomics' half-cosine scale-up, written out directly."""
    now = p["detect_rate_current"]
    r2007 = now * p["rel_detect_2007"]
    values = [0.0, r2007 * p["rel_detect_1986"], r2007, now]
    if year <= DETECTION_YEARS[0]:
        return values[0]
    if year >= DETECTION_YEARS[-1]:
        return values[-1]
    i = int(np.searchsorted(DETECTION_YEARS, year, side="right")) - 1
    u = (year - DETECTION_YEARS[i]) / (DETECTION_YEARS[i + 1] - DETECTION_YEARS[i])
    return values[i] + (values[i + 1] - values[i]) * (1.0 - np.cos(np.pi * u)) / 2.0


def test_flow_edges(model):
    n_focus, n_extent = len(model.focus.traits), len(model.extent.traits)
    detection = flow_edge_label_pairs(model.compiled, "detection")
    assert len(detection) == n_focus * n_extent
    assert all("state=active" in s and d == "state=treatment" for s, d in detection)
    relapse = flow_edge_label_pairs(model.compiled, "relapse")
    assert len(relapse) == n_focus  # one edge per focus row, minimal extent only
    assert all(s == "state=treatment" and "state=active" in d and "extent=1" in d for s, d in relapse)
    assert flow_edge_label_pairs(model.compiled, "treatment_success") == [("state=treatment", "state=recovered")]
    assert flow_edge_label_pairs(model.compiled, "rx_death") == [("state=treatment", "OUT")]


@pytest.mark.parametrize("t", [5.0, 21.5, 40.0, 61.0, 74.0])
def test_detection_rate_in_each_cell(model, frames, t):
    """Each cell's flow / stock is r(t) x (cell average of x^k) x (a + (1 - a) y), with y = 0 for the
    extrapulmonary row."""
    comp, det = frames["compartments"], frames["detection"]
    i = int(np.argmin(np.abs(comp.index.to_numpy() - t)))
    r = reference_detection_rate(START_YEAR + comp.index[i], PARAMS)
    k, a = PARAMS["detect_extent_power"], PARAMS["detect_focus_floor"]
    n, pulmonary = len(model.extent.traits), [f for f in model.focus.traits if f != EXTRAPULMONARY_TRAIT]
    for f in model.focus.traits:
        y = 0.0 if f == EXTRAPULMONARY_TRAIT else (pulmonary.index(f) + 0.5) / len(pulmonary)
        h = a + (1.0 - a) * y
        for ej, e in enumerate(model.extent.traits):
            g = n * (((ej + 1) / n) ** (k + 1) - (ej / n) ** (k + 1)) / (k + 1)
            cell = f"state=active_focus={f}_extent={e}"
            stock = comp[cell].iloc[i]
            flow = det[f"{cell} -> state=treatment"].iloc[i]
            assert flow == pytest.approx(r * g * h * stock, rel=1e-9, abs=1e-12)


def test_outcome_proportions():
    """tb_macroeconomics' outcome split, worked by hand for a 6-month course."""
    mu = 1.0 / 70.0
    props = treatment_outcome_proportions(0.5, 0.9, 0.4, mu)
    natural = 1.0 - np.exp(-0.5 * mu)
    assert float(props["rx_death"]) == pytest.approx(0.1 * 0.4 - natural)
    assert float(props["relapse"]) == pytest.approx(0.1 * 0.6)
    assert float(props["success"]) == pytest.approx(0.9)
    assert float(props["success"] + props["relapse"] + props["rx_death"]) + natural == pytest.approx(1.0)


def test_relapse_rate(model, frames):
    """Relapse is (relapse proportion / duration) x treatment stock, split over the rows as at entry."""
    comp, rel = frames["compartments"], frames["relapse"]
    i = int(np.argmin(np.abs(comp.index.to_numpy() - 70.0)))
    prop = float(treatment_outcome_proportions(
        PARAMS["rx_duration"], PARAMS["treatment_success_rate"], PARAMS["prop_unsuccessful_death"],
        PARAMS["background_mortality_rate"],
    )["relapse"])
    expected = prop / PARAMS["rx_duration"] * comp["state=treatment"].iloc[i]
    assert rel.iloc[i].sum() == pytest.approx(expected, rel=1e-9)
    share = PARAMS["extrapulmonary_share"]
    pulmonary = len(model.focus.traits) - 1
    by_row = {c.split("focus=")[1].split("_")[0]: v for c, v in rel.iloc[i].items()}
    assert by_row[EXTRAPULMONARY_TRAIT] == pytest.approx(expected * share, rel=1e-9)
    np.testing.assert_allclose([v for f, v in by_row.items() if f != EXTRAPULMONARY_TRAIT], expected * (1 - share) / pulmonary, rtol=1e-9)


def test_detection_keeps_age():
    model = build_population_model(*grid(3, 3), age_breakpoints=AGE_BREAKPOINTS, start_year=START_YEAR)
    for name in ("detection", "relapse", "treatment_success", "rx_death"):
        for src, dest in flow_edge_label_pairs(model.compiled, name):
            if dest != "OUT":
                assert src.rsplit("_age=", 1)[1] == dest.rsplit("_age=", 1)[1]
