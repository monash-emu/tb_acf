"""UN demography (tb_acf.sim_stage.demography) and the population model's data-driven death rates."""

import numpy as np
import pandas as pd
import pytest
from summer4 import FlowMass, OutputSet

from tb_acf.active_course import grid
from tb_acf.constants import AGE_BREAKPOINTS
from tb_acf.inspect import flow_edge_label_pairs
from tb_acf._jax_helpers import model_solver
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.demography import Demography, age_shares, death_rates, un_demography_path
from tb_acf.sim_stage.model import build_population_model

# The demography models start in 1925; TB emerges in 1935 (with the capped step, model_solver)
PARAMS = {**FIXED_PARAMS, "contact_rate": 50.0, "extent_drift_open": -0.07, "seed_peak_time": 1935.0}
SOLVER = model_solver()


def test_death_rates_from_raw_file():
    rates = death_rates("VNM", AGE_BREAKPOINTS)
    assert list(rates.columns) == ["0", "5", "15"]
    assert rates.index[0] == 1950.5 and rates.index[-1] == 2100.5 and len(rates) == 151
    assert np.all(rates.to_numpy() > 0)
    # 5-14 in 2000, by hand from the single-age rows: deaths over the mean of two 1 January populations
    raw = pd.read_csv(un_demography_path()).query("ISO3_code == 'VNM' and 5 <= AgeGrpStart < 15")
    deaths = raw.query("Time == 2000")["DeathTotal"].sum()
    pop = 0.5 * (raw.query("Time == 2000")["PopTotal"].sum() + raw.query("Time == 2001")["PopTotal"].sum())
    assert rates.loc[2000.5, "5"] == pytest.approx(deaths / pop, rel=1e-12)


def test_age_shares():
    shares = age_shares("VNM", AGE_BREAKPOINTS, 2025)
    assert sum(shares.values()) == pytest.approx(1.0, rel=1e-12)
    assert age_shares("VNM", AGE_BREAKPOINTS, 1900) == age_shares("VNM", AGE_BREAKPOINTS, 1950)  # clamped


@pytest.fixture(scope="module")
def demog_model():
    focus, extent = grid(4, 4)
    demography = Demography.from_un("VNM", 1925, AGE_BREAKPOINTS)
    return demography, build_population_model(focus, extent, age_breakpoints=AGE_BREAKPOINTS, demography=demography)


def test_demography_model_flows(demog_model):
    _, m = demog_model
    assert flow_edge_label_pairs(m.compiled, "birth") == [("IN", "state=mtb_naive_age=0")]
    deaths = flow_edge_label_pairs(m.compiled, "death")
    assert len(deaths) == m.compiled.pmap.size and all(d == "OUT" for _, d in deaths)


def test_demography_model_tracks_population_and_death_rates(demog_model):
    demography, m = demog_model
    by_age = OutputSet()
    by_age["deaths"] = FlowMass("death").sum_by(m.age, side="source")
    run_kwargs = dict(t0=0.0, t1=100.0, dt=0.2, solver=SOLVER)
    run = m.compiled.run(PARAMS, save=m.outputs.plan(), **run_kwargs)
    assert bool(run.solver.ok)
    pop = m.outputs.evaluate(run, PARAMS)["population"].to_pandas()["value"]
    # The population follows the UN 1 January totals (backcast geometrically before 1950) to
    # within the interpolation of dP/dt (0.11% for Vietnam, in 2006)
    years = np.arange(0.0, 101.0)
    target = demography.population.loc[(1925 + years).astype(int)].to_numpy()
    np.testing.assert_allclose(pop.loc[years].to_numpy(), target, rtol=2e-3)
    assert pop.iloc[0] == pytest.approx(demography.population.loc[1925], rel=1e-12)
    # First saved deaths are rate x stock in each band; model time 0 is 1925, before the data,
    # so the rate is held at its 1950.5 value
    run = m.compiled.run(PARAMS, save=by_age.plan(), **run_kwargs)
    deaths0 = by_age.evaluate(run, PARAMS)["deaths"].to_pandas().iloc[0]
    init = np.asarray(m.compiled.initial_state(PARAMS).data)
    for a in m.age.traits:
        stock = init[np.asarray(m.compiled.pmap.select(m.age[a]))].sum()
        assert float(deaths0[f"age={a}"]) == pytest.approx(demography.rates.iloc[0][a] * stock, rel=1e-9)
    # Everyone starts Mtb-naive (TB emerges later, by seeding), at Vietnam's 1950 age distribution
    # (1925 is before the data)
    naive_total = demography.population.loc[1925]
    for a, share in age_shares("VNM", AGE_BREAKPOINTS, 1950).items():
        naive = init[np.asarray(m.compiled.pmap.select(m.state["mtb_naive"] & m.age[a]))].sum()
        assert naive == pytest.approx(naive_total * share, rel=1e-12)


@pytest.mark.parametrize("iso3", ["VNM", "ZAF", "RUS", "KIR"])
def test_model_births_positive(iso3):
    """Births are the model's deaths + dP/dt. check_births tests the data's deaths; the model's
    differ (TB deaths, its own age structure), so check the model's own births, 1925-2025, in
    the countries whose data come closest to negative births (South Africa 2016, Russia 1992,
    Kiribati 1977), with TB low (fewest deaths) and high."""
    focus, extent = grid(4, 4)
    demography = Demography.from_un(iso3, 1925, AGE_BREAKPOINTS)
    m = build_population_model(focus, extent, age_breakpoints=AGE_BREAKPOINTS, demography=demography)
    out = OutputSet()
    out["births"] = FlowMass("birth").sum_by()
    out["population"] = m.outputs["population"]
    for contact_rate in (0.0, 60.0):
        params = {**PARAMS, "contact_rate": contact_rate}
        run = m.compiled.run(params, save=out.plan(), t0=0.0, t1=100.0, dt=0.2, solver=SOLVER)
        assert bool(run.solver.ok)
        res = out.evaluate(run, params)
        per_capita = np.asarray(res["births"].values) / np.asarray(res["population"].values)
        assert per_capita.min() > 0.002, (iso3, contact_rate, per_capita.min())


def test_check_births_raises_on_shrinking_population(tmp_path):
    """A population that halves in a year would need negative births: raise while processing."""
    data = pd.read_csv(un_demography_path()).query("ISO3_code == 'VNM'").copy()
    data.loc[data["Time"] >= 2000, "PopTotal"] *= 0.5
    path = tmp_path / "un_demography_test.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"VNM: the population shrinks faster than people die in \[1999.5\]"):
        Demography.from_un("VNM", 1925, AGE_BREAKPOINTS, path)


def test_demography_needs_matching_age_groups():
    focus, extent = grid(4, 4)
    demography = Demography.from_un("VNM", 1925, AGE_BREAKPOINTS)
    with pytest.raises(ValueError, match="needs age groups"):
        build_population_model(focus, extent, demography=demography)
    with pytest.raises(ValueError, match="do not match"):
        build_population_model(focus, extent, age_breakpoints=(0, 15), demography=demography)
