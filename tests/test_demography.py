"""UN demography (tb_acf.sim_stage.demography) and the population model's data-driven death rates."""

import numpy as np
import pandas as pd
import pytest
from summer4 import FlowMass, OutputSet

from tb_acf.active_course import grid
from tb_acf.constants import AGE_BREAKPOINTS
from tb_acf.inspect import flow_edge_label_pairs
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.demography import Demography, age_shares, death_rates, un_demography_path
from tb_acf.sim_stage.model import build_population_model

PARAMS = {**FIXED_PARAMS, "contact_rate": 50.0, "extent_drift_airway": -0.07}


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


def test_demography_model_closed_and_death_rates(demog_model):
    demography, m = demog_model
    by_age = OutputSet()
    by_age["deaths"] = FlowMass("death").sum_by(m.age, side="source")
    run_kwargs = dict(t0=0.0, t1=100.0, dt=0.2)
    run = m.compiled.run(PARAMS, save=m.outputs.plan(), **run_kwargs)
    assert bool(run.solver.ok)
    out = m.outputs.evaluate(run, PARAMS)
    np.testing.assert_allclose(np.asarray(out["population"].values), 10100.0, rtol=1e-9)  # births replace deaths
    # First saved deaths are rate x stock in each band; model time 0 is 1925, before the data,
    # so the rate is held at its 1950.5 value
    run = m.compiled.run(PARAMS, save=by_age.plan(), **run_kwargs)
    deaths0 = by_age.evaluate(run, PARAMS)["deaths"].to_pandas().iloc[0]
    init = np.asarray(m.compiled.initial_state(PARAMS).data)
    for a in m.age.traits:
        stock = init[np.asarray(m.compiled.pmap.select(m.age[a]))].sum()
        assert float(deaths0[f"age={a}"]) == pytest.approx(demography.rates.iloc[0][a] * stock, rel=1e-9)
    # Mtb-naive population starts at Vietnam's 1950 age distribution (1925 is before the data)
    for a, share in age_shares("VNM", AGE_BREAKPOINTS, 1950).items():
        naive = init[np.asarray(m.compiled.pmap.select(m.state["mtb_naive"] & m.age[a]))].sum()
        assert naive == pytest.approx(10000.0 * share, rel=1e-12)


def test_demography_needs_matching_age_groups():
    focus, extent = grid(4, 4)
    demography = Demography.from_un("VNM", 1925, AGE_BREAKPOINTS)
    with pytest.raises(ValueError, match="needs age groups"):
        build_population_model(focus, extent, demography=demography)
    with pytest.raises(ValueError, match="do not match"):
        build_population_model(focus, extent, age_breakpoints=(0, 15), demography=demography)
