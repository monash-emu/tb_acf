"""Each cohort's background mortality, reconstructed as Ragonnet et al. set it (tb_landscape.landscape_stage.background_mortality)."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from tb_landscape.active_course import grid
from tb_landscape.landscape_stage.background_mortality import (
    UNKNOWN_AGE_RATE, TBMortalityDecline, age_bands, background_mortality_table, cohort_sex, fit_tb_mortality_decline,
    load_tb_mortality,
)
from tb_landscape.landscape_stage.data import load_cohorts
from tb_landscape.landscape_stage.model import BACKGROUND_MORTALITY_RATE, CohortLikelihood, build_cohort_model


@pytest.fixture(scope="module")
def data():
    return load_cohorts()


@pytest.fixture(scope="module")
def table(data):
    return background_mortality_table(data.cohorts)


def test_matches_ragonnet_prior_mean(table):
    # Ragonnet et al.'s plot_mu_priors.R hard-codes the prior mean of cohort #47 (Lindhart, men, 1930-31)
    assert table.loc[47, "all_cause_mortality_rate"] == pytest.approx(0.011082, abs=1e-6)
    assert table.loc[47, "sex"] == "male" and table.loc[47, "life_table_year"] == 1930


def test_quirks_kept(data, table):
    assert age_bands("0-14:4.9;65-100:7") == [(0, 14, 4.9), (65, 75, 7.0)]  # an open band counts as ten years
    assert [cohort_sex(n) for n in ("Women", "men_20_21", "women_1930", "22_25", np.nan)] == ["female", "male", "female", "all", "all"]
    unknown = data.cohorts["age_distribution"].isna()
    assert (table.loc[unknown, "all_cause_mortality_rate"] == UNKNOWN_AGE_RATE).all()
    assert unknown.sum() == 36  # 40 in the source file, less four Baart De La Faille cohorts pooled into the others
    assert table.loc[57, "life_table_year"] == 1925  # floor of the mean of 1916 and 1935


def test_population_tb_mortality():
    decline = fit_tb_mortality_decline(load_tb_mortality())
    assert 0 < decline.b < 0.1 and 0 < decline.a < 0.01
    # The average over the recruitment period is the integral of pi(t), divided by its length
    integral, _ = quad(decline.rate, 1911, 1928)
    assert decline.average(1911, 1928) == pytest.approx(integral / 17, rel=1e-10)
    assert TBMortalityDecline(0.002, 0.03).rate(1900) == pytest.approx(0.002)


def test_background_rates(data, table):
    assert np.array_equal(data.background_mortality, table.loc[data.cohort_ids, "background"].to_numpy())
    assert np.allclose(table["background"], table["all_cause_mortality_rate"] - table["population_tb_mortality_rate"])
    assert (data.background_mortality > 0.002).all() and (data.background_mortality < 0.011).all()


def test_each_cohort_dies_at_its_own_background_rate(data):
    likelihood = CohortLikelihood(build_cohort_model(*grid(6, 6)), data)
    nh = {"extent_diffusion_closed": 0.04, "extent_diffusion_open": 0.04, "focus_diffusion": 0.01, "focus_drift": 0.03}
    n = data.cohort_ids.size
    curves = np.asarray(likelihood.cohort_curves(np.full(n, 0.7), np.full(n, -1.3), nh))
    for i in (0, int(np.argmin(data.background_mortality)), int(np.argmax(data.background_mortality))):
        own = likelihood.curve(0.7, data.cohort_type[i], {**nh, "extent_drift_closed": -1.3, BACKGROUND_MORTALITY_RATE: data.background_mortality[i]})
        np.testing.assert_allclose(curves[i], np.asarray(own)[likelihood.year_idx], rtol=1e-12, atol=1e-14)
