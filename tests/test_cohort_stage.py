"""The cohort stage with both smear statuses: where cohorts start and how the likelihood uses them."""

import numpy as np
import pytest

from tb_acf.active_course import focus_band_weights, grid
from tb_acf.cohort_stage.data import load_cohorts
from tb_acf.cohort_stage.model import SMEAR_FOCUS_BANDS, CohortLikelihood, build_cohort_model


@pytest.fixture(scope="module")
def likelihood():
    return CohortLikelihood(build_cohort_model(*grid(6, 6)), load_cohorts())


def test_data_has_both_statuses_and_finite_logs(likelihood):
    data = likelihood.data
    assert likelihood.statuses == ("positive", "negative")
    assert {s: int((data.smear_status == s).sum()) for s in likelihood.statuses} == {"positive": 41, "negative": 19}
    assert np.isfinite(data.log_observed).all()  # reported zeros count as half a death


@pytest.mark.parametrize("status", ["positive", "negative"])
def test_start_is_one_person_in_its_band(likelihood, status):
    m = likelihood.model
    y0 = np.asarray(m.start(m.params(0.3), status))
    assert y0.sum() == pytest.approx(1.0)
    assert y0[m.compiled.pmap.select(m.state["recovered"])].sum() == 0.0
    weights = focus_band_weights(m.focus, *SMEAR_FOCUS_BANDS[status])
    for f, w in weights.items():
        row = y0[m.compiled.pmap.select(m.state["active"] & m.focus[f])].sum()
        assert (row > 0) == (w > 0), (status, f)


def test_each_cohort_uses_its_own_status_curve(likelihood):
    curves = np.asarray(likelihood.grid_log_curves())  # candidate x cohort x year
    status = likelihood.data.smear_status
    for s in likelihood.statuses:
        own = curves[:, status == s]
        assert np.allclose(own, own[:, :1])  # identical within a status
    pos, neg = curves[:, status == "positive"][:, 0], curves[:, status == "negative"][:, 0]
    assert (neg < pos).all()  # closed disease dies more slowly at every drift and year
    assert np.isfinite(likelihood.loglik({"airway_drift_mean": 0.38, "airway_drift_between_sd": 0.24, "cohort_obs_log_sd": 0.34}))
