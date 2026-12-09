"""The latency cohort data (tb_acf.latency_data) against the numbers published with them."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tb_acf.latency_data import (
    AGE_GROUPS,
    REICHLER_CONTACTS,
    ROOT,
    SOURCES,
    SOURCES_DIR,
    TRAUER_CASES,
    TRAUER_CONTACTS,
    TRAUER_FOLLOW_UP_DAYS,
    TRAUER_RAW_KM,
    reichler_life_table,
    sloot_life_table,
    sloot_steps,
    trauer_steps,
)


def test_trauer_cases_by_age_match_paper():
    steps = trauer_steps()
    assert steps.groupby("age_group").events.sum().to_dict() == TRAUER_CASES
    for age, group in steps.groupby("age_group"):
        assert (group.day.diff().dropna() > 0).all()
        assert (group.events >= 0).all()
        # each curve ends at the last time Table 1 gives its risk for
        assert abs(group.day.iloc[-1] - TRAUER_RAW_KM[age][0]) < 5


def test_trauer_events_rebuild_published_kaplan_meier():
    """The whole cases assigned to the steps, with follow-up censored at the end of 2013 after
    uniform enrolment over 2005-2013, give Table 1's raw Kaplan-Meier risks (the drawn heights
    alone fall short, by up to 0.7 percentage points for ages 15+)."""
    steps = trauer_steps()
    for age, group in steps.groupby("age_group"):
        surv, cases = 1.0, 0
        for day, events in zip(group.day, group.events):
            surv *= 1 - events / ((TRAUER_CONTACTS[age] - cases) * (1 - day / TRAUER_FOLLOW_UP_DAYS))
            cases += events
        assert abs(100 * (1 - surv) - TRAUER_RAW_KM[age][1]) < 0.3, age


def test_sloot_life_table_is_consistent():
    table = sloot_life_table()
    first = table[table.start_year == 0]
    assert first.at_risk.sum() == 739  # caption of Figure 3
    assert table.groupby("age_group", sort=False).cases.sum().to_dict() == {"0-4": 12, "5-14": 16, "15+": 43}
    for _, group in table.groupby("age_group"):
        # nobody joins after the start: each interval's at-risk is at most the last's less its cases
        assert (group.at_risk.values[1:] <= (group.at_risk - group.cases).values[:-1]).all()


def test_sloot_steps_reproduce_life_table():
    table, steps = sloot_life_table(), sloot_steps()
    for age, group in steps.groupby("age_group"):
        life = table[table.age_group == age]
        years = group.day.clip(lower=0) / 365.25
        interval = pd.cut(years, bins=list(life.start_year) + [life.end_year.iloc[-1]], right=False, labels=False)
        by_interval = group.events.groupby(interval).sum().reindex(range(len(life)), fill_value=0)
        assert by_interval.tolist() == life.cases.tolist(), age


def test_reichler_cumulative_risk_rebuilds_from_cases_and_observed():
    table = reichler_life_table()
    assert table.observed.iloc[0] == REICHLER_CONTACTS
    assert table.cases.sum() == 102  # 13 before the index case's treatment, 89 after
    # In the first year, each month's contacts observed are the last month's less its cases
    year_one = table[table.end_month <= 12]
    assert (year_one.observed.values[1:] == (year_one.observed - year_one.cases).values[:-1]).all()
    # The paper's cumulative risk is the life-table estimate 1 - prod(1 - cases / observed), to
    # its rounding, except in months 3-6, where the paper's column is 0.6 lower (it adds 1.0 for
    # month 3's 8 cases in 425, which is 1.9%, and catches up at month 7)
    rebuilt = 100 * (1 - np.cumprod(1 - table.cases / table.observed))
    slip = table.start_month.between(3, 6)
    assert np.allclose(rebuilt[~slip], table.cum_risk_pct[~slip], atol=0.06)
    assert np.allclose(rebuilt[slip] - table.cum_risk_pct[slip], 0.63, atol=0.02)


def _extractor():
    path = ROOT / "tools" / "extract_latency_cohorts.py"
    spec = importlib.util.spec_from_file_location("extract_latency_cohorts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not all((SOURCES_DIR / s.pdf).exists() for s in SOURCES.values()),
                    reason="source PDFs not in data/sources/ (they are not committed)")
def test_extraction_reproduces_committed_data():
    extracted = _extractor().extract_all(SOURCES_DIR)
    loaders = {"trauer2016_steps": trauer_steps, "sloot2014_lifetable": sloot_life_table,
               "sloot2014_steps": sloot_steps, "reichler2018_lifetable": reichler_life_table}
    for prefix, table in extracted.items():
        # round-trip through CSV so dtypes match what the loaders read
        tmp = pd.read_csv(pd.io.common.StringIO(table.to_csv(index=False)))
        pd.testing.assert_frame_equal(tmp, loaders[prefix](), check_exact=False, atol=1e-9)


def test_preventive_therapy_counts_add_up():
    from tb_acf.latency_data import SLOOT_PREVENTIVE_THERAPY as sloot, TRAUER_PREVENTIVE_THERAPY as trauer

    assert sum(trauer.values()) == sum(TRAUER_CONTACTS.values()) == 613
    assert trauer["developed_tb"] == sum(TRAUER_CASES.values())
    # 739 infected = coprevalent + latent infection at risk after 180 days + 1 censored before then
    assert sloot["coprevalent"] + sloot["ltbi_no_therapy"] + sloot["ltbi_started_therapy"] + 1 == 739
    # Every case in the life table is coprevalent or incident
    assert sloot_life_table().cases.sum() == (
        sloot["coprevalent"] + sloot["incident_no_therapy"] + sloot["incident_started_therapy"])
