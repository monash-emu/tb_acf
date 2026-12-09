"""The historical cohorts of untreated TB (Ragonnet et al.), as the cohort stage uses them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tb_acf.cohort_stage.background_mortality import background_mortality_table

DATA_DIR = Path(__file__).resolve().parents[4] / "data"
# Cohort type (O or C, the two ends of the pulmonary focus axis) from Ragonnet et al.'s smear status
COHORT_TYPES = {"positive": "O", "negative": "C"}


@dataclass(frozen=True)
class CohortData:
    """One set of cohorts (O, C or both) and their observations.

    Attributes:
        cohorts: one row per cohort in the source file (all smear statuses), indexed by
            ``cohort_id``, with ``author``, ``smear_status`` (Ragonnet et al.'s label), ``cohort_type``
            (``COHORT_TYPES``), ``cohort_size`` and so on.
        observations: the long-format observations of the selected cohorts after time 0:
            ``cohort_id``, ``time_years``, ``perc_death`` (cumulative percentage dead).
        cohort_ids: the selected cohorts, sorted; row ``i`` of the arrays below is
            ``cohort_ids[i]``.
        years: the integer years 1, 2, ..., up to the latest observation time; column ``j``
            of the arrays below is ``years[j]``.
        cohort_type: each selected cohort's type, ``"O"`` or ``"C"`` (``COHORT_TYPES``), in
            ``cohort_ids`` order. It sets where the cohort starts on the landscape.
        proportion_dead: cumulative proportion dead, cohort x year (NaN where not reported).
        observed_mask: True where the cohort reported that year, cohort x year.
        deaths, at_risk: for each reported year, the deaths since the cohort's previous report
            (or since diagnosis) and the number alive at that previous report, cohort x year
            (0 where not reported). Reconstructed from the cumulative percentages and the
            cohort size as Ragonnet et al. did: ``round((P_k - P_{k-1}) n / 100)`` and
            ``round((1 - P_{k-1} / 100) n)``.
        previous_year: the year of each report's previous report (0 for the first), cohort x year.
        t_end: the latest observation time (years), the end of every cohort run.
        background_mortality: each selected cohort's background (non-TB) death rate, per year,
            in ``cohort_ids`` order (``tb_acf.cohort_stage.background_mortality``).
    """

    cohorts: pd.DataFrame
    observations: pd.DataFrame
    cohort_ids: np.ndarray
    years: np.ndarray
    proportion_dead: np.ndarray
    observed_mask: np.ndarray
    deaths: np.ndarray
    at_risk: np.ndarray
    previous_year: np.ndarray
    t_end: float
    cohort_type: np.ndarray
    background_mortality: np.ndarray

    @property
    def n_observations(self) -> int:
        return int(self.observed_mask.sum())


def load_cohorts(cohort_types: str | tuple[str, ...] = ("O", "C"), data_dir: Path = DATA_DIR) -> CohortData:
    """Read the cohort CSVs in ``data/`` and keep the cohorts of these types (``"O"``, ``"C"`` or
    both, the default). Ragonnet et al.'s smear status is used as is (``COHORT_TYPES``), so the four
    Baart De La Faille "smear_unsure" cohorts are C (TASKS C7).

    The CSVs are written by ``tools/extract_ragonnet_cohorts.py``; the newest-named pair is
    not chosen deliberately, so keep one pair in ``data/``.
    """
    cohorts = pd.read_csv(next(Path(data_dir).glob("ragonnet_cohorts_*.csv")), index_col="cohort_id")
    cohorts["cohort_type"] = cohorts["smear_status"].map(COHORT_TYPES)
    obs = pd.read_csv(next(Path(data_dir).glob("ragonnet_observations_*.csv")))
    types = (cohort_types,) if isinstance(cohort_types, str) else tuple(cohort_types)
    selected = cohorts.index[cohorts["cohort_type"].isin(types)]
    at_zero = obs[obs["time_years"] == 0]
    if (at_zero["perc_death"] != 0).any():
        raise ValueError("every cohort should start with no deaths at time 0")
    observations = obs[obs["cohort_id"].isin(selected) & (obs["time_years"] > 0)]

    t_end = float(observations["time_years"].max())
    cohort_ids = np.array(sorted(observations["cohort_id"].unique()))
    years = np.arange(1, int(t_end) + 1)
    wide = observations.pivot(index="cohort_id", columns="time_years", values="perc_death").reindex(
        index=cohort_ids, columns=years
    )
    observed_mask = wide.notna().to_numpy()
    percent = wide.to_numpy()
    # Deaths in each interval between reports, and the number alive at its start (Ragonnet et al.)
    size = cohorts.loc[cohort_ids, "cohort_size"].to_numpy(float)
    deaths, at_risk = np.zeros(percent.shape), np.zeros(percent.shape)
    previous_year = np.zeros(percent.shape, dtype=int)
    for i in range(len(cohort_ids)):
        prev_year, prev_percent = 0, 0.0
        for j in np.flatnonzero(observed_mask[i]):
            deaths[i, j] = np.round((percent[i, j] - prev_percent) * size[i] / 100.0)
            at_risk[i, j] = np.round((1.0 - prev_percent / 100.0) * size[i])
            previous_year[i, j] = prev_year
            prev_year, prev_percent = years[j], percent[i, j]
    if (deaths < 0).any() or (deaths > at_risk).any():
        raise ValueError("cumulative deaths must not fall, nor exceed the number at risk")
    cohort_type = cohorts.loc[cohort_ids, "cohort_type"].to_numpy()
    background = background_mortality_table(cohorts, data_dir).loc[cohort_ids, "background"].to_numpy()
    return CohortData(cohorts, observations, cohort_ids, years, percent / 100.0, observed_mask, deaths, at_risk,
                      previous_year, t_end, cohort_type, background)
