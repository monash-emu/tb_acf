"""The historical cohorts of untreated TB (Ragonnet et al.), as the cohort stage uses them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[4] / "data"


@dataclass(frozen=True)
class CohortData:
    """One set of cohorts (smear-positive, smear-negative or both) and their observations.

    Attributes:
        cohorts: one row per cohort in the source file (all smear statuses), indexed by
            ``cohort_id``, with ``author``, ``smear_status``, ``cohort_size`` and so on.
        observations: the long-format observations of the selected cohorts after time 0:
            ``cohort_id``, ``time_years``, ``perc_death`` (cumulative percentage dead).
        cohort_ids: the selected cohorts, sorted; row ``i`` of the arrays below is
            ``cohort_ids[i]``.
        years: the integer years 1, 2, ..., up to the latest observation time; column ``j``
            of the arrays below is ``years[j]``.
        smear_status: each selected cohort's smear status (``"positive"`` or ``"negative"``),
            in ``cohort_ids`` order. It sets where the cohort starts on the landscape.
        log_observed: log cumulative proportion dead, cohort x year; a reported zero counts as
            half a death (0.5 / cohort size). Years a cohort didn't
            report hold log(1) = 0, a finite filler that keeps gradients finite; they are
            excluded by ``observed_mask``.
        observed_mask: True where the cohort reported that year, cohort x year.
        t_end: the latest observation time (years), the end of every cohort run.
    """

    cohorts: pd.DataFrame
    observations: pd.DataFrame
    cohort_ids: np.ndarray
    years: np.ndarray
    log_observed: np.ndarray
    observed_mask: np.ndarray
    t_end: float
    smear_status: np.ndarray

    @property
    def n_observations(self) -> int:
        return int(self.observed_mask.sum())


def load_cohorts(smear_status: str | tuple[str, ...] = ("positive", "negative"), data_dir: Path = DATA_DIR) -> CohortData:
    """Read the cohort CSVs in ``data/`` and keep the cohorts with this ``smear_status`` (one
    status or several; by default both). Ragonnet et al.'s classification is used as is, so
    the four Baart De La Faille "smear_unsure" cohorts count as smear-negative.

    The CSVs are written by ``tools/extract_ragonnet_cohorts.py``; the newest-named pair is
    not chosen deliberately, so keep one pair in ``data/``.
    """
    cohorts = pd.read_csv(next(Path(data_dir).glob("ragonnet_cohorts_*.csv")), index_col="cohort_id")
    obs = pd.read_csv(next(Path(data_dir).glob("ragonnet_observations_*.csv")))
    statuses = (smear_status,) if isinstance(smear_status, str) else tuple(smear_status)
    selected = cohorts.index[cohorts["smear_status"].isin(statuses)]
    observations = obs[obs["cohort_id"].isin(selected) & (obs["time_years"] > 0)]

    t_end = float(observations["time_years"].max())
    cohort_ids = np.array(sorted(observations["cohort_id"].unique()))
    years = np.arange(1, int(t_end) + 1)
    wide = observations.pivot(index="cohort_id", columns="time_years", values="perc_death").reindex(
        index=cohort_ids, columns=years
    )
    observed_mask = wide.notna().to_numpy()
    # A report of no deaths (some small smear-negative cohorts) is counted as half a death
    # (0.5 / cohort size), a continuity correction that keeps the log finite
    half_death = 0.5 / cohorts.loc[cohort_ids, "cohort_size"].to_numpy()[:, None]
    proportion = np.maximum(wide.to_numpy() / 100.0, half_death)
    log_observed = np.log(np.where(observed_mask, proportion, 1.0))
    status = cohorts.loc[cohort_ids, "smear_status"].to_numpy()
    return CohortData(cohorts, observations, cohort_ids, years, log_observed, observed_mask, t_end, status)
