"""What the sim stage takes from a cohort-stage fit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from summer4.epi import NormalPrior


@dataclass(frozen=True)
class CohortStageSummary:
    """The cohort-stage posterior, summarised as the sim stage uses it.

    Only the two hyperparameters of the between-cohort distribution of ``extent_drift_airway``
    carry over: ``airway_drift_mean`` as a Normal, ``airway_drift_between_sd`` as a log-Normal.
    The observation-error SD of the cohorts (``cohort_obs_log_sd``) belongs to the cohort data
    and does not.

    Attributes:
        airway_drift_mean_loc, airway_drift_mean_scale: mean and SD of ``airway_drift_mean``.
        log_between_sd_loc, log_between_sd_scale: mean and SD of ``log(airway_drift_between_sd)``.
        correlation: their posterior correlation (recorded; the sim stage treats them as
            independent).
        source: the fit this was read from.
    """

    airway_drift_mean_loc: float
    airway_drift_mean_scale: float
    log_between_sd_loc: float
    log_between_sd_scale: float
    correlation: float
    source: str

    @classmethod
    def from_posterior(cls, path: str | Path) -> "CohortStageSummary":
        """Summarise a saved cohort-stage fit (``posterior.nc`` in ``path``)."""
        import xarray as xr

        post = xr.open_dataset(Path(path) / "posterior.nc")
        m = post["airway_drift_mean"].values.ravel()
        s = post["airway_drift_between_sd"].values.ravel()
        return cls(
            float(m.mean()), float(m.std()), float(np.log(s).mean()), float(np.log(s).std()),
            float(np.corrcoef(m, s)[0, 1]), str(path),
        )

    def new_setting_prior(self, name: str = "extent_drift_airway") -> NormalPrior:
        """Normal summary of a new setting's drift: one more draw from the between-cohort
        distribution, with the hyperparameters' uncertainty. For single-setting fits."""
        between_var = np.exp(2 * self.log_between_sd_loc + 2 * self.log_between_sd_scale**2)
        return NormalPrior(name, self.airway_drift_mean_loc, float(np.sqrt(self.airway_drift_mean_scale**2 + between_var)))
