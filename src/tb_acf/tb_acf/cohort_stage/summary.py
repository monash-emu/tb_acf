"""What the sim stage takes from a cohort-stage fit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from summer4.epi import NormalPrior


@dataclass(frozen=True)
class CohortStageSummary:
    """Stage 1 posterior summarised for the settings: airway_drift_mean and airway_drift_between_sd."""

    airway_drift_mean_loc: float
    airway_drift_mean_scale: float
    log_between_sd_loc: float
    log_between_sd_scale: float
    correlation: float
    source: str

    @classmethod
    def from_posterior(cls, path: str | Path) -> "CohortStageSummary":
        import xarray as xr

        post = xr.open_dataset(Path(path) / "posterior.nc")
        m = post["airway_drift_mean"].values.ravel()
        s = post["airway_drift_between_sd"].values.ravel()
        return cls(
            float(m.mean()), float(m.std()), float(np.log(s).mean()), float(np.log(s).std()),
            float(np.corrcoef(m, s)[0, 1]), str(path),
        )

    def new_setting_prior(self, name: str = "extent_drift_airway") -> NormalPrior:
        """Normal summary of a new draw from the between-cohort distribution."""
        between_var = np.exp(2 * self.log_between_sd_loc + 2 * self.log_between_sd_scale**2)
        return NormalPrior(name, self.airway_drift_mean_loc, float(np.sqrt(self.airway_drift_mean_scale**2 + between_var)))
