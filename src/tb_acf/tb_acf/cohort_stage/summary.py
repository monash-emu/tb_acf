"""What Stage 2 takes from a cohort-stage fit."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from summer4.epi import NormalPrior

from tb_acf.runs import run_path

# The cohort-stage fit that notebook 03 and Stage 2 read (not committed; written by
# tools/run_cohort_stage.py, about 4 hours, or on M3 by `pixi run m3 launch cohort`): the newest
# finished run in results/cohort_stage, or the run (ID or folder name) in $TB_ACF_COHORT_RUN.
COHORT_STAGE_RUN = os.environ.get("TB_ACF_COHORT_RUN", "latest")
COHORT_STAGE_RESULTS = run_path("cohort_stage", COHORT_STAGE_RUN)
COHORT_STAGE_COMMAND = ("pixi run python tools/run_cohort_stage.py --warmup 100 --samples 100 "
                        "(or on M3: pixi run m3 launch cohort --time 12:00:00 -- --warmup 100 --samples 100, then pixi run m3 fetch RUN_ID)")


@dataclass(frozen=True)
class CohortStageSummary:
    """The cohort-stage posterior, summarised as Stage 2 uses it.

    Only the two hyperparameters of the between-cohort distribution of ``extent_drift_open``
    carry over for now (the other natural-history parameters are fixed in Stage 2 at their
    cohort-stage posterior means, ``tb_acf.parameters``): ``extent_drift_open_mean`` as a Normal, ``extent_drift_open_sd`` as a log-Normal.
    The overdispersion of the cohorts' deaths (``overdispersion``) belongs to the cohort data
    and does not.

    Attributes:
        extent_drift_open_mean_loc, extent_drift_open_mean_scale: mean and SD of ``extent_drift_open_mean``.
        log_extent_drift_open_sd_loc, log_extent_drift_open_sd_scale: mean and SD of ``log(extent_drift_open_sd)``.
        correlation: their posterior correlation (recorded; Stage 2 treats them as
            independent).
        source: the fit this was read from.
    """

    extent_drift_open_mean_loc: float
    extent_drift_open_mean_scale: float
    log_extent_drift_open_sd_loc: float
    log_extent_drift_open_sd_scale: float
    correlation: float
    source: str

    @classmethod
    def from_posterior(cls, path: str | Path) -> "CohortStageSummary":
        """Summarise a saved cohort-stage fit (``posterior.nc`` in ``path``)."""
        import xarray as xr

        if not (Path(path) / "posterior.nc").exists():
            raise FileNotFoundError(f"no cohort-stage fit in {path}; make it with: {COHORT_STAGE_COMMAND}")
        post = xr.open_dataset(Path(path) / "posterior.nc")
        m = post["extent_drift_open_mean"].values.ravel()
        s = post["extent_drift_open_sd"].values.ravel()
        return cls(
            float(m.mean()), float(m.std()), float(np.log(s).mean()), float(np.log(s).std()),
            float(np.corrcoef(m, s)[0, 1]), str(path),
        )

    def new_setting_prior(self, name: str = "extent_drift_open") -> NormalPrior:
        """Normal summary of a new setting's drift: one more draw from the between-cohort
        distribution, with the hyperparameters' uncertainty. For single-setting fits."""
        between_var = np.exp(2 * self.log_extent_drift_open_sd_loc + 2 * self.log_extent_drift_open_sd_scale**2)
        return NormalPrior(name, self.extent_drift_open_mean_loc, float(np.sqrt(self.extent_drift_open_mean_scale**2 + between_var)))
