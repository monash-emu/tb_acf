"""The synthetic multi-setting demo: three made-up settings, A, B and C, with known truths.

Settings' ``extent_drift_open`` values are draws from the between-cohort distribution that
Stage 1 estimated (``extent_drift_open_mean``, ``extent_drift_open_sd``). Targets are:

- ``prevalence_per_100k``: a prevalence survey;
- ``tb_mortality_per_100k``: annual TB deaths per 100k (vital registration);
- ``far_advanced_share``: share of prevalent TB that is far-advanced on CXR.

Prevalence alone cannot separate transmission from natural history (it is not monotonic in
``extent_drift_open``). The mortality to prevalence ratio and the far-advanced share depend
almost only on ``extent_drift_open``, so either breaks that tie, mortality more strongly.
"""

from __future__ import annotations


import numpy as np
import pandas as pd

from tb_acf.active_course import grid
from tb_acf.cohort_stage.summary import COHORT_STAGE_RESULTS, CohortStageSummary
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.demography import Demography
from tb_acf.sim_stage.settings import SettingDesign, TargetSpec, build_setting



# extent_drift_open sits near the 15th, 50th and 85th percentiles of a new cohort under
# Stage 1 (results/cohort_stage/nuts_200x200: about Normal(0.71, 0.20)), with the rest of
# the natural history fixed (tb_acf.parameters). Contact rates were solved for prevalence near 190
# per 100k at the end of each window with the placeholder passive detection, giving (6 pulmonary
# rows and the extrapulmonary row by 6 columns, per 100k): prevalence 195, 191 and 199 (every
# active compartment, extrapulmonary included); notifications 81, 86 and 94 per year (16-19%
# extrapulmonary); TB deaths 8, 13 and 20 per year; far-advanced share 0.04, 0.05 and 0.06. These
# were re-measured after the seed moved from the initial conditions (100 active cases at time 0) to
# the seeding pulse, with each setting's pulse starting as its window opens (demo_params): all
# unchanged to the precision quoted, though the epidemics peak later (prevalence about 4,700, 2,600
# and 3,100 per 100k, around 1960, 1967 and 1958). Before
# the extrapulmonary row the contact rates were 200, 175 and 170; under the earlier placeholder
# natural history the drifts were -0.07, 0.08 and 0.23 with contact rates 125, 100 and 90.

# Every demo setting's window ends at the start of this calendar year, so model time 0 is
# DEMO_END_YEAR - t1 (1925 for A, 1945 for B, 1915 for C). This places the passive detection
# scale-up (from 1957) and, with demography, the UN data.
DEMO_END_YEAR = 2025


def demo_params(t1: float) -> dict:
    """A demo setting's own fixed parameters: TB emerges as its window opens, the seeding pulse
    starting in its first year (peak ``seed_duration`` years after the start). Real settings
    will set their emergence independently of their windows."""
    return {"seed_peak_time": DEMO_END_YEAR - t1 + FIXED_PARAMS["seed_duration"]}


DESIGNS = (
    SettingDesign(
        "A", {"contact_rate": 190.0, "extent_drift_open": 0.50}, 100.0,
        (TargetSpec("prevalence_per_100k", (100.0,), 0.15),
         TargetSpec("tb_mortality_per_100k", (96.0, 97.0, 98.0, 99.0, 100.0), 0.20)),
        seed=1, note="one prevalence survey, five years of vital registration", start_year=DEMO_END_YEAR - 100.0,
        params=demo_params(100.0),
    ),
    SettingDesign(
        "B", {"contact_rate": 175.0, "extent_drift_open": 0.71}, 80.0,
        (TargetSpec("prevalence_per_100k", (70.0, 80.0), 0.15),
         TargetSpec("tb_mortality_per_100k", (76.0, 77.0, 78.0, 79.0, 80.0), 0.20)),
        seed=2, note="earlier window; two prevalence surveys, five years of vital registration",
        start_year=DEMO_END_YEAR - 80.0, params=demo_params(80.0),
    ),
    SettingDesign(
        "C", {"contact_rate": 170.0, "extent_drift_open": 0.92}, 110.0,
        (TargetSpec("prevalence_per_100k", (110.0,), 0.15),
         TargetSpec("far_advanced_share", (110.0,), 0.12)),
        seed=3, note="later window; one survey with CXR grading, no vital registration",
        start_year=DEMO_END_YEAR - 110.0, params=demo_params(110.0),
    ),
)


def demo_demography(design: SettingDesign, iso3: str, age_breakpoints) -> Demography:
    """The demography of a demo setting placed in country ``iso3``, its window ending in
    ``DEMO_END_YEAR``."""
    return Demography.from_un(iso3, design.start_year, age_breakpoints)


def setup(k: int = 6, age_breakpoints=None, iso3: str | None = None):
    """The cohort-stage summary (read from ``COHORT_STAGE_RESULTS``) and the three demo settings,
    built on a k x k grid (with age groups, if ``age_breakpoints``; with the demography of
    country ``iso3``, if given, which needs ``age_breakpoints``)."""
    focus, extent = grid(k, k)
    cohort_stage_summary = CohortStageSummary.from_posterior(COHORT_STAGE_RESULTS)
    settings = {}
    for d in DESIGNS:
        demography = demo_demography(d, iso3, age_breakpoints) if iso3 is not None else None
        settings[d.name] = build_setting(d, focus, extent, age_breakpoints, demography)
    return cohort_stage_summary, settings


def truth_sites(cohort_stage_summary, settings) -> dict:
    """The joint model's sites at the synthetic truth (hyperparameters at the cohort-stage means)."""
    t = {"extent_drift_open_mean": cohort_stage_summary.extent_drift_open_mean_loc, "extent_drift_open_sd": float(np.exp(cohort_stage_summary.log_extent_drift_open_sd_loc))}
    for n, setting in settings.items():
        t[f"contact_rate_{n}"] = setting.design.truth["contact_rate"]
        t[f"z_{n}"] = (setting.design.truth["extent_drift_open"] - t["extent_drift_open_mean"]) / t["extent_drift_open_sd"]
    return t


def recovery_tables(p, cohort_stage_summary, settings):
    """How well the joint posterior ``p`` recovers the synthetic truth.

    Returns a table with one row per setting and parameter (truth, 5%, 50% and 95% quantiles,
    whether the truth is inside the 90% interval), and the hyperparameters' posterior against
    their cohort-stage priors.
    """
    q = lambda x: np.quantile(x, [0.05, 0.5, 0.95])
    rows = []
    for n, setting in settings.items():
        for par, site in (("contact_rate", f"contact_rate_{n}"), ("extent_drift_open", f"extent_drift_open_{n}")):
            x = p[site].values.ravel()
            a, b, c = q(x)
            t = setting.design.truth[par]
            rows.append(dict(setting=n, parameter=par, truth=t, q5=a, median=b, q95=c, in_90=bool(a <= t <= c), sd=float(x.std())))
    hyper = {}
    for k, prior in (("extent_drift_open_mean", (cohort_stage_summary.extent_drift_open_mean_loc, cohort_stage_summary.extent_drift_open_mean_scale)),
                     ("extent_drift_open_sd", (float(np.exp(cohort_stage_summary.log_extent_drift_open_sd_loc)), None))):
        x = p[k].values.ravel()
        hyper[k] = {"posterior_q5_50_95": list(map(float, q(x))), "posterior_sd": float(x.std()), "cohort_stage_prior": prior}
    return pd.DataFrame(rows), hyper
