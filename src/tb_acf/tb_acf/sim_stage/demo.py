"""The synthetic multi-setting demo: three made-up settings, A, B and C, with known truths.

Settings' ``extent_drift_high`` values are draws from the between-cohort distribution that
the cohort stage estimated (``v_high_mean``, ``v_high_between_sd``). Targets are:

- ``prevalence_per_100k``: a prevalence survey;
- ``tb_mortality_per_100k``: annual TB deaths per 100k (vital registration);
- ``far_advanced_share``: share of prevalent TB that is far-advanced on CXR.

Prevalence alone cannot separate transmission from natural history (it is not monotonic in
``extent_drift_high``). The mortality to prevalence ratio and the far-advanced share depend
almost only on ``extent_drift_high``, so either breaks that tie, mortality more strongly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tb_acf.active_course import grid
from tb_acf.cohort_stage.summary import Stage1Summary
from tb_acf.sim_stage.settings import SettingDesign, TargetSpec, build_setting

ROOT = Path(__file__).resolve().parents[4]
STAGE1 = ROOT / "results" / "stage1" / "sg_1000x2500"


# extent_drift_high sits near the 15th, 50th and 85th percentiles of a new cohort under
# Stage 1 (about Normal(0.074, 0.144)); contact rates give prevalence of about 400 per 100k
# at the end of each window (391, 421 and 435). Prevalence climbs steeply with contact rate
# here (A: 100 at 40, 1260 at 70), so these sit above the near-extinction region.
DESIGNS = (
    SettingDesign(
        "A", {"contact_rate": 50.0, "extent_drift_high": -0.07}, 100.0,
        (TargetSpec("prevalence_per_100k", (100.0,), 0.15),
         TargetSpec("tb_mortality_per_100k", (96.0, 97.0, 98.0, 99.0, 100.0), 0.20)),
        seed=1, note="one prevalence survey, five years of vital registration",
    ),
    SettingDesign(
        "B", {"contact_rate": 40.0, "extent_drift_high": 0.08}, 80.0,
        (TargetSpec("prevalence_per_100k", (70.0, 80.0), 0.15),
         TargetSpec("tb_mortality_per_100k", (76.0, 77.0, 78.0, 79.0, 80.0), 0.20)),
        seed=2, note="earlier window; two prevalence surveys, five years of vital registration",
    ),
    SettingDesign(
        "C", {"contact_rate": 38.0, "extent_drift_high": 0.23}, 110.0,
        (TargetSpec("prevalence_per_100k", (110.0,), 0.15),
         TargetSpec("far_advanced_share", (110.0,), 0.12)),
        seed=3, note="later window; one survey with CXR grading, no vital registration",
    ),
)


def setup(k: int = 6, start: str = "seed"):
    focus, extent = grid(k, k)
    s1 = Stage1Summary.from_posterior(STAGE1)
    settings = {d.name: build_setting(d, focus, extent, start) for d in DESIGNS}
    return s1, settings


def truth_sites(s1, settings) -> dict:
    """The joint model's sites at the synthetic truth (hyperparameters at Stage 1 means)."""
    t = {"v_high_mean": s1.v_mean_loc, "v_high_between_sd": float(np.exp(s1.log_between_sd_loc))}
    for n, st in settings.items():
        t[f"contact_rate_{n}"] = st.design.truth["contact_rate"]
        t[f"v_high_z_{n}"] = (st.design.truth["extent_drift_high"] - t["v_high_mean"]) / t["v_high_between_sd"]
    return t


def recovery_tables(p, s1, settings):
    """Per-setting recovery rows and hyperparameter summaries from a posterior dataset."""
    q = lambda x: np.quantile(x, [0.05, 0.5, 0.95])
    rows = []
    for n, st in settings.items():
        for par, site in (("contact_rate", f"contact_rate_{n}"), ("extent_drift_high", f"extent_drift_high_{n}")):
            x = p[site].values.ravel()
            a, b, c = q(x)
            t = st.design.truth[par]
            rows.append(dict(setting=n, parameter=par, truth=t, q5=a, median=b, q95=c, in_90=bool(a <= t <= c), sd=float(x.std())))
    hyper = {}
    for k, prior in (("v_high_mean", (s1.v_mean_loc, s1.v_mean_scale)),
                     ("v_high_between_sd", (float(np.exp(s1.log_between_sd_loc)), None))):
        x = p[k].values.ravel()
        hyper[k] = {"posterior_q5_50_95": list(map(float, q(x))), "posterior_sd": float(x.std()), "stage1_prior": prior}
    return pd.DataFrame(rows), hyper
