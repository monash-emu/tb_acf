"""Model runs from posterior draws, summarised as quantiles over time."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tb_acf.io import log


OUTPUTS_TO_RUN = ("prevalence_per_100k", "tb_mortality_per_100k", "far_advanced_share")


QUANTILES = (0.025, 0.25, 0.5, 0.75, 0.975)


def setting_draws(p, n: str, n_runs: int) -> dict:
    """``n_runs`` draws of setting ``n``'s two parameters, evenly thinned from the joint posterior ``p``."""
    idx = np.linspace(0, p.sizes["chain"] * p.sizes["draw"] - 1, n_runs).astype(int)
    return {"contact_rate": p[f"contact_rate_{n}"].values.ravel()[idx],
            "extent_drift_airway": p[f"extent_drift_airway_{n}"].values.ravel()[idx]}


def run_quantiles(bayesian_model, draws: dict) -> pd.DataFrame:
    """Runs of one setting's model at ``draws``, as quantiles over time: a ``scenario`` and a
    ``time`` column, then ``<output>|<quantile>`` for each of ``OUTPUTS_TO_RUN``."""
    frames = []
    for scenario, frame in bayesian_model.posterior_runs(draws, n=None).quantiles(QUANTILES).items():
        f = frame[[c for c in frame.columns if c[0] in OUTPUTS_TO_RUN]].copy()
        f.columns = [f"{a}|{b}" for a, b in f.columns]
        f = f.reset_index().rename(columns={f.index.name or "index": "time"})
        f.insert(0, "scenario", scenario)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def posterior_runs(p, models, out: Path, n_runs: int) -> None:
    """Prevalence, mortality and far-advanced share per setting, from n_runs thinned draws."""
    rows = []
    for n, bayesian_model in models.items():
        f = run_quantiles(bayesian_model, setting_draws(p, n, n_runs))
        f.insert(0, "setting", n)
        rows.append(f)
    if rows:
        pd.concat(rows).to_csv(out / "posterior_runs_quantiles.csv", index=False)
    log(f"posterior runs: {n_runs} draws per setting -> {out / 'posterior_runs_quantiles.csv'}")
