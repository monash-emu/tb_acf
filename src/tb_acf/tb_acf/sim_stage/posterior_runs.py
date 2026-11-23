"""Model runs from posterior draws, summarised as quantiles over time."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import pandas as pd

from tb_acf.io import log
from tb_acf.sim_stage.settings import simulate


OUTPUTS_TO_RUN = ("prevalence_per_100k", "tb_mortality_per_100k", "far_advanced_share")


QUANTILES = (0.025, 0.25, 0.5, 0.75, 0.975)


def equilibrium_runs(setting, draws: dict) -> pd.DataFrame:
    """summer4's ``posterior_runs`` would start from the seed, so for an equilibrium start: vmap
    :func:`simulate` over the draws and take the same quantiles (same CSV layout)."""
    def one(c, v):
        res = simulate(setting.population_model, {"contact_rate": c, "extent_drift_airway": v}, setting.run_kwargs, "equilibrium", check=False)
        return {o: res[o].values for o in OUTPUTS_TO_RUN}
    vals = jax.jit(jax.vmap(one))(np.asarray(draws["contact_rate"]), np.asarray(draws["extent_drift_airway"]))
    times = np.asarray(simulate(setting.population_model, setting.design.truth, setting.run_kwargs, "equilibrium")[OUTPUTS_TO_RUN[0]].times.values)
    cols = {}
    for o in OUTPUTS_TO_RUN:
        x = np.asarray(vals[o]).reshape(len(draws["contact_rate"]), -1)
        for q in QUANTILES:
            cols[f"{o}|{q}"] = np.quantile(x, q, axis=0)
    return pd.DataFrame({"time": times, **cols})


def posterior_runs(p, models, out: Path, n_runs: int, settings=None) -> None:
    """Prevalence, mortality and far-advanced share per setting, from n_runs thinned draws."""
    rows = []
    idx = np.linspace(0, p.sizes["chain"] * p.sizes["draw"] - 1, n_runs).astype(int)
    for n, bayesian_model in models.items():
        draws = {"contact_rate": p[f"contact_rate_{n}"].values.ravel()[idx],
                 "extent_drift_airway": p[f"extent_drift_airway_{n}"].values.ravel()[idx]}
        if settings is not None and settings[n].start == "equilibrium":
            f = equilibrium_runs(settings[n], draws)
            f.insert(0, "scenario", "baseline")
            f.insert(0, "setting", n)
            rows.append(f)
            continue
        pr = bayesian_model.posterior_runs(draws, n=None)
        for scenario, frame in pr.quantiles().items():
            keep = [c for c in frame.columns if c[0] in OUTPUTS_TO_RUN]
            f = frame[keep].copy()
            f.columns = [f"{a}|{b}" for a, b in f.columns]
            f = f.reset_index().rename(columns={f.index.name or "index": "time"})
            f.insert(0, "scenario", scenario)
            f.insert(0, "setting", n)
            rows.append(f)
    if rows:
        pd.concat(rows).to_csv(out / "posterior_runs_quantiles.csv", index=False)
    log(f"posterior runs: {n_runs} draws per setting -> {out / 'posterior_runs_quantiles.csv'}")
