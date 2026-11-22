"""Run Stage 1 (hierarchical cohort fit) from notebooks/01-TBModel.ipynb and save the results.

The notebook's own cells are executed unchanged (imports, fixed parameters, cohort model,
likelihood, run_nuts), so this fits exactly the model the notebook fits. Only MCMC_SETTINGS
is overridden from the command line.

    pixi run python tools/run_stage1.py --warmup 1000 --samples 1000 --chains 4 --out results/stage1/NAME

Writes to the output folder:
    posterior.nc, sample_stats.nc   the InferenceData groups (NetCDF3; one file per group)
    summary.csv         az.summary of the three hyperparameters
    v_high_views.csv    quantiles of the typical-cohort and new-cohort extent_drift_high
    cohort_fit.csv      per cohort: recovered own v_high, residual RMS on the log scale, n obs
    meta.json           git commit, settings, fixed parameters, run time, diagnostics
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01-TBModel.ipynb"
# Cells up to and including the Stage 1 fit, minus the display-only threshold check (cell 7)
STAGE1_CELLS = [1, 3, 5, 9, 11]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = (ROOT / args.out) if not args.out.is_absolute() else args.out
    out.mkdir(parents=True, exist_ok=True)

    import nbformat

    nb = nbformat.read(NOTEBOOK, as_version=4)
    ns = {"display": print}
    os.chdir(NOTEBOOK.parent)  # the notebook reads ../data
    for i in STAGE1_CELLS:
        exec(compile(nb.cells[i].source, f"cell[{i}]", "exec"), ns)

    np, az, jax, jnp = ns["np"], ns["az"], ns["jax"], ns["jnp"]
    import pandas as pd

    ns["MCMC_SETTINGS"].update(
        num_warmup=args.warmup, num_samples=args.samples, num_chains=args.chains
    )
    print("MCMC_SETTINGS:", ns["MCMC_SETTINGS"], flush=True)

    # Cell 12 defines stage1_model and then fits it; define it the same way, fit with our settings
    exec("def stage1_model():\n    p = sample_cohort_hyperparameters()\n    numpyro.factor('cohorts', cohort_loglik(p))\n", ns)
    assert "def stage1_model():" in nb.cells[12].source

    t0 = time.time()
    stage1 = ns["run_nuts"](ns["stage1_model"], seed=args.seed)
    runtime = time.time() - t0
    # No netCDF4/h5netcdf in the environment, so write each group as NetCDF3 via scipy.
    # NetCDF3 can't hold bool arrays or string attributes: bools become int8, and the arviz
    # attributes (creation time, library versions) go into meta.json instead.
    # Reload with: xr.open_dataset(out / "posterior.nc"), etc.
    group_attrs = {}
    for group in stage1.children:
        ds = stage1[group].to_dataset()
        group_attrs[group] = {k: str(v) for k, v in ds.attrs.items()}
        ds = ds.assign({k: v.astype("int8") for k, v in ds.data_vars.items() if v.dtype == bool})
        ds.attrs = {}
        for v in ds.variables.values():
            v.attrs = {}
        ds.to_netcdf(out / f"{group}.nc", engine="scipy")

    summary = az.summary(stage1)
    summary.to_csv(out / "summary.csv")
    print(summary.to_string(), flush=True)

    post = stage1["posterior"]
    v_mean = post["v_high_mean"].values.ravel()
    between_sd = post["v_high_between_sd"].values.ravel()
    cohort_sd = post["cohort_sd"].values.ravel()
    rng = np.random.default_rng(0)
    new_v = v_mean + between_sd * rng.standard_normal(v_mean.size)
    q = [0.025, 0.25, 0.5, 0.75, 0.975]
    views = pd.DataFrame(
        {"typical cohort (v_high_mean)": np.quantile(v_mean, q), "random new cohort": np.quantile(new_v, q)},
        index=[f"{100 * x:g}%" for x in q],
    ).T
    views["mean"] = [v_mean.mean(), new_v.mean()]
    views["sd"] = [v_mean.std(), new_v.std()]
    views.to_csv(out / "v_high_views.csv")
    print(views.round(3).to_string(), flush=True)

    # Goodness of fit. Model curves on the v_high grid don't depend on the hyperparameters,
    # so compute them once and do the rest in numpy.
    log_curves = np.asarray(ns["grid_log_curves"]())  # candidate x year
    grid = np.asarray(ns["v_high_grid"])
    log_obs, mask = ns["log_observed"], ns["observed_mask"]
    resid = log_curves[:, None, :] - log_obs[None]  # candidate x cohort x year
    sq = np.where(mask[None], resid**2, 0.0).sum(-1)  # candidate x cohort
    n_obs = mask.sum(-1)

    def grid_ll(sd):
        return -0.5 * sq / sd**2 - n_obs * (np.log(sd) + 0.5 * np.log(2 * np.pi))

    def log_w(m, s):
        d = -0.5 * ((grid - m) / s) ** 2
        return d - np.logaddexp.reduce(d)

    from scipy.special import logsumexp, softmax

    total_ll = np.empty(v_mean.size)
    w_cohort = np.zeros((grid.size, log_obs.shape[0]))
    for k in range(v_mean.size):
        ll = grid_ll(cohort_sd[k]) + log_w(v_mean[k], between_sd[k])[:, None]
        total_ll[k] = logsumexp(ll, axis=0).sum()
        w_cohort += softmax(ll, axis=0)
    w_cohort /= v_mean.size  # posterior over each cohort's own v_high, averaged over draws

    cum_w = w_cohort.cumsum(0)
    own_q = lambda p: grid[(cum_w < p).sum(0).clip(max=grid.size - 1)]
    own_mean = grid @ w_cohort
    rms = np.sqrt((w_cohort * sq).sum(0) / n_obs)  # posterior-expected RMS log residual
    cohorts, ids = ns["cohorts"], ns["cohort_ids"]
    cohort_fit = pd.DataFrame(
        {
            "author": cohorts.loc[ids, "author"].values,
            "cohort_size": cohorts.loc[ids, "cohort_size"].values,
            "n_obs": n_obs,
            "own_v_high_mean": own_mean,
            "own_v_high_2.5%": own_q(0.025),
            "own_v_high_97.5%": own_q(0.975),
            "rms_log_resid": rms,
        },
        index=pd.Index(ids, name="cohort_id"),
    )
    cohort_fit.to_csv(out / "cohort_fit.csv")

    extra = stage1["sample_stats"]
    meta = {
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
        "git_dirty_notebook": bool(subprocess.run(["git", "diff", "--quiet", "--", str(NOTEBOOK)], cwd=ROOT).returncode),
        "mcmc_settings": ns["MCMC_SETTINGS"],
        "seed": args.seed,
        "idata_group_attrs": group_attrs,
        "runtime_seconds": runtime,
        "fixed_params": ns["fixed_params"],
        "thresholds": {"PULMONARY_FROM": ns["PULMONARY_FROM"], "OPEN_FROM": ns["OPEN_FROM"]},
        "grid": {"n_focus": ns["n_focus"], "n_extent": ns["n_extent"], "v_high_grid": [float(grid[0]), float(grid[-1]), int(grid.size)]},
        "n_cohorts": int(len(ids)),
        "n_observations": int(n_obs.sum()),
        "divergences": int(extra["diverging"].values.sum()),
        "max_rhat": float(summary["r_hat"].max()),
        "min_ess_bulk": float(summary["ess_bulk"].min()),
        "min_ess_tail": float(summary["ess_tail"].min()),
        "tree_depth_max": int(extra["tree_depth"].values.max()) if "tree_depth" in extra else None,
        "mean_accept_prob": float(extra["acceptance_rate"].values.mean()) if "acceptance_rate" in extra else None,
        "loglik_posterior": {
            "mean": float(total_ll.mean()),
            "max": float(total_ll.max()),
            "q2.5": float(np.quantile(total_ll, 0.025)),
            "q97.5": float(np.quantile(total_ll, 0.975)),
        },
        "stage2_priors": {
            "typical": [float(v_mean.mean()), float(v_mean.std())],
            "new": [float(v_mean.mean()), float(np.sqrt(v_mean.var() + (between_sd**2).mean()))],
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: meta[k] for k in ("runtime_seconds", "divergences", "max_rhat", "min_ess_bulk", "min_ess_tail", "loglik_posterior", "stage2_priors")}, indent=2))


if __name__ == "__main__":
    main()
