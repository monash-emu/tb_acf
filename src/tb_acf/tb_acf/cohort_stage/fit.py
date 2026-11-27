"""Fitting the cohort stage: priors, the numpyro models, NUTS, and summaries of the fit."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import arviz as az
import jax
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS

from tb_acf.cohort_stage.model import SMEAR_POSITIVE_FOCUS_MIN, PULMONARY_FOCUS_MIN, CohortLikelihood
from tb_acf.io import save_idata

# MCMC settings for the cohort stage (short, for development; tools/run_cohort_stage.py sets longer runs)
MCMC_SETTINGS = dict(num_warmup=100, num_samples=100, num_chains=4, chain_method="parallel")


def sample_cohort_hyperparameters() -> dict:
    """Priors for the three parameters MCMC samples in the cohort likelihood.

    - ``airway_drift_mean`` ~ Uniform(-0.6, 1.0) per year: the mean across cohorts of
      ``extent_drift_airway``, the drift towards far-advanced disease at the airway end.
    - ``airway_drift_between_sd`` ~ HalfNormal(0.5) per year: the SD of that drift between cohorts.
    - ``cohort_obs_log_sd`` ~ Uniform(0.01, 1.0): the observation error, the SD of a cohort's
      log cumulative proportion dead about its own model curve.

    Each cohort's own drift is not sampled: the likelihood integrates it out on a grid.
    """
    return {
        "airway_drift_mean": numpyro.sample("airway_drift_mean", dist.Uniform(-0.6, 1.0)),
        "airway_drift_between_sd": numpyro.sample("airway_drift_between_sd", dist.HalfNormal(0.5)),
        "cohort_obs_log_sd": numpyro.sample("cohort_obs_log_sd", dist.Uniform(0.01, 1.0)),
    }


def hierarchical_model(likelihood: CohortLikelihood):
    """The cohort-stage numpyro model: the hyperparameter priors and the hierarchical likelihood."""

    def model():
        p = sample_cohort_hyperparameters()
        numpyro.factor("cohorts", likelihood.loglik(p))

    return model


def pooled_model(likelihood: CohortLikelihood):
    """Complete pooling: one extent_drift_airway for every cohort (for comparison only)."""

    def model():
        airway_drift = numpyro.sample("extent_drift_airway", dist.Uniform(-0.6, 1.0))
        cohort_obs_log_sd = numpyro.sample("cohort_obs_log_sd", dist.Uniform(0.01, 1.0))
        numpyro.factor("cohorts", likelihood.pooled_loglik(airway_drift, cohort_obs_log_sd))

    return model


def run_nuts(model, seed: int, mcmc_settings: dict = MCMC_SETTINGS, **nuts_kwargs):
    """Run NUTS and return arviz InferenceData.

    ``chain_method="parallel"`` runs the chains in parallel only if the caller set one CPU
    device per chain (``numpyro.set_host_device_count``) before JAX started.
    """
    mcmc = MCMC(NUTS(model, **nuts_kwargs), **mcmc_settings)
    mcmc.run(jax.random.PRNGKey(seed))
    print("divergences:", int(mcmc.get_extra_fields()["diverging"].sum()))
    return az.from_numpyro(mcmc)


def own_airway_drift_draws(likelihood: CohortLikelihood, idata, cohort_id, n: int = 400, seed: int = 0) -> np.ndarray:
    """Draws of one cohort's own airway_drift, recovered from hyperparameter draws on the grid."""
    post = idata["posterior"]
    draw = np.linspace(0, post.sizes["chain"] * post.sizes["draw"] - 1, n).astype(int)
    hyper = [post[k].values.ravel()[draw] for k in ("airway_drift_mean", "airway_drift_between_sd", "cohort_obs_log_sd")]
    col = list(likelihood.data.cohort_ids).index(cohort_id)
    w = np.asarray(jax.vmap(jax.jit(likelihood.cohort_posterior_weights))(*hyper))[:, :, col]
    rng = np.random.default_rng(seed)
    grid = np.asarray(likelihood.airway_drift_grid)
    idx = np.array([rng.choice(len(grid), p=wi / wi.sum()) for wi in w])
    return grid[idx]


def new_cohort_airway_drift(idata, seed: int = 0) -> np.ndarray:
    """A new cohort's airway_drift for each posterior draw: airway_drift_mean + airway_drift_between_sd * z."""
    post = idata["posterior"]
    airway_drift_mean = post["airway_drift_mean"].values.ravel()
    between_sd = post["airway_drift_between_sd"].values.ravel()
    rng = np.random.default_rng(seed)
    return airway_drift_mean + between_sd * rng.standard_normal(airway_drift_mean.size)


def save_fit(idata, likelihood: CohortLikelihood, out: Path, *, mcmc_settings: dict, seed: int,
             runtime: float, fixed_params: dict, root: Path) -> dict:
    """Write the cohort-stage fit and its summaries to ``out``; return the meta dict.

    Files: ``posterior.nc``, ``sample_stats.nc``, ``observed_data.nc`` (NetCDF3, one per
    group), ``summary.csv`` (the hyperparameters), ``airway_drift_views.csv`` (quantiles of the
    typical-cohort and new-cohort extent_drift_airway), ``cohort_fit.csv`` (per cohort: its
    own airway_drift and residual RMS on the log scale) and ``meta.json``.
    """
    out.mkdir(parents=True, exist_ok=True)
    group_attrs = save_idata(idata, out)

    summary = az.summary(idata)
    summary.to_csv(out / "summary.csv")
    print(summary.to_string(), flush=True)

    post = idata["posterior"]
    airway_drift_mean = post["airway_drift_mean"].values.ravel()
    between_sd = post["airway_drift_between_sd"].values.ravel()
    cohort_obs_log_sd = post["cohort_obs_log_sd"].values.ravel()
    new_v = new_cohort_airway_drift(idata, seed=0)
    q = [0.025, 0.25, 0.5, 0.75, 0.975]
    views = pd.DataFrame(
        {"typical cohort (airway_drift_mean)": np.quantile(airway_drift_mean, q), "random new cohort": np.quantile(new_v, q)},
        index=[f"{100 * x:g}%" for x in q],
    ).T
    views["mean"] = [airway_drift_mean.mean(), new_v.mean()]
    views["sd"] = [airway_drift_mean.std(), new_v.std()]
    views.to_csv(out / "airway_drift_views.csv")
    print(views.round(3).to_string(), flush=True)

    # Goodness of fit. Model curves on the airway_drift grid don't depend on the hyperparameters,
    # so compute them once and do the rest in numpy.
    from scipy.special import logsumexp, softmax

    log_curves = np.asarray(likelihood.grid_log_curves())  # candidate x cohort x year
    grid = np.asarray(likelihood.airway_drift_grid)
    log_obs, mask = likelihood.data.log_observed, likelihood.data.observed_mask
    resid = log_curves - log_obs[None]  # candidate x cohort x year
    sq = np.where(mask[None], resid**2, 0.0).sum(-1)  # candidate x cohort
    n_obs = mask.sum(-1)

    def grid_ll(sd):
        return -0.5 * sq / sd**2 - n_obs * (np.log(sd) + 0.5 * np.log(2 * np.pi))

    def log_w(m, s):
        d = -0.5 * ((grid - m) / s) ** 2
        return d - np.logaddexp.reduce(d)

    total_ll = np.empty(airway_drift_mean.size)
    w_cohort = np.zeros((grid.size, log_obs.shape[0]))
    for k in range(airway_drift_mean.size):
        ll = grid_ll(cohort_obs_log_sd[k]) + log_w(airway_drift_mean[k], between_sd[k])[:, None]
        total_ll[k] = logsumexp(ll, axis=0).sum()
        w_cohort += softmax(ll, axis=0)
    w_cohort /= airway_drift_mean.size  # posterior over each cohort's own airway_drift, averaged over draws

    cum_w = w_cohort.cumsum(0)
    own_q = lambda p: grid[(cum_w < p).sum(0).clip(max=grid.size - 1)]
    own_mean = grid @ w_cohort
    rms = np.sqrt((w_cohort * sq).sum(0) / n_obs)  # posterior-expected RMS log residual
    cohorts, ids = likelihood.data.cohorts, likelihood.data.cohort_ids
    cohort_fit = pd.DataFrame(
        {
            "author": cohorts.loc[ids, "author"].values,
            "smear_status": likelihood.data.smear_status,
            "cohort_size": cohorts.loc[ids, "cohort_size"].values,
            "n_obs": n_obs,
            "own_airway_drift_mean": own_mean,
            "own_airway_drift_2.5%": own_q(0.025),
            "own_airway_drift_97.5%": own_q(0.975),
            "rms_log_resid": rms,
        },
        index=pd.Index(ids, name="cohort_id"),
    )
    cohort_fit.to_csv(out / "cohort_fit.csv")

    extra = idata["sample_stats"]
    model = likelihood.model
    meta = {
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=root).stdout.strip(),
        "git_dirty": bool(subprocess.run(["git", "diff", "--quiet", "--", "src"], cwd=root).returncode),
        "mcmc_settings": mcmc_settings,
        "seed": seed,
        "idata_group_attrs": group_attrs,
        "runtime_seconds": runtime,
        "fixed_params": fixed_params,
        "thresholds": {"PULMONARY_FOCUS_MIN": PULMONARY_FOCUS_MIN, "SMEAR_POSITIVE_FOCUS_MIN": SMEAR_POSITIVE_FOCUS_MIN},
        "grid": {"n_focus": len(model.focus.traits), "n_extent": len(model.extent.traits),
                 "airway_drift_grid": [float(grid[0]), float(grid[-1]), int(grid.size)]},
        "n_cohorts": int(len(ids)),
        "n_cohorts_by_smear_status": {s: int((likelihood.data.smear_status == s).sum()) for s in likelihood.statuses},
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
        "sim_stage_priors": {
            "typical": [float(airway_drift_mean.mean()), float(airway_drift_mean.std())],
            "new": [float(airway_drift_mean.mean()), float(np.sqrt(airway_drift_mean.var() + (between_sd**2).mean()))],
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta
