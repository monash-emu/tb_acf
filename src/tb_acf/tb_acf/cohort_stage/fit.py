"""Fitting the cohort stage: priors, the hierarchical numpyro model, chunked NUTS, and summaries.

The model (``hierarchical_model``). Each cohort ``i`` has a standardised effect ``z_i ~ Normal(0, 1)``
that moves both of its extent drifts, each with its own between-cohort SD:

    extent_drift_airway_i     = airway_drift_mean     + airway_drift_between_sd     * z_i     (v_high)
    extent_drift_parenchyma_i = parenchyma_drift_mean + parenchyma_drift_between_sd * z_i     (v_low)

Both SDs are non-negative, so a cohort whose disease advances fast at the airway end also does at
the parenchymal end (the two drifts are perfectly positively correlated across cohorts). Each
cohort's data mostly inform one of its drifts (smear-positive cohorts start near the airway end,
smear-negative ones lower down), so the data cannot tell this from independent drifts; one effect
per cohort halves the number of cohort-level parameters. The ``z_i`` are sampled directly (the
non-centred parameterisation) and the drifts computed from them. ``extent_diffusion``,
``focus_diffusion``, ``airway_pull`` and the overdispersion of deaths are shared by every cohort;
each cohort's background death rate is fixed (``tb_acf.cohort_stage.background_mortality``), and
so are the extrapulmonary row's parameters (no cohort was extrapulmonary).
"""

from __future__ import annotations

import json
import pickle
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.diagnostics import split_gelman_rubin
from numpyro.infer import MCMC, NUTS, init_to_value

from tb_acf.cohort_stage.model import SMEAR_POSITIVE_FOCUS_MIN, CohortLikelihood
from tb_acf.io import save_idata


@dataclass(frozen=True)
class Prior:
    """One sampled site of the cohort-stage model: its prior, units and meaning."""

    make: Callable[[], dist.Distribution]
    text: str
    units: str
    meaning: str


# The priors of the shared (non-cohort) sites, in sampling order. Flat on the natural scale, or on
# the log scale for positive rates of unknown order of magnitude, except extent_diffusion: below about
# 0.01 per year the 6 x 6 grid's own numerical diffusion (about |v| h / 2, with h = 1/6) swamps it,
# the cohorts cannot see it, and a flat prior lets the sampler drift towards zero. Its lognormal
# prior says some waxing and waning of extent is expected, without favouring a value the data
# can see (95% interval about 0.01-0.25; the posterior is much narrower).
PRIORS: dict[str, Prior] = {
    "airway_drift_mean": Prior(lambda: dist.Uniform(-1.0, 2.0), "Uniform(-1, 2)", "per year",
                               "mean across cohorts of extent_drift_airway (v_high), the extent drift at the airway end"),
    "airway_drift_between_sd": Prior(lambda: dist.Uniform(0.0, 2.0), "Uniform(0, 2)", "per year",
                                     "SD of extent_drift_airway between cohorts"),
    "parenchyma_drift_mean": Prior(lambda: dist.Uniform(-6.0, 1.0), "Uniform(-6, 1)", "per year",
                                   "mean across cohorts of extent_drift_parenchyma (v_low), the extent drift at the "
                                   "parenchymal end of the pulmonary axis"),
    "parenchyma_drift_between_sd": Prior(lambda: dist.Uniform(0.0, 3.0), "Uniform(0, 3)", "per year",
                                         "SD of extent_drift_parenchyma between cohorts"),
    "cohort_overdispersion": Prior(lambda: dist.Uniform(0.0, 1.0), "Uniform(0, 1)", "proportion",
                                   "rho: overdispersion of the deaths in a cohort's interval (beta-binomial), the "
                                   "correlation between two people's deaths; 0 is the binomial"),
    "log_extent_diffusion": Prior(lambda: dist.Normal(np.log(0.05), 0.8), "Normal(log 0.05, 0.8)", "log per year",
                                  "log of extent_diffusion (D_x), the waxing and waning of extent; lognormal, median 0.05"),
    "log_focus_diffusion": Prior(lambda: dist.Uniform(np.log(1e-4), np.log(0.1)), "Uniform(log 1e-4, log 0.1)", "log per year",
                                 "log of focus_diffusion (D_y), leakage between focus rows"),
    "airway_pull": Prior(lambda: dist.Uniform(0.0, 1.0), "Uniform(0, 1)", "per year",
                         "c: drift towards the airways at maximal extent (focus drift c * x)"),
}
SHARED_SITES = tuple(PRIORS)
# Deterministic sites: the natural-scale diffusions and each cohort's two drifts
COHORT_DRIFTS = ("airway_drift", "parenchyma_drift")

# Where the chains start: near an earlier fit's posterior (each z_i at 0)
# (results/cohort_stage/nuts_200x200, re-expressed on the pulmonary axis: tb_acf.parameters)
INIT_VALUES = {"airway_drift_mean": 0.71, "airway_drift_between_sd": 0.16, "parenchyma_drift_mean": -1.3,
               "parenchyma_drift_between_sd": 0.2, "cohort_overdispersion": 0.01, "log_extent_diffusion": np.log(0.038),
               "log_focus_diffusion": np.log(0.016), "airway_pull": 0.038}

# NUTS settings: a dense mass matrix over the shared sites (they are correlated) and at most
# 2^8 - 1 = 255 gradient steps per draw
NUTS_SETTINGS = dict(max_tree_depth=8)
EXTRA_FIELDS = ("diverging", "num_steps", "accept_prob")


def prior_table() -> pd.DataFrame:
    """The priors of the shared sites (``PRIORS``) as a table."""
    return pd.DataFrame({k: {"prior": p.text, "units": p.units, "meaning": p.meaning} for k, p in PRIORS.items()}).T


def hierarchical_model(likelihood: CohortLikelihood):
    """The cohort-stage numpyro model (module docstring), with the priors in ``PRIORS``."""
    n = likelihood.data.cohort_ids.size

    def model():
        s = {k: numpyro.sample(k, p.make()) for k, p in PRIORS.items()}
        dx = numpyro.deterministic("extent_diffusion", jnp.exp(s["log_extent_diffusion"]))
        dy = numpyro.deterministic("focus_diffusion", jnp.exp(s["log_focus_diffusion"]))
        with numpyro.plate("cohort", n):
            z = numpyro.sample("cohort_z", dist.Normal(0.0, 1.0))
        v_high = numpyro.deterministic("airway_drift", s["airway_drift_mean"] + s["airway_drift_between_sd"] * z)
        v_low = numpyro.deterministic("parenchyma_drift", s["parenchyma_drift_mean"] + s["parenchyma_drift_between_sd"] * z)
        nh = {"extent_diffusion": dx, "focus_diffusion": dy, "airway_pull": s["airway_pull"]}
        numpyro.factor("cohorts", likelihood.loglik(v_high, v_low, s["cohort_overdispersion"], nh))

    return model


def run_nuts_chunked(likelihood: CohortLikelihood, out: Path, *, warmup: int, samples: int, chunk: int = 50,
                     chains: int = 4, seed: int = 0, extend: bool = False, nuts_settings: dict = NUTS_SETTINGS,
                     log: Callable[[str], None] = print) -> dict:
    """Run NUTS on ``hierarchical_model``, saving as it goes; return the draws (site -> chain x draw x ...).

    Saves ``out/draws.npz`` (every draw so far, with the sampler's ``extra_*`` fields and the
    elapsed ``runtime`` in seconds) and ``out/state.pkl`` (the sampler state) after warm-up and
    after every ``chunk`` draws, so a run can be inspected while it runs, and continued with
    ``extend=True`` (no warm-up; ``samples`` more draws from the saved state). Chains run in
    parallel only if the caller set one CPU device per chain (``numpyro.set_host_device_count``)
    before JAX started.
    """
    out.mkdir(parents=True, exist_ok=True)
    init = {**INIT_VALUES, "cohort_z": jnp.zeros(likelihood.data.cohort_ids.size)}
    kernel = NUTS(hierarchical_model(likelihood), init_strategy=init_to_value(values=init),
                  dense_mass=[SHARED_SITES], **nuts_settings)
    mcmc = MCMC(kernel, num_warmup=max(warmup, 1), num_samples=chunk, num_chains=chains,
                chain_method="parallel", progress_bar=True)
    draws: dict[str, list] = {}
    t0 = time.time()

    def save_state():
        with open(out / "state.pkl", "wb") as f:
            pickle.dump(jax.device_get(mcmc.last_state), f)  # blocks until the computation is done

    if extend:
        with open(out / "state.pkl", "rb") as f:
            mcmc.post_warmup_state = pickle.load(f)
        old = np.load(out / "draws.npz")
        draws = {k: [old[k]] for k in old.files if k != "runtime"}
        t0 -= float(old["runtime"])
    else:
        mcmc.warmup(jax.random.PRNGKey(seed), extra_fields=EXTRA_FIELDS, collect_warmup=False)
        save_state()
        mcmc.post_warmup_state = mcmc.last_state
        log(f"warm-up done after {(time.time() - t0) / 60:.0f} min")

    merged = {k: np.concatenate(v, axis=1) for k, v in draws.items()}
    done = 0
    while done < samples:
        mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=EXTRA_FIELDS)
        for k, v in mcmc.get_samples(group_by_chain=True).items():
            draws.setdefault(k, []).append(np.asarray(v))
        for k, v in mcmc.get_extra_fields(group_by_chain=True).items():
            draws.setdefault(f"extra_{k}", []).append(np.asarray(v))
        mcmc.post_warmup_state = mcmc.last_state
        done += chunk
        merged = {k: np.concatenate(v, axis=1) for k, v in draws.items()}
        save_state()
        np.savez(out / "draws.npz", runtime=time.time() - t0, **merged)
        n_draws = merged["airway_pull"].shape[1]
        rhat = {k: float(split_gelman_rubin(merged[k])) for k in SHARED_SITES} if n_draws >= 4 else {}
        worst = max(rhat, key=rhat.get) if rhat else None
        log(f"[{(time.time() - t0) / 60:.0f} min] {n_draws} draws per chain; divergences "
            f"{int(merged['extra_diverging'].sum())}, steps per draw {merged['extra_num_steps'].mean():.0f}"
            + (f"; max R-hat {rhat[worst]:.2f} ({worst})" if worst else ""))
    return merged


def draws_to_idata(draws: dict) -> az.InferenceData:
    """InferenceData from saved draws (``run_nuts_chunked``): posterior and sample_stats groups."""
    posterior = {k: v for k, v in draws.items() if not k.startswith("extra_") and k != "runtime"}
    stats = {"diverging": draws["extra_diverging"], "n_steps": draws["extra_num_steps"],
             "acceptance_rate": draws["extra_accept_prob"]}
    return az.from_dict({"posterior": posterior, "sample_stats": stats},
                        dims={k: ["cohort"] for k in ("cohort_z", *COHORT_DRIFTS)})


def load_fit(path: Path) -> az.InferenceData:
    """A saved cohort-stage fit (``draws.npz`` in ``path``) as InferenceData."""
    return draws_to_idata(dict(np.load(Path(path) / "draws.npz")))


def flat_posterior(idata) -> dict[str, np.ndarray]:
    """Posterior draws with chains pooled: site -> (draw, ...)."""
    post = idata["posterior"]
    return {k: post[k].values.reshape(-1, *post[k].shape[2:]) for k in post.data_vars}


def new_cohort_drifts(post: dict, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A new cohort's two drifts for each posterior draw (one new z per draw), from ``flat_posterior``."""
    z = np.random.default_rng(seed).standard_normal(post["airway_drift_mean"].size)
    return (post["airway_drift_mean"] + post["airway_drift_between_sd"] * z,
            post["parenchyma_drift_mean"] + post["parenchyma_drift_between_sd"] * z)


def shared_natural_history(post: dict, i) -> dict:
    """The shared natural-history parameters of posterior draw(s) ``i`` (``flat_posterior``)."""
    return {k: post[k][i] for k in ("extent_diffusion", "focus_diffusion", "airway_pull")}


def save_fit(draws: dict, likelihood: CohortLikelihood, out: Path, *, settings: dict, fixed_params: dict,
             root: Path) -> dict:
    """Write summaries of a cohort-stage fit (the draws already in ``out/draws.npz``); return the meta dict.

    Files: ``posterior.nc`` and ``sample_stats.nc`` (NetCDF3, the InferenceData groups),
    ``summary.csv`` (the shared sites and the natural-scale diffusions), ``cohort_fit.csv`` (per
    cohort: its two drifts, background death rate, and RMS difference between its reported and
    modelled cumulative proportion dead at the posterior-mean drifts) and ``meta.json``.
    """
    out.mkdir(parents=True, exist_ok=True)
    idata = draws_to_idata(draws)
    group_attrs = save_idata(idata, out)
    summary = az.summary(idata, var_names=[*SHARED_SITES, "extent_diffusion", "focus_diffusion"])
    summary.to_csv(out / "summary.csv")

    post = flat_posterior(idata)
    data = likelihood.data
    mean = {k: post[k].mean(0) for k in ("airway_drift", "parenchyma_drift", "extent_diffusion", "focus_diffusion", "airway_pull")}
    curves = np.asarray(likelihood.cohort_curves(mean["airway_drift"], mean["parenchyma_drift"],
                                                 {k: mean[k] for k in ("extent_diffusion", "focus_diffusion", "airway_pull")}))
    resid = np.where(data.observed_mask, curves[:, 1:] - np.nan_to_num(data.proportion_dead), 0.0)
    n_obs = data.observed_mask.sum(-1)
    q = lambda k, p: np.quantile(post[k], p, axis=0)
    cohort_fit = pd.DataFrame(
        {"author": data.cohorts.loc[data.cohort_ids, "author"].values, "smear_status": data.smear_status,
         "cohort_size": data.cohorts.loc[data.cohort_ids, "cohort_size"].values, "n_obs": n_obs,
         "airway_drift_mean": mean["airway_drift"], "airway_drift_2.5%": q("airway_drift", 0.025),
         "airway_drift_97.5%": q("airway_drift", 0.975), "parenchyma_drift_mean": mean["parenchyma_drift"],
         "parenchyma_drift_2.5%": q("parenchyma_drift", 0.025), "parenchyma_drift_97.5%": q("parenchyma_drift", 0.975),
         "background_mortality": data.background_mortality, "rms_resid": np.sqrt((resid**2).sum(-1) / n_obs)},
        index=pd.Index(data.cohort_ids, name="cohort_id"),
    )
    cohort_fit.to_csv(out / "cohort_fit.csv")

    rhat_cohort = az.rhat(idata, var_names=list(COHORT_DRIFTS))
    model = likelihood.model
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=root)
    meta = {
        "git_commit": git("rev-parse", "HEAD").stdout.strip(),
        "git_dirty": bool(git("diff", "--quiet", "--", "src").returncode),
        "settings": settings,
        "priors": {k: p.text for k, p in PRIORS.items()},
        "idata_group_attrs": group_attrs,
        "runtime_seconds": float(draws.get("runtime", np.nan)),
        "fixed_params": fixed_params,
        "thresholds": {"SMEAR_POSITIVE_FOCUS_MIN": SMEAR_POSITIVE_FOCUS_MIN},
        "grid": {"focus_rows": list(model.focus.traits), "n_extent": len(model.extent.traits)},
        "n_chains": int(draws["airway_pull"].shape[0]),
        "n_draws_per_chain": int(draws["airway_pull"].shape[1]),
        "n_cohorts": int(data.cohort_ids.size),
        "n_cohorts_by_smear_status": {s: int((data.smear_status == s).sum()) for s in likelihood.statuses},
        "n_observations": int(n_obs.sum()),
        "divergences": int(draws["extra_diverging"].sum()),
        "mean_steps_per_draw": float(draws["extra_num_steps"].mean()),
        "max_steps_per_draw": int(draws["extra_num_steps"].max()),
        "mean_accept_prob": float(draws["extra_accept_prob"].mean()),
        "max_rhat_shared": float(summary["r_hat"].max()),
        "min_ess_bulk_shared": float(summary["ess_bulk"].min()),
        "max_rhat_cohort_drifts": float(max(float(rhat_cohort[k].max()) for k in COHORT_DRIFTS)),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta
