"""Fitting the progression stage: sources, priors, the numpyro model and NUTS.

The model (``progression_model``) samples the progression parameters of
``docs/progression-from-infection-structure.md`` section 10, as the likelihood takes them
(``tb_acf.progression_stage.likelihood``):

- $\\pi$ (``progression_rate``, per year) and $\\kappa$ (``containment_rate``, per year), one value
  per age group (0-4, 5-14, 15+), each sampled on the log scale;
- $h$ (``late_reactivation_rate``, per year), shared by every age, sampled on the log scale;
- $\\omega$ (``reactivation_share``, proportion), shared, unless fixed (``fixed_omega``): the
  positions on progression are fits at fixed values of $\\omega$ (``docs/progression-stage.md``
  section 7).

The landscape is fixed at the cohort stage's posterior means (``tb_acf.progression_stage.model``).
Priors are flat: on the log scale for the rates (positive, order of magnitude unknown), on
$[0, 1]$ for $\\omega$. Each source is one likelihood, summed (``SOURCES``); Trauer and Sloot are
the core (``CORE_SOURCES``).
"""

from __future__ import annotations

from typing import Callable

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value

from tb_acf.cohort_stage.fit import Prior
from tb_acf.progression_stage.likelihood import (
    AGE_GROUPS,
    Intervals,
    ProgressionLikelihood,
    reichler_intervals,
    sloot_intervals,
    trauer_intervals,
)

# Each source's intervals, by name; the core sources are fitted first
SOURCES: dict[str, Callable[[], list[Intervals]]] = {
    "trauer2016": trauer_intervals,
    "sloot2014": sloot_intervals,
    "reichler2018": reichler_intervals,
}
CORE_SOURCES = ("trauer2016", "sloot2014")

# Flat priors on the log scale (bounds in per year), and on [0, 1] for omega
LOG_RATE_BOUNDS = {
    "progression_rate": (1e-3, 1e2),
    "containment_rate": (1e-2, 1e2),
    "late_reactivation_rate": (1e-5, 1e-1),
}
PRIORS: dict[str, Prior] = {
    "log_progression_rate": Prior(
        lambda: dist.Uniform(*np.log(LOG_RATE_BOUNDS["progression_rate"])), "Uniform(log 1e-3, log 1e2), by age",
        "log per year", "log of pi: progression of incipient infection to active TB (minimal extent), by age group"),
    "log_containment_rate": Prior(
        lambda: dist.Uniform(*np.log(LOG_RATE_BOUNDS["containment_rate"])), "Uniform(log 1e-2, log 1e2), by age",
        "log per year", "log of kappa: containment of incipient infection, by age group"),
    "log_late_reactivation_rate": Prior(
        lambda: dist.Uniform(*np.log(LOG_RATE_BOUNDS["late_reactivation_rate"])), "Uniform(log 1e-5, log 1e-1)",
        "log per year", "log of h: rate at which contained infection reaches active TB, shared by every age"),
    "reactivation_share": Prior(
        lambda: dist.Uniform(0.0, 1.0), "Uniform(0, 1)", "proportion",
        "omega: share of contained infections that eventually reactivate rather than clear, shared"),
}
BY_AGE = ("log_progression_rate", "log_containment_rate")

# Where the chains start: near the higher of two maxima of the likelihood of Trauer and Sloot found
# on the 4 x 4 grid (2026-12-19, log-likelihood -511.2). The other (-513.8) has slow adult
# progression (pi 0.13, kappa 2.4) and a late hazard that barely decays (h 0.002, any omega).
INIT_VALUES = {
    "log_progression_rate": np.log([3.3, 1.8, 0.33]),
    "log_containment_rate": np.log([4.6, 7.1, 8.8]),
    "log_late_reactivation_rate": np.log(0.015),
    "reactivation_share": 0.025,
}


def prior_table():
    """The priors (``PRIORS``) as a table."""
    import pandas as pd

    return pd.DataFrame({k: {"prior": p.text, "units": p.units, "meaning": p.meaning} for k, p in PRIORS.items()}).T


def build_likelihood(model, sources=CORE_SOURCES) -> ProgressionLikelihood:
    """The likelihood of the named sources (``SOURCES``) under the progression cohort model."""
    intervals = [iv for name in sources for iv in SOURCES[name]()]
    return ProgressionLikelihood(model, intervals)


def theta_from_sites(sites: dict) -> dict:
    """The likelihood's parameters (``progression_rate[<age>]`` and so on) from sampled sites."""
    pi = jnp.exp(sites["log_progression_rate"])
    kappa = jnp.exp(sites["log_containment_rate"])
    theta = {f"progression_rate[{g}]": pi[i] for i, g in enumerate(AGE_GROUPS)}
    theta.update({f"containment_rate[{g}]": kappa[i] for i, g in enumerate(AGE_GROUPS)})
    theta["late_reactivation_rate"] = jnp.exp(sites["log_late_reactivation_rate"])
    theta["reactivation_share"] = sites["reactivation_share"]
    return theta


def progression_model(likelihood: ProgressionLikelihood, fixed_omega: float | None = None):
    """The progression stage numpyro model (module docstring); ``fixed_omega`` fixes $\\omega$."""

    def model():
        sites = {}
        for name, prior in PRIORS.items():
            if name == "reactivation_share" and fixed_omega is not None:
                sites[name] = jnp.asarray(fixed_omega)
            elif name in BY_AGE:
                with numpyro.plate("age_group", len(AGE_GROUPS)):
                    sites[name] = numpyro.sample(name, prior.make())
            else:
                sites[name] = numpyro.sample(name, prior.make())
        theta = theta_from_sites(sites)
        numpyro.deterministic("progression_rate", jnp.exp(sites["log_progression_rate"]))
        numpyro.deterministic("containment_rate", jnp.exp(sites["log_containment_rate"]))
        numpyro.deterministic("late_reactivation_rate", theta["late_reactivation_rate"])
        for source, ll in likelihood.loglik_by_source(theta).items():
            numpyro.factor(source, ll)

    return model


def run_nuts(likelihood: ProgressionLikelihood, *, warmup: int, samples: int, chains: int = 4, seed: int = 0,
             fixed_omega: float | None = None) -> az.InferenceData:
    """NUTS on ``progression_model`` with a dense mass matrix; the draws as InferenceData (dimension
    ``age_group`` for the by-age sites). Chains run in sequence unless the caller set one CPU
    device per chain (``numpyro.set_host_device_count``) before JAX started."""
    init = dict(INIT_VALUES)
    if fixed_omega is not None:
        init.pop("reactivation_share")
    kernel = NUTS(progression_model(likelihood, fixed_omega), dense_mass=True, init_strategy=init_to_value(values=init))
    method = "parallel" if jax.local_device_count() >= chains else "sequential"
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=samples, num_chains=chains, chain_method=method,
                progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging",))
    age_sites = (*BY_AGE, "progression_rate", "containment_rate")
    return az.from_numpyro(mcmc, coords={"age_group": list(AGE_GROUPS)},
                           dims={k: ["age_group"] for k in age_sites})


def posterior_thetas(idata: az.InferenceData, fixed_omega: float | None = None) -> list[dict]:
    """The likelihood's parameters for every posterior draw (chains pooled)."""
    post = idata["posterior"]
    flat = {k: post[k].values.reshape(-1, *post[k].shape[2:]) for k in post.data_vars}
    n = flat["log_late_reactivation_rate"].shape[0]
    omega = flat["reactivation_share"] if fixed_omega is None else np.full(n, fixed_omega)
    return [theta_from_sites({**{k: flat[k][i] for k in flat}, "reactivation_share": omega[i]}) for i in range(n)]
