"""Fitting the landscape stage: priors, the hierarchical numpyro model, chunked NUTS, and summaries.

The model (``hierarchical_model``). The extent course at the middles of the O and C halves of the pulmonary
focus axis (``y = 0.75`` and ``0.25``) is estimated as a diffusion, ``D_O`` or ``D_C``, and a Peclet number, drift over
diffusion: ``Pe_O`` or ``Pe_C``. Pe sets how disease ends (healing or death) and, given Pe, the diffusion sets how
fast; the deaths mainly inform Pe, so the flat priors are on it (docs/landscape-stage.md section 8). Each cohort
``i`` has a standardised effect ``z_i ~ Normal(0, 1)`` that moves the Pe of its own half, the other
staying at its mean:

    O cohort:  Pe_O_i = extent_peclet_open_mean   + extent_peclet_sd * z_i,  Pe_C_i = extent_peclet_closed_mean
    C cohort:  Pe_C_i = extent_peclet_closed_mean + extent_peclet_sd * z_i,  Pe_O_i = extent_peclet_open_mean

The drifts at the middles are ``Pe_O_i D_O`` and ``Pe_C_i D_C`` (``MID_DRIFTS``: their means and SDs, for the shared
diffusions). The straight line through the two gives the cohort's drifts at the ends of the axis, v_O and v_C
(``end_drifts``), which the landscape uses. The SD is the same for O and C cohorts: with one each, the C
cohorts' SD could grow until the mean Pe_C no longer described them (docs/landscape-stage.md section 5). (Earlier versions estimated the drifts at the ends:
on a 2 x 2 grid, whose rows are at 0.25 and 0.75, those are extrapolations, and their means were
correlated at -0.999. One moved both drifts by the same ``z_i``: the two SDs could then stand in for
each other, with divergences and poor mixing; docs/landscape-stage.md section 5.) The ``z_i`` are sampled
directly (the non-centred parameterisation) and the drifts computed from them. ``extent_diffusion_open``
(D_O) and ``extent_diffusion_closed`` (D_C), the extent diffusions at the same two middles, ``focus_diffusion``, ``focus_drift`` and the overdispersion of deaths are shared by every cohort;
the O shares of the studies that report both O and C cohorts anchor the focus axis
(``CohortLikelihood.open_share_loglik``, at the typical cohort, with its own overdispersion);
each cohort's background death rate is fixed (``tb_landscape.landscape_stage.background_mortality``), and
so are the extrapulmonary row's parameters (no cohort was extrapulmonary). If the likelihood has a
conversion study (``tb_landscape.landscape_stage.conversion``), it is one more C cohort, with its own effect
``z_conversion``, observed through conversion instead of deaths. Likewise a reversion study is one more O cohort, with
its own effect ``z_reversion``, observed through who is dead, positive and negative at its second examination.

There are two main analyses (docs/landscape-stage.md): the rate of diagnosis before the cohorts were
diagnosed (``diagnosis_rate``, which depletes the undiagnosed population and so moves where the
cohorts start) fixed at 0, and estimated (``DIAGNOSIS_RATE_PRIOR``, shared by every cohort;
``hierarchical_model(..., estimate_diagnosis_rate=True)``).
"""

from __future__ import annotations

import json
import pickle
import subprocess
import time
from dataclasses import asdict, dataclass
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
from numpyro.distributions import biject_to
from numpyro.infer import MCMC, NUTS, init_to_value

from tb_landscape.active_course import DIAGNOSIS_RATE
from tb_landscape.landscape_stage.model import OPEN_FOCUS_MIN, CohortLikelihood, end_drifts
from tb_landscape.io import save_idata


@dataclass(frozen=True)
class Prior:
    """One sampled site of the landscape stage model: its prior, units and meaning."""

    make: Callable[[], dist.Distribution]
    text: str
    units: str
    meaning: str


# The priors of the shared (non-cohort) sites, in sampling order. Flat on the natural scale, or on
# the log scale for positive rates of unknown order of magnitude, except the two extent diffusions: below about
# 0.01 per year the 6 x 6 grid's own numerical diffusion (about |v| h / 2, with h = 1/6) swamps it,
# the cohorts cannot see it, and a flat prior lets the sampler drift towards zero. Its lognormal
# prior says some waxing and waning of extent is expected, without favouring a value the data
# can see (95% interval about 0.01-0.25). D_O and D_C have the same prior, independently, so neither is
# assumed the larger. The means and SDs are of Pe, not the drift: a flat prior on a drift, or its SD, favours
# large diffusions, because the range of drifts at a given Pe grows with the diffusion (docs/landscape-stage.md section 8).
PRIORS: dict[str, Prior] = {
    "extent_peclet_open_mean": Prior(lambda: dist.Uniform(-20.0, 20.0), "Uniform(-20, 20)", "none",
                                     "mean across cohorts of Pe_O: extent drift over extent diffusion at the middle of "
                                     "the O half of the pulmonary focus axis (y = 0.75)"),
    "extent_peclet_closed_mean": Prior(lambda: dist.Uniform(-40.0, 20.0), "Uniform(-40, 20)", "none",
                                       "mean across cohorts of Pe_C: extent drift over extent diffusion at the middle of "
                                       "the C half of the pulmonary focus axis (y = 0.25)"),
    "extent_peclet_sd": Prior(lambda: dist.Uniform(0.0, 20.0), "Uniform(0, 20)", "none",
                              "SD between cohorts of the Pe of their own half: Pe_O between O cohorts, Pe_C between C cohorts"),
    "overdispersion": Prior(lambda: dist.Uniform(0.0, 1.0), "Uniform(0, 1)", "proportion",
                                   "rho: overdispersion of the deaths in a cohort's interval (beta-binomial), the "
                                   "correlation between two people's deaths; 0 is the binomial"),
    "open_share_overdispersion": Prior(lambda: dist.Uniform(0.0, 1.0), "Uniform(0, 1)", "proportion",
                                       "rho_S: overdispersion of the O share of pulmonary patients between the "
                                       "studies that report both O and C cohorts (beta-binomial); 0 is the binomial"),
    "log_extent_diffusion_open": Prior(lambda: dist.Normal(np.log(0.05), 0.8), "Normal(log 0.05, 0.8)", "log per year",
                                  "log of extent_diffusion_open (D_O), the waxing and waning of extent at the middle of "
                                  "the O half of the pulmonary focus axis (y = 0.75); lognormal, median 0.05"),
    "log_extent_diffusion_closed": Prior(lambda: dist.Normal(np.log(0.05), 0.8), "Normal(log 0.05, 0.8)", "log per year",
                                  "log of extent_diffusion_closed (D_C), the waxing and waning of extent at the middle of "
                                  "the C half of the pulmonary focus axis (y = 0.25); lognormal, median 0.05"),
    "log_focus_diffusion": Prior(lambda: dist.Uniform(np.log(1e-4), np.log(0.1)), "Uniform(log 1e-4, log 0.1)", "log per year",
                                 "log of focus_diffusion (D_y), leakage between focus rows"),
    "focus_drift": Prior(lambda: dist.Uniform(-5.0, 5.0), "Uniform(-5, 5)", "per year",
                         "v_F: focus drift towards the O end at maximal extent (focus drift v_F * x); negative: towards "
                         "the C end"),
}
# The prior of diagnosis_rate (r) in the analysis that estimates it: flat, from no depletion to a mean
# time to diagnosis of half a year at full extent
DIAGNOSIS_RATE_PRIOR = Prior(lambda: dist.Uniform(0.0, 2.0), "Uniform(0, 2)", "per year",
                             "r: rate of diagnosis at full extent before the cohorts were diagnosed (hazard r * x), "
                             "which depletes the undiagnosed population; shared by every cohort")
SHARED_SITES = tuple(PRIORS)


def shared_sites(estimate_diagnosis_rate: bool = False) -> tuple[str, ...]:
    """The sampled shared (non-cohort) sites: ``SHARED_SITES``, and ``diagnosis_rate`` if estimated."""
    return SHARED_SITES + ((DIAGNOSIS_RATE,) if estimate_diagnosis_rate else ())


# Deterministic sites: the natural-scale diffusions (EXTENT_DIFFUSIONS and focus_diffusion); the typical cohort's drifts at the ends of the
# axis (TYPICAL_DRIFTS); and each cohort's own (COHORT_DRIFTS)
TYPICAL_DRIFTS = ("extent_drift_open_mean", "extent_drift_closed_mean")
COHORT_DRIFTS = ("extent_drift_open", "extent_drift_closed")
EXTENT_DIFFUSIONS = ("extent_diffusion_open", "extent_diffusion_closed")
# Also deterministic: the drifts at the middles of the halves, their means and between-cohort SDs (Pe times diffusion).
# Sampled themselves in fits from before Pe was
MID_DRIFTS = ("extent_drift_open_mid_mean", "extent_drift_open_mid_sd", "extent_drift_closed_mid_mean", "extent_drift_closed_mid_sd")

# Where the chains start (each z_i at 0): the best fit with every cohort at the same drifts (no
# between-cohort SD), found by L-BFGS-B from several starts on the 6 x 6 grid, with diagnosis_rate 0
# (docs/landscape-stage.md), its drifts (0.06 and -0.49 at the ends) read at the middles of the halves; the SDs are guesses. Starting here keeps the chains away from a poor local
# optimum with almost no O share. diagnosis_rate, when estimated, starts just above 0.
LOG_DIFFUSION_INIT = -2.73  # of both extent diffusions
INIT_VALUES = {
    # Drifts (and guessed SDs) per year, over the diffusion
    "extent_peclet_open_mean": -0.0775 / np.exp(LOG_DIFFUSION_INIT), 
    "extent_peclet_closed_mean": -0.3525 / np.exp(LOG_DIFFUSION_INIT), "extent_peclet_sd": 0.1 / np.exp(LOG_DIFFUSION_INIT),
    "overdispersion": 0.034, "open_share_overdispersion": 0.04,
    "log_extent_diffusion_open": LOG_DIFFUSION_INIT, "log_extent_diffusion_closed": LOG_DIFFUSION_INIT,
    "log_focus_diffusion": -6.76, "focus_drift": 0.87}
DIAGNOSIS_RATE_INIT = 0.05
# A second place to start, in the other solution found (docs/landscape-stage.md section 8): almost no pull towards O with
# extent, and more movement between C and O by chance (medians of the draws in it, run 20261230T021802Z-9fd3870-4x4_pe_one_sd_conversion,
# rounded). Chains alternate between CHAIN_STARTS, so that they agree only if the data, not the start, decide.
CHANCE_INIT_VALUES = {
    "extent_peclet_open_mean": 1.2, "extent_peclet_closed_mean": -17.0, "extent_peclet_sd": 1.4,
    "overdispersion": 0.021, "open_share_overdispersion": 0.24,
    "log_extent_diffusion_open": -2.73, "log_extent_diffusion_closed": -5.27,
    "log_focus_diffusion": -3.51, "focus_drift": 0.02}
CHAIN_STARTS = (INIT_VALUES, CHANCE_INIT_VALUES)

# NUTS settings: a dense mass matrix over the shared sites (they are correlated) and at most
# 2^8 - 1 = 255 gradient steps per draw
NUTS_SETTINGS = dict(max_tree_depth=8)
EXTRA_FIELDS = ("diverging", "num_steps", "accept_prob")


def prior_table() -> pd.DataFrame:
    """The priors of the shared sites (``PRIORS``) as a table."""
    return pd.DataFrame({k: {"prior": p.text, "units": p.units, "meaning": p.meaning} for k, p in PRIORS.items()}).T


def hierarchical_model(likelihood: CohortLikelihood, estimate_diagnosis_rate: bool = False):
    """The landscape stage numpyro model (module docstring), with the priors in ``PRIORS`` (and
    ``DIAGNOSIS_RATE_PRIOR`` if ``estimate_diagnosis_rate``; otherwise ``diagnosis_rate`` is fixed,
    ``tb_landscape.parameters``)."""
    n = likelihood.data.cohort_ids.size
    is_open = jnp.asarray(likelihood.data.cohort_type == "O", dtype=float)
    is_closed = 1.0 - is_open

    def model():
        s = {k: numpyro.sample(k, p.make()) for k, p in PRIORS.items()}
        if estimate_diagnosis_rate:
            s[DIAGNOSIS_RATE] = numpyro.sample(DIAGNOSIS_RATE, DIAGNOSIS_RATE_PRIOR.make())
        extent_diffusions = {k: numpyro.deterministic(k, jnp.exp(s[f"log_{k}"])) for k in EXTENT_DIFFUSIONS}
        dy = numpyro.deterministic("focus_diffusion", jnp.exp(s["log_focus_diffusion"]))
        with numpyro.plate("cohort", n):
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))
        # The drifts at the middles of the halves, means and SDs: Pe times diffusion
        mid = {f"extent_drift_{half}_mid_{stat}": numpyro.deterministic(
                   f"extent_drift_{half}_mid_{stat}", s[site] * extent_diffusions[f"extent_diffusion_{half}"])
               for half in ("open", "closed") for stat, site in (("mean", f"extent_peclet_{half}_mean"), ("sd", "extent_peclet_sd"))}
        # Each cohort's effect moves the drift at the middle of its own half only
        open_mid = mid["extent_drift_open_mid_mean"] + mid["extent_drift_open_mid_sd"] * z * is_open
        closed_mid = mid["extent_drift_closed_mid_mean"] + mid["extent_drift_closed_mid_sd"] * z * is_closed
        # The same lines' drifts at the ends of the axis, for each cohort and the typical one (z = 0)
        v_o, v_c = (numpyro.deterministic(k, v) for k, v in zip(COHORT_DRIFTS, end_drifts(open_mid, closed_mid)))
        typical_v_o, typical_v_c = (numpyro.deterministic(k, v) for k, v in zip(
            TYPICAL_DRIFTS, end_drifts(mid["extent_drift_open_mid_mean"], mid["extent_drift_closed_mid_mean"])))
        nh = {**extent_diffusions, "focus_diffusion": dy, "focus_drift": s["focus_drift"],
              **({DIAGNOSIS_RATE: s[DIAGNOSIS_RATE]} if estimate_diagnosis_rate else {})}
        numpyro.factor("cohorts", likelihood.loglik(v_o, v_c, s["overdispersion"], nh))
        # The studies' O shares, at the typical cohort (z = 0)
        numpyro.factor("open_share", likelihood.open_share_loglik(
            typical_v_o, typical_v_c, s["open_share_overdispersion"], nh))
        # The conversion study: one more C cohort, at its own effect
        if likelihood.conversion is not None:
            z_conversion = numpyro.sample("z_conversion", dist.Normal(0.0, 1.0))
            curve = numpyro.deterministic("conversion_curve", likelihood.conversion_curve(
                *cohort_end_drifts(mid, "C", z_conversion), nh))
            numpyro.factor("conversion", likelihood.conversion_loglik_at(curve))
        # The reversion study: one more O cohort, at its own effect
        if likelihood.reversion is not None:
            z_reversion = numpyro.sample("z_reversion", dist.Normal(0.0, 1.0))
            outcome = numpyro.deterministic("reversion_outcome", likelihood.reversion_outcome(
                *cohort_end_drifts(mid, "O", z_reversion), nh))
            numpyro.factor("reversion", likelihood.reversion_loglik_at(outcome))

    return model


def chain_starts(likelihood: CohortLikelihood, chains: int, estimate_diagnosis_rate: bool = False) -> dict:
    """Where each chain starts, on the sampler's unconstrained scale (site -> chain x ...): alternately at each of
    ``CHAIN_STARTS``, with every cohort's and study's effect at 0."""
    priors = {**PRIORS, **({DIAGNOSIS_RATE: DIAGNOSIS_RATE_PRIOR} if estimate_diagnosis_rate else {})}
    starts = [{**CHAIN_STARTS[c % len(CHAIN_STARTS)], DIAGNOSIS_RATE: DIAGNOSIS_RATE_INIT} for c in range(chains)]
    shared = {k: jnp.stack([biject_to(p.make().support).inv(jnp.asarray(s[k], dtype=float)) for s in starts])
              for k, p in priors.items()}
    studies = [k for k, study in (("z_conversion", likelihood.conversion), ("z_reversion", likelihood.reversion)) if study is not None]
    return {**shared, "z": jnp.zeros((chains, likelihood.data.cohort_ids.size)), **{k: jnp.zeros(chains) for k in studies}}


def run_nuts_chunked(likelihood: CohortLikelihood, out: Path, *, warmup: int, samples: int, chunk: int = 50,
                     chains: int = 4, seed: int = 0, extend: bool = False, nuts_settings: dict = NUTS_SETTINGS,
                     estimate_diagnosis_rate: bool = False, log: Callable[[str], None] = print) -> dict:
    """Run NUTS on ``hierarchical_model`` (with ``diagnosis_rate`` estimated if
    ``estimate_diagnosis_rate``), saving as it goes; return the draws (site -> chain x draw x ...).

    Saves ``out/draws.npz`` (every draw so far, with the sampler's ``extra_*`` fields and the
    elapsed ``runtime`` in seconds) and ``out/state.pkl`` (the sampler state) after warm-up and
    after every ``chunk`` draws, so a run can be inspected while it runs, and continued with
    ``extend=True`` (no warm-up; ``samples`` more draws from the saved state). Chains run in
    parallel only if the caller set one CPU device per chain (``numpyro.set_host_device_count``)
    before JAX started.
    """
    out.mkdir(parents=True, exist_ok=True)
    sites = shared_sites(estimate_diagnosis_rate)
    init = chain_starts(likelihood, chains, estimate_diagnosis_rate)
    # The strategy only has to give numpyro a valid point: init_params (below) replaces it
    kernel = NUTS(hierarchical_model(likelihood, estimate_diagnosis_rate),
                  init_strategy=init_to_value(values={**INIT_VALUES, "z": jnp.zeros(likelihood.data.cohort_ids.size)}),
                  dense_mass=[sites], **nuts_settings)
    mcmc = MCMC(kernel, num_warmup=max(warmup, 1), num_samples=chunk, num_chains=chains,
                chain_method="parallel", progress_bar=True)
    draws: dict[str, list] = {}
    t0 = time.time()

    # Each file is written to a temporary name and then renamed, so a job killed mid-write (a
    # Slurm timeout) leaves the last complete one. The state is saved before the draws: a job
    # killed between them loses that chunk's draws when resumed, rather than repeating them.
    def save_state():
        with open(out / "state.pkl.tmp", "wb") as f:
            pickle.dump(jax.device_get(mcmc.last_state), f)  # blocks until the computation is done
        (out / "state.pkl.tmp").replace(out / "state.pkl")

    def save_draws(merged):
        with open(out / "draws.npz.tmp", "wb") as f:
            np.savez(f, runtime=time.time() - t0, **merged)
        (out / "draws.npz.tmp").replace(out / "draws.npz")

    if extend:
        with open(out / "state.pkl", "rb") as f:
            mcmc.post_warmup_state = pickle.load(f)
        if (out / "draws.npz").exists():  # absent if a run stopped after warm-up, before its first chunk
            old = np.load(out / "draws.npz")
            draws = {k: [old[k]] for k in old.files if k != "runtime"}
            t0 -= float(old["runtime"])
    else:
        mcmc.warmup(jax.random.PRNGKey(seed), extra_fields=EXTRA_FIELDS, collect_warmup=False,
                    init_params=init if chains > 1 else jax.tree.map(lambda v: v[0], init))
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
        save_draws(merged)
        n_draws = merged["focus_drift"].shape[1]
        rhat = {k: float(split_gelman_rubin(merged[k])) for k in sites} if n_draws >= 4 else {}
        worst = max(rhat, key=rhat.get) if rhat else None
        log(f"[{(time.time() - t0) / 60:.0f} min] {n_draws} draws per chain; divergences "
            f"{int(merged['extra_diverging'].sum())}, steps per draw {merged['extra_num_steps'].mean():.0f}"
            + (f"; max R-hat {rhat[worst]:.2f} ({worst})" if worst else ""))
    return {**merged, "runtime": np.asarray(time.time() - t0)}


def draws_to_idata(draws: dict) -> az.InferenceData:
    """InferenceData from saved draws (``run_nuts_chunked``): posterior and sample_stats groups."""
    posterior = {k: v for k, v in draws.items() if not k.startswith("extra_") and k != "runtime"}
    if "extent_diffusion" in posterior:  # a fit from before D_O and D_C were separate: the two are equal
        posterior.update({k: posterior["extent_diffusion"] for k in EXTENT_DIFFUSIONS})
        del posterior["extent_diffusion"]
    stats = {"diverging": draws["extra_diverging"], "n_steps": draws["extra_num_steps"],
             "acceptance_rate": draws["extra_accept_prob"]}
    return az.from_dict({"posterior": posterior, "sample_stats": stats},
                        dims={k: ["cohort"] for k in ("z", *COHORT_DRIFTS)})


def load_fit(path: Path) -> az.InferenceData:
    """A saved landscape-stage fit (``draws.npz`` in ``path``) as InferenceData."""
    return draws_to_idata(dict(np.load(Path(path) / "draws.npz")))


def flat_posterior(idata) -> dict[str, np.ndarray]:
    """Posterior draws with chains pooled: site -> (draw, ...)."""
    post = idata["posterior"]
    return {k: post[k].values.reshape(-1, *post[k].shape[2:]) for k in post.data_vars}


def cohort_end_drifts(values: dict, cohort_type: str, z=0.0):
    """The two drifts at the ends of the focus axis (v_O, v_C) of a cohort of ``cohort_type`` (``"O"`` or
    ``"C"``) whose standardised effect is ``z`` (0: the typical cohort), from ``values``, the shared sites
    (draws of ``flat_posterior``, or one value of each). Also reads fits made before the drifts were
    estimated at the middles of the halves, whose effect moved the drift at an end."""
    z_open, z_closed = z * (cohort_type == "O"), z * (cohort_type == "C")
    if "extent_drift_open_mid_mean" in values:
        return end_drifts(values["extent_drift_open_mid_mean"] + values["extent_drift_open_mid_sd"] * z_open,
                          values["extent_drift_closed_mid_mean"] + values["extent_drift_closed_mid_sd"] * z_closed)
    return (values["extent_drift_open_mean"] + values["extent_drift_open_sd"] * z_open,
            values["extent_drift_closed_mean"] + values["extent_drift_closed_sd"] * z_closed)


def new_cohort_drifts(post: dict, cohort_type: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A new cohort's two drifts at the ends of the axis (v_O, v_C) for each posterior draw, from
    ``flat_posterior``: one new z per draw, moving its own half's drift (``cohort_end_drifts``)."""
    z = np.random.default_rng(seed).standard_normal(post["extent_drift_open_mean"].size)
    return cohort_end_drifts(post, cohort_type, z)


def natural_history_sites(post: dict) -> tuple[str, ...]:
    """The shared natural-history parameters in a posterior: the diffusions, focus drift, and
    ``diagnosis_rate`` if it was estimated."""
    return (*EXTENT_DIFFUSIONS, "focus_diffusion", "focus_drift") + ((DIAGNOSIS_RATE,) if DIAGNOSIS_RATE in post else ())


def shared_natural_history(post: dict, i) -> dict:
    """The shared natural-history parameters of posterior draw(s) ``i`` (``flat_posterior``)."""
    return {k: post[k][i] for k in natural_history_sites(post)}


def typical_cohort_derived(likelihood: CohortLikelihood, post: dict) -> dict[str, np.ndarray]:
    """Derived outputs of every posterior draw (``flat_posterior``) for the typical cohort (both drifts
    at their between-cohort means, the mean background death rate): ``open_share`` (the O share of
    pulmonary patients at diagnosis), and ``prevalence`` and ``at_diagnosis``, each the share of
    every active cell (draw x focus row x extent column, the rows in ``focus`` trait order, from
    the extrapulmonary row; each draw sums to 1)."""
    from tb_landscape.active_course import diagnosed_distribution, steady_state_prevalence
    from tb_landscape.landscape_stage.model import BACKGROUND_MORTALITY_RATE

    m = likelihood.model
    pmap = m.compiled.pmap
    cells = np.array([[pmap.select(m.state["active"] & m.focus[f] & m.extent[e])[0] for e in m.extent.traits]
                      for f in m.focus.traits])
    nh_sites = natural_history_sites(post)

    @jax.jit
    def one(v_o, v_c, nh):
        p = m.params(v_o, {**nh, "extent_drift_closed": v_c, BACKGROUND_MORTALITY_RATE: likelihood.typical_background_mortality})
        prev = steady_state_prevalence(m.compiled, p, m.state, m.focus, m.extent)[cells]
        diag = diagnosed_distribution(m.compiled, p, m.state, m.focus, m.extent)[cells]
        return m.open_share(p), prev / prev.sum(), diag / diag.sum()

    results = [one(post["extent_drift_open_mean"][i], post["extent_drift_closed_mean"][i],
                   {k: post[k][i] for k in nh_sites}) for i in range(post["extent_drift_open_mean"].size)]
    return {k: np.stack([np.asarray(r[j]) for r in results]) for j, k in enumerate(("open_share", "prevalence", "at_diagnosis"))}


def save_fit(draws: dict, likelihood: CohortLikelihood, out: Path, *, settings: dict, fixed_params: dict,
             root: Path) -> dict:
    """Write summaries of a landscape-stage fit (the draws already in ``out/draws.npz``); return the meta dict.

    Files: ``posterior.nc`` and ``sample_stats.nc`` (NetCDF3, the InferenceData groups),
    ``summary.csv`` (the shared sites, the typical cohort's drifts at the ends of the axis and the natural-scale diffusions), ``cohort_fit.csv`` (per
    cohort: its two drifts, background death rate, and RMS difference between its reported and
    modelled cumulative proportion dead at the posterior-mean drifts), ``derived.npz`` (the typical
    cohort's O share and landscape for every draw, ``typical_cohort_derived``), ``landscape.html``
    (its mean landscape, in the Coussens orientation) and ``meta.json``.
    """
    out.mkdir(parents=True, exist_ok=True)
    idata = draws_to_idata(draws)
    group_attrs = save_idata(idata, out)
    estimated = DIAGNOSIS_RATE in draws
    sites = [k for k in shared_sites(estimated) if k in draws]  # an earlier fit has no Pe
    summary = az.summary(idata, var_names=[*sites, *(k for k in MID_DRIFTS if k in draws), *TYPICAL_DRIFTS, *EXTENT_DIFFUSIONS, "focus_diffusion"])
    summary.to_csv(out / "summary.csv")

    post = flat_posterior(idata)
    data = likelihood.data
    nh_sites = natural_history_sites(post)
    mean = {k: post[k].mean(0) for k in ("extent_drift_open", "extent_drift_closed", *nh_sites)}
    curves = np.asarray(likelihood.cohort_curves(mean["extent_drift_open"], mean["extent_drift_closed"],
                                                 {k: mean[k] for k in nh_sites}))
    resid = np.where(data.observed_mask, curves[:, 1:] - np.nan_to_num(data.proportion_dead), 0.0)
    n_obs = data.observed_mask.sum(-1)
    q = lambda k, p: np.quantile(post[k], p, axis=0)
    cohort_fit = pd.DataFrame(
        {"author": data.cohorts.loc[data.cohort_ids, "author"].values, "cohort_type": data.cohort_type,
         "cohort_size": data.cohorts.loc[data.cohort_ids, "cohort_size"].values, "n_obs": n_obs,
         "extent_drift_open": mean["extent_drift_open"], "extent_drift_open_2.5%": q("extent_drift_open", 0.025),
         "extent_drift_open_97.5%": q("extent_drift_open", 0.975), "extent_drift_closed": mean["extent_drift_closed"],
         "extent_drift_closed_2.5%": q("extent_drift_closed", 0.025), "extent_drift_closed_97.5%": q("extent_drift_closed", 0.975),
         "background_mortality": data.background_mortality, "rms_resid": np.sqrt((resid**2).sum(-1) / n_obs)},
        index=pd.Index(data.cohort_ids, name="cohort_id"),
    )
    cohort_fit.to_csv(out / "cohort_fit.csv")

    from tb_landscape.plotting import plot_landscape

    derived = typical_cohort_derived(likelihood, post)
    np.savez(out / "derived.npz", focus=np.array(likelihood.model.focus.traits),
             extent=np.array(likelihood.model.extent.traits), **derived)
    index = pd.Index(likelihood.model.focus.traits, name="focus")
    columns = pd.Index(likelihood.model.extent.traits, name="extent")
    frames = {name: pd.DataFrame(100 * derived[key].mean(0), index=index, columns=columns)
              for name, key in (("prevalence", "prevalence"), ("at diagnosis", "at_diagnosis"))}
    plot_landscape(frames).write_html(out / "landscape.html", include_plotlyjs="cdn")

    rhat_cohort = az.rhat(idata, var_names=list(COHORT_DRIFTS))
    model = likelihood.model
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=root)
    meta = {
        "git_commit": git("rev-parse", "HEAD").stdout.strip(),
        "git_dirty": bool(git("diff", "--quiet", "--", "src").returncode),
        "settings": settings,
        "priors": {**{k: p.text for k, p in PRIORS.items()},
                   **({DIAGNOSIS_RATE: DIAGNOSIS_RATE_PRIOR.text} if estimated else {})},
        "diagnosis_rate": "estimated" if estimated else fixed_params.get(DIAGNOSIS_RATE, 0.0),
        "idata_group_attrs": group_attrs,
        "runtime_seconds": float(draws.get("runtime", np.nan)),
        "fixed_params": fixed_params,
        "thresholds": {"OPEN_FOCUS_MIN": OPEN_FOCUS_MIN},
        "grid": {"focus_rows": list(model.focus.traits), "n_extent": len(model.extent.traits)},
        "n_chains": int(draws["focus_drift"].shape[0]),
        "n_draws_per_chain": int(draws["focus_drift"].shape[1]),
        "n_cohorts": int(data.cohort_ids.size),
        "n_cohorts_by_type": {s: int((data.cohort_type == s).sum()) for s in likelihood.cohort_types},
        "n_observations": int(n_obs.sum()),
        "conversion": None if likelihood.conversion is None else asdict(likelihood.conversion),
        "reversion": None if likelihood.reversion is None else asdict(likelihood.reversion),
        "divergences": int(draws["extra_diverging"].sum()),
        "mean_steps_per_draw": float(draws["extra_num_steps"].mean()),
        "max_steps_per_draw": int(draws["extra_num_steps"].max()),
        "mean_accept_prob": float(draws["extra_accept_prob"].mean()),
        "max_rhat_shared": float(summary["r_hat"].max()),
        "min_ess_bulk_shared": float(summary["ess_bulk"].min()),
        "max_rhat_cohort_drifts": float(max(float(rhat_cohort[k].max()) for k in COHORT_DRIFTS)),
        "open_share_typical_cohort": {"mean": float(derived["open_share"].mean()),
                                      "2.5%": float(np.quantile(derived["open_share"], 0.025)),
                                      "97.5%": float(np.quantile(derived["open_share"], 0.975))},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta
