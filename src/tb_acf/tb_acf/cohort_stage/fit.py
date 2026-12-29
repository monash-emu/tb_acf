"""Fitting the cohort stage: priors, the hierarchical numpyro model, chunked NUTS, and summaries.

The model (``hierarchical_model``). The extent drifts estimated are those at the middles of the O and
C halves of the pulmonary focus axis (``y = 0.75`` and ``0.25``), on any grid. Each cohort ``i`` has a
standardised effect ``z_i ~ Normal(0, 1)`` that moves the drift at the middle of its own half, the
other staying at its mean:

    O cohort:  open_mid_i   = extent_drift_open_mid_mean   + extent_drift_open_mid_sd   * z_i,
               closed_mid_i = extent_drift_closed_mid_mean
    C cohort:  closed_mid_i = extent_drift_closed_mid_mean + extent_drift_closed_mid_sd * z_i,
               open_mid_i   = extent_drift_open_mid_mean

The straight line through the two gives the cohort's drifts at the ends of the axis, v_O and v_C
(``end_drifts``), which the landscape uses. So ``extent_drift_open_mid_sd`` is informed by the O cohorts
and ``extent_drift_closed_mid_sd`` by the C cohorts. (Earlier versions estimated the drifts at the ends:
on a 2 x 2 grid, whose rows are at 0.25 and 0.75, those are extrapolations, and their means were
correlated at -0.999. One moved both drifts by the same ``z_i``: the two SDs could then stand in for
each other, with divergences and poor mixing; docs/cohort-stage.md section 5.) The ``z_i`` are sampled
directly (the non-centred parameterisation) and the drifts computed from them. ``extent_diffusion``,
``focus_diffusion``, ``focus_drift`` and the overdispersion of deaths are shared by every cohort;
the O shares of the studies that report both O and C cohorts anchor the focus axis
(``CohortLikelihood.open_share_loglik``, at the typical cohort, with its own overdispersion);
each cohort's background death rate is fixed (``tb_acf.cohort_stage.background_mortality``), and
so are the extrapulmonary row's parameters (no cohort was extrapulmonary).

There are two main analyses (docs/cohort-stage.md): the rate of diagnosis before the cohorts were
diagnosed (``diagnosis_rate``, which depletes the undiagnosed population and so moves where the
cohorts start) fixed at 0, and estimated (``DIAGNOSIS_RATE_PRIOR``, shared by every cohort;
``hierarchical_model(..., estimate_diagnosis_rate=True)``).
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

from tb_acf.active_course import DIAGNOSIS_RATE
from tb_acf.cohort_stage.model import OPEN_FOCUS_MIN, CohortLikelihood, end_drifts
from tb_acf.io import save_idata


@dataclass(frozen=True)
class Prior:
    """One sampled site of the cohort stage model: its prior, units and meaning."""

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
    "extent_drift_open_mid_mean": Prior(lambda: dist.Uniform(-1.0, 2.0), "Uniform(-1, 2)", "per year",
                                        "mean across cohorts of the extent drift at the middle of the O half of the "
                                        "pulmonary focus axis (y = 0.75)"),
    "extent_drift_open_mid_sd": Prior(lambda: dist.Uniform(0.0, 2.0), "Uniform(0, 2)", "per year",
                                      "SD between O cohorts of the extent drift at the middle of the O half"),
    "extent_drift_closed_mid_mean": Prior(lambda: dist.Uniform(-6.0, 1.0), "Uniform(-6, 1)", "per year",
                                          "mean across cohorts of the extent drift at the middle of the C half of the "
                                          "pulmonary focus axis (y = 0.25)"),
    "extent_drift_closed_mid_sd": Prior(lambda: dist.Uniform(0.0, 3.0), "Uniform(0, 3)", "per year",
                                        "SD between C cohorts of the extent drift at the middle of the C half"),
    "overdispersion": Prior(lambda: dist.Uniform(0.0, 1.0), "Uniform(0, 1)", "proportion",
                                   "rho: overdispersion of the deaths in a cohort's interval (beta-binomial), the "
                                   "correlation between two people's deaths; 0 is the binomial"),
    "open_share_overdispersion": Prior(lambda: dist.Uniform(0.0, 1.0), "Uniform(0, 1)", "proportion",
                                       "rho_S: overdispersion of the O share of pulmonary patients between the "
                                       "studies that report both O and C cohorts (beta-binomial); 0 is the binomial"),
    "log_extent_diffusion": Prior(lambda: dist.Normal(np.log(0.05), 0.8), "Normal(log 0.05, 0.8)", "log per year",
                                  "log of extent_diffusion (D_x), the waxing and waning of extent; lognormal, median 0.05"),
    "log_focus_diffusion": Prior(lambda: dist.Uniform(np.log(1e-4), np.log(0.1)), "Uniform(log 1e-4, log 0.1)", "log per year",
                                 "log of focus_diffusion (D_y), leakage between focus rows"),
    "focus_drift": Prior(lambda: dist.Uniform(0.0, 5.0), "Uniform(0, 5)", "per year",
                         "v_F: focus drift towards the O end at maximal extent (focus drift v_F * x)"),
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


# Deterministic sites: the natural-scale diffusions; the typical cohort's drifts at the ends of the
# axis (TYPICAL_DRIFTS); and each cohort's own (COHORT_DRIFTS)
TYPICAL_DRIFTS = ("extent_drift_open_mean", "extent_drift_closed_mean")
COHORT_DRIFTS = ("extent_drift_open", "extent_drift_closed")

# Where the chains start (each z_i at 0): the best fit with every cohort at the same drifts (no
# between-cohort SD), found by L-BFGS-B from several starts on the 6 x 6 grid, with diagnosis_rate 0
# (docs/cohort-stage.md), its drifts (0.06 and -0.49 at the ends) read at the middles of the halves; the SDs are guesses. Starting here keeps the chains away from a poor local
# optimum with almost no O share. diagnosis_rate, when estimated, starts just above 0.
INIT_VALUES = {"extent_drift_open_mid_mean": -0.0775, "extent_drift_open_mid_sd": 0.1, "extent_drift_closed_mid_mean": -0.3525,
               "extent_drift_closed_mid_sd": 0.2, "overdispersion": 0.034, "open_share_overdispersion": 0.04,
               "log_extent_diffusion": -2.73, "log_focus_diffusion": -6.76, "focus_drift": 0.87}
DIAGNOSIS_RATE_INIT = 0.05

# NUTS settings: a dense mass matrix over the shared sites (they are correlated) and at most
# 2^8 - 1 = 255 gradient steps per draw
NUTS_SETTINGS = dict(max_tree_depth=8)
EXTRA_FIELDS = ("diverging", "num_steps", "accept_prob")


def prior_table() -> pd.DataFrame:
    """The priors of the shared sites (``PRIORS``) as a table."""
    return pd.DataFrame({k: {"prior": p.text, "units": p.units, "meaning": p.meaning} for k, p in PRIORS.items()}).T


def hierarchical_model(likelihood: CohortLikelihood, estimate_diagnosis_rate: bool = False):
    """The cohort stage numpyro model (module docstring), with the priors in ``PRIORS`` (and
    ``DIAGNOSIS_RATE_PRIOR`` if ``estimate_diagnosis_rate``; otherwise ``diagnosis_rate`` is fixed,
    ``tb_acf.parameters``)."""
    n = likelihood.data.cohort_ids.size
    is_open = jnp.asarray(likelihood.data.cohort_type == "O", dtype=float)
    is_closed = 1.0 - is_open

    def model():
        s = {k: numpyro.sample(k, p.make()) for k, p in PRIORS.items()}
        if estimate_diagnosis_rate:
            s[DIAGNOSIS_RATE] = numpyro.sample(DIAGNOSIS_RATE, DIAGNOSIS_RATE_PRIOR.make())
        dx = numpyro.deterministic("extent_diffusion", jnp.exp(s["log_extent_diffusion"]))
        dy = numpyro.deterministic("focus_diffusion", jnp.exp(s["log_focus_diffusion"]))
        with numpyro.plate("cohort", n):
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))
        # Each cohort's effect moves the drift at the middle of its own half only
        open_mid = s["extent_drift_open_mid_mean"] + s["extent_drift_open_mid_sd"] * z * is_open
        closed_mid = s["extent_drift_closed_mid_mean"] + s["extent_drift_closed_mid_sd"] * z * is_closed
        # The same lines' drifts at the ends of the axis, for each cohort and the typical one (z = 0)
        v_o, v_c = (numpyro.deterministic(k, v) for k, v in zip(COHORT_DRIFTS, end_drifts(open_mid, closed_mid)))
        typical_v_o, typical_v_c = (numpyro.deterministic(k, v) for k, v in zip(
            TYPICAL_DRIFTS, end_drifts(s["extent_drift_open_mid_mean"], s["extent_drift_closed_mid_mean"])))
        nh = {"extent_diffusion": dx, "focus_diffusion": dy, "focus_drift": s["focus_drift"],
              **({DIAGNOSIS_RATE: s[DIAGNOSIS_RATE]} if estimate_diagnosis_rate else {})}
        numpyro.factor("cohorts", likelihood.loglik(v_o, v_c, s["overdispersion"], nh))
        # The studies' O shares, at the typical cohort (z = 0)
        numpyro.factor("open_share", likelihood.open_share_loglik(
            typical_v_o, typical_v_c, s["open_share_overdispersion"], nh))

    return model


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
    init = {**INIT_VALUES, **({DIAGNOSIS_RATE: DIAGNOSIS_RATE_INIT} if estimate_diagnosis_rate else {}),
            "z": jnp.zeros(likelihood.data.cohort_ids.size)}
    kernel = NUTS(hierarchical_model(likelihood, estimate_diagnosis_rate), init_strategy=init_to_value(values=init),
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
    stats = {"diverging": draws["extra_diverging"], "n_steps": draws["extra_num_steps"],
             "acceptance_rate": draws["extra_accept_prob"]}
    return az.from_dict({"posterior": posterior, "sample_stats": stats},
                        dims={k: ["cohort"] for k in ("z", *COHORT_DRIFTS)})


def load_fit(path: Path) -> az.InferenceData:
    """A saved cohort-stage fit (``draws.npz`` in ``path``) as InferenceData."""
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
    return ("extent_diffusion", "focus_diffusion", "focus_drift") + ((DIAGNOSIS_RATE,) if DIAGNOSIS_RATE in post else ())


def shared_natural_history(post: dict, i) -> dict:
    """The shared natural-history parameters of posterior draw(s) ``i`` (``flat_posterior``)."""
    return {k: post[k][i] for k in natural_history_sites(post)}


def typical_cohort_derived(likelihood: CohortLikelihood, post: dict) -> dict[str, np.ndarray]:
    """Derived outputs of every posterior draw (``flat_posterior``) for the typical cohort (both drifts
    at their between-cohort means, the mean background death rate): ``open_share`` (the O share of
    pulmonary patients at diagnosis), and ``prevalence`` and ``at_diagnosis``, each the share of
    every active cell (draw x focus row x extent column, the rows in ``focus`` trait order, from
    the extrapulmonary row; each draw sums to 1)."""
    from tb_acf.active_course import diagnosed_distribution, steady_state_prevalence
    from tb_acf.cohort_stage.model import BACKGROUND_MORTALITY_RATE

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
    """Write summaries of a cohort-stage fit (the draws already in ``out/draws.npz``); return the meta dict.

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
    sites = [k for k in shared_sites(estimated) if k in draws]  # an earlier fit has no mid-half drifts
    summary = az.summary(idata, var_names=[*sites, *TYPICAL_DRIFTS, "extent_diffusion", "focus_diffusion"])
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

    from tb_acf.plotting import plot_landscape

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
