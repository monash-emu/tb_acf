"""Running NUTS from the Laplace metric, and summarising the run."""

from __future__ import annotations

import time

import numpy as np
from summer4.epi.calibration import workflow as wf

from tb_acf.calibration.configs import CHAINS, MAX_WARMUP


# A string, not a callable: summer4's sample_until keeps the pmapped sampler compiled between
# chunks only for chain_method="parallel" or "vectorized" (0.3.0a6).
CHAIN_METHOD = "parallel"


def sample_with_laplace(post, run, laplace, *, num_warmup, chunk, stop, seed=0):
    """Dense NUTS started from the Laplace metric, warmed up until WarmupRule passes."""
    nuts_setting = wf.NutsSetting("dense+laplace", {"dense_mass": True}, laplace=True, num_warmup=num_warmup)
    make = nuts_setting.make_mcmc(post.numpyro_model(), num_samples=chunk, num_chains=CHAINS,
                             chain_method=CHAIN_METHOD, metric=laplace)
    t0 = time.time()
    warm = wf.warmup_until(make, num_warmup, wf.WarmupRule(), carry_metric=True, seed=seed, max_warmup=MAX_WARMUP,
                           init_params=run.candidates.init_params(CHAINS, seed=seed))
    t_warm = time.time() - t0
    mcmc_run = wf.sample_until(warm.mcmc, stop, seed=seed, extra_fields=("num_steps", "accept_prob"))
    return warm, mcmc_run, t_warm, time.time() - t0 - t_warm


def records(x) -> list[dict]:
    """Progress tables (DataFrame or list of rows) as JSON-ready dicts."""
    rows = x.to_dict("records") if hasattr(x, "to_dict") else [dict(r) for r in x]
    plain = (int, float, str, bool, type(None))
    return [{k: (v.item() if hasattr(v, "item") else v if isinstance(v, plain) else str(v)) for k, v in r.items()} for r in rows]


def mcmc_stats(mcmc_run, warm, t_warm, t_sample) -> dict:
    """Diagnostics of a NUTS run (R-hat, ESS, divergences, gradients per draw, timings) and its
    arviz summary table."""
    import arviz as az

    idata = mcmc_run.idata
    summ = az.summary(idata)
    steps = np.asarray(mcmc_run.extra["num_steps"])
    return {
        "warmup_rounds": records(warm.progress),
        "draws_per_chain": int(idata["posterior"].sizes["draw"]),
        "max_rhat": float(summ["r_hat"].max()),
        "min_ess_bulk": float(summ["ess_bulk"].min()),
        "min_ess_tail": float(summ["ess_tail"].min()),
        "divergences": int(np.asarray(mcmc_run.diverging).sum()) if mcmc_run.diverging is not None else None,
        "mean_grad_evals_per_draw": float(steps.mean()),
        "max_grad_evals_per_draw": int(steps.max()),
        "mean_accept_prob": float(np.asarray(mcmc_run.extra["accept_prob"]).mean()),
        "warmup_seconds": t_warm,
        "sampling_seconds": t_sample,
        "progress": records(mcmc_run.progress),
    }, summ
