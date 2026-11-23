"""Running NUTS from the Laplace metric, and summarising the run."""

from __future__ import annotations

import time

import numpy as np
from summer4.epi.calibration import workflow as wf

from tb_acf._jax_helpers import CachedPmap
from tb_acf.calibration.configs import CHAINS, MAX_WARMUP


CHAIN_METHOD = CachedPmap()


def sample_with_laplace(post, run, lm, *, num_warmup, chunk, stop, seed=0):
    """Dense NUTS started from the Laplace metric, warmed up until WarmupRule passes."""
    setting = wf.NutsSetting("dense+laplace", {"dense_mass": True}, laplace=True, num_warmup=num_warmup)
    make = setting.make_mcmc(post.numpyro_model(), num_samples=chunk, num_chains=CHAINS,
                             chain_method=CHAIN_METHOD, metric=lm)
    t0 = time.time()
    warm = wf.warmup_until(make, num_warmup, wf.WarmupRule(), carry_metric=True, seed=seed, max_warmup=MAX_WARMUP,
                           init_params=run.candidates.init_params(CHAINS, seed=seed))
    t_warm = time.time() - t0
    mrun = wf.sample_until(warm.mcmc, stop, seed=seed, extra_fields=("num_steps", "accept_prob"))
    return warm, mrun, t_warm, time.time() - t0 - t_warm


def records(x) -> list[dict]:
    """Progress tables (DataFrame or list of rows) as JSON-ready dicts."""
    rows = x.to_dict("records") if hasattr(x, "to_dict") else [dict(r) for r in x]
    plain = (int, float, str, bool, type(None))
    return [{k: (v.item() if hasattr(v, "item") else v if isinstance(v, plain) else str(v)) for k, v in r.items()} for r in rows]


def mcmc_stats(mrun, warm, t_warm, t_sample) -> dict:
    import arviz as az

    idata = mrun.idata
    summ = az.summary(idata)
    steps = np.asarray(mrun.extra["num_steps"])
    return {
        "warmup_rounds": records(warm.progress),
        "draws_per_chain": int(idata["posterior"].sizes["draw"]),
        "max_rhat": float(summ["r_hat"].max()),
        "min_ess_bulk": float(summ["ess_bulk"].min()),
        "min_ess_tail": float(summ["ess_tail"].min()),
        "divergences": int(np.asarray(mrun.diverging).sum()) if mrun.diverging is not None else None,
        "mean_grad_evals_per_draw": float(steps.mean()),
        "max_grad_evals_per_draw": int(steps.max()),
        "mean_accept_prob": float(np.asarray(mrun.extra["accept_prob"]).mean()),
        "warmup_seconds": t_warm,
        "sampling_seconds": t_sample,
        "progress": records(mrun.progress),
    }, summ
