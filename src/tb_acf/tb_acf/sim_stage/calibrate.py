"""The sim-stage calibration pipeline, end to end (``tools/run_sim_stage.py all``).

lhs -> Newton (or Adam) -> Laplace metric -> NUTS warm-up -> sample until R-hat and ESS pass
-> recovery against the synthetic truth -> posterior runs.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from summer4.epi.calibration import workflow as wf

from tb_acf.calibration.configs import CHAINS, Config
from tb_acf.calibration.mode import laplace_summary, newton_modes
from tb_acf.calibration.nuts import CHAIN_METHOD, mcmc_stats
from tb_acf.io import log, save_idata
from tb_acf.sim_stage.demo import ROOT, recovery_tables, setup
from tb_acf.sim_stage.joint import hessian_twin, joint_posterior
from tb_acf.sim_stage.posterior_runs import posterior_runs

RESULTS_DIR = ROOT / "results" / "sim_stage"


def run_joint_calibration(cfg: Config, out: Path, *, seed: int = 0, init: str | None = None,
                          results_dir: Path = RESULTS_DIR) -> dict:
    """The whole joint calibration of the demo settings in one process, timed phase by phase.

    lhs -> evaluate -> optimize -> Laplace metric -> NUTS warm-up -> sample_until -> recovery
    -> posterior runs. Nothing is read from earlier stages, so a model change is picked up.

    ``init`` names an earlier run (a folder under ``results_dir``) whose saved mode starts the
    optimiser, skipping the lhs. Writes ``fit.json``, ``summary.csv``, ``recovery.csv``,
    ``mode.npz``, the InferenceData groups and the posterior-run quantiles to ``out``.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"config: {json.dumps(asdict(cfg))}")
    times, t = {}, time.time()

    def phase(name):
        nonlocal t
        times[name] = round(time.time() - t, 1)
        log(f"[{name}] {times[name]} s")
        t = time.time()

    cohort_stage_summary, settings = setup(cfg.grid, cfg.age_breakpoints, cfg.demography_iso3)
    post, models = joint_posterior(cohort_stage_summary, settings, likelihood=cfg.likelihood)
    phase("setup")
    init = None
    if init and cfg.optimizer == "newton":
        prev = wf.Candidates.load(results_dir / init / "mode.npz")
        if set(prev.sites) == set(wf.lhs(post, 2, seed=0).sites):
            init = prev
    if init is not None:
        log(f"starting from the mode saved in {init}; no lhs")
        starts_in = init
    else:
        if init:
            log(f"--init {init}: sites differ or optimizer is not newton; running lhs")
        design = wf.evaluate(post, wf.lhs(post, cfg.lhs_points, seed=seed))
        starts_in = design.best(cfg.n_starts)
    phase("lhs+evaluate")
    if cfg.optimizer == "newton":
        ends, laplace, starts = newton_modes(post, starts_in, max_iter=cfg.opt_max_steps)
        ld = np.array([e["log_density"] for e in ends])
        converged = sum(e["converged"] for e in ends)
        iterations = [e["iterations"] for e in ends]
        best = starts.take(np.array([int(np.nanargmax(ld))]))
        phase("optimize")
    else:
        run = wf.optimize(post, starts_in, max_steps=cfg.opt_max_steps, seed=seed)
        ld = run.candidates.to_frame()["log_density"].to_numpy(float)
        converged, iterations = int(np.asarray(run.converged).sum()), None
        best = run.candidates.best(1)
        phase("optimize")
        laplace = (wf.laplace_metric(post, run.candidates, hessian="fd") if cfg.laplace == "fd"
                   else wf.laplace_metric(hessian_twin(cohort_stage_summary, settings), run.candidates,
                                          hessian="exact"))
    best.save(out / "mode.npz")  # for --init on a later run
    phase("laplace")

    nuts_setting = wf.NutsSetting(cfg.name, cfg.nuts, laplace=True, num_warmup=cfg.num_warmup)
    make = nuts_setting.make_mcmc(post.numpyro_model(), num_samples=cfg.chunk, num_chains=CHAINS,
                             chain_method=CHAIN_METHOD, metric=laplace)
    warm = wf.warmup_until(make, cfg.num_warmup, wf.WarmupRule(), carry_metric=True, seed=seed,
                           max_warmup=cfg.max_warmup if cfg.grow_warmup else cfg.num_warmup,
                           warn=cfg.grow_warmup, init_params=best.init_params(CHAINS, seed=seed))
    phase("warmup")
    stop = wf.StopRule(rhat=cfg.rhat, ess=cfg.ess, max_samples=cfg.max_samples, per_element=True)
    mcmc_run = wf.sample_until(warm.mcmc, stop, seed=seed, extra_fields=("num_steps", "accept_prob"))
    phase("sampling")

    stats, summ = mcmc_stats(mcmc_run, warm, times["warmup"], times["sampling"])
    save_idata(mcmc_run.idata, out)
    summ.to_csv(out / "summary.csv")
    p = mcmc_run.idata["posterior"]
    rec_df, hyper = recovery_tables(p, cohort_stage_summary, settings)
    rec_df.to_csv(out / "recovery.csv", index=False)
    phase("summaries")
    if cfg.n_runs:
        posterior_runs(p, models, out, cfg.n_runs)
    phase("posterior_runs")

    mode = {"converged": int(converged), "starts": cfg.n_starts, "iterations": iterations,
            "end_log_density_range": [float(np.nanmin(ld)), float(np.nanmax(ld))],
            "starts_within_0.1_of_best": int((ld > np.nanmax(ld) - 0.1).sum()),
            "laplace": laplace_summary(laplace)}
    result = {"config": asdict(cfg), "seconds": times, "total_seconds": round(sum(times.values()), 1),
              "mode": mode, "mcmc": stats, "hyperparameters": hyper}
    (out / "fit.json").write_text(json.dumps(result, indent=2, default=str))
    log(summ.to_string())
    log(rec_df.round(3).to_string(index=False))
    log("mode:", json.dumps({k: v for k, v in mode.items() if k != "laplace"}),
        f"laplace cond {mode['laplace']['condition_number']:.0f}")
    log("mcmc:", {k: stats[k] for k in ("draws_per_chain", "max_rhat", "min_ess_bulk", "min_ess_tail", "divergences",
                                         "mean_grad_evals_per_draw", "mean_accept_prob")},
        "warmup:", {k: stats["warmup_rounds"][-1].get(k) for k in ("num_warmup", "divergence_frac", "failed")})
    log("seconds:", times, "total", result["total_seconds"])
    return result
