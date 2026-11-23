"""Multi-setting calibration demo, stage by stage, with summer4's calibration workflow.

    pixi run python tools/run_sim_stage.py geometry
    pixi run python tools/run_sim_stage.py recovery --settings B C
    pixi run python tools/run_sim_stage.py tune
    pixi run python tools/run_sim_stage.py fit
    pixi run python tools/run_sim_stage.py all --config dev [--init dev] [--set grid=4 ...]
    pixi run python tools/run_sim_stage.py all --config dev_eq   # equilibrium start, likelihood via callbacks

``all`` runs the whole joint calibration in one process under a named Config ("dev" for
fast iteration, "report" for reported results); see docs/multisetting-demo.md section 6.

Each stage writes to results/sim_stage/<stage>/ (JSON summaries, CSV tables, NetCDF3
posteriors). The cohort-stage posterior is read from results/cohort_stage/sg_1000x2500.

Chains: 4, one CPU device each (parallel chains through CachedPmap); no stage runs more.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpyro

numpyro.set_host_device_count(4)  # before JAX starts: one device per chain

import jax
import numpy as np
import pandas as pd
from summer4.epi.calibration import workflow as wf

from tb_acf._jax_helpers import hessian_solver
from tb_acf.calibration.configs import CHAINS, CONFIGS, MAX_WARMUP, parse_overrides
from tb_acf.calibration.mode import pipeline_to_mode
from tb_acf.calibration.nuts import CHAIN_METHOD, mcmc_stats, sample_with_laplace
from tb_acf.io import log, save_idata
from tb_acf.sim_stage.calibrate import run_joint_calibration
from tb_acf.sim_stage.demo import setup, truth_sites
from tb_acf.sim_stage.joint import hessian_twin, joint_posterior
from tb_acf.sim_stage.posterior_runs import posterior_runs
from tb_acf.sim_stage.settings import setting_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sim_stage"


# --- stages -----------------------------------------------------------------------------

def stage_geometry(args):
    out = OUT / "geometry"
    out.mkdir(parents=True, exist_ok=True)
    cohort_stage_summary, settings = setup()
    pd.concat([setting.observations for setting in settings.values()]).to_csv(out / "observations.csv", index=False)
    result = {"cohort_stage": cohort_stage_summary.__dict__, "settings": {}}
    for n, setting in settings.items():
        bayesian_model = setting_model(setting, cohort_stage_summary.new_setting_prior())
        bayesian_model_hessian = setting_model(setting, cohort_stage_summary.new_setting_prior(), solver=hessian_solver())
        summ, run, laplace, ends = pipeline_to_mode(bayesian_model, bayesian_model_hessian)
        summ["truth"] = setting.design.truth
        summ["gradient_ms"] = wf.time_gradient(bayesian_model, run.candidates) * 1e3
        result["settings"][n] = summ
        ends.to_csv(out / f"optimise_ends_{n}.csv", index=False)
        log(f"[{n}] {json.dumps({k: summ[k] for k in ('design_ok_frac', 'design_finite_grad_frac', 'converged', 'starts_within_0.1_of_best', 'map', 'truth', 'gradient_ms')})}")
        log(f"     laplace: cond {summ['laplace']['condition_number']:.0f}, clipped {summ['laplace']['clipped']}, corr {summ['laplace']['strong_correlations']}")
    post, _ = joint_posterior(cohort_stage_summary, settings)
    summ, run, laplace, ends = pipeline_to_mode(post, hessian_twin(cohort_stage_summary, settings), n_starts=8, max_steps=1500)
    summ["gradient_ms"] = wf.time_gradient(post, run.candidates) * 1e3
    summ["truth_sites"] = truth_sites(cohort_stage_summary, settings)
    summ["log_density_at_truth"] = float(post.log_density(post.unconstrain(truth_sites(cohort_stage_summary, settings))))
    result["joint"] = summ
    ends.to_csv(out / "optimise_ends_joint.csv", index=False)
    run.candidates.save(out / "joint_mode_candidates.npz")  # load() needs the .npz in the name
    log(f"[joint] rows in optimiser end table: {len(ends)}")
    log(ends.round(3).to_string(index=False))
    log(f"[joint] {json.dumps({k: summ[k] for k in ('design_ok_frac', 'design_finite_grad_frac', 'converged', 'starts_within_0.1_of_best', 'end_log_density_range', 'gradient_ms', 'log_density_at_truth')})}")
    log(f"[joint] MAP {json.dumps({k: round(v, 4) for k, v in summ['map'].items()})}")
    log(f"[joint] laplace: cond {summ['laplace']['condition_number']:.0f}, clipped {summ['laplace']['clipped']}, corr {summ['laplace']['strong_correlations']}")
    (out / "geometry.json").write_text(json.dumps(result, indent=2, default=str))


def stage_recovery(args):
    cohort_stage_summary, settings = setup()
    for n in args.settings:
        out = OUT / "recovery" / n
        out.mkdir(parents=True, exist_ok=True)
        setting = settings[n]
        bayesian_model = setting_model(setting, cohort_stage_summary.new_setting_prior())
        bayesian_model_hessian = setting_model(setting, cohort_stage_summary.new_setting_prior(), solver=hessian_solver())
        mode, run, laplace, _ = pipeline_to_mode(bayesian_model, bayesian_model_hessian)
        stop = wf.StopRule(rhat=1.05, ess=200, max_samples=3000)
        warm, mcmc_run, t_w, t_s = sample_with_laplace(bayesian_model, run, laplace, num_warmup=200, chunk=250, stop=stop)
        stats, summ = mcmc_stats(mcmc_run, warm, t_w, t_s)
        save_idata(mcmc_run.idata, out)
        summ.to_csv(out / "summary.csv")
        post = mcmc_run.idata["posterior"]
        rows = {}
        for k in ("contact_rate", "extent_drift_airway"):
            x = post[k].values.ravel()
            q = np.quantile(x, [0.05, 0.5, 0.95])
            rows[k] = {"truth": setting.design.truth[k], "q5": q[0], "median": q[1], "q95": q[2],
                       "in_90%": bool(q[0] <= setting.design.truth[k] <= q[2]), "posterior_sd": float(x.std())}
        prior_sd = float(cohort_stage_summary.new_setting_prior().scale)
        rows["extent_drift_airway"]["prior_sd"] = prior_sd
        div = (np.zeros(post["contact_rate"].size, bool) if mcmc_run.diverging is None
               else np.asarray(mcmc_run.diverging).astype(bool).ravel())
        dpost = {k: post[k].values.ravel() for k in ("contact_rate", "extent_drift_airway")}
        divergent = pd.DataFrame({k: v[div] for k, v in dpost.items()})
        divergent.to_csv(out / "divergent_draws.csv", index=False)
        stats["divergent_extent_drift_airway"] = sorted(map(float, np.round(divergent["extent_drift_airway"], 4)))[:50]
        result = {"setting": n, "design": setting.design.note, "mode": mode, "mcmc": stats, "recovery": rows}
        (out / "recovery.json").write_text(json.dumps(result, indent=2, default=str))
        log(f"[{n}] {setting.design.note}")
        log(summ.to_string())
        log(pd.DataFrame(rows).T.to_string())
        log(f"[{n}] mcmc: { {k: stats[k] for k in ('draws_per_chain', 'max_rhat', 'min_ess_bulk', 'divergences', 'mean_grad_evals_per_draw', 'max_grad_evals_per_draw', 'warmup_seconds', 'sampling_seconds')} }")
        log(f"[{n}] warmup rounds: {stats['warmup_rounds']}")
        log(f"[{n}] divergent draws at extent_drift_airway: {stats['divergent_extent_drift_airway']}")


def stage_tune(args):
    out = OUT / "tune"
    out.mkdir(parents=True, exist_ok=True)
    cohort_stage_summary, settings = setup()
    post, _ = joint_posterior(cohort_stage_summary, settings)
    init = wf.Candidates.load(OUT / "geometry" / "joint_mode_candidates.npz")
    t0 = time.time()
    # tune_nuts(laplace=True) would take the Hessian through the sampling posterior's
    # reverse-only adjoint, so build NutsTuning with a metric from the Hessian twin and run
    # tune_nuts's two stages explicitly (the same calls tune_nuts makes).
    metric = wf.laplace_metric(hessian_twin(cohort_stage_summary, settings), init)
    on_pilot = lambda row: log("pilot:", {k: row[k] for k in row if k in ("label", "usable", "why", "warmup_passed", "num_warmup", "rhat_max", "ess_min", "divergences", "mean_num_steps", "cost_grads", "cost_seconds")})
    tuning = wf.NutsTuning(post, init, laplace=True, metric=metric, num_chains=CHAINS, pilot_samples=200,
                           chain_method=CHAIN_METHOD, on_pilot=on_pilot)
    # Only the Laplace-started metrics: the joint posterior's condition number is about 1e4 with
    # contact/offset correlations near -0.93, so the plain diag and dense starts (identity
    # metric) run to max tree depth; the first such pilot had not finished after 20 minutes.
    tuning.run(tuple(s for s in wf.metric_screen(100) if "laplace" in s.label))
    tuning.run(wf.trajectory_screen(tuning.best(args.target_ess).setting))
    table = tuning.table(args.target_ess)
    table.to_csv(out / "pilots.csv", index=False)
    log(table.to_string())
    rec = tuning.recommended(args.target_ess)
    (out / "recommended.json").write_text(json.dumps(
        {"label": rec.label, "kwargs": dict(rec.kwargs), "laplace": rec.laplace, "num_warmup": rec.num_warmup,
         "target_ess": args.target_ess, "seconds": time.time() - t0}, indent=2, default=str))
    log("recommended:", rec, f"({time.time() - t0:.0f}s)")


def stage_fit(args):
    out = OUT / "fit"
    out.mkdir(parents=True, exist_ok=True)
    cohort_stage_summary, settings = setup()
    post, models = joint_posterior(cohort_stage_summary, settings)
    init = wf.Candidates.load(OUT / "geometry" / "joint_mode_candidates.npz")
    rec = json.loads((OUT / "tune" / "recommended.json").read_text())
    nuts_setting = wf.NutsSetting(rec["label"], rec["kwargs"], laplace=rec["laplace"], num_warmup=rec["num_warmup"])
    laplace = wf.laplace_metric(hessian_twin(cohort_stage_summary, settings), init) if rec["laplace"] else None
    make = nuts_setting.make_mcmc(post.numpyro_model(), num_samples=args.chunk, num_chains=CHAINS,
                             chain_method=CHAIN_METHOD, metric=laplace)
    t0 = time.time()
    warm = wf.warmup_until(make, nuts_setting.num_warmup, wf.WarmupRule(), carry_metric=True, seed=args.seed,
                           max_warmup=MAX_WARMUP, init_params=init.init_params(CHAINS, seed=args.seed))
    t_w = time.time() - t0
    stop = wf.StopRule(rhat=args.rhat, ess=args.ess, max_samples=args.max_samples, per_element=True)
    mcmc_run = wf.sample_until(warm.mcmc, stop, seed=args.seed, extra_fields=("num_steps", "accept_prob"))
    stats, summ = mcmc_stats(mcmc_run, warm, t_w, time.time() - t0 - t_w)
    save_idata(mcmc_run.idata, out)
    summ.to_csv(out / "summary.csv")

    # Recovery, shrinkage and hyperparameters
    p = mcmc_run.idata["posterior"]
    q = lambda x: np.quantile(x, [0.05, 0.5, 0.95])
    rec_rows = []
    for n, setting in settings.items():
        for par, site in (("contact_rate", f"contact_rate_{n}"), ("extent_drift_airway", f"extent_drift_airway_{n}")):
            x = p[site].values.ravel()
            a, b, c = q(x)
            t = setting.design.truth[par]
            rec_rows.append(dict(setting=n, parameter=par, truth=t, q5=a, median=b, q95=c, in_90=bool(a <= t <= c), sd=float(x.std())))
    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(out / "recovery.csv", index=False)
    hyper = {}
    for k, prior in (("airway_drift_mean", (cohort_stage_summary.airway_drift_mean_loc, cohort_stage_summary.airway_drift_mean_scale)),
                     ("airway_drift_between_sd", (float(np.exp(cohort_stage_summary.log_between_sd_loc)), None))):
        x = p[k].values.ravel()
        hyper[k] = {"posterior_q5_50_95": list(map(float, q(x))), "posterior_sd": float(x.std()), "cohort_stage_prior": prior}
    # Single-setting posteriors for comparison (from the recovery stage, if present)
    single = {}
    for n in settings:
        f = OUT / "recovery" / n / "recovery.json"
        if f.exists():
            single[n] = json.loads(f.read_text())["recovery"]
    result = {"mcmc": stats, "recommended_setting": rec, "hyperparameters": hyper, "single_setting": single,
              "stop_rule": {"rhat": args.rhat, "ess": args.ess, "max_samples": args.max_samples, "per_element": True}}
    (out / "fit.json").write_text(json.dumps(result, indent=2, default=str))

    posterior_runs(p, models, out, args.n_runs)

    log(summ.to_string())
    log(rec_df.round(3).to_string(index=False))
    log("hyperparameters:", json.dumps(hyper, default=str))
    log("mcmc:", {k: stats[k] for k in ("draws_per_chain", "max_rhat", "min_ess_bulk", "min_ess_tail", "divergences",
                                         "mean_grad_evals_per_draw", "max_grad_evals_per_draw", "mean_accept_prob",
                                         "warmup_seconds", "sampling_seconds")})


def stage_all(args):
    """The whole joint calibration in one process, under a named config (tb_acf.sim_stage.calibrate)."""
    cfg = parse_overrides(CONFIGS[args.config], args.set)
    run_joint_calibration(cfg, OUT / (args.out or cfg.name), seed=args.seed, init=args.init, results_dir=OUT)


def stage_runs(args):
    """Posterior runs from a saved fit (results/sim_stage/fit/posterior.nc)."""
    import xarray as xr

    out = OUT / "fit"
    cohort_stage_summary, settings = setup()
    _, models = joint_posterior(cohort_stage_summary, settings)
    p = xr.open_dataset(out / "posterior.nc")
    posterior_runs(p, models, out, args.n_runs)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("geometry")
    r = sub.add_parser("recovery")
    r.add_argument("--settings", nargs="+", default=["B", "C"])
    t = sub.add_parser("tune")
    t.add_argument("--target-ess", type=float, default=400.0)
    f = sub.add_parser("fit")
    f.add_argument("--chunk", type=int, default=250)
    f.add_argument("--rhat", type=float, default=1.05)
    f.add_argument("--ess", type=float, default=200.0)
    f.add_argument("--max-samples", type=int, default=4000)
    f.add_argument("--n-runs", type=int, default=200)
    f.add_argument("--seed", type=int, default=0)
    pr = sub.add_parser("runs")
    pr.add_argument("--n-runs", type=int, default=200)
    a = sub.add_parser("all", help="the whole joint calibration in one process, under a named config")
    a.add_argument("--config", choices=sorted(CONFIGS), default="dev")
    a.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config fields, e.g. num_warmup=100 nuts.target_accept_prob=0.95")
    a.add_argument("--out", help="output folder under results/sim_stage (default: the config name)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--init", metavar="RUN", help="start the optimiser from RUN's saved mode (a folder under "
                   "results/sim_stage), skipping the lhs; falls back to the lhs if the sites differ")
    args = ap.parse_args()
    log(f"XLA_FLAGS={os.environ.get('XLA_FLAGS')!r}, devices={len(jax.devices())}")
    {"geometry": stage_geometry, "recovery": stage_recovery, "tune": stage_tune, "fit": stage_fit,
     "runs": stage_runs, "all": stage_all}[args.stage](args)


if __name__ == "__main__":
    main()