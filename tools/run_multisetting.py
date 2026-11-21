"""Multi-setting calibration demo, stage by stage, with summer4's calibration workflow.

    pixi run python tools/run_multisetting.py geometry
    pixi run python tools/run_multisetting.py recovery --settings B C
    pixi run python tools/run_multisetting.py tune
    pixi run python tools/run_multisetting.py fit

Each stage writes to results/multisetting/<stage>/ (JSON summaries, CSV tables, NetCDF3
posteriors). The Stage 1 posterior is read from results/stage1/sg_1000x2500.

Chains: 4, one CPU device each (chain_method="parallel"); no stage runs more.
"""

from __future__ import annotations

import os

import numpyro

numpyro.set_host_device_count(4)  # before JAX starts: one device per chain

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from summer4.epi.calibration import workflow as wf
from tb_acf import multisetting as ms
from tb_acf.population import grid

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "multisetting"
STAGE1 = ROOT / "results" / "stage1" / "sg_1000x2500"
CHAINS = 4
CHAIN_METHOD = "parallel"
MAX_WARMUP = 800  # warmup_until doubles from num_warmup up to this


def log(*a):
    print(*a, flush=True)


def save_idata(idata, out: Path) -> None:
    """NetCDF3 via scipy (no netCDF4/h5netcdf here): bools to int8, attributes dropped."""
    out.mkdir(parents=True, exist_ok=True)
    for group in idata.children:
        ds = idata[group].to_dataset()
        ds = ds.assign({k: v.astype("int8") for k, v in ds.data_vars.items() if v.dtype == bool})
        ds.attrs = {}
        for v in ds.variables.values():
            v.attrs = {}
        ds.to_netcdf(out / f"{group}.nc", engine="scipy")


def setup():
    focus, extent = grid()
    s1 = ms.Stage1Summary.from_posterior(STAGE1)
    settings = {d.name: ms.build_setting(d, focus, extent) for d in ms.DESIGNS}
    return s1, settings


def joint_posterior(s1, settings, solver=None):
    models = {n: ms.setting_model(st, s1.new_setting_prior(), solver=solver) for n, st in settings.items()}
    return wf.NumpyroPosterior(ms.multisetting_model(models, s1), seed=0), models


def hessian_twin(s1, settings):
    """The joint posterior through DirectAdjoint: same density, supports jax.hessian."""
    return joint_posterior(s1, settings, solver=ms.hessian_solver())[0]


def truth_sites(s1, settings) -> dict:
    """The joint model's sites at the synthetic truth (hyperparameters at Stage 1 means)."""
    t = {"v_high_mean": s1.v_mean_loc, "v_high_between_sd": float(np.exp(s1.log_between_sd_loc))}
    for n, st in settings.items():
        t[f"contact_rate_{n}"] = st.design.truth["contact_rate"]
        t[f"v_high_z_{n}"] = (st.design.truth["extent_drift_high"] - t["v_high_mean"]) / t["v_high_between_sd"]
    return t


def laplace_summary(lm) -> dict:
    C = lm.covariance
    d = np.sqrt(np.diag(C))
    R = C / np.outer(d, d)
    names = list(lm.element_names)
    return {
        "sd_unconstrained": dict(zip(names, map(float, lm.std))),
        "eigenvalues": list(map(float, lm.eigenvalues)),
        "condition_number": float(lm.eigenvalues.max() / lm.eigenvalues.min()),
        "clipped": int(lm.clipped),
        "strong_correlations": [
            (names[a], names[b], float(R[a, b])) for a in range(len(d)) for b in range(a + 1, len(d)) if abs(R[a, b]) > 0.5
        ],
    }


def pipeline_to_mode(post, hess_post, m_design=256, n_starts=16, max_steps=1000, seed=0):
    """lhs -> evaluate -> optimize -> laplace_metric, with diagnostics.

    ``hess_post`` is the same posterior through a solver adjoint that supports
    second derivatives (the Laplace step's jax.hessian); ``post`` does the rest.
    """
    t0 = time.time()
    design = wf.evaluate(post, wf.lhs(post, m_design, seed=seed))
    ok = np.asarray(design.ok)
    grads = jax.jit(jax.vmap(jax.grad(post.log_density)))(design.z)
    gfin = np.all(np.stack([np.all(np.isfinite(np.asarray(v)).reshape(m_design, -1), axis=1) for v in grads.values()]), axis=0)
    run = wf.optimize(post, design.best(n_starts), max_steps=max_steps, seed=seed)
    ends = run.candidates.to_frame()
    lm = wf.laplace_metric(hess_post, run.candidates)
    best = {k: float(np.asarray(v)) for k, v in run.best_params.items()}
    ld = ends["log_density"].to_numpy(float)
    summary = {
        "design_ok_frac": float(ok.mean()),
        "design_finite_grad_frac": float(gfin.mean()),
        "design_log_density_range": [float(np.nanmin(np.asarray(design.log_density))), float(np.nanmax(np.asarray(design.log_density)))],
        "starts": int(n_starts),
        "converged": int(np.asarray(run.converged).sum()),
        "restarts": int(np.asarray(run.restarts).sum()),
        "end_log_density_range": [float(np.nanmin(ld)), float(np.nanmax(ld))],
        "starts_within_0.1_of_best": int((ld > np.nanmax(ld) - 0.1).sum()),
        "map": best,
        "laplace": laplace_summary(lm),
        "seconds": time.time() - t0,
    }
    return summary, run, lm, ends


# --- stages -----------------------------------------------------------------------------

def stage_geometry(args):
    out = OUT / "geometry"
    out.mkdir(parents=True, exist_ok=True)
    s1, settings = setup()
    pd.concat([st.observations for st in settings.values()]).to_csv(out / "observations.csv", index=False)
    result = {"stage1": s1.__dict__, "settings": {}}
    for n, st in settings.items():
        bm = ms.setting_model(st, s1.new_setting_prior())
        bmh = ms.setting_model(st, s1.new_setting_prior(), solver=ms.hessian_solver())
        summ, run, lm, ends = pipeline_to_mode(bm, bmh)
        summ["truth"] = st.design.truth
        summ["gradient_ms"] = wf.time_gradient(bm, run.candidates) * 1e3
        result["settings"][n] = summ
        ends.to_csv(out / f"optimise_ends_{n}.csv", index=False)
        log(f"[{n}] {json.dumps({k: summ[k] for k in ('design_ok_frac', 'design_finite_grad_frac', 'converged', 'starts_within_0.1_of_best', 'map', 'truth', 'gradient_ms')})}")
        log(f"     laplace: cond {summ['laplace']['condition_number']:.0f}, clipped {summ['laplace']['clipped']}, corr {summ['laplace']['strong_correlations']}")
    post, _ = joint_posterior(s1, settings)
    summ, run, lm, ends = pipeline_to_mode(post, hessian_twin(s1, settings), n_starts=8, max_steps=1500)
    summ["gradient_ms"] = wf.time_gradient(post, run.candidates) * 1e3
    summ["truth_sites"] = truth_sites(s1, settings)
    summ["log_density_at_truth"] = float(post.log_density(post.unconstrain(truth_sites(s1, settings))))
    result["joint"] = summ
    ends.to_csv(out / "optimise_ends_joint.csv", index=False)
    run.candidates.save(out / "joint_mode_candidates.npz")  # load() needs the .npz in the name
    log(f"[joint] rows in optimiser end table: {len(ends)}")
    log(ends.round(3).to_string(index=False))
    log(f"[joint] {json.dumps({k: summ[k] for k in ('design_ok_frac', 'design_finite_grad_frac', 'converged', 'starts_within_0.1_of_best', 'end_log_density_range', 'gradient_ms', 'log_density_at_truth')})}")
    log(f"[joint] MAP {json.dumps({k: round(v, 4) for k, v in summ['map'].items()})}")
    log(f"[joint] laplace: cond {summ['laplace']['condition_number']:.0f}, clipped {summ['laplace']['clipped']}, corr {summ['laplace']['strong_correlations']}")
    (out / "geometry.json").write_text(json.dumps(result, indent=2, default=str))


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


def stage_recovery(args):
    s1, settings = setup()
    for n in args.settings:
        out = OUT / "recovery" / n
        out.mkdir(parents=True, exist_ok=True)
        st = settings[n]
        bm = ms.setting_model(st, s1.new_setting_prior())
        bmh = ms.setting_model(st, s1.new_setting_prior(), solver=ms.hessian_solver())
        mode, run, lm, _ = pipeline_to_mode(bm, bmh)
        stop = wf.StopRule(rhat=1.05, ess=200, max_samples=3000)
        warm, mrun, t_w, t_s = sample_with_laplace(bm, run, lm, num_warmup=200, chunk=250, stop=stop)
        stats, summ = mcmc_stats(mrun, warm, t_w, t_s)
        save_idata(mrun.idata, out)
        summ.to_csv(out / "summary.csv")
        post = mrun.idata["posterior"]
        rows = {}
        for k in ("contact_rate", "extent_drift_high"):
            x = post[k].values.ravel()
            q = np.quantile(x, [0.05, 0.5, 0.95])
            rows[k] = {"truth": st.design.truth[k], "q5": q[0], "median": q[1], "q95": q[2],
                       "in_90%": bool(q[0] <= st.design.truth[k] <= q[2]), "posterior_sd": float(x.std())}
        prior_sd = float(s1.new_setting_prior().scale)
        rows["extent_drift_high"]["prior_sd"] = prior_sd
        div = (np.zeros(post["contact_rate"].size, bool) if mrun.diverging is None
               else np.asarray(mrun.diverging).astype(bool).ravel())
        dpost = {k: post[k].values.ravel() for k in ("contact_rate", "extent_drift_high")}
        divergent = pd.DataFrame({k: v[div] for k, v in dpost.items()})
        divergent.to_csv(out / "divergent_draws.csv", index=False)
        stats["divergent_extent_drift_high"] = sorted(map(float, np.round(divergent["extent_drift_high"], 4)))[:50]
        result = {"setting": n, "design": st.design.note, "mode": mode, "mcmc": stats, "recovery": rows}
        (out / "recovery.json").write_text(json.dumps(result, indent=2, default=str))
        log(f"[{n}] {st.design.note}")
        log(summ.to_string())
        log(pd.DataFrame(rows).T.to_string())
        log(f"[{n}] mcmc: { {k: stats[k] for k in ('draws_per_chain', 'max_rhat', 'min_ess_bulk', 'divergences', 'mean_grad_evals_per_draw', 'max_grad_evals_per_draw', 'warmup_seconds', 'sampling_seconds')} }")
        log(f"[{n}] warmup rounds: {stats['warmup_rounds']}")
        log(f"[{n}] divergent draws at extent_drift_high: {stats['divergent_extent_drift_high']}")


def stage_tune(args):
    out = OUT / "tune"
    out.mkdir(parents=True, exist_ok=True)
    s1, settings = setup()
    post, _ = joint_posterior(s1, settings)
    init = wf.Candidates.load(OUT / "geometry" / "joint_mode_candidates.npz")
    t0 = time.time()
    # tune_nuts(laplace=True) would take the Hessian through the sampling posterior's
    # reverse-only adjoint, so build NutsTuning with a metric from the Hessian twin and run
    # tune_nuts's two stages explicitly (the same calls tune_nuts makes).
    metric = wf.laplace_metric(hessian_twin(s1, settings), init)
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
    s1, settings = setup()
    post, models = joint_posterior(s1, settings)
    init = wf.Candidates.load(OUT / "geometry" / "joint_mode_candidates.npz")
    rec = json.loads((OUT / "tune" / "recommended.json").read_text())
    setting = wf.NutsSetting(rec["label"], rec["kwargs"], laplace=rec["laplace"], num_warmup=rec["num_warmup"])
    lm = wf.laplace_metric(hessian_twin(s1, settings), init) if rec["laplace"] else None
    make = setting.make_mcmc(post.numpyro_model(), num_samples=args.chunk, num_chains=CHAINS,
                             chain_method=CHAIN_METHOD, metric=lm)
    t0 = time.time()
    warm = wf.warmup_until(make, setting.num_warmup, wf.WarmupRule(), carry_metric=True, seed=args.seed,
                           max_warmup=MAX_WARMUP, init_params=init.init_params(CHAINS, seed=args.seed))
    t_w = time.time() - t0
    stop = wf.StopRule(rhat=args.rhat, ess=args.ess, max_samples=args.max_samples, per_element=True)
    mrun = wf.sample_until(warm.mcmc, stop, seed=args.seed, extra_fields=("num_steps", "accept_prob"))
    stats, summ = mcmc_stats(mrun, warm, t_w, time.time() - t0 - t_w)
    save_idata(mrun.idata, out)
    summ.to_csv(out / "summary.csv")

    # Recovery, shrinkage and hyperparameters
    p = mrun.idata["posterior"]
    q = lambda x: np.quantile(x, [0.05, 0.5, 0.95])
    rec_rows = []
    for n, st in settings.items():
        for par, site in (("contact_rate", f"contact_rate_{n}"), ("extent_drift_high", f"extent_drift_high_{n}")):
            x = p[site].values.ravel()
            a, b, c = q(x)
            t = st.design.truth[par]
            rec_rows.append(dict(setting=n, parameter=par, truth=t, q5=a, median=b, q95=c, in_90=bool(a <= t <= c), sd=float(x.std())))
    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(out / "recovery.csv", index=False)
    hyper = {}
    for k, prior in (("v_high_mean", (s1.v_mean_loc, s1.v_mean_scale)),
                     ("v_high_between_sd", (float(np.exp(s1.log_between_sd_loc)), None))):
        x = p[k].values.ravel()
        hyper[k] = {"posterior_q5_50_95": list(map(float, q(x))), "posterior_sd": float(x.std()), "stage1_prior": prior}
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


def posterior_runs(p, models, out: Path, n_runs: int) -> None:
    """Prevalence, mortality and far-advanced share per setting, from n_runs thinned draws."""
    rows = []
    idx = np.linspace(0, p.sizes["chain"] * p.sizes["draw"] - 1, n_runs).astype(int)
    for n, bm in models.items():
        draws = {"contact_rate": p[f"contact_rate_{n}"].values.ravel()[idx],
                 "extent_drift_high": p[f"extent_drift_high_{n}"].values.ravel()[idx]}
        pr = bm.posterior_runs(draws, n=None)
        for scenario, frame in pr.quantiles().items():
            keep = [c for c in frame.columns if c[0] in ("prevalence_per_100k", "tb_mortality_per_100k", "far_advanced_share")]
            f = frame[keep].copy()
            f.columns = [f"{a}|{b}" for a, b in f.columns]
            f = f.reset_index().rename(columns={f.index.name or "index": "time"})
            f.insert(0, "scenario", scenario)
            f.insert(0, "setting", n)
            rows.append(f)
    if rows:
        pd.concat(rows).to_csv(out / "posterior_runs_quantiles.csv", index=False)
    log(f"posterior runs: {n_runs} draws per setting -> {out / 'posterior_runs_quantiles.csv'}")


def stage_runs(args):
    """Posterior runs from a saved fit (results/multisetting/fit/posterior.nc)."""
    import xarray as xr

    out = OUT / "fit"
    s1, settings = setup()
    _, models = joint_posterior(s1, settings)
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
    args = ap.parse_args()
    log(f"XLA_FLAGS={os.environ.get('XLA_FLAGS')!r}, devices={len(jax.devices())}")
    {"geometry": stage_geometry, "recovery": stage_recovery, "tune": stage_tune, "fit": stage_fit, "runs": stage_runs}[args.stage](args)


if __name__ == "__main__":
    main()
