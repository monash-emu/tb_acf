"""Multi-setting calibration demo, stage by stage, with summer4's calibration workflow.

    pixi run python tools/run_multisetting.py geometry
    pixi run python tools/run_multisetting.py recovery --settings B C
    pixi run python tools/run_multisetting.py tune
    pixi run python tools/run_multisetting.py fit
    pixi run python tools/run_multisetting.py all --config dev [--init dev] [--set grid=4 ...]
    pixi run python tools/run_multisetting.py all --config dev_eq   # equilibrium start, likelihood via callbacks

``all`` runs the whole joint calibration in one process under a named Config ("dev" for
fast iteration, "report" for reported results); see docs/multisetting-demo.md section 6.

Each stage writes to results/multisetting/<stage>/ (JSON summaries, CSV tables, NetCDF3
posteriors). The Stage 1 posterior is read from results/stage1/sg_1000x2500.

Chains: 4, one CPU device each (parallel chains through CachedPmap); no stage runs more.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpyro

numpyro.set_host_device_count(4)  # before JAX starts: one device per chain

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace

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


class CachedPmap:
    """numpyro ``chain_method``: parallel chains (``jax.pmap``) without a recompile per run.

    numpyro's ``chain_method="parallel"`` calls ``pmap(partial(...))`` on a new partial at every
    ``MCMC.run``, so each ``sample_until`` chunk re-traces and recompiles the whole sampler
    (measured: about 27 s per call on the 6 x 6 model, whether it draws 2 draws or 50). This
    keeps one pmapped function per MCMC object and per everything numpyro reads while
    tracing (collected fields, collection window, warm-up length), so later chunks reuse the
    compiled program. A change of input structure (first run vs a warmed-up state) still
    retraces, through pmap's own cache.
    """

    def __init__(self):
        self._fns = {}

    def __call__(self, fn):
        mcmc = fn.func.__self__
        key = (id(mcmc), fn.keywords["collect_fields"], fn.keywords["remove_sites"],
               tuple(sorted(mcmc._collection_params.items())), mcmc.num_warmup, mcmc.num_samples,
               mcmc.thinning)
        if key not in self._fns:
            self._fns[key] = jax.pmap(fn)
        return self._fns[key]


CHAIN_METHOD = CachedPmap()
MAX_WARMUP = 800  # warmup_until doubles from num_warmup up to this


@dataclass(frozen=True)
class Config:
    """One calibration pipeline configuration for the ``all`` stage (mode -> metric -> NUTS).

    ``optimizer="newton"`` refines the best lhs points with :func:`newton_modes` and takes the
    Laplace metric from its last Hessian (``laplace`` is then ignored). ``laplace`` picks how the starting metric's Hessian is taken: ``"fd"`` by central
    differences of the ordinary reverse-mode gradient (2 x 8 gradients), ``"exact"`` by
    jax.hessian through the DirectAdjoint twin (slow to compile and run).
    ``grow_warmup`` doubles the warm-up with ``warmup_until`` until ``WarmupRule`` passes (up to
    ``max_warmup``); otherwise there is one round of ``num_warmup``.
    ``start`` is how each setting starts (``ms.START_MODES``): ``"seed"`` runs from the seed at
    time 0, ``"equilibrium"`` from the setting's equilibrium just before its observations. The
    synthetic data are simulated the same way, so fits under the two starts aren't comparable.
    ``likelihood="callback"`` compiles each setting's likelihood gradient once and calls it
    from NUTS, Newton and the lhs through a host callback, so their programs compile in
    seconds; it pays off when the likelihood is slow to compile but quick to run (the
    equilibrium start). The exact Laplace metric still goes through the inline twin.
    """

    name: str
    grid: int  # focus rows = extent columns; the synthetic data are simulated on the same grid
    lhs_points: int
    n_starts: int
    optimizer: str  # "newton" (FD-Hessian Newton, here) or "adam" (wf.optimize)
    opt_max_steps: int  # adam steps, or newton iterations
    laplace: str
    nuts: dict
    num_warmup: int
    grow_warmup: bool
    max_warmup: int
    chunk: int  # draws per chain between StopRule checks
    rhat: float
    ess: float
    max_samples: int
    n_runs: int  # posterior runs per setting
    start: str = "seed"
    likelihood: str = "inline"  # "inline", or "callback" (ms.CallbackLikelihood)


CONFIGS = {
    # Fast iteration while developing the model or trying settings.
    "dev": Config("dev", grid=6, lhs_points=64, n_starts=4, optimizer="newton", opt_max_steps=30, laplace="fd",
                  nuts={"dense_mass": True, "target_accept_prob": 0.9}, num_warmup=150,
                  grow_warmup=False, max_warmup=150, chunk=25, rhat=1.05, ess=100.0,
                  max_samples=2000, n_runs=50),
    # Results to report (AGENTS.md: R-hat <= 1.01).
    "report": Config("report", grid=6, lhs_points=256, n_starts=8, optimizer="adam", opt_max_steps=1500, laplace="exact",
                     nuts={"dense_mass": True, "target_accept_prob": 0.9}, num_warmup=200,
                     grow_warmup=True, max_warmup=800, chunk=100, rhat=1.01, ess=400.0,
                     max_samples=4000, n_runs=200),
}
# dev with the equilibrium start, its likelihood behind callbacks (docs section 6.3)
CONFIGS["dev_eq"] = replace(CONFIGS["dev"], name="dev_eq", start="equilibrium", likelihood="callback")


def parse_overrides(cfg: Config, items: list[str]) -> Config:
    """``key=value`` overrides, e.g. ``num_warmup=100`` or ``nuts.target_accept_prob=0.95``."""
    changes, nuts = {}, dict(cfg.nuts)
    for item in items:
        key, value = item.split("=", 1)
        parsed = value if value in ("fd", "exact", "newton", "adam", "inline", "callback", *ms.START_MODES) else json.loads(value)
        if key.startswith("nuts."):
            nuts[key[5:]] = parsed
        else:
            changes[key] = parsed
    return replace(cfg, nuts=nuts, **changes)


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


def setup(k: int = 6, start: str = "seed"):
    focus, extent = grid(k, k)
    s1 = ms.Stage1Summary.from_posterior(STAGE1)
    settings = {d.name: ms.build_setting(d, focus, extent, start) for d in ms.DESIGNS}
    return s1, settings


def joint_posterior(s1, settings, solver=None, likelihood="inline"):
    """The joint posterior and the per-setting BayesianModels. ``likelihood="callback"`` scores
    each setting through an ``ms.CallbackLikelihood`` (the returned models stay BayesianModels)."""
    models = {n: ms.setting_model(st, s1.new_setting_prior(), solver=solver) for n, st in settings.items()}
    scorers = models if likelihood == "inline" else {n: ms.CallbackLikelihood(bm) for n, bm in models.items()}
    return wf.NumpyroPosterior(ms.multisetting_model(scorers, s1), seed=0), models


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


class FlatDensity:
    """The posterior's log density and gradient on a flat unconstrained vector (jitted)."""

    def __init__(self, post, cand):
        from jax.flatten_util import ravel_pytree

        z = cand.z
        template = {s: np.asarray(z[s])[0] for s in sorted(z)}
        self.flat0, self.unravel = ravel_pytree(template)
        self.sites = tuple(sorted(template))
        self.shapes = {s: tuple(np.shape(template[s])) for s in self.sites}
        f = lambda v: post.log_density(self.unravel(v))
        self.value = jax.jit(f)
        self.value_and_grad = jax.jit(jax.value_and_grad(f))
        self.post = post

    def row(self, cand, i) -> np.ndarray:
        from jax.flatten_util import ravel_pytree

        return np.asarray(ravel_pytree({s: np.asarray(cand.z[s])[i] for s in self.sites})[0])

    def hessian(self, x, h=1e-4) -> np.ndarray:
        """Central differences of the reverse-mode gradient (2 x dim evaluations)."""
        g = lambda v: np.asarray(self.value_and_grad(v)[1])
        cols = [(g(x + h * e) - g(x - h * e)) / (2 * h) for e in np.eye(x.size)]
        H = np.stack(cols, axis=1)
        return 0.5 * (H + H.T)


def clipped_covariance(hessian, min_var=1e-4, max_var=25.0):
    """Inverse negative Hessian with variances clipped, as ``wf.laplace_metric`` does."""
    vals, vecs = np.linalg.eigh(-hessian)
    with np.errstate(divide="ignore"):
        raw = np.where(vals > 0, 1.0 / np.where(vals > 0, vals, 1.0), np.inf)
    var = np.clip(raw, min_var, max_var)
    clipped = int(np.sum((vals <= 0) | (raw < min_var) | (raw > max_var)))
    return (vecs * var) @ vecs.T, vals, clipped


def laplace_from_hessian(fd: FlatDensity, x, hessian):
    cov, vals, clipped = clipped_covariance(hessian)
    point = {s: np.asarray(v) for s, v in fd.unravel(x).items()}
    return wf.LaplaceMetric(sites=fd.sites, shapes=fd.shapes, mode=point, covariance=cov,
                            eigenvalues=vals, clipped=clipped)


def fd_laplace_metric(post, cand):
    """``wf.laplace_metric`` at the best candidate, with a finite-difference Hessian.

    Uses the posterior's own reverse-mode gradient, so no second adjoint, no
    forward-over-reverse compile, and no DirectAdjoint twin.
    """
    fd = FlatDensity(post, cand)
    x = fd.row(cand.best(1), 0)
    return laplace_from_hessian(fd, x, fd.hessian(x))


def newton_modes(post, cand, *, max_iter=30, tol=1e-4):
    """Damped Newton ascent from each candidate, with finite-difference Hessians.

    Each step is ``C g``, with ``C`` the clipped inverse negative Hessian (so it always goes
    uphill), halved until the log density rises. Stops when the Newton decrement
    ``g' C g / 2`` falls below ``tol``. Returns per start: final point, log density, iterations,
    converged; and the Laplace metric at the best end (its Hessian is already computed).
    """
    fd = FlatDensity(post, cand)
    ends = []
    for i in range(int(np.asarray(cand.z[fd.sites[0]]).shape[0])):
        x = fd.row(cand, i)
        f, g = (np.asarray(a) for a in fd.value_and_grad(x))
        converged, it = False, 0
        for it in range(1, max_iter + 1):
            if not np.isfinite(f):
                break
            H = fd.hessian(x)
            C = clipped_covariance(H)[0]
            step = C @ g
            if 0.5 * g @ step < tol:
                converged = True
                break
            x_new = None
            # Newton direction first; if it never goes uphill (Hessian noise far from the
            # mode), fall back to the gradient direction, capped at unit length.
            for direction in (step, g / max(1.0, float(np.linalg.norm(g)))):
                for alpha in 0.5 ** np.arange(16):
                    f_try = float(fd.value(x + alpha * direction))
                    if np.isfinite(f_try) and f_try > f:
                        x_new = x + alpha * direction
                        break
                if x_new is not None:
                    break
            if x_new is None:
                break  # no uphill step found
            x = x_new
            f, g = (np.asarray(a) for a in fd.value_and_grad(x))
        ends.append(dict(x=x, log_density=float(f), iterations=it, converged=converged, hessian=H))
    best = max(ends, key=lambda e: e["log_density"] if np.isfinite(e["log_density"]) else -np.inf)
    lm = laplace_from_hessian(fd, best["x"], best["hessian"])
    z = {s: np.stack([np.asarray(fd.unravel(e["x"])[s]) for e in ends]) for s in fd.sites}
    starts = wf.Candidates.from_z(post, z)
    return ends, lm, starts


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


OUTPUTS_TO_RUN = ("prevalence_per_100k", "tb_mortality_per_100k", "far_advanced_share")
QUANTILES = (0.025, 0.25, 0.5, 0.75, 0.975)


def equilibrium_runs(st, draws: dict) -> pd.DataFrame:
    """summer4's ``posterior_runs`` would start from the seed, so for an equilibrium start: vmap
    :func:`ms.simulate` over the draws and take the same quantiles (same CSV layout)."""
    def one(c, v):
        res = ms.simulate(st.pm, {"contact_rate": c, "extent_drift_high": v}, st.run_kwargs, "equilibrium", check=False)
        return {o: res[o].values for o in OUTPUTS_TO_RUN}
    vals = jax.jit(jax.vmap(one))(np.asarray(draws["contact_rate"]), np.asarray(draws["extent_drift_high"]))
    times = np.asarray(ms.simulate(st.pm, st.design.truth, st.run_kwargs, "equilibrium")[OUTPUTS_TO_RUN[0]].times.values)
    cols = {}
    for o in OUTPUTS_TO_RUN:
        x = np.asarray(vals[o]).reshape(len(draws["contact_rate"]), -1)
        for q in QUANTILES:
            cols[f"{o}|{q}"] = np.quantile(x, q, axis=0)
    return pd.DataFrame({"time": times, **cols})


def posterior_runs(p, models, out: Path, n_runs: int, settings=None) -> None:
    """Prevalence, mortality and far-advanced share per setting, from n_runs thinned draws."""
    rows = []
    idx = np.linspace(0, p.sizes["chain"] * p.sizes["draw"] - 1, n_runs).astype(int)
    for n, bm in models.items():
        draws = {"contact_rate": p[f"contact_rate_{n}"].values.ravel()[idx],
                 "extent_drift_high": p[f"extent_drift_high_{n}"].values.ravel()[idx]}
        if settings is not None and settings[n].start == "equilibrium":
            f = equilibrium_runs(settings[n], draws)
            f.insert(0, "scenario", "baseline")
            f.insert(0, "setting", n)
            rows.append(f)
            continue
        pr = bm.posterior_runs(draws, n=None)
        for scenario, frame in pr.quantiles().items():
            keep = [c for c in frame.columns if c[0] in OUTPUTS_TO_RUN]
            f = frame[keep].copy()
            f.columns = [f"{a}|{b}" for a, b in f.columns]
            f = f.reset_index().rename(columns={f.index.name or "index": "time"})
            f.insert(0, "scenario", scenario)
            f.insert(0, "setting", n)
            rows.append(f)
    if rows:
        pd.concat(rows).to_csv(out / "posterior_runs_quantiles.csv", index=False)
    log(f"posterior runs: {n_runs} draws per setting -> {out / 'posterior_runs_quantiles.csv'}")


def recovery_tables(p, s1, settings):
    """Per-setting recovery rows and hyperparameter summaries from a posterior dataset."""
    q = lambda x: np.quantile(x, [0.05, 0.5, 0.95])
    rows = []
    for n, st in settings.items():
        for par, site in (("contact_rate", f"contact_rate_{n}"), ("extent_drift_high", f"extent_drift_high_{n}")):
            x = p[site].values.ravel()
            a, b, c = q(x)
            t = st.design.truth[par]
            rows.append(dict(setting=n, parameter=par, truth=t, q5=a, median=b, q95=c, in_90=bool(a <= t <= c), sd=float(x.std())))
    hyper = {}
    for k, prior in (("v_high_mean", (s1.v_mean_loc, s1.v_mean_scale)),
                     ("v_high_between_sd", (float(np.exp(s1.log_between_sd_loc)), None))):
        x = p[k].values.ravel()
        hyper[k] = {"posterior_q5_50_95": list(map(float, q(x))), "posterior_sd": float(x.std()), "stage1_prior": prior}
    return pd.DataFrame(rows), hyper


def stage_all(args):
    """The whole joint calibration in one process, timed phase by phase.

    lhs -> evaluate -> optimize -> Laplace metric -> NUTS warm-up -> sample_until -> recovery
    -> posterior runs. Nothing is read from earlier stages, so a model change is picked up.
    """
    cfg = parse_overrides(CONFIGS[args.config], args.set)
    out = OUT / (args.out or cfg.name)
    out.mkdir(parents=True, exist_ok=True)
    log(f"config: {json.dumps(asdict(cfg))}")
    times, t = {}, time.time()

    def phase(name):
        nonlocal t
        times[name] = round(time.time() - t, 1)
        log(f"[{name}] {times[name]} s")
        t = time.time()

    s1, settings = setup(cfg.grid, cfg.start)
    post, models = joint_posterior(s1, settings, likelihood=cfg.likelihood)
    phase("setup")
    init = None
    if args.init and cfg.optimizer == "newton":
        prev = wf.Candidates.load(OUT / args.init / "mode.npz")
        if set(prev.sites) == set(wf.lhs(post, 2, seed=0).sites):
            init = prev
    if init is not None:
        log(f"starting from the mode saved in {args.init}; no lhs")
        starts_in = init
    else:
        if args.init:
            log(f"--init {args.init}: sites differ or optimizer is not newton; running lhs")
        design = wf.evaluate(post, wf.lhs(post, cfg.lhs_points, seed=args.seed))
        starts_in = design.best(cfg.n_starts)
    phase("lhs+evaluate")
    if cfg.optimizer == "newton":
        ends, lm, starts = newton_modes(post, starts_in, max_iter=cfg.opt_max_steps)
        ld = np.array([e["log_density"] for e in ends])
        converged = sum(e["converged"] for e in ends)
        iterations = [e["iterations"] for e in ends]
        best = starts.take(np.array([int(np.nanargmax(ld))]))
        phase("optimize")
    else:
        run = wf.optimize(post, starts_in, max_steps=cfg.opt_max_steps, seed=args.seed)
        ld = run.candidates.to_frame()["log_density"].to_numpy(float)
        converged, iterations = int(np.asarray(run.converged).sum()), None
        best = run.candidates.best(1)
        phase("optimize")
        lm = (fd_laplace_metric(post, run.candidates) if cfg.laplace == "fd"
              else wf.laplace_metric(hessian_twin(s1, settings), run.candidates))
    best.save(out / "mode.npz")  # for --init on a later run (load() needs the .npz in the name)
    phase("laplace")

    setting = wf.NutsSetting(cfg.name, cfg.nuts, laplace=True, num_warmup=cfg.num_warmup)
    make = setting.make_mcmc(post.numpyro_model(), num_samples=cfg.chunk, num_chains=CHAINS,
                             chain_method=CHAIN_METHOD, metric=lm)
    warm = wf.warmup_until(make, cfg.num_warmup, wf.WarmupRule(), carry_metric=True, seed=args.seed,
                           max_warmup=cfg.max_warmup if cfg.grow_warmup else cfg.num_warmup,
                           warn=cfg.grow_warmup, init_params=best.init_params(CHAINS, seed=args.seed))
    phase("warmup")
    stop = wf.StopRule(rhat=cfg.rhat, ess=cfg.ess, max_samples=cfg.max_samples, per_element=True)
    mrun = wf.sample_until(warm.mcmc, stop, seed=args.seed, extra_fields=("num_steps", "accept_prob"))
    phase("sampling")

    stats, summ = mcmc_stats(mrun, warm, times["warmup"], times["sampling"])
    save_idata(mrun.idata, out)
    summ.to_csv(out / "summary.csv")
    p = mrun.idata["posterior"]
    rec_df, hyper = recovery_tables(p, s1, settings)
    rec_df.to_csv(out / "recovery.csv", index=False)
    phase("summaries")
    if cfg.n_runs:
        posterior_runs(p, models, out, cfg.n_runs, settings)
    phase("posterior_runs")

    mode = {"converged": int(converged), "starts": cfg.n_starts, "iterations": iterations,
            "end_log_density_range": [float(np.nanmin(ld)), float(np.nanmax(ld))],
            "starts_within_0.1_of_best": int((ld > np.nanmax(ld) - 0.1).sum()),
            "laplace": laplace_summary(lm)}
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
    a = sub.add_parser("all", help="the whole joint calibration in one process, under a named config")
    a.add_argument("--config", choices=sorted(CONFIGS), default="dev")
    a.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config fields, e.g. num_warmup=100 nuts.target_accept_prob=0.95")
    a.add_argument("--out", help="output folder under results/multisetting (default: the config name)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--init", metavar="RUN", help="start the optimiser from RUN's saved mode (a folder under "
                   "results/multisetting), skipping the lhs; falls back to the lhs if the sites differ")
    args = ap.parse_args()
    log(f"XLA_FLAGS={os.environ.get('XLA_FLAGS')!r}, devices={len(jax.devices())}")
    {"geometry": stage_geometry, "recovery": stage_recovery, "tune": stage_tune, "fit": stage_fit,
     "runs": stage_runs, "all": stage_all}[args.stage](args)


if __name__ == "__main__":
    main()
