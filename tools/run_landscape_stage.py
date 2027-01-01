"""Run the landscape stage (the hierarchical fit to the cohorts) and save the results.

    pixi run python tools/run_landscape_stage.py --warmup 200 --samples 200            # a new run, new run ID
    pixi run python tools/run_landscape_stage.py --warmup 200 --samples 200 --label dev
    pixi run python tools/run_landscape_stage.py --warmup 200 --samples 200 --estimate-diagnosis-rate
    pixi run python tools/run_landscape_stage.py --warmup 200 --samples 200 --grid-size 2   # 2 x 2 pulmonary grid
    pixi run python tools/run_landscape_stage.py --run RUN_ID --resume       # finish an interrupted run
    pixi run python tools/run_landscape_stage.py --run RUN_ID --extend 200   # 200 more draws
    pixi run python tools/run_landscape_stage.py --run RUN_ID --summarise    # summaries only

Each run lives in ``results/landscape_stage/<run ID>/`` (``tb_landscape.runs``; the ID is the UTC launch
time and the short git commit). ``--run`` also accepts a folder named by hand before run IDs
(``dev_100x100``), and ``--out PATH`` writes anywhere. On M3, ``tools/m3/launch.sh`` makes the
ID and runs this script under Slurm (docs/remote-running.md).

The draws are saved as the run goes (after warm-up and every --chunk draws), so a long run can be
looked at while it runs, resumed after a timeout (``--resume``: back to the draws it was asked
for; it does nothing if the run has finished, so resubmissions can be queued in advance) and
continued if it has not converged (``--extend``). On a recent laptop (Apple silicon), 50 warm-up and
50 draws on 4 chains took 2.2 hours: about 2 hours of warm-up, then about 14 seconds per draw.

Writes to the run folder (see ``tb_landscape.landscape_stage.fit``):
    run.json                 run ID, git commit, status, and each job that worked on it
    settings.json            warm-up, draws asked for, chunk, chains, seed, NUTS settings
    draws.npz, state.pkl     every draw so far, and the sampler state (run_nuts_chunked)
    posterior.nc, sample_stats.nc    the InferenceData groups (NetCDF3)
    summary.csv         az.summary of the shared sites
    cohort_fit.csv      per cohort: its two drifts and the RMS residual of its proportion dead
    meta.json           git commit, settings, priors, fixed parameters, run time, diagnostics
"""

import argparse
import importlib.util
import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = "landscape_stage"


def _load_runs():
    """tb_landscape.runs on its own: importing the tb_landscape package starts JAX, which must wait
    until the number of CPU devices (one per chain) is set."""
    spec = importlib.util.spec_from_file_location("tb_landscape_runs", ROOT / "src" / "tb_landscape" / "tb_landscape" / "runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runs = _load_runs()
git_state, new_run_id, read_manifest, record_job, run_path, update_manifest = (
    runs.git_state, runs.new_run_id, runs.read_manifest, runs.record_job, runs.run_path, runs.update_manifest)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=50, help="draws per chain between saves (at most --samples; "
                    "draws are taken in whole chunks, so --samples and --extend round up to a multiple)")
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--estimate-diagnosis-rate", action="store_true",
                    help="estimate diagnosis_rate (the second main analysis); otherwise it is fixed at 0")
    ap.add_argument("--without-extrapulmonary", action="store_true",
                    help="no extrapulmonary disease (extrapulmonary_share 0): the cohorts' pulmonary landscape alone")
    ap.add_argument("--without-conversion", action="store_true",
                    help="leave out the C to O conversion study: the deaths and O shares alone")
    ap.add_argument("--without-reversion", action="store_true", help="leave out the O to C reversion study")
    ap.add_argument("--grid-size", type=int, default=6, choices=(2, 4, 6),
                    help="pulmonary focus rows and extent columns (default 6, the main analysis)")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--run", help="run ID (or hand-named folder) under results/landscape_stage; "
                                     "omit to start a new run with a new ID")
    where.add_argument("--out", type=Path, help="write to this folder instead")
    ap.add_argument("--label", help="optional suffix for a new run ID (letters, digits, '_', '.')")
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--resume", action="store_true", help="finish an interrupted run")
    action.add_argument("--extend", type=int, metavar="N", help="continue a saved run for N more draws")
    action.add_argument("--summarise", action="store_true", help="only rewrite the summaries of a saved run")
    args = ap.parse_args()
    continuing = args.resume or args.extend or args.summarise
    if continuing and not (args.run or args.out):
        ap.error("--resume, --extend and --summarise need --run or --out")
    if args.label and (args.run or args.out):
        ap.error("--label names a new run; it can't go with --run or --out")
    return args


def main():
    args = parse_args()
    if args.out:
        out = args.out if args.out.is_absolute() else ROOT / args.out
    else:
        out = run_path(STAGE, args.run or new_run_id(git_state()["short_commit"], args.label))
    settings_path = out / "settings.json"
    continuing = args.resume or args.extend or args.summarise
    if continuing and not settings_path.exists():
        sys.exit(f"no settings.json in {out}: nothing to continue")
    if args.resume and read_manifest(out).get("status") == "finished":
        print(f"{out.name} has finished; nothing to resume", flush=True)
        return
    settings = json.loads(settings_path.read_text()) if continuing else {
        "warmup": args.warmup, "samples": args.samples, "chunk": min(args.chunk, args.samples), "chains": args.chains,
        "seed": args.seed, "estimate_diagnosis_rate": args.estimate_diagnosis_rate,
        "without_extrapulmonary": args.without_extrapulmonary, "grid_size": args.grid_size,
        "conversion": not args.without_conversion, "reversion": not args.without_reversion}

    # One CPU device per chain, before JAX starts (on M3, Slurm gives the job one CPU per chain)
    import numpyro

    numpyro.set_host_device_count(settings["chains"])

    import numpy as np

    from tb_landscape.active_course import grid
    from tb_landscape.landscape_stage.conversion import FRIMODT_MOLLER, RAJ_NARAIN
    from tb_landscape.landscape_stage.data import load_cohorts
    from tb_landscape.landscape_stage.fit import NUTS_SETTINGS, run_nuts_chunked, save_fit
    from tb_landscape.landscape_stage.model import FIT_DT, CohortLikelihood, build_cohort_model
    from tb_landscape.io import log
    from tb_landscape.parameters import FIXED_PARAMS

    action = "resume" if args.resume else "extend" if args.extend else "summarise" if args.summarise else "start"
    now = lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    state = git_state()
    if action == "start":
        settings["nuts"] = NUTS_SETTINGS
        out.mkdir(parents=True, exist_ok=True)
        # Keep a run ID, commit or branch already recorded (by an earlier start of the same run)
        launched = read_manifest(out)
        update_manifest(out, created=now(), dirty=state["dirty"], **{k: v for k, v in {
            "run_id": out.name, "stage": STAGE, "chains": settings["chains"], "commit": state["commit"],
            "branch": state["branch"]}.items() if k not in launched})
    record_job(out, {"action": action, "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
                     "started": now(), "commit": state["commit"], "argv": sys.argv[1:]})
    update_manifest(out, status="running")
    log(f"run {out.name} ({action}), commit {state['short_commit']}{' (dirty)' if state['dirty'] else ''}, "
        f"{settings['chains']} chains, folder {out}")
    if action == "start" and state["dirty"]:
        log("WARNING: uncommitted changes, so this run's commit does not say what code ran and it can't be published "
            "(docs/remote-running.md)")

    data = load_cohorts()  # O and C cohorts
    # Without extrapulmonary disease, nobody would enter the extrapulmonary row, so it is left out
    without_ep = settings.get("without_extrapulmonary", False)
    fixed_params = {**FIXED_PARAMS, **({"extrapulmonary_share": 0.0} if without_ep else {})}
    conversion = FRIMODT_MOLLER if settings.get("conversion", False) else None  # not in runs from before the option
    reversion = RAJ_NARAIN if settings.get("reversion", False) else None  # likewise
    size = settings.get("grid_size", 6)  # runs from before the option were all 6 x 6
    likelihood = CohortLikelihood(build_cohort_model(*grid(size, size, extrapulmonary=not without_ep), fixed_params), data, dt=FIT_DT,
                                  conversion=conversion, reversion=reversion)
    counts = {s: int((data.cohort_type == s).sum()) for s in likelihood.cohort_types}
    log(f"{size} x {size} pulmonary grid, {'without' if without_ep else 'with'} extrapulmonary disease; {data.cohort_ids.size} cohorts {counts}, {data.n_observations} observations, to year {data.t_end:.0f}; conversion: {conversion.name if conversion else 'none'}; reversion: {reversion.name if reversion else 'none'}")

    run = lambda **kw: run_nuts_chunked(likelihood, out, chunk=settings["chunk"], chains=settings["chains"],
                                        nuts_settings=settings["nuts"],
                                        estimate_diagnosis_rate=settings.get("estimate_diagnosis_rate", False),
                                        log=log, **kw)
    n_done = lambda: int(np.load(out / "draws.npz")["focus_drift"].shape[1]) if (out / "draws.npz").exists() else 0
    try:
        if action == "extend":
            settings["samples"] += args.extend  # recorded first, so an interrupted extension resumes to it
            settings_path.write_text(json.dumps(settings, indent=2))
        if action == "summarise":
            draws = dict(np.load(out / "draws.npz"))
        elif action == "start" or (action == "resume" and not (out / "state.pkl").exists()):
            settings_path.write_text(json.dumps(settings, indent=2))
            if action == "resume":
                log("warm-up never finished: starting again")
            draws = run(warmup=settings["warmup"], samples=settings["samples"], seed=settings["seed"])
        elif settings["samples"] > n_done():
            log(f"{n_done()} of {settings['samples']} draws per chain done; continuing")
            draws = run(warmup=0, samples=settings["samples"] - n_done(), extend=True)
        else:
            draws = dict(np.load(out / "draws.npz"))
        meta = save_fit(draws, likelihood, out, settings=settings, fixed_params=fixed_params, root=ROOT)
    except BaseException as e:  # a Slurm timeout kills the job without an exception: status stays "running"
        update_manifest(out, status="interrupted" if isinstance(e, KeyboardInterrupt) else "failed",
                        error=f"{type(e).__name__}: {e}"[:500])
        raise
    rhat = meta["max_rhat_shared"]
    update_manifest(out, status="finished", finished=now(), n_draws_per_chain=meta["n_draws_per_chain"],
                    max_rhat_shared=rhat if np.isfinite(rhat) else None)
    log(json.dumps({k: meta[k] for k in ("runtime_seconds", "n_draws_per_chain", "divergences", "mean_steps_per_draw",
                                         "max_rhat_shared", "min_ess_bulk_shared", "max_rhat_cohort_drifts")}, indent=2))


if __name__ == "__main__":
    main()
