"""Run the cohort stage (the hierarchical cohort fit) and save the results.

    pixi run python tools/run_cohort_stage.py --warmup 200 --samples 200 --out results/cohort_stage/NAME
    pixi run python tools/run_cohort_stage.py --extend 200 --out results/cohort_stage/NAME   # 200 more draws
    pixi run python tools/run_cohort_stage.py --summarise --out results/cohort_stage/NAME    # summaries only

The draws are saved as the run goes (after warm-up and every --chunk draws), so a long run can be
looked at while it runs and continued if it has not converged. On a recent laptop, 100 warm-up
and 100 draws on 4 chains took 4.2 hours, 3.2 of them warm-up (results/cohort_stage/dev_100x100).

Writes to the output folder (see ``tb_acf.cohort_stage.fit``):
    draws.npz, state.pkl     every draw so far, and the sampler state (run_nuts_chunked)
    posterior.nc, sample_stats.nc    the InferenceData groups (NetCDF3)
    summary.csv         az.summary of the shared sites
    cohort_fit.csv      per cohort: its two drifts and the RMS residual of its proportion dead
    meta.json           git commit, settings, priors, fixed parameters, run time, diagnostics
"""

import argparse
import json
from pathlib import Path

import numpyro

numpyro.set_host_device_count(4)  # before JAX starts: one CPU device per chain

import numpy as np

from tb_acf.active_course import grid
from tb_acf.cohort_stage.data import load_cohorts
from tb_acf.cohort_stage.fit import NUTS_SETTINGS, run_nuts_chunked, save_fit
from tb_acf.cohort_stage.model import CohortLikelihood, build_cohort_model
from tb_acf.io import log
from tb_acf.parameters import FIXED_PARAMS

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=50, help="draws per chain between saves")
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extend", type=int, metavar="N", help="continue a saved run for N more draws")
    ap.add_argument("--summarise", action="store_true", help="only rewrite the summaries of a saved run")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = (ROOT / args.out) if not args.out.is_absolute() else args.out

    data = load_cohorts()  # O and C cohorts
    likelihood = CohortLikelihood(build_cohort_model(*grid(6, 6)), data)
    counts = {s: int((data.cohort_type == s).sum()) for s in likelihood.cohort_types}
    log(f"{data.cohort_ids.size} cohorts {counts}, {data.n_observations} observations, to year {data.t_end:.0f}")

    settings_path = out / "settings.json"
    if args.summarise:
        draws = dict(np.load(out / "draws.npz"))
        settings = json.loads(settings_path.read_text())
    elif args.extend:
        settings = json.loads(settings_path.read_text())
        draws = run_nuts_chunked(likelihood, out, warmup=0, samples=args.extend, chunk=args.chunk,
                                 chains=settings["chains"], extend=True, log=log)
        settings["samples"] += args.extend
    else:
        settings = {"warmup": args.warmup, "samples": args.samples, "chunk": args.chunk, "chains": args.chains,
                    "seed": args.seed, "nuts": NUTS_SETTINGS}
        out.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps(settings, indent=2))
        draws = run_nuts_chunked(likelihood, out, warmup=args.warmup, samples=args.samples, chunk=args.chunk,
                                 chains=args.chains, seed=args.seed, log=log)
    settings_path.write_text(json.dumps(settings, indent=2))
    meta = save_fit(draws, likelihood, out, settings=settings, fixed_params=FIXED_PARAMS, root=ROOT)
    log(json.dumps({k: meta[k] for k in ("runtime_seconds", "n_draws_per_chain", "divergences", "mean_steps_per_draw",
                                         "max_rhat_shared", "min_ess_bulk_shared", "max_rhat_cohort_drifts")}, indent=2))


if __name__ == "__main__":
    main()
