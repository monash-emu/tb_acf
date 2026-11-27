"""Run the cohort stage (Stage 1, the hierarchical cohort fit) and save the results.

    pixi run python tools/run_cohort_stage.py --warmup 1000 --samples 1000 --chains 4 --out results/cohort_stage/NAME

Writes to the output folder (see ``tb_acf.cohort_stage.fit.save_fit``):
    posterior.nc, sample_stats.nc, observed_data.nc   the InferenceData groups (NetCDF3)
    summary.csv         az.summary of the three hyperparameters
    airway_drift_views.csv    quantiles of the typical-cohort and new-cohort extent_drift_airway
    cohort_fit.csv      per cohort: recovered own airway_drift, residual RMS on the log scale, n obs
    meta.json           git commit, settings, fixed parameters, run time, diagnostics
"""

import argparse
import json
import time
from pathlib import Path

import numpyro

numpyro.set_host_device_count(4)  # before JAX starts: one CPU device per chain

from tb_acf.cohort_stage.data import load_cohorts
from tb_acf.cohort_stage.fit import MCMC_SETTINGS, hierarchical_model, run_nuts, save_fit
from tb_acf.cohort_stage.model import CohortLikelihood, build_cohort_model
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.active_course import grid

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = (ROOT / args.out) if not args.out.is_absolute() else args.out
    out.mkdir(parents=True, exist_ok=True)

    data = load_cohorts()  # smear-positive and smear-negative
    likelihood = CohortLikelihood(build_cohort_model(*grid(6, 6)), data)
    counts = {s: int((data.smear_status == s).sum()) for s in likelihood.statuses}
    print(f"{data.cohort_ids.size} cohorts {counts}, {data.n_observations} observations, to year {data.t_end:.0f}")
    mcmc_settings = {**MCMC_SETTINGS, "num_warmup": args.warmup, "num_samples": args.samples, "num_chains": args.chains}
    print("MCMC_SETTINGS:", mcmc_settings, flush=True)

    t0 = time.time()
    idata = run_nuts(hierarchical_model(likelihood), seed=args.seed, mcmc_settings=mcmc_settings)
    runtime = time.time() - t0
    meta = save_fit(idata, likelihood, out, mcmc_settings=mcmc_settings, seed=args.seed, runtime=runtime,
                    fixed_params=FIXED_PARAMS, root=ROOT)
    print(json.dumps({k: meta[k] for k in ("runtime_seconds", "divergences", "max_rhat", "min_ess_bulk", "min_ess_tail",
                                           "loglik_posterior", "sim_stage_priors")}, indent=2))


if __name__ == "__main__":
    main()
