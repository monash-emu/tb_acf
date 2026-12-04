"""Re-record the regression reference values from the current code.

Run from the repo root: pixi run python tests/golden/make_reference_values.py

Rewrites tests/golden/reference_values.json in place. Its inputs (the points at which likelihoods
and gradients are evaluated, and the frozen cohort-stage summary) are set here, and every model
output is recomputed from the current code, through the same calls that
tests/test_regression.py makes. Names and vector layouts are the current ones, so the test's
renaming and reordering are the identity on the new file.

Run it only after a deliberate model change, and say why in the commit message. The previous
baseline (bd2f213, before the restructure, written by make_reference_values_bd2f213.py) is in git
history.
"""

import json
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from summer4.epi.calibration import workflow as wf
from tb_acf.active_course import grid
from tb_acf.calibration.mode import newton_modes
from numpyro.infer.util import log_density
from tb_acf.cohort_stage.data import load_cohorts
from tb_acf.cohort_stage.fit import INIT_VALUES, hierarchical_model
from tb_acf.cohort_stage.model import CohortLikelihood, build_cohort_model
from tb_acf.cohort_stage.summary import CohortStageSummary
from tb_acf.inspect import flow_edge_label_pairs
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.demo import DESIGNS, truth_sites
from tb_acf.sim_stage.joint import joint_posterior
from tb_acf.sim_stage.model import build_population_model
from tb_acf.sim_stage.settings import build_setting, setting_model

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "tests" / "golden" / "reference_values.json"
old = json.loads(PATH.read_text())


def arr(x):
    return np.asarray(x, dtype=float).tolist()


def describe():
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return run("describe", "--always", "--dirty")


# --- Stage 1 -------------------------------------------------------------------------
# Inputs (chosen when Stage 1 became the hierarchical per-cohort model): shared natural
# history for the curves, drifts at which to record them, and points of the hierarchical model
cohort = CohortLikelihood(build_cohort_model(*grid(6, 6)), load_cohorts())
data = cohort.data
n = data.cohort_ids.size
COHORT_NH = {"extent_diffusion": 0.04, "focus_diffusion": 0.016, "focus_drift": 0.038, "extent_drift_closed": -1.3,
             "background_mortality_rate": 0.0085}
DRIFTS = [-0.5, 0.0, 0.5, 0.7, 1.0, 1.5]
POINTS = [
    {**INIT_VALUES, "z": np.linspace(-1.5, 1.5, n)},
    {"extent_drift_open_mean": 0.71, "extent_drift_open_sd": 0.16, "extent_drift_closed_mean": -1.3, "extent_drift_closed_sd": 0.2,
     "overdispersion": 0.005, "open_share_overdispersion": 0.1, "log_extent_diffusion": np.log(0.038), "log_focus_diffusion": np.log(0.016), "focus_drift": 0.038,
     "z": np.cos(np.arange(n))},
]
model = hierarchical_model(cohort)
log_density_cases = []
for point in POINTS:
    params = {k: jnp.asarray(v, dtype=float) for k, v in point.items()}
    v, g = jax.value_and_grad(lambda q: log_density(model, (), {}, q)[0])(params)
    log_density_cases.append({"params": {k: arr(x) if np.ndim(x) else float(x) for k, x in point.items()},
                              "value": float(v), "grad": {k: arr(x) if np.ndim(x) else float(x) for k, x in g.items()}})
cohort_stage = {
    "cohort_ids": [int(i) for i in data.cohort_ids],
    "n_observations": int(data.n_observations),
    "deaths_sum": float(data.deaths.sum()),
    "at_risk_sum": float(data.at_risk.sum()),
    "background_mortality": arr(data.background_mortality),
    "nh": COHORT_NH,
    "drifts": DRIFTS,
    "curves": {s: arr(cohort.curves(jnp.asarray(DRIFTS), s, COHORT_NH)) for s in cohort.cohort_types},
    "start_0.71": {s: arr(cohort.model.start(cohort.model.params(0.71, COHORT_NH), s)) for s in cohort.cohort_types},
    "log_density": log_density_cases,
}

# --- Stage 2 ----------------------------------------------------------------------------
ss_old = old["sim_stage"]
population_model = build_population_model(*grid(6, 6))
compiled, outputs = population_model.compiled, population_model.outputs

p = {**FIXED_PARAMS, "contact_rate": 45.0, "extent_drift_open": 0.0}
res = outputs.evaluate(compiled.run(p, save=outputs.plan(), t0=0.0, t1=100.0, dt=0.2), p)
times = np.array([0.2, 10.0, 50.0, 100.0])
seed_run = {name: arr(np.asarray(res[name].at_times(times).values).ravel()) for name in ss_old["seed_run_45_0"]}
vector_field_initial = arr(compiled.vector_field(0.0, compiled.initial_state(p), p).data)

# The frozen cohort-stage summary (rounded from results/cohort_stage/nuts_200x200), and the points at
# which each setting's likelihood is recorded: its truth, and 10% more transmission with faster drift
STAGE1_SUMMARY = [0.71, 0.092, -1.92, 0.466, 0.18]
summary = CohortStageSummary(*STAGE1_SUMMARY, "golden")
prior = summary.new_setting_prior()

settings_ref = {}
for key_old, case_old in ss_old["settings"].items():
    parts = key_old.split("/")  # "4x4/A", or "4x4/seed/A" from before the equilibrium start was removed
    if len(parts) == 3 and parts[1] != "seed":
        continue
    size, name = parts[0], parts[-1]
    key = f"{size}/{name}"
    k = int(size.split("x")[0])
    design = next(d for d in DESIGNS if d.name == name)
    setting = build_setting(design, *grid(k, k))
    model = setting_model(setting, prior)
    f = jax.jit(jax.value_and_grad(lambda x: model.log_likelihood({"contact_rate": x[0], "extent_drift_open": x[1]})))
    c, v0 = design.truth["contact_rate"], design.truth["extent_drift_open"]
    cases = []
    for point in ([c, v0], [1.1 * c, v0 + 0.05]):
        v, g = f(jnp.asarray(point))
        cases.append({"point": point, "value": float(v), "grad": arr(g)})
    settings_ref[key] = {
        "run_kwargs": {kk: float(vv) for kk, vv in setting.run_kwargs.items() if kk != "solver"},
        "true": arr(setting.observations["true"]),
        "observed": arr(setting.observations["observed"]),
        "loglik": cases,
    }

settings = {d.name: build_setting(d, *grid(4, 4)) for d in DESIGNS}
post, _ = joint_posterior(summary, settings)
truth = truth_sites(summary, settings)
ld, grad = jax.value_and_grad(post.log_density)(post.unconstrain(truth))
design = wf.evaluate(post, wf.lhs(post, 16, seed=0))
ends, laplace, _ = newton_modes(post, design.best(2), max_iter=30)
joint = {
    "truth_sites": {name: arr(v) if np.ndim(v) else float(v) for name, v in truth.items()},
    "log_density_at_truth": float(ld),
    "grad_at_truth": {name: arr(v) if np.ndim(v) else float(v) for name, v in grad.items()},
    "lhs16_log_density": arr(design.log_density),
    "laplace_sites": list(laplace.element_names),
    "newton_best2": [
        {"converged": bool(e["converged"]), "log_density": float(e["log_density"]), "x": arr(e["x"])} for e in ends
    ],
    "laplace_cov": arr(laplace.covariance),
}

sim_stage = {
    "labels_6x6": list(compiled.pmap.labels()),
    "edges_6x6": {name: [list(e) for e in flow_edge_label_pairs(compiled, name)] for name in compiled.flows},
    "seed_run_45_0": seed_run,
    "vector_field_initial_45_0": vector_field_initial,
    "stage1_summary": STAGE1_SUMMARY,
    "new_setting_prior": [float(prior.loc), float(prior.scale)],
    "settings": settings_ref,
    "joint_4x4": joint,
}

PATH.write_text(json.dumps({"commit": describe(), "cohort_stage": cohort_stage, "sim_stage": sim_stage}, indent=1) + "\n")
print("wrote", PATH)
