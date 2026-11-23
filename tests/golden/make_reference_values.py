"""Re-record the regression reference values from the current code.

Run from the repo root: pixi run python tests/golden/make_reference_values.py

Rewrites tests/golden/reference_values.json in place. It keeps the inputs of the existing file (the
points at which likelihoods and gradients are evaluated, and the frozen cohort-stage summary) and
recomputes every model output from the current code, through the same calls that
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
from tb_acf.cohort_stage.data import load_cohorts
from tb_acf.cohort_stage.model import CohortLikelihood, build_cohort_model
from tb_acf.cohort_stage.summary import CohortStageSummary
from tb_acf.inspect import flow_edge_label_pairs
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.demo import DESIGNS, truth_sites
from tb_acf.sim_stage.equilibrium import equilibrium_state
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


# --- cohort stage -------------------------------------------------------------------------
cohort = CohortLikelihood(build_cohort_model(*grid(6, 6)), load_cohorts("positive"))
data = cohort.data
cs_old = old["cohort_stage"]
loglik = []
for case in cs_old["loglik"]:
    f = lambda x: cohort.loglik({"airway_drift_mean": x[0], "airway_drift_between_sd": x[1], "cohort_obs_log_sd": x[2]})
    v, g = jax.value_and_grad(f)(jnp.asarray(case["point"]))
    loglik.append({"point": case["point"], "value": float(v), "grad": arr(g)})
cohort_stage = {
    "cohort_ids": [int(i) for i in data.cohort_ids],
    "n_observations": int(data.n_observations),
    "log_observed_masked_sum": float(np.where(data.observed_mask, data.log_observed, 0.0).sum()),
    "grid_log_curves": arr(cohort.grid_log_curves()),
    "cohort_curve_0.08": arr(cohort.curve(0.08)),
    "open_start_0.08": arr(cohort.model.smear_positive_start(cohort.model.params(0.08))),
    "loglik": loglik,
}

# --- sim stage ----------------------------------------------------------------------------
ss_old = old["sim_stage"]
population_model = build_population_model(*grid(6, 6))
compiled, outputs = population_model.compiled, population_model.outputs

p = {**FIXED_PARAMS, "contact_rate": 45.0, "extent_drift_airway": 0.0}
res = outputs.evaluate(compiled.run(p, save=outputs.plan(), t0=0.0, t1=100.0, dt=0.2), p)
times = np.array([0.2, 10.0, 50.0, 100.0])
seed_run = {name: arr(np.asarray(res[name].at_times(times).values).ravel()) for name in ss_old["seed_run_45_0"]}
vector_field_initial = arr(compiled.vector_field(0.0, compiled.initial_state(p), p).data)

p_eq = {**FIXED_PARAMS, "contact_rate": 50.0, "extent_drift_airway": -0.07}
eq = equilibrium_state(compiled, p_eq)
other = {**p_eq, "contact_rate": 60.0, "extent_drift_airway": 0.1}

summary = CohortStageSummary(*ss_old["stage1_summary"], "golden")
prior = summary.new_setting_prior()

settings_ref = {}
for key, case_old in ss_old["settings"].items():
    size, start, name = key.split("/")
    k = int(size.split("x")[0])
    design = next(d for d in DESIGNS if d.name == name)
    setting = build_setting(design, *grid(k, k), start)
    model = setting_model(setting, prior)
    f = jax.jit(jax.value_and_grad(lambda x: model.log_likelihood({"contact_rate": x[0], "extent_drift_airway": x[1]})))
    cases = []
    for case in case_old["loglik"]:
        v, g = f(jnp.asarray(case["point"]))
        cases.append({"point": case["point"], "value": float(v), "grad": arr(g)})
    settings_ref[key] = {
        "run_kwargs": {kk: float(vv) for kk, vv in setting.run_kwargs.items()},
        "true": arr(setting.observations["true"]),
        "observed": arr(setting.observations["observed"]),
        "loglik": cases,
    }

settings = {d.name: build_setting(d, *grid(4, 4), "equilibrium") for d in DESIGNS}
post, _ = joint_posterior(summary, settings, likelihood="callback")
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
    "equilibrium_50_-0.07": arr(eq.data),
    "vector_field_at_eq_other_params": arr(compiled.vector_field(0.0, eq, other).data),
    "stage1_summary": ss_old["stage1_summary"],
    "new_setting_prior": [float(prior.loc), float(prior.scale)],
    "settings": settings_ref,
    "joint_4x4_eq": joint,
}

PATH.write_text(json.dumps({"commit": describe(), "cohort_stage": cohort_stage, "sim_stage": sim_stage}, indent=1) + "\n")
print("wrote", PATH)
