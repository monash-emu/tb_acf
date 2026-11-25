"""Record reference values from the code at commit bd2f213 (before the restructure).

Run from the repo root: pixi run python <this file>
Writes tests/golden/reference_values.json.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "tools"))
import run_multisetting as rm  # sets 4 host devices before JAX starts

import jax
import jax.numpy as jnp
import numpy as np
import nbformat
import numpyro
from numpyro.infer import MCMC, NUTS

from summer4.epi.calibration import workflow as wf
from tb_acf import multisetting as ms
from tb_acf.inspect import flow_edge_label_pairs
from tb_acf.population import FIXED_PARAMS, build_population_model, grid

jax.config.update("jax_enable_x64", True)
G = {"commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}


def arr(x):
    return np.asarray(x, dtype=float).tolist()


# ---------------- cohort stage (Stage 1), from notebook 01's own cells ----------------
nb = nbformat.read(ROOT / "notebooks" / "01-TBModel.ipynb", as_version=4)
ns = {"display": print}
cwd = os.getcwd()
os.chdir(ROOT / "notebooks")
for i in (1, 3, 5, 9, 11):
    exec(compile(nb.cells[i].source, f"cell[{i}]", "exec"), ns)
os.chdir(cwd)

c = {}
c["cohort_ids"] = [int(i) for i in ns["cohort_ids"]]
c["n_observations"] = int(ns["observed_mask"].sum())
c["log_observed_masked_sum"] = float(np.where(ns["observed_mask"], ns["log_observed"], 0.0).sum())
c["grid_log_curves"] = arr(ns["grid_log_curves"]())
c["cohort_curve_0.08"] = arr(ns["cohort_curve"](0.08))
p_nh = {**ns["nh_fixed"], "extent_drift_high": 0.08}
c["open_start_0.08"] = arr(ns["open_cohort_start"](p_nh))
c["loglik"] = []
for hp in ((0.07, 0.14, 0.25), (0.2, 0.3, 0.4), (-0.1, 0.05, 0.6)):
    f = lambda x: ns["cohort_loglik"]({"v_high_mean": x[0], "v_high_between_sd": x[1], "cohort_sd": x[2]})
    v, g = jax.value_and_grad(f)(jnp.asarray(hp))
    c["loglik"].append({"point": list(hp), "value": float(v), "grad": arr(g)})


def stage1_model():
    p = ns["sample_cohort_hyperparameters"]()
    numpyro.factor("cohorts", ns["cohort_loglik"](p))


mcmc = MCMC(NUTS(stage1_model), num_warmup=30, num_samples=30, num_chains=1, chain_method="sequential", progress_bar=False)
mcmc.run(jax.random.PRNGKey(0))
c["short_nuts_seed0_30x30"] = {k: arr(v) for k, v in mcmc.get_samples().items()}
G["cohort_stage"] = c

# ---------------- sim stage (Stage 2) ----------------
s = {}
focus, extent = grid(6, 6)
pm = build_population_model(focus, extent)
s["labels_6x6"] = list(pm.compiled.pmap.labels())
s["edges_6x6"] = {name: [list(e) for e in flow_edge_label_pairs(pm.compiled, name)] for name in pm.compiled.flows}
p = {**FIXED_PARAMS, "contact_rate": 45.0, "extent_drift_high": 0.0}
run = pm.compiled.run(p, save=pm.outputs.plan(), t0=0.0, t1=100.0, dt=0.2)
res = pm.outputs.evaluate(run, p)
times = np.array([0.2, 10.0, 50.0, 100.0])
s["seed_run_45_0"] = {o: arr(np.asarray(res[o].at_times(times).values).ravel())
                      for o in ("prevalence_per_100k", "tb_mortality_per_100k", "far_advanced_share", "incidence", "population")}
y0 = pm.compiled.initial_state(p)
s["vector_field_initial_45_0"] = arr(pm.compiled.vector_field(0.0, y0, p).data)
p_eq = {**FIXED_PARAMS, "contact_rate": 50.0, "extent_drift_high": -0.07}
eq = ms.equilibrium_state(pm.compiled, p_eq)
s["equilibrium_50_-0.07"] = arr(eq.data)
s["vector_field_at_eq_other_params"] = arr(pm.compiled.vector_field(0.0, eq, {**p_eq, "contact_rate": 60.0, "extent_drift_high": 0.1}).data)

stage1 = ms.Stage1Summary(0.0743, 0.0229, float(np.log(0.138)), 0.129, 0.1, "golden")
s["stage1_summary"] = [stage1.v_mean_loc, stage1.v_mean_scale, stage1.log_between_sd_loc, stage1.log_between_sd_scale, stage1.correlation]
prior = stage1.new_setting_prior()
s["new_setting_prior"] = [float(prior.loc), float(prior.scale)]

settings_out = {}
for k in (4, 6):
    fo, ex = grid(k, k)
    for start in ("seed", "equilibrium"):
        if k == 6 and start == "seed":
            continue
        for d in ms.DESIGNS:
            st = ms.build_setting(d, fo, ex, start)
            bm = ms.setting_model(st, prior)
            f = jax.jit(jax.value_and_grad(lambda x: bm.log_likelihood({"contact_rate": x[0], "extent_drift_high": x[1]})))
            pts = [(d.truth["contact_rate"], d.truth["extent_drift_high"]),
                   (d.truth["contact_rate"] * 1.1, d.truth["extent_drift_high"] + 0.05)]
            lls = []
            for pt in pts:
                v, g = f(jnp.asarray(pt))
                lls.append({"point": list(pt), "value": float(v), "grad": arr(g)})
            settings_out[f"{k}x{k}/{start}/{d.name}"] = {
                "run_kwargs": {kk: float(vv) for kk, vv in st.run_kwargs.items()},
                "observed": arr(st.observations["observed"]),
                "true": arr(st.observations["true"]),
                "loglik": lls,
            }
s["settings"] = settings_out

# joint posterior, 4x4 equilibrium start, callback likelihood (the dev_eq path)
s1g, settings = stage1, {d.name: ms.build_setting(d, *grid(4, 4), "equilibrium") for d in ms.DESIGNS}
post, models = rm.joint_posterior(s1g, settings, likelihood="callback")
truth = rm.truth_sites(s1g, settings)
z = post.unconstrain(truth)
ld, gz = jax.value_and_grad(post.log_density)(z)
s["joint_4x4_eq"] = {"truth_sites": truth, "log_density_at_truth": float(ld),
                     "grad_at_truth": {kk: float(vv) for kk, vv in gz.items()}}
design = wf.evaluate(post, wf.lhs(post, 16, seed=0))
s["joint_4x4_eq"]["lhs16_log_density"] = arr(design.log_density)
ends, lm, starts = rm.newton_modes(post, design.best(2), max_iter=30)
s["joint_4x4_eq"]["newton_best2"] = [{"log_density": e["log_density"], "iterations": e["iterations"],
                                      "converged": bool(e["converged"]), "x": arr(e["x"])} for e in ends]
s["joint_4x4_eq"]["laplace_cov"] = arr(lm.covariance)
s["joint_4x4_eq"]["laplace_sites"] = list(lm.element_names)
G["sim_stage"] = s

out = ROOT / "tests" / "golden"
out.mkdir(exist_ok=True)
(out / "reference_values.json").write_text(json.dumps(G, indent=1))
print("written", out / "reference_values.json")
