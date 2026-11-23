"""Prototype (not used by the pipeline): equilibrium by pseudo-transient continuation, then a short window.

    pixi run python tools/equilibrium_prototype.py GRID ITERS

Checks convergence over the prior range and times value+grad against the solve from the seed."""
import sys, time
import numpy as np, jax, jax.numpy as jnp
from summer4.jax.propertydata import PropertyData
from tb_acf.active_course import grid
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.demo import DESIGNS
from tb_acf.sim_stage.model import build_population_model

k = int(sys.argv[1]) if len(sys.argv) > 1 else 6
focus, extent = grid(k, k)
population_model = build_population_model(focus, extent)
cm = population_model.compiled
P0 = {**FIXED_PARAMS, "contact_rate": 50.0, "extent_drift_airway": 0.08}
pmap = cm.initial_state(P0).pmap
print("state size", pmap.size)
act = jnp.asarray(np.asarray(PropertyData(pmap, jnp.ones(pmap.size)).keep(population_model.state["active"]).data, bool))

def F(y, p):
    return cm.vector_field(0.0, PropertyData(pmap, y), p).data

ref = cm.run(P0, t0=0.0, t1=300.0, dt=300.0)
U_REF = jnp.log(jnp.asarray(np.asarray(getattr(ref.final_state, "data", ref.final_state))))
N = float(jnp.exp(U_REF).sum())

ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
def equilibrium(p, iters=None):
    """Pseudo-transient continuation from the seed: implicit Euler steps y += (I/h - J)^-1 F, h doubling
    from 0.5 y (and growing faster as |F| falls). Implicit Euler keeps the total, follows the dynamics
    to the attracting equilibrium. Gradient by the implicit function theorem on G = F + (N - sum y)."""
    y_seed = cm.initial_state(p).data
    n = y_seed.shape[0]
    def G(y):
        return F(y, p) + (N - jnp.sum(y)) / n
    def solve(g, y):
        def body(c, _):
            y, h = c
            f = F(y, p)
            J = jax.jacfwd(lambda z: F(z, p))(y)
            y_new = y + jnp.linalg.solve(jnp.eye(n) / h - J, f)
            return (y_new, h * 2.0), None
        (y, _), _ = jax.lax.scan(body, (y_seed, 0.5), None, length=iters or ITERS)
        return y
    def tangent_solve(g, b):
        return jnp.linalg.solve(jax.jacfwd(g)(jnp.zeros_like(b)), b)
    return jax.lax.custom_root(G, y_seed, solve, tangent_solve)

eq = jax.jit(equilibrium)
print("robustness over the prior range:")
worst = 0.0
for c in (20.0, 30.0, 40.0, 60.0, 90.0, 150.0):
    row = []
    for v in (-0.4, -0.2, 0.0, 0.2, 0.4):
        p = {**P0, "contact_rate": c, "extent_drift_airway": v}
        y = eq(p)
        r = float(jnp.max(jnp.abs(F(y, p))))
        worst = max(worst, r) if np.isfinite(r) else np.inf
        row.append(f"{float(y[act].sum()/y.sum()*1e5):7.1f}{'!' if not r < 1e-6 else ' '}")
    print(f"  c {c:5.0f}: prev at v=-0.4..0.4", " ".join(row))
print("  worst max|F|", worst)

# gradient cost: a scalar of log outputs at the setting's target times
plan = population_model.outputs.plan()
def scalar_eq_window(c, v, d, window):
    p = {**P0, "contact_rate": c, "extent_drift_airway": v}
    y0 = eq(p)
    run = cm.run(p, y0=PropertyData(pmap, y0), t0=0.0, t1=window, dt=0.2, save=plan)
    res = population_model.outputs.evaluate(run, p)
    tot = 0.0
    for spec in d.targets:
        ts = np.asarray(spec.times) - (d.t1 - window)
        tot = tot + jnp.sum(res["log_" + spec.output].at_times(ts).values)
    return tot
def scalar_seed(c, v, d):
    p = {**P0, "contact_rate": c, "extent_drift_airway": v}
    run = cm.run(p, t0=0.0, t1=d.t1, dt=0.2, save=plan)
    res = population_model.outputs.evaluate(run, p)
    tot = 0.0
    for spec in d.targets:
        tot = tot + jnp.sum(res["log_" + spec.output].at_times(np.asarray(spec.times)).values)
    return tot

def bench(f, *a):
    g = jax.jit(jax.value_and_grad(f, argnums=(0, 1)))
    out = g(*a); jax.block_until_ready(out)
    t = time.perf_counter(); n = 20
    for _ in range(n):
        jax.block_until_ready(g(*a))
    return (time.perf_counter() - t) / n * 1e3, out

for d in DESIGNS:
    window = max(spec_t for s in d.targets for spec_t in s.times) - min(spec_t for s in d.targets for spec_t in s.times)
    window = max(window, 0.2)
    c, v = jnp.asarray(d.truth["contact_rate"]), jnp.asarray(d.truth["extent_drift_airway"])
    t_seed, (val_s, g_s) = bench(lambda c, v: scalar_seed(c, v, d), c, v)
    t_eq, (val_e, g_e) = bench(lambda c, v: scalar_eq_window(c, v, d, window), c, v)
    print(f"{d.name}: seed {t_seed:6.1f} ms  val {float(val_s):.4f} grad {float(g_s[0]):+.4f},{float(g_s[1]):+.3f} | "
          f"equilibrium+{window:.0f}y {t_eq:6.1f} ms  val {float(val_e):.4f} grad {float(g_e[0]):+.4f},{float(g_e[1]):+.3f}", flush=True)
