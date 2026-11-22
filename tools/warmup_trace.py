"""Per-iteration warm-up trace: divergences, step size, acceptance.

    pixi run python tools/warmup_trace.py GRID RUN_WITH_MODE_NPZ NUM_WARMUP...
"""
import sys, json, time
sys.path.insert(0, "tools")
import run_multisetting as rm
import numpy as np, jax
from summer4.epi.calibration import workflow as wf

grid = int(sys.argv[1]); mode_dir = sys.argv[2]; nws = [int(a) for a in sys.argv[3:]] or [150]
s1, settings = rm.setup(grid)
post, models = rm.joint_posterior(s1, settings)
best = wf.Candidates.load(rm.OUT / mode_dir / "mode.npz")
fd = rm.FlatDensity(post, best); x0 = fd.row(best, 0); lm = rm.laplace_from_hessian(fd, x0, fd.hessian(x0))
cfg = rm.CONFIGS["dev"]
for nw in nws:
    setting = wf.NutsSetting("dev", cfg.nuts, laplace=True, num_warmup=nw)
    make = setting.make_mcmc(post.numpyro_model(), num_samples=25, num_chains=4, chain_method=rm.CHAIN_METHOD, metric=lm)
    mcmc = make(nw)
    t = time.time()
    mcmc.warmup(jax.random.PRNGKey(0), collect_warmup=True, init_params=best.init_params(4, seed=0),
                extra_fields=("diverging", "adapt_state.step_size", "accept_prob", "num_steps", "potential_energy"))
    ex = mcmc.get_extra_fields(group_by_chain=True)
    div = np.asarray(ex["diverging"]); ss = np.asarray(ex["adapt_state.step_size"]); acc = np.asarray(ex["accept_prob"])
    ns = np.asarray(ex["num_steps"]); pe = np.asarray(ex["potential_energy"])
    print(f"\n=== warmup {nw} ({time.time()-t:.0f} s); divergences per chain {div.sum(1).tolist()}")
    idx = np.argwhere(div)
    print("divergent (chain, iter):", [(int(c), int(i)) for c, i in idx])
    from numpyro.infer.hmc_util import build_adaptation_schedule
    print("windows:", build_adaptation_schedule(nw))
    for i in range(nw):
        if i % 5 == 0 or div[:, i].any():
            print(f"{i:4d} ss {np.round(ss[:, i], 4).tolist()} acc {np.round(acc[:, i], 2).tolist()} steps {ns[:, i].tolist()} pe {np.round(pe[:, i], 1).tolist()} {'DIV' if div[:, i].any() else ''}")
    # where are divergent points? last samples' z
    z = mcmc.get_samples(group_by_chain=True)
    for c, i in idx:
        print("div point", int(c), int(i), {k: np.round(np.asarray(v[c, i]), 3).tolist() for k, v in z.items()})
