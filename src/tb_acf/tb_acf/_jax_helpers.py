"""JAX and numpyro workarounds (tier 2: numerical plumbing, not part of the method)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from summer4.epi import BayesianModel


class CallbackLikelihood:
    """A ``BayesianModel``'s ``log_likelihood``, compiled once and called through a host callback.

    ``value_and_grad`` of the likelihood is compiled on its own, at construction. Inside a
    jitted program (NUTS's warm-up and sampling, Newton, lhs evaluation) the likelihood is
    an opaque ``pure_callback`` with a custom VJP that returns the stored gradient, so those
    programs don't inline the model and each compiles in seconds. The cost is a host
    round trip per call, and every call runs on CPU device 0. Only first derivatives:
    ``jax.hessian`` through it fails, so take an exact Hessian from the model itself.
    """

    def __init__(self, bayesian_model: BayesianModel, names=("contact_rate", "extent_drift_airway")):
        self.names = tuple(names)
        n = len(self.names)
        self.value_and_grad = jax.jit(jax.value_and_grad(
            lambda x: bayesian_model.log_likelihood({k: x[i] for i, k in enumerate(self.names)})))
        jax.block_until_ready(self.value_and_grad(jnp.asarray(
            [float(bayesian_model.fixed_params[k]) for k in self.names], jnp.float64)))  # compile now
        vg = self.value_and_grad
        shapes = (jax.ShapeDtypeStruct((), jnp.float64), jax.ShapeDtypeStruct((n,), jnp.float64))

        def host(x):
            v, g = vg(np.asarray(x))
            return np.asarray(v), np.asarray(g)

        def call(x):
            return jax.pure_callback(host, shapes, x, vmap_method="sequential")

        @jax.custom_vjp
        def ll(x):
            return call(x)[0]

        def ll_bwd(g, ct):
            return (ct * g,)

        ll.defvjp(call, ll_bwd)
        self._ll = ll

    def log_likelihood(self, draws) -> jax.Array:
        return self._ll(jnp.stack([jnp.asarray(draws[k], jnp.float64) for k in self.names]))


def hessian_solver():
    """The default solver with diffrax's DirectAdjoint, for second derivatives.

    The default adjoint (RecursiveCheckpointAdjoint) is reverse-mode only, so jax.hessian
    (forward over reverse, as in summer4's laplace_metric) fails through it. DirectAdjoint
    supports both modes at a higher cost, so use it for the Laplace step only.
    """
    import diffrax
    from summer4.solvers import Diffrax

    return Diffrax(diffrax.Tsit5(), stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-9),
                   adjoint=diffrax.DirectAdjoint())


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
