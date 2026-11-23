"""Starting a setting at its endemic equilibrium, for each parameter draw."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from summer4.epi import BayesianModel
from summer4.jax.propertydata import PropertyData


EQUILIBRIUM_ITERATIONS = 25  # converged to |dy/dt| < 1e-11 over the prior range; 15 is not (7e-5)


def equilibrium_state(compiled, params, iterations: int = EQUILIBRIUM_ITERATIONS) -> PropertyData:
    """The equilibrium the model reaches from its initial population, at ``params``.

    Pseudo-transient continuation: implicit-Euler steps ``y += (I/h - J)^-1 dy/dt`` from the
    initial population, ``h`` doubling from half a year. Implicit Euler keeps the total
    population and follows the dynamics, so it lands on the attracting equilibrium: endemic
    where TB persists, disease-free where it dies out (as a long solve would). The gradient
    with respect to ``params`` comes from the implicit function theorem (``lax.custom_root``)
    on ``dy/dt + (N - sum y) / n``, which pins the total so the Jacobian is not singular.
    Traceable: use it inside jit and grad.
    """
    pmap = compiled.pmap
    y_seed = compiled.initial_state(params).data
    n = y_seed.shape[-1]
    total = jnp.sum(y_seed)

    def field_(y):
        return compiled.vector_field(0.0, PropertyData(pmap, y), params).data

    def pinned(y):
        return field_(y) + (total - jnp.sum(y)) / n

    def solve(_, y0):
        def step(carry, _):
            y, h = carry
            J = jax.jacfwd(field_)(y)
            return (y + jnp.linalg.solve(jnp.eye(n) / h - J, field_(y)), 2.0 * h), None

        (y, _), _ = jax.lax.scan(step, (y0, 0.5), None, length=iterations)
        return y

    def tangent_solve(g, b):
        return jnp.linalg.solve(jax.jacfwd(g)(jnp.zeros_like(b)), b)

    return PropertyData(pmap, jax.lax.custom_root(pinned, y_seed, solve, tangent_solve))


# CompiledModel is static (hashable by digest), so it goes in as a static argument
_equilibrium_state_jit = jax.jit(equilibrium_state, static_argnums=(0, 2))


class EquilibriumStartModel(BayesianModel):
    """A ``BayesianModel`` whose run starts from :func:`equilibrium_state` at each draw's parameters.

    Overrides ``BayesianModel._resolve_y0`` (summer4 has no hook for a parameter-dependent
    ``y0``). summer4's ``posterior_runs`` does not call it, so it would start from the seed:
    use :func:`simulate` for forward runs instead.
    """

    def _resolve_y0(self, params):
        return equilibrium_state(self.compiled, params)
