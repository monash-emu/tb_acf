"""Age mixing for the population model's force of infection.

Symbols follow tb_macroeconomics (``tb_macro/mixing.py``). Mixing starts from the per-pair
matrix **S**: s_ij is the rate at which one particular person in age group i contacts one
particular person in group j, independent of population size (the matrix a density-dependent
model would use). Under frequency-dependent transmission, a person's contacts are spread over the
population in proportion to its composition, so the population-scaled contact matrix is

    C(t) = S diag(p(t)),        p_j(t) = N_j(t) / N(t),

c_ij(t) being the rate at which a person in group i contacts anyone in group j. C changes over
time with the age structure even though S does not. The force of infection on group i is then

    lambda_i(t) = beta * sum_j c_ij(t) * I_j(t) / N_j(t) = (beta / N(t)) * sum_j s_ij I_j(t),

with beta the parameter ``contact_rate`` and I_j the infectiousness-weighted number with active TB
in group j. The model evaluates the right-hand form: summer4's ``ForceOfInfection`` with
``group_by=age``, the density kind, the constant S as an unnormalised mixing matrix and
``contact_rate / N`` as the contact rate. That avoids rebuilding C at every step: building C
there made a gradient of a run about 1.5 times slower. ``c_matrix`` gives C itself, for
inspection.

Differences from tb_macroeconomics: C scales S by population *shares* p_j, not sizes N_j, and is
not divided by its dominant eigenvalue (spectral radius). With shares, a flat S of ones keeps
``contact_rate`` at its meaning in the model without age mixing; tb_macroeconomics' spectral
normalisation removes the scale of N_j instead.

Properties:

- a flat S of ones gives C = 1 p^T, so lambda_i = beta * I / N for every group: exactly the
  homogeneous force of infection of the model without age mixing, with the same beta;
- a symmetric S gives reciprocal contacts, c_ij N_i = c_ji N_j, at every time and population;
- the scale of S is not separated from beta: S sets relative per-pair contact rates, with the
  flat matrix's entries of 1 as the reference.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from summer4 import GroupedRate


def flat_s_matrix(n_groups: int) -> np.ndarray:
    """Per-pair contact matrix S with every entry 1: homogeneous mixing, at the reference contact
    level (so ``contact_rate`` keeps its meaning from the model without age)."""
    return np.ones((n_groups, n_groups))


def within_age_s_matrix(n_groups: int, within):
    """Per-pair contact matrix S with ``within`` on the diagonal and 1 elsewhere: s_ii = d, s_ij = 1.

    d (parameter ``within_age_mixing``) is the per-pair contact rate between two people in the
    same age group relative to two people in different groups; d = 1 is homogeneous mixing
    (``flat_s_matrix``) and d > 1 assortative. S is symmetric, so contacts are reciprocal. Under
    frequency dependence the force of infection on group i becomes
    lambda_i = (beta / N) * (I + (d - 1) * I_i). ``within`` may be a number or a rate expression
    such as ``Param("within_age_mixing")``.
    """
    eye = np.eye(n_groups)
    return within * eye + (1.0 - eye)


def c_matrix(population, s_matrix):
    """The population-scaled contact matrix C = S diag(p) at the current population.

    Args:
        population: current population by age group, N_j (a summer4 ``GroupedRate`` over age
            when called from the model, or an array).
        s_matrix: the per-pair contact matrix S, rows the group being infected.
    """
    n = population.data if isinstance(population, GroupedRate) else jnp.asarray(population)
    return jnp.asarray(s_matrix) * (n / jnp.sum(n))[None, :]
