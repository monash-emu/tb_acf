"""The progression cohort model: contacts from infection to diagnosis (progression stage).

A fixed group of people infected at time zero, with no transmission and no reinfection (the
contact cohorts are from low-incidence settings). Structure
(``docs/progression-from-infection-structure.md``, sections 6-10):

- ``incipient`` progresses to the active landscape at $\\pi$ (``progression_rate``) or is contained
  at $\\kappa$ (``containment_rate``);
- ``contained`` breaks down to ``incipient`` at $\\beta$ or is cleared at $\\gamma$.

$\\beta$ and $\\gamma$ are not parameters themselves. They are computed from the late reactivation
rate $h$ (``late_reactivation_rate``, the rate at which contained people go on to active TB) and
the share $\\omega$ of contained infections that eventually reactivate rather than clear
(``reactivation_share``):

$$\\beta = h\\,(\\pi+\\kappa)/\\pi, \\qquad \\gamma = h\\,(1-\\omega)/\\omega,$$

so $\\omega$ must be above 0 here; $\\omega = 0$ (no late reactivation) is the limit $h = 0$.

Active disease follows the cohort stage's landscape (``tb_acf.active_course``), entered at
minimal extent as in the simulation stage. People with active TB are diagnosed at
$r_c\,g(x)$ into ``diagnosed``, the observed event: $r_c$ (``contact_detection_rate``, per year)
is the rate for the most extensive disease, and $g(x) = x^{k_c}$
(``tb_acf.sim_stage.health_system.extent_detection_weights``) has its own power $k_c$
(``contact_detect_extent_power``). This is the simulation stage's form of detection, but contact
screening (chest X-ray, sputum) finds minimal disease, so $k_c$ is set to 0 for now: with the
simulation stage's power of 1, detection would wait for extent to grow and nearly half of disease
would heal first. Active TB also heals (to ``recovered``) or kills (``tb_death``). There is no
background mortality or censoring yet (``docs/progression-stage.md``, section 4).

Placeholders, all to be settled (``docs/progression-stage.md``, section 8): one fixed contact
detection rate for every study; no baseline screening (infection at time zero, so no one has
active TB then); the cohort stage's landscape at fixed values, with the adult landscape applied
to every age.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from summer4 import FlowModel, Param, Property, TransitionFlow, Multiply

from tb_acf.active_course import add_active_course, entry_focus_split, stratify_active
from tb_acf.cohort_stage.model import NATURAL_HISTORY_KEYS, linear_generator
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.health_system import extent_detection_weights

STATES = ["incipient", "contained", "cleared", "active", "recovered", "diagnosed"]

# Progression-stage parameters not yet in tb_acf.parameters (to move there, with their symbols,
# once their values and priors are settled; docs/progression-from-infection-structure.md, section 9).
PROGRESSION_STAGE_DEFAULTS = {
    # h: late reactivation rate of contained infection (per year); placeholder
    "late_reactivation_rate": 0.005,
    # omega: share of contained infections that eventually reactivate rather than clear; placeholder
    "reactivation_share": 0.5,
    # Detection of the most extensive disease among followed-up contacts (per year): one fixed value
    # for every study for now. Placeholder: a mean of about a month for far-advanced disease.
    "contact_detection_rate": 12.0,
    # k_c: power of extent in contact detection; 0 = independent of extent (screening finds minimal disease)
    "contact_detect_extent_power": 0.0,
    # The cohort stage's extent drift at the O end: its posterior mean, as the simulation stage's demo uses it
    "extent_drift_open": 0.71,
}

# Landscape and detection-shape parameters the progression cohort model takes from tb_acf.parameters
FIXED_KEYS = NATURAL_HISTORY_KEYS + ("progression_rate", "containment_rate")


def breakdown_rate():
    """$\\beta = h (\\pi + \\kappa) / \\pi$: contained infection breaking down to incipient, so that
    contained people reach active TB at the late reactivation rate $h$ (each breakdown ends in
    progression with probability $\\pi / (\\pi + \\kappa)$)."""
    pi, kappa = Param("progression_rate"), Param("containment_rate")
    return Param("late_reactivation_rate") * (pi + kappa) / pi


def clearance_rate():
    """$\\gamma = h (1 - \\omega) / \\omega$: clearance of contained infection, so that a share $\\omega$
    of contained infections eventually reactivates (in the odds $h : \\gamma$) and the rest clear."""
    omega = Param("reactivation_share")
    return Param("late_reactivation_rate") * (1.0 - omega) / omega


def expm_scaled_taylor(a, squarings: int = 12, order: int = 14):
    """exp(a) by scaling and squaring with a fixed Taylor series: exp(a) = (T(a / 2^s))^(2^s), with
    T the series to ``order`` terms. Fixed work, so it compiles the same way every time.
    ``jax.scipy.linalg.expm`` gave wrong results here under ``jax.jit`` (entries of order 1e7
    in a stochastic matrix) while matching SciPy uncompiled; ``tests/test_progression_stage.py``
    checks this one against SciPy, compiled. Accurate to double precision while
    ||a|| / 2^s is well below 1 (``a`` here is Q dt with dt one week)."""
    small = a / 2.0**squarings
    term = jnp.eye(a.shape[0])
    total = term
    for k in range(1, order + 1):
        term = term @ small / k
        total = total + term
    for _ in range(squarings):
        total = total @ total
    return total


@dataclass(frozen=True)
class ProgressionCohortModel:
    """The compiled progression cohort model.

    Attributes:
        compiled: the compiled summer4 model.
        state: the state property (``STATES``).
        focus, extent: the active grid's properties.
        fixed: the fixed parameter values the model is run with (``params`` adds to or replaces them).
    """

    compiled: object
    state: Property
    focus: Property
    extent: Property
    fixed: dict

    def params(self, values: dict | None = None) -> dict:
        """The fixed parameters, with ``values`` replacing or adding to them."""
        return {**self.fixed, **(values or {})}

    def start(self):
        """One person, newly infected (in ``incipient``)."""
        y0 = jnp.zeros(self.compiled.pmap.size)
        return y0.at[self.compiled.pmap.select(self.state["incipient"])].set(1.0)

    def cumulative_diagnosed(self, params: dict, t_end: float, dt: float):
        """The cumulative proportion diagnosed at times 0, dt, ..., t_end (years after infection).

        The model is linear with constant rates, ``dy/dt = Q y``, so it is solved exactly as
        ``y(t + dt) = exp(Q dt) y(t)``, as the cohort stage does. JAX-traceable in ``params``."""
        return self.cumulative_diagnosed_many([params], t_end, dt)[0]

    def cumulative_diagnosed_many(self, params_list: list[dict], t_end: float, dt: float):
        """``cumulative_diagnosed`` for several parameter sets at once (one row each), stepped
        together in a single ``lax.scan``."""
        steps = jnp.stack([expm_scaled_taylor(linear_generator(self.compiled, p) * dt) for p in params_list])
        n_steps = int(round(t_end / dt))
        diagnosed = self.compiled.pmap.select(self.state["diagnosed"])

        def advance(y, _):
            y = jnp.einsum("kij,kj->ki", steps, y)
            return y, y

        y0 = jnp.tile(self.start(), (len(params_list), 1))
        _, ys = jax.lax.scan(advance, y0, None, length=n_steps)  # (n_steps, k, size)
        start = y0[:, diagnosed].sum(axis=1)[:, None]
        return jnp.concatenate([start, ys[:, :, diagnosed].sum(axis=2).T], axis=1)


def build_progression_cohort_model(focus: Property, extent: Property, fixed_params: dict = FIXED_PARAMS) -> ProgressionCohortModel:
    """The progression cohort model on the given focus x extent grid (module docstring)."""
    state = Property("state", STATES)
    model = FlowModel(stratify_active(state, focus, extent))
    model.add_flow(TransitionFlow("containment", state["incipient"], state["contained"], Param("containment_rate")))
    model.add_flow(TransitionFlow("breakdown", state["contained"], state["incipient"], breakdown_rate()))
    model.add_flow(TransitionFlow("clearance", state["contained"], state["cleared"], clearance_rate()))
    model.add_flow(
        TransitionFlow(
            "progression",
            state["incipient"],
            state["active"] & extent[extent.traits[0]],
            Param("progression_rate"),
            split=entry_focus_split(focus),
        )
    )
    add_active_course(model, state, focus, extent)
    adjust = [Multiply(w, where=extent[e]) for e, w in extent_detection_weights(extent, "contact_detect_extent_power").items()]
    model.add_flow(
        TransitionFlow("detection", state["active"], state["diagnosed"], Param("contact_detection_rate"), adjust=adjust)
    )
    fixed = {**{k: fixed_params[k] for k in FIXED_KEYS}, **PROGRESSION_STAGE_DEFAULTS}
    return ProgressionCohortModel(model.compile(), state, focus, extent, fixed)
