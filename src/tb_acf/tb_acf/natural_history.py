"""Natural history from infection to outcome: the cohort and progression stages together.

A cohort of one person, newly infected at time zero (in ``incipient``), followed through every
state of the progression cohort model (``tb_acf.progression_stage.model``): incipient, contained
and cleared infection, active TB on the landscape (by extent and by focus), recovery, and TB death.
Untreated: contact detection is switched off (``contact_detection_rate`` = 0), so nobody is
diagnosed, and there is no background mortality or reinfection. Everything is a proportion of the
cohort; TB death is what has left (one minus the total).

The landscape is the cohort stage's (fixed at its posterior means), and progression is one
posterior draw of the progression stage for one age group (``docs/natural-history-stage.md``,
section 3, item 5).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from tb_acf.cohort_stage.model import linear_generator
from tb_acf.progression_stage.likelihood import age_params
from tb_acf.progression_stage.model import ProgressionCohortModel, expm_scaled_taylor

UNTREATED = {"contact_detection_rate": 0.0}
INFECTION_STATES = ("incipient", "contained", "cleared")


def course_masks(model: ProgressionCohortModel) -> dict[str, np.ndarray]:
    """Compartment indices of each reported group: the infection states, active TB (all, by extent
    column ``active_extent=<e>``, by focus row ``active_focus=<f>``) and ``recovered``."""
    pmap, state, focus, extent = model.compiled.pmap, model.state, model.focus, model.extent
    masks = {s: pmap.select(state[s]) for s in (*INFECTION_STATES, "active", "recovered")}
    masks.update({f"active_extent={e}": pmap.select(state["active"] & extent[e]) for e in extent.traits})
    masks.update({f"active_focus={f}": pmap.select(state["active"] & focus[f]) for f in focus.traits})
    return masks


def infection_course(model: ProgressionCohortModel, params: dict, years: float, dt: float = 1.0 / 12.0) -> pd.DataFrame:
    """The untreated course of one newly infected person (module docstring): the proportion in each
    group of ``course_masks``, and ``tb_death``, at times 0, dt, ..., ``years`` (years since
    infection). ``params`` are the progression cohort model's parameters (``model.params``)."""
    step = expm_scaled_taylor(linear_generator(model.compiled, {**params, **UNTREATED}) * dt)
    n_steps = int(round(years / dt))

    def advance(y, _):
        y = step @ y
        return y, y

    y0 = model.start()
    _, ys = jax.lax.scan(advance, y0, None, length=n_steps)
    occupancy = np.asarray(jnp.concatenate([y0[None, :], ys]))
    table = {name: occupancy[:, idx].sum(axis=1) for name, idx in course_masks(model).items()}
    table["tb_death"] = 1.0 - occupancy.sum(axis=1)
    return pd.DataFrame(table, index=pd.Index(np.arange(n_steps + 1) * dt, name="years"))


def age_group_course(model: ProgressionCohortModel, theta: dict, age_group: str, years: float,
                     dt: float = 1.0 / 12.0) -> pd.DataFrame:
    """``infection_course`` for one age group, at the progression stage's parameters ``theta``
    (as the likelihood takes them, ``tb_acf.progression_stage.fit.theta_from_sites``)."""
    return infection_course(model, age_params(model, theta, age_group), years, dt)
