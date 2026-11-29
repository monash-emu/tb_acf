"""The cohort model and the hierarchical cohort likelihood (the cohort stage).

The cohort model is a closed group of people with untreated active TB and no transmission:
the active-TB landscape (``tb_acf.active_course``), healing to ``recovered``, TB death out of
the last extent column, and background death. Each cohort starts from the steady-state
prevalence of active TB that its own natural history produces, restricted to the focus band of
its smear status (``CohortModel.start``): smear-positive cohorts in the open band, smear-negative
ones in the closed band below it. Both share the same natural history, so any difference in
their mortality comes only from where they start.

Each cohort has its own two extent drifts (``CohortLikelihood``); how they vary between cohorts
is set in ``tb_acf.cohort_stage.fit``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from summer4 import Compartments, ExitFlow, FlowModel, OutputSet, Param, Property

from tb_acf.active_course import add_active_course, focus_band_weights, occupancy_start, stratify_active
from tb_acf.cohort_stage.data import CohortData
from tb_acf.parameters import FIXED_PARAMS

# Where the historical cohorts start: steady-state prevalence of untreated active TB in a band of
# focus. Below PULMONARY_FOCUS_MIN is extrapulmonary (the cohorts were pulmonary); "open" (smear-positive)
# cohorts are at or above SMEAR_POSITIVE_FOCUS_MIN, "closed" (smear-negative) ones in between. Both are arbitrary
# for now; the cohort stage checks the split they imply against the studies that report both.
PULMONARY_FOCUS_MIN, SMEAR_POSITIVE_FOCUS_MIN = 0.2, 0.6
# The focus band (lower, upper) each smear status starts in
SMEAR_FOCUS_BANDS = {"positive": (SMEAR_POSITIVE_FOCUS_MIN, 1.0), "negative": (PULMONARY_FOCUS_MIN, SMEAR_POSITIVE_FOCUS_MIN)}

# Natural-history parameters of the cohort runs, fixed unless given (extent_drift_airway is always given); see tb_acf.parameters
NATURAL_HISTORY_KEYS = ("extent_drift_extrapul", "extent_diffusion", "focus_diffusion", "airway_pull", "cohort_background_mortality_rate")

COHORT_DT = 0.1  # save spacing of the cohort runs (years)


@dataclass(frozen=True)
class CohortModel:
    """The compiled cohort model and what defines it.

    Attributes:
        compiled: the compiled summer4 model (active grid plus ``recovered``).
        state: the disease-state property (``active``, ``recovered``).
        focus, extent: the grid properties (rows and columns of the active grid).
        outputs: ``cumulative_death_prop``, the cumulative proportion dead (of one person).
        natural_history_fixed: the fixed parameters the cohort runs use (``NATURAL_HISTORY_KEYS``).
    """

    compiled: object
    state: Property
    focus: Property
    extent: Property
    outputs: OutputSet
    natural_history_fixed: dict

    def params(self, airway_drift, natural_history: dict | None = None) -> dict:
        """The cohort model's parameters at one value of ``extent_drift_airway``, with any
        values in ``natural_history`` (free natural-history parameters) replacing the fixed ones."""
        return {**self.natural_history_fixed, **(natural_history or {}), "extent_drift_airway": airway_drift}

    def start(self, params: dict, smear_status: str):
        """One person, spread over prevalence in the focus band of ``smear_status``
        (``SMEAR_FOCUS_BANDS``: open for ``"positive"``, closed for ``"negative"``), for parameters ``params``."""
        return occupancy_start(self.compiled, params, self.state, self.focus, self.extent, *SMEAR_FOCUS_BANDS[smear_status])


def linear_generator(compiled, params: dict):
    """The matrix ``Q`` of a linear model with constant rates, ``dy/dt = Q y`` (the Jacobian of
    its vector field; exact because the cohort model has no transmission)."""
    size = compiled.pmap.size
    return jax.jacfwd(lambda y: jnp.asarray(compiled.vector_field(0.0, y, params)))(jnp.zeros(size))


def build_cohort_model(focus: Property, extent: Property, fixed_params: dict = FIXED_PARAMS) -> CohortModel:
    """The untreated active course for a closed cohort, on the given focus x extent grid."""
    state = Property("state", ["active", "recovered"])
    model = FlowModel(stratify_active(state, focus, extent))
    add_active_course(model, state, focus, extent)
    model.add_flow(ExitFlow("death", state.present(), Param("cohort_background_mortality_rate")))
    compiled = model.compile()
    # One person in total, so outputs are proportions
    outputs = OutputSet()
    outputs["cumulative_death_prop"] = 1.0 - Compartments().sum_by()
    natural_history_fixed = {k: fixed_params[k] for k in NATURAL_HISTORY_KEYS}
    return CohortModel(compiled, state, focus, extent, outputs, natural_history_fixed)


def prevalence_split(cohort_model: CohortModel, airway_drift, natural_history: dict | None = None) -> dict[str, float]:
    """Shares of active-TB prevalence implied by the focus thresholds, at one airway_drift (and
    natural-history parameters replacing the fixed ones)."""
    cm = cohort_model
    p = cm.params(airway_drift, natural_history)
    y0 = np.asarray(occupancy_start(cm.compiled, p, cm.state, cm.focus, cm.extent, 0.0, 1.0))
    rows = np.array([y0[cm.compiled.pmap.select(cm.state["active"] & cm.focus[f])].sum() for f in cm.focus.traits])

    def share(lo, hi):
        return rows @ np.array(list(focus_band_weights(cm.focus, lo, hi).values()))

    closed, open_ = share(PULMONARY_FOCUS_MIN, SMEAR_POSITIVE_FOCUS_MIN), share(SMEAR_POSITIVE_FOCUS_MIN, 1.0)
    return {"extrapulmonary": share(0.0, PULMONARY_FOCUS_MIN), "open / pulmonary": open_ / (open_ + closed)}


@dataclass
class CohortLikelihood:
    """The log-likelihood of a set of cohorts, each at its own extent drifts.

    Every cohort shares the natural history (``extent_diffusion``, ``focus_diffusion``,
    ``airway_pull``, ``cohort_background_mortality_rate``) and the observation error, and has its
    own two extent drifts, ``extent_drift_airway`` (v_high) and ``extent_drift_extrapul`` (v_low).
    Smear-positive and smear-negative cohorts differ otherwise only in where they start
    (``CohortModel.start``). How the cohorts' drifts are distributed is the numpyro model's
    business (``tb_acf.cohort_stage.fit.hierarchical_model``).

    Each cohort's data are its log cumulative proportion dead at each reported year, Normal about
    the log of its model curve with SD ``cohort_obs_log_sd`` (a reported zero counts as half a death,
    ``tb_acf.cohort_stage.data``).

    Methods take ``nh``, a dict of shared natural-history parameters replacing the fixed ones
    (``CohortModel.natural_history_fixed``); empty or ``None``: all fixed.

    Attributes set on construction: ``statuses``, the smear statuses present in ``data``;
    ``year_idx``, the saved-grid index of each of ``data.years``.
    """

    model: CohortModel
    data: CohortData
    dt: float = COHORT_DT

    def __post_init__(self):
        self.year_idx = np.round(self.data.years / self.dt).astype(int)  # saved-grid index of each year
        self.statuses = tuple(s for s in SMEAR_FOCUS_BANDS if s in set(self.data.smear_status))
        self._by_status = {s: np.flatnonzero(self.data.smear_status == s) for s in self.statuses}
        # Undoes the concatenation of the cohorts grouped by status
        self._inverse = np.argsort(np.concatenate([self._by_status[s] for s in self.statuses]))

    def curve(self, airway_drift, smear_status: str = "positive", nh: dict | None = None):
        """Cumulative proportion dead on the saved grid (every ``dt`` years), for one value of
        extent_drift_airway (and of extent_drift_extrapul, if in ``nh``), starting from prevalence
        in the focus band of ``smear_status``.

        The cohort model is linear with constant rates, ``dy/dt = Q y``, so it is solved exactly:
        ``y(t + dt) = exp(Q dt) y(t)``, one matrix exponential then repeated products. This matches
        the ODE solver (``CohortModel.compiled.run``) to its tolerance, and its gradient compiles
        in seconds where the solver's, batched over many curves, took most of an hour.
        """
        m = self.model
        p = m.params(airway_drift, nh)
        step = jax.scipy.linalg.expm(linear_generator(m.compiled, p) * self.dt)
        n_steps = int(round(self.data.t_end / self.dt))

        def advance(y, _):
            y = step @ y
            return y, y

        y0 = m.start(p, smear_status)
        _, ys = jax.lax.scan(advance, y0, None, length=n_steps)
        return 1.0 - jnp.concatenate([y0.sum()[None], ys.sum(axis=1)])  # one person: dead = 1 - alive

    def curves(self, airway_drifts, smear_status: str = "positive", nh: dict | None = None, extrapul_drifts=None):
        """``curve`` over values of extent_drift_airway (and, if given, extent_drift_extrapul paired
        with them; otherwise from ``nh`` or fixed): (value x saved time).

        Looped with ``lax.map``, which compiles one curve, not batched with ``jax.vmap``: with free
        natural-history parameters the vmapped gradient took 7-75 minutes to compile, the looped
        one about 16 seconds, at a similar cost per evaluation."""
        nh = dict(nh or {})
        if extrapul_drifts is None:
            return jax.lax.map(lambda v: self.curve(v, smear_status, nh), jnp.asarray(airway_drifts))
        pairs = jnp.stack([jnp.asarray(airway_drifts), jnp.asarray(extrapul_drifts)], axis=1)
        return jax.lax.map(lambda a: self.curve(a[0], smear_status, {**nh, "extent_drift_extrapul": a[1]}), pairs)

    def cohort_log_curves(self, airway_drifts, extrapul_drifts, nh: dict | None = None):
        """Log cumulative proportion dead at each integer year, each cohort at its own two drifts
        (arrays over ``data.cohort_ids``) and starting in its own smear status's band: (cohort x year)."""
        airway_drifts, extrapul_drifts = jnp.asarray(airway_drifts), jnp.asarray(extrapul_drifts)
        parts = [
            jnp.log(self.curves(airway_drifts[idx], s, nh, extrapul_drifts[idx])[:, self.year_idx])
            for s, idx in self._by_status.items()
        ]
        return jnp.concatenate(parts)[self._inverse]

    def cohort_loglik(self, airway_drifts, extrapul_drifts, cohort_obs_log_sd, nh: dict | None = None):
        """Log-likelihood of each cohort's data, summed over its reported years: (cohort,)."""
        log_curves = self.cohort_log_curves(airway_drifts, extrapul_drifts, nh)
        lls = dist.Normal(log_curves, cohort_obs_log_sd).log_prob(self.data.log_observed)
        return jnp.where(self.data.observed_mask, lls, 0.0).sum(-1)

    def loglik(self, airway_drifts, extrapul_drifts, cohort_obs_log_sd, nh: dict | None = None):
        """Log-likelihood of all the cohorts' data (independent cohorts)."""
        return self.cohort_loglik(airway_drifts, extrapul_drifts, cohort_obs_log_sd, nh).sum()
