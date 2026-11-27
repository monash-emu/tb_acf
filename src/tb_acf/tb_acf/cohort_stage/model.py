"""The cohort model and the hierarchical cohort likelihood (the cohort stage).

The cohort model is a closed group of people with untreated active TB and no transmission:
the active-TB landscape (``tb_acf.active_course``), healing to ``recovered``, TB death out of
the last extent column, and background death. Each cohort starts from the steady-state
prevalence of active TB that its own natural history produces, restricted to the focus band of
its smear status (``CohortModel.start``): smear-positive cohorts in the open band, smear-negative
ones in the closed band below it. Both share the same natural history, so any difference in
their mortality comes only from where they start.

The likelihood is hierarchical: each cohort has its own ``extent_drift_airway``, normal across
cohorts, integrated out on a fixed grid (``CohortLikelihood``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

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

# Fixed parameters of the cohort runs (extent_drift_airway is added per candidate); see tb_acf.parameters
NATURAL_HISTORY_KEYS = ("extent_drift_extrapul", "extent_diffusion", "focus_diffusion", "airway_pull", "background_mortality_rate")

COHORT_DT = 0.1  # save spacing of the cohort runs (years)
# Grid on which each cohort's own extent_drift_airway is integrated out: (first, last, points),
# per year. 60 points matched a 600-point grid to within 0.005 in total log-likelihood.
AIRWAY_DRIFT_GRID = (-1.0, 1.5, 60)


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

    def params(self, airway_drift) -> dict:
        """The cohort model's parameters at one value of ``extent_drift_airway``."""
        return {**self.natural_history_fixed, "extent_drift_airway": airway_drift}

    def start(self, params: dict, smear_status: str):
        """One person, spread over prevalence in the focus band of ``smear_status``
        (``SMEAR_FOCUS_BANDS``: open for ``"positive"``, closed for ``"negative"``), for parameters ``params``."""
        return occupancy_start(self.compiled, params, self.state, self.focus, self.extent, *SMEAR_FOCUS_BANDS[smear_status])


def build_cohort_model(focus: Property, extent: Property, fixed_params: dict = FIXED_PARAMS) -> CohortModel:
    """The untreated active course for a closed cohort, on the given focus x extent grid."""
    state = Property("state", ["active", "recovered"])
    model = FlowModel(stratify_active(state, focus, extent))
    add_active_course(model, state, focus, extent)
    model.add_flow(ExitFlow("death", state.present(), Param("background_mortality_rate")))
    compiled = model.compile()
    # One person in total, so outputs are proportions
    outputs = OutputSet()
    outputs["cumulative_death_prop"] = 1.0 - Compartments().sum_by()
    natural_history_fixed = {k: fixed_params[k] for k in NATURAL_HISTORY_KEYS}
    return CohortModel(compiled, state, focus, extent, outputs, natural_history_fixed)


def prevalence_split(cohort_model: CohortModel, airway_drift) -> dict[str, float]:
    """Shares of active-TB prevalence implied by the focus thresholds, at one airway_drift."""
    cm = cohort_model
    y0 = np.asarray(occupancy_start(cm.compiled, cm.params(airway_drift), cm.state, cm.focus, cm.extent, 0.0, 1.0))
    rows = np.array([y0[cm.compiled.pmap.select(cm.state["active"] & cm.focus[f])].sum() for f in cm.focus.traits])

    def share(lo, hi):
        return rows @ np.array(list(focus_band_weights(cm.focus, lo, hi).values()))

    closed, open_ = share(PULMONARY_FOCUS_MIN, SMEAR_POSITIVE_FOCUS_MIN), share(SMEAR_POSITIVE_FOCUS_MIN, 1.0)
    return {"extrapulmonary": share(0.0, PULMONARY_FOCUS_MIN), "open / pulmonary": open_ / (open_ + closed)}


@dataclass
class CohortLikelihood:
    """The hierarchical log-likelihood of a set of cohorts, in four steps.

    Smear-positive and smear-negative cohorts share everything (the natural history, the
    between-cohort distribution of ``extent_drift_airway`` and the observation error) except
    where they start (``CohortModel.start``).

    1. A table of model curves, one per candidate ``extent_drift_airway`` on ``airway_drift_grid``
       and smear status (the start and the curve depend only on airway_drift and smear status,
       so one run per candidate and status serves all cohorts): ``grid_log_curves``.
    2. Every cohort scored against every candidate curve, a Normal likelihood on the log
       scale summed over the cohort's reported years: ``grid_loglik``.
    3. The candidates weighted by the between-cohort distribution (hyperparameters only):
       ``grid_log_weights``.
    4. Steps 1-2 and 3 combined, averaging each cohort's likelihood over the weighted
       candidates and adding across cohorts: ``loglik``. Each cohort's own airway_drift is
       integrated out, so MCMC samples only the three hyperparameters.

    Attributes set on construction: ``statuses``, the smear statuses present in ``data``;
    ``year_idx``, the saved-grid index of each of ``data.years``.
    """

    model: CohortModel
    data: CohortData
    airway_drift_grid: jax.Array = field(default_factory=lambda: jnp.linspace(*AIRWAY_DRIFT_GRID))
    dt: float = COHORT_DT

    def __post_init__(self):
        self.year_idx = np.round(self.data.years / self.dt).astype(int)  # saved-grid index of each year
        self.statuses = tuple(s for s in SMEAR_FOCUS_BANDS if s in set(self.data.smear_status))
        # Row of each cohort in a (status x ...) table
        self._status_idx = np.array([self.statuses.index(s) for s in self.data.smear_status])

    def curve(self, airway_drift, smear_status: str = "positive"):
        """Cumulative proportion dead on the saved grid (every ``dt`` years), for one value of
        extent_drift_airway, starting from prevalence in the focus band of ``smear_status``."""
        m = self.model
        p = m.params(airway_drift)
        run = m.compiled.run(p, m.start(p, smear_status), save=m.outputs.plan(), t0=0.0, t1=self.data.t_end, dt=self.dt)
        return m.outputs.evaluate(run, p)["cumulative_death_prop"].values

    def curves(self, airway_drifts, smear_status: str = "positive"):
        """``curve`` batched over values of extent_drift_airway: (value x saved time)."""
        return jax.vmap(lambda v: self.curve(v, smear_status))(airway_drifts)

    def cohort_log_curves(self, airway_drifts):
        """Log cumulative proportion dead at each integer year, each cohort starting in its own
        smear status's band: (value x cohort x year)."""
        by_status = jnp.stack([jnp.log(self.curves(airway_drifts, s)[:, self.year_idx]) for s in self.statuses])
        return jnp.moveaxis(by_status[self._status_idx], 0, 1)

    def grid_log_curves(self):
        """Step 1. Log cumulative proportion dead at each integer year, for each grid value of
        airway_drift and each cohort (whose smear status sets the start): (candidate x cohort x year)."""
        return self.cohort_log_curves(self.airway_drift_grid)

    def grid_loglik(self, cohort_obs_log_sd):
        """Step 2. Log-likelihood of each cohort's data at each grid value of airway_drift:
        (candidate x cohort). Independent of the hyperparameters other than ``cohort_obs_log_sd``."""
        log_output = self.grid_log_curves()
        all_lls = dist.Normal(log_output, cohort_obs_log_sd).log_prob(self.data.log_observed[None])
        valid_lls = jnp.where(self.data.observed_mask[None], all_lls, 0.0)  # zero where not observed
        return valid_lls.sum(-1)  # sum over each cohort's observation years

    def grid_log_weights(self, p):
        """Step 3. Log weight of each grid value of airway_drift under the between-cohort distribution
        (normal, hyperparameters from ``p``). The weights sum to 1."""
        grid_log_dens = dist.Normal(p["airway_drift_mean"], p["airway_drift_between_sd"]).log_prob(self.airway_drift_grid)
        return jax.nn.log_softmax(grid_log_dens)

    def loglik(self, p):
        """Step 4. Hierarchical cohort log-likelihood: each cohort's airway_drift integrated over its normal."""
        ll = self.grid_loglik(p["cohort_obs_log_sd"]) + self.grid_log_weights(p)[:, None]
        return jax.nn.logsumexp(ll, axis=0).sum()

    def pooled_loglik(self, airway_drift, cohort_obs_log_sd):
        """Complete pooling: one extent_drift_airway for every cohort (for comparison only)."""
        log_curve = self.cohort_log_curves(jnp.atleast_1d(airway_drift))[0]  # cohort x year
        lls = dist.Normal(log_curve, cohort_obs_log_sd).log_prob(self.data.log_observed)
        return jnp.where(self.data.observed_mask, lls, 0.0).sum()

    def cohort_posterior_weights(self, airway_drift_mean, airway_drift_between_sd, cohort_obs_log_sd):
        """Posterior weight of each grid value for each cohort's own airway_drift: (candidate x cohort).

        The step-4 table normalised over candidates instead of summed (Bayes's rule on the grid).
        """
        p = {"airway_drift_mean": airway_drift_mean, "airway_drift_between_sd": airway_drift_between_sd}
        ll = self.grid_loglik(cohort_obs_log_sd) + self.grid_log_weights(p)[:, None]
        return jax.nn.softmax(ll, axis=0)
