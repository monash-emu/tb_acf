"""The cohort model and the hierarchical cohort likelihood (the cohort stage).

The cohort model is a closed group of people with untreated active TB and no transmission:
the active-TB landscape (``tb_acf.active_course``), healing to ``recovered``, TB death out of
the last extent column, and background death. Each cohort starts from the steady-state
prevalence of active TB that its own natural history produces (``smear_positive_start``).

The likelihood is hierarchical: each cohort has its own ``extent_drift_high``, normal across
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
# focus. Below PULMONARY_FROM is extrapulmonary (the cohorts were pulmonary); "open" (smear-positive)
# cohorts are at or above OPEN_FROM, "closed" (smear-negative) ones in between. Both are arbitrary
# for now; the cohort stage checks the split they imply against the studies that report both.
PULMONARY_FROM, OPEN_FROM = 0.2, 0.6

# Natural-history parameters of the cohort runs that are fixed (extent_drift_high is added per candidate)
NATURAL_HISTORY_KEYS = ("extent_drift_low", "extent_diffusion", "focus_diffusion", "focus_pull", "mu")

COHORT_DT = 0.1  # save spacing of the cohort runs (years)
# Fixed grid of plausible cohort-specific drifts at the airway end (per year)
V_HIGH_GRID = (-1.0, 1.5, 60)


@dataclass(frozen=True)
class CohortModel:
    """The compiled cohort model and what defines it."""

    compiled: object
    state: Property
    focus: Property
    extent: Property
    outputs: OutputSet
    natural_history_fixed: dict

    def params(self, v_high) -> dict:
        """The cohort model's parameters at one value of ``extent_drift_high``."""
        return {**self.natural_history_fixed, "extent_drift_high": v_high}

    def smear_positive_start(self, params: dict):
        """One person, spread over open (smear-positive) prevalence for parameters ``params``."""
        return occupancy_start(self.compiled, params, self.state, self.focus, self.extent, OPEN_FROM, 1.0)


def build_cohort_model(focus: Property, extent: Property, fixed_params: dict = FIXED_PARAMS) -> CohortModel:
    """The untreated active course for a closed cohort, on the given focus x extent grid."""
    state = Property("stage", ["active", "recovered"])
    model = FlowModel(stratify_active(state, focus, extent))
    add_active_course(model, state, focus, extent)
    model.add_flow(ExitFlow("death", state.present(), Param("mu")))
    compiled = model.compile()
    # One person in total, so outputs are proportions
    outputs = OutputSet()
    outputs["cum_dead_frac"] = 1.0 - Compartments().sum_by()
    natural_history_fixed = {k: fixed_params[k] for k in NATURAL_HISTORY_KEYS}
    return CohortModel(compiled, state, focus, extent, outputs, natural_history_fixed)


def prevalence_split(cohort_model: CohortModel, v_high) -> dict[str, float]:
    """Shares of active-TB prevalence implied by the focus thresholds, at one v_high."""
    cm = cohort_model
    y0 = np.asarray(occupancy_start(cm.compiled, cm.params(v_high), cm.state, cm.focus, cm.extent, 0.0, 1.0))
    rows = np.array([y0[cm.compiled.pmap.select(cm.state["active"] & cm.focus[f])].sum() for f in cm.focus.traits])

    def share(lo, hi):
        return rows @ np.array(list(focus_band_weights(cm.focus, lo, hi).values()))

    closed, open_ = share(PULMONARY_FROM, OPEN_FROM), share(OPEN_FROM, 1.0)
    return {"extrapulmonary": share(0.0, PULMONARY_FROM), "open / pulmonary": open_ / (open_ + closed)}


@dataclass
class CohortLikelihood:
    """The hierarchical log-likelihood of a set of cohorts, in four steps.

    1. A table of model curves, one per candidate ``extent_drift_high`` on ``v_high_grid``
       (the start and the curve depend only on v_high, so one run per candidate serves all
       cohorts): ``grid_log_curves``.
    2. Every cohort scored against every candidate curve, a Normal likelihood on the log
       scale summed over the cohort's reported years: ``grid_loglik``.
    3. The candidates weighted by the between-cohort distribution (hyperparameters only):
       ``grid_log_weights``.
    4. Steps 1-2 and 3 combined, averaging each cohort's likelihood over the weighted
       candidates and adding across cohorts: ``loglik``. Each cohort's own v_high is
       integrated out, so MCMC samples only the three hyperparameters.
    """

    model: CohortModel
    data: CohortData
    v_high_grid: jax.Array = field(default_factory=lambda: jnp.linspace(*V_HIGH_GRID))
    dt: float = COHORT_DT

    def __post_init__(self):
        self.year_idx = np.round(self.data.years / self.dt).astype(int)  # saved-grid index of each year
        self.curves = jax.vmap(self.curve)  # batched over candidate drifts

    def curve(self, v_high):
        """Cumulative proportion dead on the saved grid (every ``dt`` years), for one value of
        extent_drift_high, starting from open prevalence for that value."""
        m = self.model
        p = m.params(v_high)
        run = m.compiled.run(p, m.smear_positive_start(p), save=m.outputs.plan(), t0=0.0, t1=self.data.t_end, dt=self.dt)
        return m.outputs.evaluate(run, p)["cum_dead_frac"].values

    def grid_log_curves(self):
        """Step 1. Log cumulative proportion dead at each integer year, for each grid value of
        v_high: (candidate x year)."""
        return jnp.log(self.curves(self.v_high_grid)[:, self.year_idx])

    def grid_loglik(self, cohort_sd):
        """Step 2. Log-likelihood of each cohort's data at each grid value of v_high:
        (candidate x cohort). Independent of the hyperparameters other than ``cohort_sd``."""
        log_output = self.grid_log_curves()
        all_lls = dist.Normal(log_output[:, None, :], cohort_sd).log_prob(self.data.log_observed[None])
        valid_lls = jnp.where(self.data.observed_mask[None], all_lls, 0.0)  # zero where not observed
        return valid_lls.sum(-1)  # sum over each cohort's observation years

    def grid_log_weights(self, p):
        """Step 3. Log weight of each grid value of v_high under the between-cohort distribution
        (normal, hyperparameters from ``p``). The weights sum to 1."""
        grid_log_dens = dist.Normal(p["v_high_mean"], p["v_high_between_sd"]).log_prob(self.v_high_grid)
        return jax.nn.log_softmax(grid_log_dens)

    def loglik(self, p):
        """Step 4. Hierarchical cohort log-likelihood: each cohort's v_high integrated over its normal."""
        ll = self.grid_loglik(p["cohort_sd"]) + self.grid_log_weights(p)[:, None]
        return jax.nn.logsumexp(ll, axis=0).sum()

    def pooled_loglik(self, v_high, cohort_sd):
        """Complete pooling: one extent_drift_high for every cohort (for comparison only)."""
        log_curve = jnp.log(self.curve(v_high)[self.year_idx])
        lls = dist.Normal(log_curve, cohort_sd).log_prob(self.data.log_observed)
        return jnp.where(self.data.observed_mask, lls, 0.0).sum()

    def cohort_posterior_weights(self, v_high_mean, v_high_between_sd, cohort_sd):
        """Posterior weight of each grid value for each cohort's own v_high: (candidate x cohort).

        The step-4 table normalised over candidates instead of summed (Bayes's rule on the grid).
        """
        p = {"v_high_mean": v_high_mean, "v_high_between_sd": v_high_between_sd}
        ll = self.grid_loglik(cohort_sd) + self.grid_log_weights(p)[:, None]
        return jax.nn.softmax(ll, axis=0)
