"""The cohort model and the hierarchical cohort likelihood (the landscape stage).

The cohort model is a fixed group of people with untreated active TB and no transmission:
the active-TB landscape (``tb_landscape.active_course``), healing to ``recovered``, TB death out of
the last extent column, and background death at each cohort's own rate
(``tb_landscape.landscape_stage.background_mortality``). Each cohort starts as patients at diagnosis
(``tb_landscape.active_course.diagnosed_start``): where people are on the landscape when diagnosed,
given the natural history the cohort itself has, restricted to the focus band of its type
(``CohortModel.start``): O cohorts in the O band, the upper half of the pulmonary focus axis, C
cohorts in the C band below it. Both share the same natural history, so any difference in their
mortality comes only from where they start.

Each cohort has its own two extent drifts (``CohortLikelihood``); how they vary between cohorts
is set in ``tb_landscape.landscape_stage.fit``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from summer4 import Compartments, ExitFlow, FlowModel, OutputSet, Param, Property

from tb_landscape.active_course import (
    EXTRAPULMONARY_TRAIT, add_active_course, diagnosed_distribution, diagnosed_start, focus_band_weights,
    steady_state_prevalence, stratify_active,
)
from tb_landscape.landscape_stage.data import CohortData
from tb_landscape.parameters import FIXED_PARAMS

if TYPE_CHECKING:
    from tb_landscape.landscape_stage.conversion import ConversionStudy, ReversionStudy

# Where the historical cohorts start: patients at diagnosis in a band of the pulmonary focus axis
# (every cohort was pulmonary, so never the extrapulmonary row). O cohorts are at or above
# OPEN_FOCUS_MIN, C ones below it. Focus has no units of its own, so the threshold is a convention
# that sets the scale of the focus axis: at another threshold the drifts rescale and the cohorts'
# curves and O shares barely change (docs/landscape-stage.md). 0.5, the middle of the axis, is a row
# boundary on any even grid. The O shares of the studies with both kinds of cohort tie the O share
# of pulmonary patients at diagnosis above it to the data (CohortLikelihood.open_share_loglik).
OPEN_FOCUS_MIN = 0.5
# The focus band (lower, upper) each cohort type starts in
FOCUS_BANDS = {"O": (OPEN_FOCUS_MIN, 1.0), "C": (0.0, OPEN_FOCUS_MIN)}

# Natural-history parameters of the cohort runs, fixed unless given (extent_drift_open is always
# given); see tb_landscape.parameters. The extrapulmonary row's parameters stay fixed in the landscape stage.
NATURAL_HISTORY_KEYS = ("extent_drift_closed", "extent_diffusion_closed", "extent_diffusion_open", "focus_diffusion", "focus_drift",
                        "extent_drift_extrapulmonary", "extent_diffusion_extrapulmonary",
                        "extrapulmonary_to_pulmonary", "extrapulmonary_share", "diagnosis_rate")
# Smallest and largest interval death probability allowed in the likelihood (keeps the beta-binomial finite)
PROBABILITY_FLOOR = 1e-12
# The background death rate of a cohort run (per year): each cohort's own, from CohortData.background_mortality
BACKGROUND_MORTALITY_RATE = "background_mortality_rate"

COHORT_DT = 0.1  # save spacing of the cohort runs (years)
# Save spacing for fitting (years): the data are at whole years and the solution is exact at any
# spacing (CohortLikelihood.curve), so nothing finer is needed for the likelihood
FIT_DT = 1.0


def end_drifts(open_mid, closed_mid):
    """The extent drifts at the ends of the pulmonary focus axis, ``(v_O, v_C)`` at ``y = 1`` and
    ``y = 0``, of the straight line with drift ``open_mid`` (``v_O^mid``) at the middle of the O band
    and ``closed_mid`` (``v_C^mid``) at the middle of the C band (``FOCUS_BANDS``: ``y = 0.75`` and
    ``0.25``). The landscape stage estimates the drifts at the middles, which every even grid has rows at
    or evenly around; the landscape (``tb_landscape.active_course``) is written in the drifts at the ends."""
    y_open, y_closed = (sum(FOCUS_BANDS[s]) / 2.0 for s in ("O", "C"))
    slope = (open_mid - closed_mid) / (y_open - y_closed)
    return open_mid + slope * (1.0 - y_open), closed_mid - slope * y_closed


@dataclass(frozen=True)
class CohortModel:
    """The compiled cohort model and what defines it.

    Attributes:
        compiled: the compiled summer4 model (active grid plus ``recovered``).
        state: the disease-state property (``active``, ``recovered``).
        focus, extent: the grid properties (rows and columns of the active grid).
        outputs: ``cumulative_death_prop``, the cumulative proportion dead (of one person).
        natural_history_fixed: the fixed parameters the cohort runs use (``NATURAL_HISTORY_KEYS``);
            the background death rate (``BACKGROUND_MORTALITY_RATE``) is not among them and must be given.
    """

    compiled: object
    state: Property
    focus: Property
    extent: Property
    outputs: OutputSet
    natural_history_fixed: dict

    def params(self, extent_drift_open, natural_history: dict | None = None) -> dict:
        """The cohort model's parameters at one value of ``extent_drift_open``, with any
        values in ``natural_history`` (free natural-history parameters, and ``BACKGROUND_MORTALITY_RATE``)
        replacing or adding to the fixed ones."""
        return {**self.natural_history_fixed, **(natural_history or {}), "extent_drift_open": extent_drift_open}

    def open_share(self, params: dict, threshold: float = OPEN_FOCUS_MIN):
        """The O share of pulmonary patients at diagnosis: the distribution at diagnosis
        (``diagnosed_distribution``) at or above ``threshold`` on the pulmonary focus axis, over all
        pulmonary patients (rows straddling the threshold counted in proportion). JAX-traceable in
        ``params``."""
        prev = diagnosed_distribution(self.compiled, params, self.state, self.focus, self.extent)
        o_band, pulmonary = np.zeros(prev.shape), np.zeros(prev.shape)
        for band, (lo, hi) in ((o_band, (threshold, 1.0)), (pulmonary, (0.0, 1.0))):
            for f, w in focus_band_weights(self.focus, lo, hi).items():
                band[self.compiled.pmap.select(self.state["active"] & self.focus[f])] = w
        return (prev * o_band).sum() / (prev * pulmonary).sum()

    def start(self, params: dict, cohort_type: str):
        """One person, spread over patients at diagnosis in the focus band of ``cohort_type``
        (``"O"`` or ``"C"``, ``FOCUS_BANDS``), for parameters ``params``."""
        return diagnosed_start(self.compiled, params, self.state, self.focus, self.extent, *FOCUS_BANDS[cohort_type])


def linear_generator(compiled, params: dict):
    """The matrix ``Q`` of a linear model with constant rates, ``dy/dt = Q y`` (the Jacobian of
    its vector field; exact because the cohort model has no transmission)."""
    size = compiled.pmap.size
    return jax.jacfwd(lambda y: jnp.asarray(compiled.vector_field(0.0, y, params)))(jnp.zeros(size))


def build_cohort_model(focus: Property, extent: Property, fixed_params: dict = FIXED_PARAMS) -> CohortModel:
    """The untreated active course for a cohort (no entry, no transmission), on the given focus x extent grid."""
    state = Property("state", ["active", "recovered"])
    model = FlowModel(stratify_active(state, focus, extent))
    add_active_course(model, state, focus, extent)
    model.add_flow(ExitFlow("death", state.present(), Param(BACKGROUND_MORTALITY_RATE)))
    compiled = model.compile()
    # One person in total, so outputs are proportions
    outputs = OutputSet()
    outputs["cumulative_death_prop"] = 1.0 - Compartments().sum_by()
    natural_history_fixed = {k: fixed_params[k] for k in NATURAL_HISTORY_KEYS}
    return CohortModel(compiled, state, focus, extent, outputs, natural_history_fixed)


def prevalence_split(cohort_model: CohortModel, extent_drift_open, background_mortality: float,
                     natural_history: dict | None = None, threshold: float = OPEN_FOCUS_MIN) -> dict[str, float]:
    """Shares of steady-state active-TB prevalence (not of patients at diagnosis, as
    ``CohortModel.open_share``): extrapulmonary (of all), and O (at or
    above ``threshold``, by default ``OPEN_FOCUS_MIN``) of pulmonary, at one
    extent_drift_open and background death rate (and natural-history parameters replacing the fixed ones)."""
    cm = cohort_model
    p = cm.params(extent_drift_open, {**(natural_history or {}), BACKGROUND_MORTALITY_RATE: background_mortality})
    prev = np.asarray(steady_state_prevalence(cm.compiled, p, cm.state, cm.focus, cm.extent))
    rows = {f: prev[cm.compiled.pmap.select(cm.state["active"] & cm.focus[f])].sum() for f in cm.focus.traits}

    def share(lo, hi):
        return sum(rows[f] * w for f, w in focus_band_weights(cm.focus, lo, hi).items())

    pulmonary = share(0.0, 1.0)
    return {"extrapulmonary": rows.get(EXTRAPULMONARY_TRAIT, 0.0) / sum(rows.values()), "O / pulmonary": share(threshold, 1.0) / pulmonary}


@dataclass
class CohortLikelihood:
    """The log-likelihood of a set of cohorts, each at its own extent drifts.

    Every cohort shares the natural history (``extent_diffusion_closed``, ``extent_diffusion_open``,
    ``focus_diffusion``, ``focus_drift``) and the overdispersion of its deaths, and has its own two extent drifts on the
    pulmonary axis, ``extent_drift_open`` (v_O) and ``extent_drift_closed`` (v_C), and
    its own fixed background death rate (``data.background_mortality``). O and C cohorts differ
    otherwise only in where they start (``CohortModel.start``). How
    the cohorts' drifts are distributed is the numpyro model's business
    (``tb_landscape.landscape_stage.fit.hierarchical_model``).

    The data are, first, the deaths in each interval between a cohort's reports among those alive at its
    start (``data.deaths``, ``data.at_risk``), as in Ragonnet et al. With ``F(t)`` the cohort's
    cumulative proportion dead, the probability of dying in the interval ``(t_{k-1}, t_k]`` having
    survived to ``t_{k-1}`` is ``p_k = (F(t_k) - F(t_{k-1})) / (1 - F(t_{k-1}))``, and the deaths are
    beta-binomial with mean ``n_k p_k`` and variance ``n_k p_k (1 - p_k) (1 + (n_k - 1) rho)``:
    ``rho`` (``overdispersion``) is the correlation between the deaths of two people in the
    same interval, and ``rho = 0`` is the binomial. Intervals are independent given the curve.

    Second, the O share of pulmonary patients in each study that reports both O and C cohorts
    (``open_share_counts``), which anchors the focus axis: the cohort curves alone barely identify
    ``focus_diffusion`` and ``focus_drift``, which set how prevalence spreads along it. Each study's
    O patients are beta-binomial out of its O and C patients, with mean share ``q``, the O share of
    pulmonary patients at diagnosis (``CohortModel.open_share``) of a typical cohort (both drifts at their
    between-cohort means, the mean background death rate), and overdispersion ``rho_S``
    (``open_share_overdispersion``), separate from the deaths' (``open_share_loglik``).

    Third, if ``conversion`` is given, the people in that study first positive in each interval, and never
    (``conversion_loglik``), which inform how fast C disease becomes O.

    Fourth, if ``reversion`` is given, the people in that study dead, positive and negative at its second
    examination (``reversion_loglik``), which inform whether O disease becomes C or heals.

    Methods take ``nh``, a dict of shared natural-history parameters replacing the fixed ones
    (``CohortModel.natural_history_fixed``); empty or ``None``: all fixed.

    Attributes set on construction: ``cohort_types``, the cohort types present in ``data``;
    ``open_share_counts``, the O and C patients (summed cohort sizes) of each study in ``data``
    with both;
    ``year_idx``, the saved-grid index of each of ``0, data.years``; ``typical_background_mortality``,
    the mean of the cohorts' background death rates, used for a curve not tied to a cohort
    (``curve`` without ``BACKGROUND_MORTALITY_RATE`` in ``nh``: a typical or new cohort).
    """

    model: CohortModel
    data: CohortData
    dt: float = COHORT_DT
    conversion: ConversionStudy | None = None
    reversion: ReversionStudy | None = None

    def __post_init__(self):
        years = np.concatenate([[0], self.data.years])
        self.year_idx = np.round(years / self.dt).astype(int)  # saved-grid index of year 0, 1, 2, ...
        self.cohort_types = tuple(s for s in FOCUS_BANDS if s in set(self.data.cohort_type))
        self._by_type = {s: np.flatnonzero(self.data.cohort_type == s) for s in self.cohort_types}
        # Undoes the concatenation of the cohorts grouped by type
        self._inverse = np.argsort(np.concatenate([self._by_type[s] for s in self.cohort_types]))
        self.typical_background_mortality = float(np.mean(self.data.background_mortality))
        selected = self.data.cohorts.loc[self.data.cohort_ids]
        by_study = selected.pivot_table(index="author", columns="cohort_type", values="cohort_size", aggfunc="sum")
        self.open_share_counts = by_study.reindex(columns=["O", "C"]).dropna().astype(int)

    def curve(self, extent_drift_open, cohort_type: str = "O", nh: dict | None = None):
        """Cumulative proportion dead on the saved grid (every ``dt`` years), for one value of
        extent_drift_open (and of extent_drift_closed and the background death rate, if in
        ``nh``; otherwise fixed, and ``typical_background_mortality``), starting from prevalence in
        the focus band of ``cohort_type``.

        The cohort model is linear with constant rates, ``dy/dt = Q y``, so it is solved exactly:
        ``y(t + dt) = exp(Q dt) y(t)``, one matrix exponential then repeated products. This matches
        the ODE solver (``CohortModel.compiled.run``) to its tolerance, and its gradient compiles
        in seconds where the solver's, batched over many curves, took most of an hour.
        """
        m = self.model
        p = m.params(extent_drift_open, {BACKGROUND_MORTALITY_RATE: self.typical_background_mortality, **(nh or {})})
        step = jax.scipy.linalg.expm(linear_generator(m.compiled, p) * self.dt)
        n_steps = int(round(self.data.t_end / self.dt))

        def advance(y, _):
            y = step @ y
            return y, y

        y0 = m.start(p, cohort_type)
        _, ys = jax.lax.scan(advance, y0, None, length=n_steps)
        return 1.0 - jnp.concatenate([y0.sum()[None], ys.sum(axis=1)])  # one person: dead = 1 - alive

    def curves(self, open_drifts, cohort_type: str = "O", nh: dict | None = None, closed_drifts=None,
               background_mortality=None):
        """``curve`` over values of extent_drift_open (and, if given, extent_drift_closed and
        background death rates paired with them; otherwise from ``nh`` or as in ``curve``):
        (value x saved time).

        Looped with ``lax.map``, which compiles one curve, not batched with ``jax.vmap``: with free
        natural-history parameters the vmapped gradient took 7-75 minutes to compile, the looped
        one about 16 seconds, at a similar cost per evaluation."""
        nh = dict(nh or {})
        columns = {"extent_drift_closed": closed_drifts, BACKGROUND_MORTALITY_RATE: background_mortality}
        columns = {k: jnp.asarray(v) for k, v in columns.items() if v is not None}
        args = (jnp.asarray(open_drifts), columns)
        return jax.lax.map(lambda a: self.curve(a[0], cohort_type, {**nh, **a[1]}), args)

    def cohort_curves(self, open_drifts, closed_drifts, nh: dict | None = None):
        """Cumulative proportion dead at year 0, 1, 2, ..., each cohort at its own two drifts
        (arrays over ``data.cohort_ids``) and its own background death rate, starting in its own
        type's band: (cohort x year, from year 0)."""
        open_drifts, closed_drifts = jnp.asarray(open_drifts), jnp.asarray(closed_drifts)
        parts = [
            self.curves(open_drifts[idx], s, nh, closed_drifts[idx], self.data.background_mortality[idx])[:, self.year_idx]
            for s, idx in self._by_type.items()
        ]
        return jnp.concatenate(parts)[self._inverse]

    def interval_death_probabilities(self, open_drifts, closed_drifts, nh: dict | None = None):
        """``p_k``: the probability of dying between each report and the cohort's previous one,
        having survived to the previous one: (cohort x year; meaningful where ``data.observed_mask``)."""
        f = self.cohort_curves(open_drifts, closed_drifts, nh)  # cohort x (0, years)
        f_now = f[:, 1:]
        f_prev = jnp.take_along_axis(f, jnp.asarray(self.data.previous_year), axis=1)
        p = (f_now - f_prev) / (1.0 - f_prev)
        return jnp.clip(p, PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)

    def cohort_loglik(self, open_drifts, closed_drifts, overdispersion, nh: dict | None = None):
        """Beta-binomial log-likelihood of each cohort's interval deaths, summed over its reports: (cohort,)."""
        p = self.interval_death_probabilities(open_drifts, closed_drifts, nh)
        concentration = (1.0 - overdispersion) / overdispersion
        dist_ = dist.BetaBinomial(p * concentration, (1.0 - p) * concentration, total_count=jnp.asarray(self.data.at_risk))
        lls = dist_.log_prob(jnp.asarray(self.data.deaths))
        return jnp.where(self.data.observed_mask, lls, 0.0).sum(-1)

    def open_share_loglik(self, open_drift, closed_drift, open_share_overdispersion, nh: dict | None = None):
        """Beta-binomial log-likelihood of the studies' O patients out of their O and C patients
        (``open_share_counts``), given the typical cohort's O share of pulmonary patients at diagnosis at drifts
        ``open_drift`` and ``closed_drift``; 0 if no study has both kinds of cohort."""
        counts = self.open_share_counts
        if counts.empty:
            return jnp.asarray(0.0)
        m = self.model
        p = m.params(open_drift, {BACKGROUND_MORTALITY_RATE: self.typical_background_mortality, **(nh or {}),
                                  "extent_drift_closed": closed_drift})
        q = jnp.clip(m.open_share(p), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
        concentration = (1.0 - open_share_overdispersion) / open_share_overdispersion
        total = jnp.asarray(counts.sum(axis=1).to_numpy(float))
        dist_ = dist.BetaBinomial(q * concentration, (1.0 - q) * concentration, total_count=total)
        return dist_.log_prob(jnp.asarray(counts["O"].to_numpy(float))).sum()

    def _negative_and_positive_cells(self, positive_focus_min: float):
        """Which active compartments test negative (below ``positive_focus_min``) and positive: two 0/1 arrays."""
        m = self.model
        negative, positive = np.zeros(m.compiled.pmap.size), np.zeros(m.compiled.pmap.size)
        for cells, band in ((negative, (0.0, positive_focus_min)), (positive, (positive_focus_min, 1.0))):
            for f, w in focus_band_weights(m.focus, *band).items():
                if not (np.isclose(w, 0.0) or np.isclose(w, 1.0)):
                    raise ValueError(f"positive_focus_min {positive_focus_min} is not a row boundary of this grid")
                cells[m.compiled.pmap.select(m.state["active"] & m.focus[f])] = np.round(w)
        return negative, positive

    def _study_params(self, open_drift, closed_drift, nh: dict | None):
        """The parameters of a study at drifts ``open_drift`` and ``closed_drift`` and the mean background death rate."""
        return self.model.params(open_drift, {BACKGROUND_MORTALITY_RATE: self.typical_background_mortality, **(nh or {}),
                                              "extent_drift_closed": closed_drift})

    def conversion_curve(self, open_drift, closed_drift, nh: dict | None = None):
        """Cumulative proportion of the ``conversion`` study's people who have ever been positive, at each of
        its ``years``, at drifts ``open_drift`` and ``closed_drift`` and the mean background death rate.

        They were found by a survey, so they start as steady-state prevalence (not patients at diagnosis)
        below ``positive_focus_min``. Conversion is the first time they reach it: with positive cells
        made absorbing, the proportion in them at ``t`` is the proportion ever positive. People who heal or
        die first never convert, but stay in the denominator, as in the study's."""
        m, study = self.model, self.conversion
        p = self._study_params(open_drift, closed_drift, nh)
        negative, positive = self._negative_and_positive_cells(study.positive_focus_min)
        start = steady_state_prevalence(m.compiled, p, m.state, m.focus, m.extent) * negative
        first_passage = linear_generator(m.compiled, p) * (1.0 - positive)  # no moves out of positive cells
        step = jax.scipy.linalg.expm(first_passage)  # one year
        y, ever_positive = start / start.sum(), []
        for _ in range(study.years[-1]):
            y = step @ y
            ever_positive.append((y * positive).sum())
        return jnp.stack(ever_positive)[np.array(study.years) - 1]

    def conversion_loglik(self, open_drift, closed_drift, nh: dict | None = None):
        """Multinomial log-likelihood of the ``conversion`` study's people first positive in each interval
        between its reports, or never (``ConversionStudy.outcome_counts``)."""
        return self.conversion_loglik_at(self.conversion_curve(open_drift, closed_drift, nh))

    def conversion_loglik_at(self, curve):
        """``conversion_loglik`` given its ``conversion_curve``."""
        p = jnp.diff(jnp.concatenate([jnp.zeros(1), curve, jnp.ones(1)]))
        p = jnp.clip(p, PROBABILITY_FLOOR, 1.0)
        return dist.Multinomial(total_count=self.conversion.size, probs=p / p.sum()).log_prob(
            jnp.asarray(self.conversion.outcome_counts))

    def reversion_outcome(self, open_drift, closed_drift, nh: dict | None = None):
        """Proportions of the ``reversion`` study's people dead, positive and negative at its second examination, at
        drifts ``open_drift`` and ``closed_drift`` and the mean background death rate.

        They were found by a survey, so they start as steady-state prevalence at or above ``positive_focus_min``.
        Their state is that at the second examination only: someone who turned negative and positive again is positive.
        Negative people are below ``positive_focus_min`` or healed."""
        m, study = self.model, self.reversion
        p = self._study_params(open_drift, closed_drift, nh)
        negative, positive = self._negative_and_positive_cells(study.positive_focus_min)
        negative[m.compiled.pmap.select(m.state["recovered"])] = 1.0
        start = steady_state_prevalence(m.compiled, p, m.state, m.focus, m.extent) * positive
        y = jax.scipy.linalg.expm(linear_generator(m.compiled, p) * study.years) @ (start / start.sum())
        still_positive, now_negative = (y * positive).sum(), (y * negative).sum()
        return jnp.stack([1.0 - still_positive - now_negative, still_positive, now_negative])

    def reversion_loglik(self, open_drift, closed_drift, nh: dict | None = None):
        """Multinomial log-likelihood of the ``reversion`` study's ``ReversionStudy.outcome_counts``."""
        return self.reversion_loglik_at(self.reversion_outcome(open_drift, closed_drift, nh))

    def reversion_loglik_at(self, outcome):
        """``reversion_loglik`` given its ``reversion_outcome``."""
        p, counts = jnp.clip(outcome, PROBABILITY_FLOOR, 1.0), self.reversion.outcome_counts
        return dist.Multinomial(total_count=int(counts.sum()), probs=p / p.sum()).log_prob(jnp.asarray(counts))

    def loglik(self, open_drifts, closed_drifts, overdispersion, nh: dict | None = None):
        """Log-likelihood of all the cohorts' data (independent cohorts)."""
        return self.cohort_loglik(open_drifts, closed_drifts, overdispersion, nh).sum()
