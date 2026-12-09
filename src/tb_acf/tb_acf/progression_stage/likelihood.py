"""The progression stage's likelihood: the contact cohorts' diagnoses, interval by interval.

Each source is reduced to intervals of time since infection, each with the number at risk at its
start and the cases diagnosed in it (``Intervals``). Given the model's cumulative proportion
diagnosed $F(t)$ for the interval's age group, the cases are binomial with probability
$(F(b) - F(a)) / (1 - F(a))$ for an interval $[a, b]$ (``docs/progression-stage.md``, section 6).
One likelihood per source, summed.

Parameters by age (``AGE_SPECIFIC``): $\\pi$ and $\\kappa$ have one value per age group, named
``progression_rate[0-4]`` and so on; $h$ and $\\omega$ are shared (``docs/progression-stage.md``,
section 5).

Approximations, all to revisit:

- **Infection at time zero** (no offset): Reichler's cases diagnosed before or on the day the index
  case's treatment started are counted in its first month.
- **Trauer's censoring is not in the figure**, so its intervals take everyone not yet diagnosed as
  still at risk, and stop at the last time its Kaplan-Meier curve shows for each age
  (``TRAUER_RAW_KM``). This overstates those at risk late in follow-up.
- **Reichler is not split by age**: its curve is a mixture of the age groups' curves with weights
  ``REICHLER_AGE_WEIGHTS``, for now all adult (15+) until its age mix is known.
- No censoring for preventive therapy yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from tb_acf import latency_data
from tb_acf.progression_stage.model import ProgressionCohortModel

AGE_GROUPS = latency_data.AGE_GROUPS
AGE_SPECIFIC = ("progression_rate", "containment_rate")
SHARED = ("late_reactivation_rate", "reactivation_share")

DAYS_PER_YEAR = 365.25
DAYS_PER_MONTH = 30.0  # Reichler's months (latency_data.reichler_life_table)
TRAUER_BIN_EDGES = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0)  # years
REICHLER_AGE_WEIGHTS = {"15+": 1.0}  # placeholder until Reichler's age mix is known

PROBABILITY_FLOOR = 1e-12
SOLVE_DT = 7.0 / DAYS_PER_YEAR  # one week


@dataclass(frozen=True)
class Intervals:
    """One source's data as intervals of time since infection (years): ``start`` and ``end``, the
    number ``at_risk`` at the start and the ``cases`` diagnosed in each; ``age_group`` is the age
    group whose curve applies (``"all"`` for a mixture over age groups)."""

    source: str
    age_group: str
    start: np.ndarray
    end: np.ndarray
    at_risk: np.ndarray
    cases: np.ndarray


def sloot_intervals() -> list[Intervals]:
    """Sloot's life table by age, as published."""
    table = latency_data.sloot_life_table()
    return [
        Intervals("sloot2014", g, *(rows[c].to_numpy(float) for c in ("start_year", "end_year", "at_risk", "cases")))
        for g, rows in table.groupby("age_group", sort=False)
    ]


def reichler_intervals() -> list[Intervals]:
    """Reichler's Table 3, months converted to years; the rows before the index case's treatment
    and for its first day are merged into the first month (module docstring)."""
    table = latency_data.reichler_life_table()
    early = table["end_month"] <= 1
    first = {"start": 0.0, "end": DAYS_PER_MONTH / DAYS_PER_YEAR,
             "at_risk": float(table.loc[early, "observed"].iloc[0]), "cases": float(table.loc[early, "cases"].sum())}
    rest = table[~early]
    start = np.concatenate([[first["start"]], (rest["start_month"].to_numpy(float) - 1) * DAYS_PER_MONTH / DAYS_PER_YEAR])
    end = np.concatenate([[first["end"]], rest["end_month"].to_numpy(float) * DAYS_PER_MONTH / DAYS_PER_YEAR])
    at_risk = np.concatenate([[first["at_risk"]], rest["observed"].to_numpy(float)])
    cases = np.concatenate([[first["cases"]], rest["cases"].to_numpy(float)])
    return [Intervals("reichler2018", "all", start, end, at_risk, cases)]


def trauer_intervals() -> list[Intervals]:
    """Trauer's Kaplan-Meier steps by age, binned at ``TRAUER_BIN_EDGES`` up to the last time
    shown for each age; everyone not yet diagnosed is taken as at risk (module docstring)."""
    steps = latency_data.trauer_steps()
    out = []
    for g in AGE_GROUPS:
        rows = steps[steps["age_group"] == g]
        last = latency_data.TRAUER_RAW_KM[g][0] / DAYS_PER_YEAR
        edges = np.array([e for e in TRAUER_BIN_EDGES if e < last] + [last])
        years = rows["day"].to_numpy(float) / DAYS_PER_YEAR
        cases, _ = np.histogram(years, bins=edges, weights=rows["events"].to_numpy(float))
        at_risk = latency_data.TRAUER_CONTACTS[g] - np.concatenate([[0.0], np.cumsum(cases)[:-1]])
        out.append(Intervals("trauer2016", g, edges[:-1], edges[1:], at_risk, cases))
    return out


def all_intervals() -> list[Intervals]:
    """Every source's intervals."""
    return trauer_intervals() + sloot_intervals() + reichler_intervals()


def age_params(model: ProgressionCohortModel, theta: dict, age_group: str) -> dict:
    """The model's parameters for one age group: ``AGE_SPECIFIC`` values from
    ``theta['<name>[<age_group>]']``, ``SHARED`` values from ``theta['<name>']``."""
    values = {name: theta[f"{name}[{age_group}]"] for name in AGE_SPECIFIC}
    values.update({name: theta[name] for name in SHARED if name in theta})
    return model.params(values)


@dataclass
class ProgressionLikelihood:
    """The binomial likelihood of every source's intervals under the progression cohort model."""

    model: ProgressionCohortModel
    intervals: list[Intervals]
    dt: float = SOLVE_DT

    def __post_init__(self):
        self.t_end = max(float(iv.end.max()) for iv in self.intervals)
        self.n_steps = int(np.ceil(self.t_end / self.dt))
        self.times = np.arange(self.n_steps + 1) * self.dt

    def curves(self, theta: dict) -> dict[str, jnp.ndarray]:
        """The cumulative proportion diagnosed on ``self.times``, by age group, and ``"all"``
        (Reichler's mixture, ``REICHLER_AGE_WEIGHTS``)."""
        rows = self.model.cumulative_diagnosed_many([age_params(self.model, theta, g) for g in AGE_GROUPS], self.times[-1], self.dt)
        out = dict(zip(AGE_GROUPS, rows))
        out["all"] = sum(w * out[g] for g, w in REICHLER_AGE_WEIGHTS.items())
        return out

    def interval_probabilities(self, curve, iv: Intervals):
        """$(F(b) - F(a)) / (1 - F(a))$ for each interval, with $F$ interpolated on ``self.times``."""
        f_start = jnp.interp(iv.start, self.times, curve)
        f_end = jnp.interp(iv.end, self.times, curve)
        p = (f_end - f_start) / (1.0 - f_start)
        return jnp.clip(p, PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)

    def loglik_by_source(self, theta: dict) -> dict[str, jnp.ndarray]:
        """Binomial log-likelihood (without the binomial coefficients, which do not depend on
        the parameters), summed within each source."""
        curves = self.curves(theta)
        out: dict[str, jnp.ndarray] = {}
        for iv in self.intervals:
            p = self.interval_probabilities(curves[iv.age_group], iv)
            ll = jnp.sum(iv.cases * jnp.log(p) + (iv.at_risk - iv.cases) * jnp.log1p(-p))
            out[iv.source] = out.get(iv.source, 0.0) + ll
        return out

    def loglik(self, theta: dict):
        """The total log-likelihood over sources."""
        return sum(self.loglik_by_source(theta).values())
