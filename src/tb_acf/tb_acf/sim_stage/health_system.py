"""Passive case detection and treatment (docs/case-detection.md), ported from tb_macroeconomics.

Detection moves people from each active cell to ``treatment`` at

    r(t) * g(x) * h(y),

- r(t): the effective detection rate of the most severe disease (far-advanced, x = 1, and at the
  O end, y = 1), per year, scaled up over calendar time (``passive_detection_rate``);
- g(x) = x^k: the effect of extent, with k = ``detect_extent_power`` (expected above 1, because
  presenting for care has a symptom threshold), averaged over each extent column;
- h(y) = a + (1 - a) y: the effect of focus, with a = ``detect_focus_floor`` (1 for now, so
  focus has no effect).

Treatment ends after ``rx_duration`` in success (to ``recovered``), relapse (back to the
minimal-extent column of the active grid) or death (``rx_death``), as in tb_macroeconomics'
``add_treatment_flows``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from summer4 import ExitFlow, FlowModel, Multiply, Param, Property, Time, TransitionFlow
from summer4.timevarying import linear

from tb_acf.active_course import entry_focus_split, focus_centres_with_extrapulmonary


def cosine_curve(arg, times: Sequence[float], values: Sequence[object]):
    """Half-cosine interpolation of ``values`` at ``times``, evaluated at ``arg``.

    Between neighbouring knots the curve is v_i + (v_(i+1) - v_i) (1 - cos(pi u)) / 2, with u
    the fraction of the way from t_i to t_(i+1); it is flat outside the knots. This is
    tb_macroeconomics' ``get_cos_multicurve``, built from summer4 expressions: a linear map from
    ``arg`` to the knot index s, then the index warped within its segment.
    """
    index = linear(arg, times, [float(i) for i in range(len(times))])
    whole = np.floor(index)
    warped = whole + 0.5 * (1.0 - np.cos(np.pi * (index - whole)))
    return linear(warped, [float(i) for i in range(len(times))], values)


# Calendar years of the scale-up of passive detection (tb_macroeconomics, Vietnam): none before
# 1957, then rising through 1986 and 2007 to the current rate in 2014. tb_macroeconomics' COVID-19
# fall in 2021 is left out.
DETECTION_YEARS = (1957.0, 1986.0, 2007.0, 2014.0)


def passive_detection_rate(start_year: float):
    """r(t), the effective passive detection rate of the most severe disease (per year).

    Zero until 1957, then a half-cosine scale-up (``cosine_curve``) through 1986 and 2007 to
    ``detect_rate_current`` in 2014. The 2007 rate is ``rel_detect_2007`` times the current rate
    and the 1986 rate ``rel_detect_1986`` times the 2007 rate; constant from 2014. Model time t is
    calendar year ``start_year + t``.
    """
    now = Param("detect_rate_current")
    rate_2007 = now * Param("rel_detect_2007")
    rate_1986 = rate_2007 * Param("rel_detect_1986")
    values = (0.0, rate_1986, rate_2007, now)
    return cosine_curve(Time(), [y - start_year for y in DETECTION_YEARS], values)


def extent_detection_weights(extent: Property, power: str = "detect_extent_power") -> dict[str, object]:
    """g(x) = x^k averaged over each extent column (k the parameter named ``power``, by default
    ``detect_extent_power``; the progression stage's contact detection has its own).

    Column j covers [lo, hi] = [(j - 1)/n, j/n]; its average of x^k is
    n (hi^(k+1) - lo^(k+1)) / (k + 1) (docs/case-detection.md, section 8). The lo = 0 term of the
    first column is left out (it is zero), which keeps the gradient in k finite there.
    """
    n = len(extent.traits)
    k1 = Param(power) + 1.0
    weights = {}
    for j, e in enumerate(extent.traits):
        lo, hi = j / n, (j + 1) / n
        upper = hi**k1
        weights[e] = n * (upper if j == 0 else upper - lo**k1) / k1
    return weights


def focus_detection_weights(focus: Property) -> dict[str, object]:
    """h(y) = a + (1 - a) y at each focus row's centre (a = ``detect_focus_floor``); h is linear,
    so this is also its average over the row. The extrapulmonary row counts as y = 0 (h = a)."""
    a = Param("detect_focus_floor")
    return {f: a + (1.0 - a) * y for f, y in focus_centres_with_extrapulmonary(focus).items()}


def add_detection(model: FlowModel, state: Property, focus: Property, extent: Property, start_year: float):
    """Passive detection ``detection``: each active cell to ``treatment`` at r(t) g(x) h(y).

    One ``Multiply`` per extent column and per focus row, which summer4 composes, so each cell
    gets its own g(x) h(y). Returns the FlowRef.
    """
    adjust = [Multiply(w, where=extent[e]) for e, w in extent_detection_weights(extent).items()]
    adjust += [Multiply(w, where=focus[f]) for f, w in focus_detection_weights(focus).items()]
    return model.add_flow(
        TransitionFlow("detection", state["active"], state["treatment"], passive_detection_rate(start_year), adjust=adjust)
    )


def treatment_outcome_proportions(duration, success, death_share, background_death_rate) -> dict[str, object]:
    """Proportions of a treatment course ending in success, relapse and death from TB.

    tb_macroeconomics' ``compute_outcome_props``. Background deaths during a course of length
    delta happen with probability 1 - exp(-delta mu) (mu the background death rate; those people
    leave through the model's background ``death`` flow). The unsuccessful share 1 - TSR splits
    into deaths (``death_share`` of it) and relapse (the rest); background deaths are subtracted
    from the deaths, so only deaths in excess of background mortality are TB deaths on treatment.
    """
    natural = 1.0 - np.exp(-duration * background_death_rate)
    tb_death = np.maximum((1.0 - success) * death_share - natural, 0.0)
    relapse = np.maximum(1.0 - success - tb_death - natural, 0.0)
    return {
        "success": np.maximum(1.0 - relapse - tb_death - natural, 0.0),
        "relapse": relapse,
        "rx_death": tb_death,
    }


def add_treatment(model: FlowModel, state: Property, focus: Property, extent: Property, background_death_rate):
    """Treatment outcomes, each proportion (``treatment_outcome_proportions``) over
    ``rx_duration`` as a competing rate (per year):

    - ``treatment_success`` to ``recovered``;
    - ``relapse`` to the active grid's minimal-extent column, split over the focus rows as at entry (``entry_focus_split``)
      (as new disease is; tb_macroeconomics sent relapse to subclinical, low-infectious TB);
    - ``rx_death``, TB death on treatment (an exit; births replace it).

    ``background_death_rate`` is the rate the model's background ``death`` flow uses (a parameter
    or, with demography, by age and time). Treatment success (``treatment_success_rate``) and the
    deaths' share of unsuccessful outcomes (``prop_unsuccessful_death``) are constant for now.
    Returns the ``rx_death`` FlowRef.
    """
    duration = Param("rx_duration")
    props = treatment_outcome_proportions(
        duration, Param("treatment_success_rate"), Param("prop_unsuccessful_death"), background_death_rate
    )
    model.add_flow(TransitionFlow("treatment_success", state["treatment"], state["recovered"], props["success"] / duration))
    model.add_flow(
        TransitionFlow(
            "relapse",
            state["treatment"],
            state["active"] & extent[extent.traits[0]],
            props["relapse"] / duration,
            split=entry_focus_split(focus),
        )
    )
    return model.add_flow(ExitFlow("rx_death", state["treatment"], props["rx_death"] / duration))
