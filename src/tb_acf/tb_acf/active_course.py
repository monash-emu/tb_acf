"""Untreated active TB as a drift-diffusion landscape on a focus x extent grid.

The design, and the reasons for each choice, are in ``docs/active-tb-landscape.md``.

The ``active`` state is people with macroscopic pathology. That does not necessarily mean
they are symptomatic, infectious or radiologically detectable,
which are all handled separately conceptually.

Two conceptual coordinates (which later map to compartments/strata), each on [0, 1]:

- extent ``x``: the load of macroscopic pathology, minimal (0) to far advanced (1);
- focus ``y``: proximity to the airways, extrapulmonary (0) to airway (1).

The grid has ``m`` focus rows by ``n`` extent columns (the traits of the ``focus`` and
``extent`` properties, in declaration order). Cell centres are therefore ``y_i = (i - 1/2) / m``
and ``x_j = (j - 1/2) / n`` (numbering from one).
The grid size is a numerical resolution only: the parameters keep
their meaning (per-year units) at any ``m`` and ``n``.

Movement incorporates both drift and diffusion along each axis,
to vertically or horizontally adjacent compartments
(no diagonal moves are allowed).

- extent drift ``v_x(y) = v_low * (1 - y) + airway_drift * y`` (varies by row),
- focus drift ``v_y(x) = c * x`` (varies by column, towards the airways),
- constant diffusions ``D_x`` and ``D_y``.

Moves on both axes use the Scharfetter-Gummel scheme, with the Bernoulli function
``B(z) = z / (exp(z) - 1)`` and the grid Peclet numbers ``Pe = v_x / (D_x n)`` (extent) and
``Pe_y = v_y / (D_y m)`` (focus). Every rate is positive and smooth in the drift (the upwind
``max(v, 0)`` put kinks in the likelihood wherever a row's drift crossed zero), the two
directions differ by exactly the drift (``right - left = v_x n``, ``down - up = v_y m``), and the
extra spread from the grid is far smaller than upwind's (docs/active-tb-landscape.md, 4.4).

====================  ============================  ===============================
move                  rate                          where
====================  ============================  ===============================
right (more extent)   ``D_x n^2 B(-Pe)``            out of column n it is TB death
left (less extent)    ``D_x n^2 B(Pe)``             not from column 1
healing               ``D_x n B(v_x / D_x)``        column 1 only, to recovered
down a row (airways)  ``D_y m^2 B(-Pe_y)``          not from row m
up a row              ``D_y m^2 B(Pe_y)``           not from row 1
====================  ============================  ===============================

Entry from the incipient state is into column 1, spread uniformly over the rows
(``uniform_focus_split``).

Historical cohorts start from steady-state prevalence restricted to a band of focus
(``occupancy_start``).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from summer4 import (
    ExitFlow,
    FlowModel,
    Overwrite,
    Param,
    Property,
    PropertyMap,
    TraitChain,
    TransitionFlow,
)

EXTENT_DRIFT_EXTRAPUL = "extent_drift_extrapul"
EXTENT_DRIFT_AIRWAY = "extent_drift_airway"
EXTENT_DIFFUSION = "extent_diffusion"
FOCUS_DIFFUSION = "focus_diffusion"
AIRWAY_PULL = "airway_pull"

# The landscape parameters, in the order of docs/active-tb-landscape.md. Their symbols, meanings
# and units are in tb_acf.parameters.PARAMETERS. Axis lengths are 1, so drifts are per year and
# diffusions are (axis lengths squared) per year.
LANDSCAPE_PARAMS = (EXTENT_DRIFT_EXTRAPUL, EXTENT_DRIFT_AIRWAY, EXTENT_DIFFUSION, FOCUS_DIFFUSION, AIRWAY_PULL)


def consecutive(prop: Property) -> tuple[tuple[str, str], ...]:
    """Adjacent trait pairs in declaration order: (t0, t1), (t1, t2), ..."""
    t = prop.traits
    return tuple((t[k], t[k + 1]) for k in range(len(t) - 1))


def consecutive_rev(prop: Property) -> tuple[tuple[str, str], ...]:
    """Adjacent trait pairs in reverse: (t1, t0), (t2, t1), ..."""
    t = prop.traits
    return tuple((t[k + 1], t[k]) for k in range(len(t) - 1))


def cell_centres(prop: Property) -> dict[str, float]:
    """Coordinate on [0, 1] of each trait's cell centre: (k + 1/2) / number of traits."""
    size = len(prop.traits)
    return {t: (k + 0.5) / size for k, t in enumerate(prop.traits)}


def stratify_active(state_prop: Property, focus: Property, extent: Property) -> PropertyMap:
    """Compartment structure with ``state_prop['active']`` split into a focus x extent grid.

    Focus is stratified before extent, so active compartments are ordered row by row
    (rows = focus, columns = extent). Use this for every model that carries the active
    course (population and cohort), so they share exactly the same grid.
    """
    return (
        PropertyMap.from_property(state_prop)
        .stratify(focus, where=state_prop["active"])
        .stratify(extent, where=state_prop["active"])
    )


def extent_drift(y: float):
    """Extent drift (rate expression) in a row at focus ``y``."""
    return Param(EXTENT_DRIFT_EXTRAPUL) * (1.0 - y) + Param(EXTENT_DRIFT_AIRWAY) * y


# Keeps r / sinh(r) away from 0 / 0 at zero drift; B is then off by about BERNOULLI_EPS**2 / 6.
BERNOULLI_EPS = 1e-4


def bernoulli(z):
    """``B(z) = z / (exp(z) - 1)`` (``B(0) = 1``) as a smooth rate expression.

    Written as ``exp(-z/2) * r / sinh(r)`` with ``r = sqrt((z/2)^2 + eps^2)``: ``u / sinh(u)``
    is even, so replacing ``|z/2|`` by ``r`` changes it by ``O(eps^2)`` and removes the
    singular form at ``z = 0`` without a branch (rate expressions have no ``where``).
    Evaluated as ``2 r exp(-z/2 - r) / (1 - exp(-2r))``, the same quantity, so that nothing
    overflows at large ``|z|`` (small diffusion; ``sinh`` overflowed at ``|z|`` above about 1400).
    """
    r = np.sqrt((z / 2.0) ** 2 + BERNOULLI_EPS**2)
    return 2.0 * r * np.exp(-z / 2.0 - r) / (1.0 - np.exp(-2.0 * r))


# Rate floor (per year) in ``scharfetter_gummel_pair``, standing in for 0 / 0 when there is neither
# drift nor diffusion; and a diffusion floor so that zero diffusion gives tanh(inf), not 0 / 0.
SG_RATE_EPS = 1e-10
SG_DIFFUSION_TINY = 1e-30


def scharfetter_gummel_pair(drift_rate, diffusion_rate):
    """Scharfetter-Gummel rates with and against the drift, finite at zero diffusion.

    With ``a = v / (2h)`` (half the drift rate ``v/h``) and ``b = D / h^2`` (the diffusion rate),
    ``b B(-Pe) = a coth(a/b) + a`` and ``b B(Pe) = a coth(a/b) - a``, with ``Pe = 2a/b = v h / D``
    (docs/active-tb-landscape.md, 4.4). Written this way the rates do not overflow for small ``D``,
    and at ``D = 0`` they are the upwind rates with no diffusion (``v/h`` and 0 for ``v > 0``), the
    fallback of section 7. ``|a|`` is replaced by ``sqrt(a^2 + eps^2)`` as in ``bernoulli``.
    Returns ``(rate with the drift's positive direction, rate against it)``.
    """
    a = drift_rate / 2.0
    r = np.sqrt(a**2 + SG_RATE_EPS**2)
    s = r / np.tanh(r / (diffusion_rate + SG_DIFFUSION_TINY))
    return s + a, s - a


def add_active_course(
    m: FlowModel,
    state_prop: Property,
    focus: Property,
    extent: Property,
    recovered: str = "recovered",
):
    """Add the untreated active-course flows on ``state_prop['active']``.

    Adds ``extent_right``, ``extent_left``, ``focus_down``, ``focus_up`` (moves between
    adjacent cells), ``healing`` (column 1 to ``state_prop[recovered]``) and ``tb_death``
    (out of column n). Each flow names its moving property through a ``TraitChain`` and
    leaves the other grid property free on both sides, so nobody changes row on an extent
    move or column on a focus move. Rates that vary by row (or column) are set with one
    ``Overwrite`` per row (or column). Returns the ``tb_death`` FlowRef.
    """
    rows, cols = len(focus.traits), len(extent.traits)
    y_centre, x_centre = cell_centres(focus), cell_centres(extent)
    active = state_prop["active"]
    d_x, d_y, pull = Param(EXTENT_DIFFUSION), Param(FOCUS_DIFFUSION), Param(AIRWAY_PULL)

    def by_row(rate_of_drift):
        """One Overwrite per focus row, with the rate a function of that row's extent drift."""
        return [Overwrite(rate_of_drift(extent_drift(y)), where=focus[f]) for f, y in y_centre.items()]

    # Scharfetter-Gummel: the exact flux for constant drift and diffusion across one cell
    # (width 1/n), and for healing across a unit length (so its rate scales with n).
    def right_rate(v):
        return d_x * cols**2 * bernoulli(-v / (d_x * cols))

    def left_rate(v):
        return d_x * cols**2 * bernoulli(v / (d_x * cols))

    def healing_rate(v):
        return d_x * cols * bernoulli(v / d_x)

    if cols > 1:
        for name, pairs, rate in (
            ("extent_right", consecutive(extent), right_rate),
            ("extent_left", consecutive_rev(extent), left_rate),
        ):
            m.add_flow(
                TransitionFlow(
                    name, active, active, 0.0,
                    pairing=TraitChain(extent, pairs), adjust=by_row(rate),
                )
            )
    if rows > 1:
        # Scharfetter-Gummel on focus too, with focus drift v_y = c x constant down a column:
        # down D_y m^2 B(-Pe_y), up D_y m^2 B(Pe_y), Pe_y = c x / (D_y m), in the form that is
        # finite at D_y = 0
        def by_column(which):
            """One Overwrite per extent column: the down (0) or up (1) focus rate."""
            return [
                Overwrite(scharfetter_gummel_pair(pull * x * rows, d_y * rows**2)[which], where=extent[e])
                for e, x in x_centre.items()
            ]

        for name, pairs, which in (
            ("focus_down", consecutive(focus), 0),
            ("focus_up", consecutive_rev(focus), 1),
        ):
            m.add_flow(
                TransitionFlow(
                    name, active, active, 0.0,
                    pairing=TraitChain(focus, pairs), adjust=by_column(which),
                )
            )
    m.add_flow(
        TransitionFlow(
            "healing",
            active & extent[extent.traits[0]],
            state_prop[recovered],
            0.0,
            adjust=by_row(healing_rate),
        )
    )
    return m.add_flow(
        ExitFlow("tb_death", active & extent[extent.traits[-1]], 0.0, adjust=by_row(right_rate))
    )


def uniform_focus_split(focus: Property) -> dict[str, dict[str, float]]:
    """``split=`` for entry into the active state: equal shares across the focus rows."""
    return {focus.name: {f: 1.0 / len(focus.traits) for f in focus.traits}}


def infectiousness_weights(focus: Property, extent: Property) -> dict[tuple[str, str], float]:
    """Relative infectiousness ``x * y`` at each cell centre, keyed by (focus, extent) trait."""
    y_centre, x_centre = cell_centres(focus), cell_centres(extent)
    return {(f, e): x * y for f, y in y_centre.items() for e, x in x_centre.items()}


def infectiousness_pairs(focus: Property, extent: Property) -> list[tuple[Any, float]]:
    """The ``x * y`` cell weights as ``ForceOfInfection(infectiousness=...)`` pairs.

    summer4 multiplies every pair whose selector matches a compartment, so one factor per
    focus row (``y``) and one per extent column (``x``) gives each active cell ``x * y``,
    the same weights as :func:`infectiousness_weights` in one weighted sum (36 separate
    ``Reduce`` terms on a 6 x 6 grid lower to about twice the operations).
    """
    y_centre, x_centre = cell_centres(focus), cell_centres(extent)
    return [(focus[f], y) for f, y in y_centre.items()] + [(extent[e], x) for e, x in x_centre.items()]


def focus_band_weights(focus: Property, lower: float, upper: float) -> dict[str, float]:
    """Share of each focus row's height that lies in the band ``[lower, upper)`` of ``y``.

    Row ``i`` (numbering from one) covers ``[(i - 1)/m, i/m]``. A row that straddles a
    threshold is counted in proportion, so a band means the same thing at any grid size.
    """
    size = len(focus.traits)
    return {
        f: max(min(upper, (k + 1) / size) - max(lower, k / size), 0.0) * size
        for k, f in enumerate(focus.traits)
    }


def occupancy_start(
    compiled,
    params: dict,
    state_prop: Property,
    focus: Property,
    extent: Property,
    y_lower: float,
    y_upper: float,
):
    """Initial state for a cohort drawn from prevalent untreated TB in a focus band.

    With constant entry into column 1 (spread evenly over the rows, as in the population
    model), steady-state prevalence in each active cell is proportional to the expected
    time one entrant spends there, ``tau = (-Q)^-1 e``. Here ``Q`` is the generator of
    the active cells (moves, healing, TB death and any other exits in ``compiled``) and
    ``e`` the entry distribution. The cohort model is linear, so ``Q`` is the Jacobian of
    its vector field. Prevalence does not depend on how much incidence there is, only on
    the parameters of the active course, so this is computed for each parameter set.

    Prevalence is then restricted to the band ``y_lower <= y < y_upper`` (with partial
    rows, as in :func:`focus_band_weights`) and normalised to one person. Returns a
    ``y0`` array for ``compiled.run``, in ``compiled.pmap`` order. JAX-traceable in
    ``params``, so it can sit inside ``jax.vmap`` and a likelihood.
    """
    pmap = compiled.pmap
    active = pmap.select(state_prop["active"])
    entry = np.zeros(pmap.size)
    entry[pmap.select(state_prop["active"] & extent[extent.traits[0]])] = 1.0 / len(focus.traits)
    band = np.zeros(pmap.size)
    for f, share in focus_band_weights(focus, y_lower, y_upper).items():
        band[pmap.select(state_prop["active"] & focus[f])] = share

    def field(y):
        return jnp.asarray(compiled.vector_field(0.0, y, params))

    generator = jax.jacfwd(field)(jnp.zeros(pmap.size))[np.ix_(active, active)]
    occupancy = jnp.linalg.solve(-generator, entry[active])
    weighted = occupancy * band[active]
    return jnp.zeros(pmap.size).at[active].set(weighted / weighted.sum())


def point_start(
    state_prop: Property, focus: Property, extent: Property, x0: float, y0: float, total: float = 1.0
) -> dict:
    """Initial population at the point (x0, y0), shared over the nearest cell centres.

    Bilinear interpolation between the (up to four) neighbouring cell centres, so the
    starting state means the same thing at any grid size. Points outside the outermost
    centres are clamped to them. Returns a dict for ``FlowModel.set_initial_population``.
    """

    def weights(prop: Property, coord: float) -> dict[str, float]:
        size = len(prop.traits)
        pos = min(max(coord * size - 0.5, 0.0), size - 1.0)
        lo = int(np.floor(pos))
        hi, frac = min(lo + 1, size - 1), pos - lo
        w = {prop.traits[lo]: 1.0 - frac}
        w[prop.traits[hi]] = w.get(prop.traits[hi], 0.0) + frac
        return w

    start = {}
    for f, wf in weights(focus, y0).items():
        for e, we in weights(extent, x0).items():
            if wf * we > 0.0:
                start[state_prop["active"] & focus[f] & extent[e]] = total * wf * we
    return start


def grid(n_focus: int = 6, n_extent: int = 6) -> tuple[Property, Property]:
    """Focus rows (1 = extrapulmonary) by extent columns (1 = minimal), as in the notebook."""
    focus = Property("pulmonary_focus", [str(i) for i in range(1, n_focus + 1)])
    extent = Property("extent", [str(j) for j in range(1, n_extent + 1)])
    return focus, extent
