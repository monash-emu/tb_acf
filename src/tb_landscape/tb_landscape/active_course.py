"""Untreated active TB as a drift-diffusion landscape on a focus x extent grid.

The design, and the reasons for each choice, are in ``docs/active-tb-landscape.md``.

The ``active`` state is people with macroscopic pathology. That does not necessarily mean
they are symptomatic, infectious or radiologically detectable,
which are all handled separately conceptually.

Two conceptual coordinates (which later map to compartments/strata), each on [0, 1]:

- extent ``x``: the load of macroscopic pathology (or, for extrapulmonary disease, its
  severity), minimal (0) to far advanced (1);
- focus ``y``: for pulmonary disease, proximity to the airways, from the C end (0, furthest
  from the airways) to the O end (1).  O and C are docs/landscape-stage.md's names for the two kinds
  of cohort (historically "open" and "closed" TB) that start at each end.

Extrapulmonary disease is one extra focus row, the first (trait ``EXTRAPULMONARY_TRAIT``), outside the
pulmonary focus axis: it has an extent course of its own (its own drift and diffusion, so its
duration and fatality can be set apart from pulmonary disease), and people move from it into the
first pulmonary row, at the same extent, at a constant rate (extrapulmonary disease becoming
pulmonary). Nothing moves the other way.

The grid has one extrapulmonary row and ``m`` pulmonary focus rows by ``n`` extent columns (the
traits of the ``focus`` and ``extent`` properties, in declaration order). Pulmonary cell centres
are ``y_i = (i - 1/2) / m`` and ``x_j = (j - 1/2) / n`` (numbering from one). The grid size is a
numerical resolution only: the parameters keep their meaning (per-year units) at any ``m`` and
``n``.

Movement incorporates both drift and diffusion along each axis,
to vertically or horizontally adjacent compartments
(no diagonal moves are allowed).

- extent drift ``v_x(y) = v_C * (1 - y) + v_O * y`` in pulmonary row ``y`` (``v_C`` =
  ``extent_drift_closed``, ``v_O`` = ``extent_drift_open``), and ``v_E``
  (``extent_drift_extrapulmonary``) in the extrapulmonary row;
- focus drift ``v_y(x) = v_F * x`` (``v_F`` = ``focus_drift``) between pulmonary rows (varies by
  column, towards the O end);
- extent diffusion ``D_x(y)`` in pulmonary row ``y``, a straight line on the log scale through ``D_C``
  (``extent_diffusion_closed``) at ``y = 0.25`` and ``D_O`` (``extent_diffusion_open``) at ``y = 0.75``,
  the middles of the C and O halves: ``log D_x(y) = (1 - w) log D_C + w log D_O``,
  ``w = (y - 0.25) / 0.5``. It is constant along a row (docs/active-tb-landscape.md, "How movement varies
  across the landscape");
- constant diffusions ``D_E`` (``extent_diffusion_extrapulmonary``, extent in the extrapulmonary row)
  and ``D_y`` (focus, between pulmonary rows).

Moves on both axes use the Scharfetter-Gummel scheme, with the Bernoulli function
``B(z) = z / (exp(z) - 1)`` and the Peclet numbers ``Pe_x = v_x / D_x`` (extent) and
``Pe_y = v_y / D_y`` (focus), divided by ``n`` and ``m`` for the width of one cell. Every rate is positive and smooth in the drift (the upwind
``max(v, 0)`` put kinks in the likelihood wherever a row's drift crossed zero), the two
directions differ by exactly the drift (``right - left = v_x n``, ``down - up = v_y m``), and the
extra spread from the grid is far smaller than upwind's when drift across one cell is weak (docs/active-tb-landscape.md,
"Transition rates between cells").

====================  ============================  ===============================
move                  rate                          where
====================  ============================  ===============================
right (more extent)   ``D_x n^2 B(-Pe_x / n)``      out of column n it is TB death
left (less extent)    ``D_x n^2 B(Pe_x / n)``       not from column 1
healing               ``D_x n B(Pe_x)``             column 1 only, to recovered
down a row (to O)     ``D_y m^2 B(-Pe_y / m)``      pulmonary rows, not from row m
up a row              ``D_y m^2 B(Pe_y / m)``       pulmonary rows, not from row 1
E to row 1            ``k_E``                       extrapulmonary row, same column
====================  ============================  ===============================

``D_x`` is ``D_x(y)`` of the row. In the extrapulmonary row the extent moves use ``v_E`` and ``D_E`` in place of ``v_x`` and ``D_x``.
``k_E`` (``extrapulmonary_to_pulmonary``, per year) does not depend on the grid.

Entry from the incipient state is into column 1: a share ``extrapulmonary_share`` into the
extrapulmonary row, and the rest into the first pulmonary row, at the C end of the focus axis
(``entry_focus_split``). New disease is minimal and far from the airways, and reaches
the O end by focus drift as it extends, or by focus diffusion.

Historical cohorts start as patients at diagnosis (``diagnosed_start``): diagnosis is a hazard
``r x`` on the landscape (``r`` = ``diagnosis_rate``, per year at full extent), so patients are
diagnosed in proportion to the time they spend in each cell times its extent. The cohort's
distribution is that, restricted to a band of focus (docs/landscape-stage.md, "Where each cohort starts").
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

EXTENT_DRIFT_CLOSED = "extent_drift_closed"
EXTENT_DRIFT_OPEN = "extent_drift_open"
EXTENT_DRIFT_EXTRAPULMONARY = "extent_drift_extrapulmonary"
EXTENT_DIFFUSION_CLOSED = "extent_diffusion_closed"
EXTENT_DIFFUSION_OPEN = "extent_diffusion_open"
EXTENT_DIFFUSION_EXTRAPULMONARY = "extent_diffusion_extrapulmonary"
EXTRAPULMONARY_TO_PULMONARY = "extrapulmonary_to_pulmonary"
FOCUS_DIFFUSION = "focus_diffusion"
FOCUS_DRIFT = "focus_drift"
EXTRAPULMONARY_SHARE = "extrapulmonary_share"
# The rate of diagnosis at full extent (per year), which depletes the undiagnosed population before
# the cohorts are diagnosed (diagnosed_distribution); 0 (no depletion) unless given. Not a flow of
# any model: it only shapes where the cohorts start.
DIAGNOSIS_RATE = "diagnosis_rate"

# The landscape parameters, in the order of docs/active-tb-landscape.md. Their symbols, meanings
# and units are in tb_landscape.parameters.PARAMETERS. Axis lengths are 1, so drifts are per year and
# diffusions are (axis lengths squared) per year.
LANDSCAPE_PARAMS = (
    EXTENT_DRIFT_CLOSED,
    EXTENT_DRIFT_OPEN,
    EXTENT_DIFFUSION_CLOSED,
    EXTENT_DIFFUSION_OPEN,
    FOCUS_DIFFUSION,
    FOCUS_DRIFT,
    EXTENT_DRIFT_EXTRAPULMONARY,
    EXTENT_DIFFUSION_EXTRAPULMONARY,
    EXTRAPULMONARY_TO_PULMONARY,
    EXTRAPULMONARY_SHARE,
)

# Where on the pulmonary focus axis extent_diffusion_closed (D_C) and extent_diffusion_open (D_O) are the
# extent diffusion: the middles of the C and O halves
DIFFUSION_FOCUS_CLOSED, DIFFUSION_FOCUS_OPEN = 0.25, 0.75

# The extrapulmonary row's trait in the focus property (the first)
EXTRAPULMONARY_TRAIT = "extrapulmonary"


def consecutive(prop: Property) -> tuple[tuple[str, str], ...]:
    """Adjacent trait pairs in declaration order: (t0, t1), (t1, t2), ..."""
    t = prop.traits
    return tuple((t[k], t[k + 1]) for k in range(len(t) - 1))


def consecutive_rev(prop: Property) -> tuple[tuple[str, str], ...]:
    """Adjacent trait pairs in reverse: (t1, t0), (t2, t1), ..."""
    t = prop.traits
    return tuple((t[k + 1], t[k]) for k in range(len(t) - 1))


def axis_traits(prop: Property) -> tuple[str, ...]:
    """The traits of a grid property that lie on its axis: every trait except the
    extrapulmonary row (which is not on the focus axis)."""
    return tuple(t for t in prop.traits if t != EXTRAPULMONARY_TRAIT)


def cell_centres(prop: Property) -> dict[str, float]:
    """Coordinate on [0, 1] of each on-axis trait's cell centre (``axis_traits``):
    (k + 1/2) / number of on-axis traits. The extrapulmonary row has none."""
    traits = axis_traits(prop)
    return {t: (k + 0.5) / len(traits) for k, t in enumerate(traits)}


def stratify_active(
    state_prop: Property, focus: Property, extent: Property
) -> PropertyMap:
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
    """Extent drift (rate expression) in a pulmonary row at focus ``y``."""
    return Param(EXTENT_DRIFT_CLOSED) * (1.0 - y) + Param(EXTENT_DRIFT_OPEN) * y


def row_extent_drifts(focus: Property) -> dict[str, object]:
    """Extent drift (rate expression) of each focus row: ``extent_drift`` at the centre of each
    pulmonary row, ``extent_drift_extrapulmonary`` in the extrapulmonary row."""
    drifts = {f: extent_drift(y) for f, y in cell_centres(focus).items()}
    if EXTRAPULMONARY_TRAIT in focus.traits:
        drifts[EXTRAPULMONARY_TRAIT] = Param(EXTENT_DRIFT_EXTRAPULMONARY)
    return drifts


def extent_diffusion(y: float):
    """Extent diffusion ``D_x(y)`` (rate expression) in a pulmonary row at focus ``y``: a straight line on the
    log scale through ``D_C`` and ``D_O`` at the middles of the C and O halves. On the natural scale the line
    would go negative in the outermost C row once ``D_O`` was a few times ``D_C``."""
    w = (y - DIFFUSION_FOCUS_CLOSED) / (DIFFUSION_FOCUS_OPEN - DIFFUSION_FOCUS_CLOSED)
    return np.exp((1.0 - w) * np.log(Param(EXTENT_DIFFUSION_CLOSED)) + w * np.log(Param(EXTENT_DIFFUSION_OPEN)))


def row_extent_diffusions(focus: Property) -> dict[str, object]:
    """Extent diffusion (rate expression) of each focus row: ``extent_diffusion`` at the centre of each
    pulmonary row, ``extent_diffusion_extrapulmonary`` in the extrapulmonary row."""
    diffusions = {f: extent_diffusion(y) for f, y in cell_centres(focus).items()}
    if EXTRAPULMONARY_TRAIT in focus.traits:
        diffusions[EXTRAPULMONARY_TRAIT] = Param(EXTENT_DIFFUSION_EXTRAPULMONARY)
    return diffusions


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
    ``b B(-Pe) = a coth(a/b) + a`` and ``b B(Pe) = a coth(a/b) - a``, with ``Pe = 2a/b = v h / D``, the
    Peclet number of one cell (docs/active-tb-landscape.md, "Transition rates between cells"). Written this way the rates do not overflow for small ``D``,
    and at ``D = 0`` they are the upwind rates with no diffusion (``v/h`` and 0 for ``v > 0``).
    ``|a|`` is replaced by ``sqrt(a^2 + eps^2)`` as in ``bernoulli``.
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
    adjacent cells; focus moves between pulmonary rows), ``extrapulmonary_to_pulmonary`` (from the
    extrapulmonary row into the first pulmonary row, same column, if there is an extrapulmonary
    row), ``healing`` (column 1 to ``state_prop[recovered]``) and ``tb_death`` (out of column n).
    Each flow names its moving property through a ``TraitChain`` and
    leaves the other grid property free on both sides, so nobody changes row on an extent
    move or column on a focus move. Rates that vary by row (or column) are set with one
    ``Overwrite`` per row (or column). Returns the ``tb_death`` FlowRef.
    """
    pulmonary = axis_traits(focus)
    rows, cols = len(pulmonary), len(extent.traits)
    x_centre = cell_centres(extent)
    drifts, diffusions = row_extent_drifts(focus), row_extent_diffusions(focus)
    active = state_prop["active"]
    d_y, pull = Param(FOCUS_DIFFUSION), Param(FOCUS_DRIFT)

    def by_row(rate_of_drift):
        """One Overwrite per focus row, with the rate a function of that row's extent drift and diffusion."""
        return [Overwrite(rate_of_drift(v, diffusions[f]), where=focus[f]) for f, v in drifts.items()]

    # Scharfetter-Gummel: the exact flux for constant drift and diffusion across one cell
    # (width 1/n), and for healing across a unit length (so its rate scales with n).
    def right_rate(v, d_x):
        return d_x * cols**2 * bernoulli(-v / (d_x * cols))

    def left_rate(v, d_x):
        return d_x * cols**2 * bernoulli(v / (d_x * cols))

    def healing_rate(v, d_x):
        return d_x * cols * bernoulli(v / d_x)

    # A single column or a single pulmonary row is a valid landscape
    if cols > 1:
        for name, pairs, rate in (
            ("extent_right", consecutive(extent), right_rate),
            ("extent_left", consecutive_rev(extent), left_rate),
        ):
            m.add_flow(
                TransitionFlow(
                    name,
                    active,
                    active,
                    0.0,
                    pairing=TraitChain(extent, pairs),
                    adjust=by_row(rate),
                )
            )
    if rows > 1:
        # Scharfetter-Gummel on focus too, with focus drift v_y = v_F x constant down a column:
        # down D_y m^2 B(-Pe_y / m), up D_y m^2 B(Pe_y / m), Pe_y = v_F x / D_y, in the form that is
        # finite at D_y = 0
        def by_column(which):
            """One Overwrite per extent column: the down (0) or up (1) focus rate."""
            return [
                Overwrite(
                    scharfetter_gummel_pair(pull * x * rows, d_y * rows**2)[which],
                    where=extent[e],
                )
                for e, x in x_centre.items()
            ]

        down = tuple((pulmonary[k], pulmonary[k + 1]) for k in range(rows - 1))
        for name, pairs, which in (
            ("focus_down", down, 0),
            ("focus_up", tuple((b, a) for a, b in down), 1),
        ):
            m.add_flow(
                TransitionFlow(
                    name,
                    active,
                    active,
                    0.0,
                    pairing=TraitChain(focus, pairs),
                    adjust=by_column(which),
                )
            )
    if EXTRAPULMONARY_TRAIT in focus.traits:
        # Extrapulmonary disease becoming pulmonary: into the first pulmonary row, at the same extent
        m.add_flow(
            TransitionFlow(
                "extrapulmonary_to_pulmonary", active, active, Param(EXTRAPULMONARY_TO_PULMONARY),
                pairing=TraitChain(focus, ((EXTRAPULMONARY_TRAIT, pulmonary[0]),)),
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
        ExitFlow(
            "tb_death",
            active & extent[extent.traits[-1]],
            0.0,
            adjust=by_row(right_rate),
        )
    )


def entry_focus_shares(focus: Property, extrapulmonary_share) -> dict[str, object]:
    """Share of entrants into each focus row: ``extrapulmonary_share`` into the extrapulmonary
    row (if there is one), the rest into the first pulmonary row (the C end of the focus axis;
    docs/active-tb-landscape.md, "How disease starts and ends"), none into the other rows. Works with numbers, JAX
    values or rate expressions."""
    pulmonary = axis_traits(focus)
    has_extrapulmonary = EXTRAPULMONARY_TRAIT in focus.traits
    pulmonary_share = 1.0 - extrapulmonary_share if has_extrapulmonary else 1.0
    pulmonary_shares = {f: (pulmonary_share if k == 0 else 0.0) for k, f in enumerate(pulmonary)}
    return {**({EXTRAPULMONARY_TRAIT: extrapulmonary_share} if has_extrapulmonary else {}), **pulmonary_shares}


def entry_focus_split(focus: Property) -> dict[str, dict[str, object]]:
    """``split=`` for entry into the active state (``entry_focus_shares``, with
    ``extrapulmonary_share`` a parameter)."""
    return {focus.name: entry_focus_shares(focus, Param(EXTRAPULMONARY_SHARE))}


def focus_centres_with_extrapulmonary(focus: Property) -> dict[str, float]:
    """``y`` of each focus row's centre, with 0 for the extrapulmonary row (for weights that are
    functions of focus, such as infectiousness, where extrapulmonary disease counts as y = 0).
    """
    return {
        **({EXTRAPULMONARY_TRAIT: 0.0} if EXTRAPULMONARY_TRAIT in focus.traits else {}),
        **cell_centres(focus),
    }


def infectiousness_weights(
    focus: Property, extent: Property
) -> dict[tuple[str, str], float]:
    """Relative infectiousness ``x * y`` at each cell centre, keyed by (focus, extent) trait;
    zero in the extrapulmonary row."""
    y_centre, x_centre = focus_centres_with_extrapulmonary(focus), cell_centres(extent)
    return {(f, e): x * y for f, y in y_centre.items() for e, x in x_centre.items()}


def infectiousness_pairs(focus: Property, extent: Property) -> list[tuple[Any, float]]:
    """The ``x * y`` cell weights as ``ForceOfInfection(infectiousness=...)`` pairs.

    summer4 multiplies every pair whose selector matches a compartment, so one factor per
    focus row (``y``) and one per extent column (``x``) gives each active cell ``x * y``,
    the same weights as :func:`infectiousness_weights` in one weighted sum (36 separate
    ``Reduce`` terms on a 6 x 6 grid lower to about twice the operations).
    """
    y_centre, x_centre = focus_centres_with_extrapulmonary(focus), cell_centres(extent)
    focus_pairs = [(focus[f], y) for f, y in y_centre.items()]
    extent_pairs = [(extent[e], x) for e, x in x_centre.items()]
    return focus_pairs + extent_pairs


def focus_band_weights(focus: Property, lower: float, upper: float) -> dict[str, float]:
    """Share of each pulmonary row's height that lies in the band ``[lower, upper)`` of ``y``
    (0 for the extrapulmonary row, which is not on the axis).

    Pulmonary row ``i`` (numbering from one) covers ``[(i - 1)/m, i/m]``. A row that straddles a
    threshold is counted in proportion, so a band means the same thing at any grid size.
    """
    pulmonary = axis_traits(focus)
    size = len(pulmonary)
    weights = {
        f: max(min(upper, (k + 1) / size) - max(lower, k / size), 0.0) * size
        for k, f in enumerate(pulmonary)
    }
    extrapul_weight = (
        {EXTRAPULMONARY_TRAIT: 0.0} if EXTRAPULMONARY_TRAIT in focus.traits else {}
    )
    return {**extrapul_weight, **weights}


def diagnosis_weights(compiled, state_prop: Property, extent: Property) -> np.ndarray:
    """The relative diagnosis hazard ``w = x`` of each compartment (the cell average of ``x``
    over its extent column, which is the column's centre), 0 outside the active cells
    (docs/landscape-stage.md, "Where each cohort starts")."""
    pmap = compiled.pmap
    weights = np.zeros(pmap.size)
    for e, x in cell_centres(extent).items():
        weights[pmap.select(state_prop["active"] & extent[e])] = x
    return weights


def undiagnosed_occupancy(
    compiled, params: dict, state_prop: Property, focus: Property, extent: Property, diagnosis_rate=0.0
):
    """Expected time one entrant spends undiagnosed in each cell (years), one value per
    compartment in ``compiled.pmap`` order (zero outside the active cells).

    With constant entry ``e`` into column 1 (split over the rows as in the population model,
    ``entry_focus_shares``), and diagnosis as an extra exit at rate ``r w`` (``r`` =
    ``diagnosis_rate``, ``w`` = ``diagnosis_weights``), the time in each active cell is
    ``tau = (-(Q - diag(r w)))^-1 e``. ``Q`` is the generator of the active cells (moves, healing,
    TB death and any other exits in ``compiled``), the Jacobian of its (linear) vector field. It
    is proportional to the steady-state prevalence of undiagnosed TB, which does not depend on how
    much incidence there is. JAX-traceable in ``params`` and ``diagnosis_rate``.
    """
    pmap = compiled.pmap
    active = pmap.select(state_prop["active"])
    entry = jnp.zeros(pmap.size)
    for f, share in entry_focus_shares(focus, params.get(EXTRAPULMONARY_SHARE, 0.0)).items():
        entry = entry.at[pmap.select(state_prop["active"] & focus[f] & extent[extent.traits[0]])].set(share)

    def field(y):
        return jnp.asarray(compiled.vector_field(0.0, y, params))

    generator = jax.jacfwd(field)(jnp.zeros(pmap.size))[np.ix_(active, active)]
    diagnosis = diagnosis_rate * jnp.asarray(diagnosis_weights(compiled, state_prop, extent)[active])
    tau = jnp.linalg.solve(-(generator - jnp.diag(diagnosis)), entry[active])
    return jnp.zeros(pmap.size).at[active].set(tau)


def steady_state_prevalence(
    compiled, params: dict, state_prop: Property, focus: Property, extent: Property
):
    """Steady-state prevalence of untreated active TB, up to a constant: the time one entrant
    spends in each cell with no diagnosis (``undiagnosed_occupancy`` at ``r = 0``), one value per
    compartment in ``compiled.pmap`` order. JAX-traceable in ``params``."""
    return undiagnosed_occupancy(compiled, params, state_prop, focus, extent)


def diagnosed_distribution(
    compiled, params: dict, state_prop: Property, focus: Property, extent: Property
):
    """Where people are on the landscape when they are diagnosed, up to a constant: the flux of
    diagnoses out of each cell, ``r w tau``, divided by ``r`` (docs/landscape-stage.md,
    "Where each cohort starts"). ``tau`` is ``undiagnosed_occupancy`` at ``r = params[DIAGNOSIS_RATE]`` (0 if
    absent) and ``w = x`` (``diagnosis_weights``). At ``r = 0`` (no depletion, the limit of rare
    diagnosis) it is prevalence times extent: a person is diagnosed in proportion to the time spent
    in a cell and its extent. One value per compartment in ``compiled.pmap`` order; JAX-traceable
    in ``params``."""
    tau = undiagnosed_occupancy(compiled, params, state_prop, focus, extent, params.get(DIAGNOSIS_RATE, 0.0))
    return tau * jnp.asarray(diagnosis_weights(compiled, state_prop, extent))


def diagnosed_start(
    compiled,
    params: dict,
    state_prop: Property,
    focus: Property,
    extent: Property,
    y_lower: float,
    y_upper: float,
):
    """Initial state for a cohort of patients at diagnosis in a focus band.

    The distribution at diagnosis (``diagnosed_distribution``) restricted to the band
    ``y_lower <= y < y_upper`` of the pulmonary axis (with partial rows, as in
    :func:`focus_band_weights`; never the extrapulmonary row) and normalised to one person.
    Returns a ``y0`` array for ``compiled.run``, in ``compiled.pmap`` order. JAX-traceable in
    ``params``, so it can sit inside ``jax.vmap`` and a likelihood.
    """
    pmap = compiled.pmap
    band = np.zeros(pmap.size)
    for f, share in focus_band_weights(focus, y_lower, y_upper).items():
        band[pmap.select(state_prop["active"] & focus[f])] = share
    weighted = diagnosed_distribution(compiled, params, state_prop, focus, extent) * band
    return weighted / weighted.sum()


def point_start(
    state_prop: Property,
    focus: Property,
    extent: Property,
    x0: float,
    y0: float,
    total: float = 1.0,
) -> dict:
    """Initial population at the point (x0, y0) of the pulmonary landscape, shared over the
    nearest cell centres.

    Bilinear interpolation between the (up to four) neighbouring cell centres, so the
    starting state means the same thing at any grid size. Points outside the outermost
    centres are clamped to them. Returns a dict for ``FlowModel.set_initial_population``.
    """

    def weights(prop: Property, coord: float) -> dict[str, float]:
        traits = axis_traits(prop)
        size = len(traits)
        pos = min(max(coord * size - 0.5, 0.0), size - 1.0)
        lo = int(np.floor(pos))
        hi, frac = min(lo + 1, size - 1), pos - lo
        w = {traits[lo]: 1.0 - frac}
        w[traits[hi]] = w.get(traits[hi], 0.0) + frac
        return w

    start = {}
    for f, wf in weights(focus, y0).items():
        for e, we in weights(extent, x0).items():
            if wf * we > 0.0:
                start[state_prop["active"] & focus[f] & extent[e]] = total * wf * we
    return start


def grid(
    n_focus: int = 6, n_extent: int = 6, extrapulmonary: bool = True
) -> tuple[Property, Property]:
    """Focus rows by extent columns (1 = minimal): the extrapulmonary row (``EXTRAPULMONARY_TRAIT``, first,
    unless ``extrapulmonary`` is False) then ``n_focus`` pulmonary rows (1 = the C end to
    ``n_focus`` = the O end).

    The model builders call this, not ``add_active_course``: the same two Property objects must
    stratify the model and define its flows, so they are made once by the caller (which also
    chooses the grid size) and passed to both."""
    extrapul_row = [EXTRAPULMONARY_TRAIT] if extrapulmonary else []
    pul_rows = [str(i) for i in range(1, n_focus + 1)]
    extent_cols = [str(j) for j in range(1, n_extent + 1)]

    focus = Property("focus", extrapul_row + pul_rows)
    extent = Property("extent", extent_cols)

    return focus, extent
