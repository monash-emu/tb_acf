"""The sim-stage population model: transmission, latency, the active-TB landscape, detection and treatment.

The structure: the emergence of TB as a seeding pulse in calendar time (the model starts free
of TB, so emergence is not tied to the start of the run), latency stages, the focus x extent active grid (``add_active_course``), passive
case detection and treatment (``tb_acf.sim_stage.health_system``),
frequency-dependent infection weighted by focus x extent (with age mixing when there are age
groups, ``tb_acf.sim_stage.mixing``), background deaths
replaced by births, and optionally age groups with ageing (``age_breakpoints``) and age-specific,
time-varying death rates and population size from UN data (``demography``). Outputs include survey-style quantities used as calibration targets
(prevalence, TB mortality, far-advanced share), each also on the log scale.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp

from summer4 import (
    CompiledModel,
    Compartments,
    EntryFlow,
    ExitFlow,
    FlowMass,
    FlowModel,
    IsIn,
    Multiply,
    OutputSet,
    Param,
    Property,
    Reduce,
    TraitChain,
    Time,
    TransitionFlow,
    clip,
    defer,
)

from summer4.epi import FOIKind, ForceOfInfection, MixingMatrix, MixingNormalize

from tb_acf.constants import DEFAULT_START_YEAR
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.health_system import add_detection, add_treatment
from tb_acf.sim_stage.mixing import within_age_s_matrix
from tb_acf.active_course import (
    add_active_course,
    axis_traits,
    infectiousness_pairs,
    stratify_active,
    entry_focus_split,
)

if TYPE_CHECKING:
    from tb_acf.sim_stage.demography import Demography


# Disease states. Mtb-naive people are infected into "incipient" (recent infection), which
# becomes "contained" or progresses to "active" (the focus x extent grid); contained infection
# is "cleared" or breaks down to incipient again; active TB heals to "recovered", kills, or is
# detected onto "treatment", which ends in recovery, relapse or death.
STATES = ["mtb_naive", "incipient", "contained", "cleared", "active", "recovered", "treatment"]


INFECTABLE = ["mtb_naive", "contained", "cleared", "recovered"]


LOG_FLOOR = 1e-9  # keeps log outputs finite where TB has died out

ADULT_AGE = 15  # lower bound (years) of the adult population counted by adult prevalence surveys


def _log_floor(o):
    return jnp.log(jnp.maximum(o.values, LOG_FLOOR))


def _share(part, whole):
    """part / whole, 0 where whole is 0 (before TB emerges). Floors the denominator rather than
    dividing and masking, so the gradient stays finite there (0 / 0 would give NaN gradients
    even at times no target uses)."""
    return part.values / jnp.maximum(whole.values, LOG_FLOOR)


def age_property(breakpoints: Sequence[float]) -> Property:
    """The age property: one trait per band, named by its lower bound in years ("0", "5", "15")."""
    return Property("age", tuple(f"{b:g}" for b in breakpoints))


def age_group_labels(breakpoints: Sequence[float]) -> dict[str, str]:
    """Readable labels for the age bands, keyed by trait name: (0, 5, 15) gives
    {"0": "0–4", "5": "5–14", "15": "15+"}. Ages in completed years, so a band's upper label is
    the next breakpoint minus one."""
    names = [f"{b:g}" for b in breakpoints]
    labels = {lo: f"{lo}–{hi_b - 1:g}" for lo, hi_b in zip(names[:-1], breakpoints[1:])}
    labels[names[-1]] = f"{names[-1]}+"
    return labels


def stable_age_distribution(breakpoints: Sequence[float], death_rate: float) -> dict[str, float]:
    """Share of the population in each age band at the stationary age structure.

    A constant population whose deaths (rate ``death_rate`` per year, the same in every band)
    are replaced by births into the youngest band, and which ages out of band i at
    1 / width_i per year. With births B per year, band i holds
    n_i = inflow_i / (1 / width_i + death_rate), inflow_0 = B and
    inflow_i = n_(i-1) / width_(i-1); the last band has no ageing exit. Returned normalised,
    keyed by trait name.
    """
    widths = [hi - lo for lo, hi in zip(breakpoints[:-1], breakpoints[1:])] + [None]
    sizes, inflow = [], 1.0
    for width in widths:
        sizes.append(inflow / ((0.0 if width is None else 1.0 / width) + death_rate))
        inflow = sizes[-1] / width if width is not None else 0.0
    total = sum(sizes)
    return {f"{b:g}": n / total for b, n in zip(breakpoints, sizes)}


def seeding_rate(start_year: float):
    """Per-capita rate (per year) at which Mtb-naive people are infected by seeding: the emergence of TB.

    A triangular pulse in calendar year c = ``start_year`` + t (t the model time),
    ``seed_peak_rate`` * max(0, 1 - |c - ``seed_peak_time``| / ``seed_duration``), as in
    vietnam_acf_cea (``seed_peak``). It infects about 1 - exp(-``seed_peak_rate`` * ``seed_duration``)
    of the Mtb-naive population over the pulse. Its timing is in calendar years, so it does not
    move with the model's start.

    A run whose pulse starts after the model does needs a capped step
    (``tb_acf._jax_helpers.model_solver``, in ``tb_acf.sim_stage.settings.SOLVER``): before the pulse
    the state is stationary, and an uncapped adaptive step can jump over the whole pulse.
    """
    calendar = Time() + start_year
    return clip(Param("seed_peak_rate") * (1.0 - abs(calendar - Param("seed_peak_time")) / Param("seed_duration")), 0.0)


@dataclass(frozen=True)
class PopulationModel:
    """The compiled population model and what defines it.

    Attributes:
        compiled: the compiled summer4 model.
        outputs: derived outputs, including the calibration targets and their logs.
        state: the disease-state property (``STATES``).
        focus, extent: the grid properties (rows and columns of the active grid).
        age: the age property, or None for a model without age groups.
    """

    compiled: CompiledModel
    outputs: OutputSet
    state: Property
    focus: Property
    extent: Property
    age: Property | None = None


def build_population_model(
    focus: Property,
    extent: Property,
    *,
    population: float = 10000.0,
    far_advanced_from: int | None = None,
    age_breakpoints: Sequence[float] | None = None,
    demography: Demography | None = None,
    s_matrix=None,
    start_year: float | None = None,
) -> PopulationModel:
    """Build and compile the population model on the given focus x extent grid.

    Flows (all rates per year; parameters in ``tb_acf.parameters``):

    - seeding ``seeding`` (the emergence of TB, ``seeding_rate``): Mtb-naive to incipient, at a
      per-capita rate that is a triangular pulse in calendar time, peaking at ``seed_peak_rate`` in
      ``seed_peak_time`` and zero more than ``seed_duration`` years either side (as in
      vietnam_acf_cea). The model starts free of TB, so when TB emerges is a parameter, not the
      start of the run;
    - infection ``infect_<state>``: Mtb-naive, contained, cleared and recovered people to
      incipient, at the force of infection times their relative susceptibility. The force of
      infection is frequency-dependent and homogeneous: ``contact_rate`` times the
      infectiousness-weighted prevalence of active TB, a cell's infectiousness being x * y
      (extent times focus, so both pathology and airway access are needed). Without age
      groups mixing is homogeneous; with them, see **Age mixing** below;
    - latency: ``containment`` (incipient to contained), ``clearance`` (contained to cleared),
      ``breakdown`` (contained to incipient), ``progression`` (incipient to the active grid's
      minimal-extent column, split over the focus rows as at entry (``entry_focus_split``));
    - the active course (``add_active_course``): moves within the grid, ``healing`` to
      recovered and ``tb_death`` out of the last extent column;
    - passive case detection (``tb_acf.sim_stage.health_system``, docs/case-detection.md):
      ``detection`` from each active cell to treatment at r(t) x^k (a + (1 - a) y), r(t) scaled
      up over calendar time (model time t is calendar year ``start_year + t``);
    - treatment outcomes: ``treatment_success`` to recovered, ``relapse`` to the minimal-extent
      column (split over the focus rows as at entry (``entry_focus_split``)) and ``rx_death`` (TB death on treatment);
    - demography: background ``death`` from every state, ``birth`` into Mtb-naive replacing
      all deaths (background and TB, untreated and on treatment), so the population stays
      constant.

    ``start_year`` places model time in calendar time for the seeding pulse and the detection
    scale-up. With
    ``demography`` it defaults to (and must equal) ``demography.start_year``; otherwise it
    defaults to ``tb_acf.constants.DEFAULT_START_YEAR``.

    The initial population is ``population`` Mtb-naive people: there is no TB until seeding.

    **Age groups** (``age_breakpoints``, lower bounds in years, by default
    ``tb_acf.constants.AGE_BREAKPOINTS``, (0, 5, 15)):
    every compartment is split by age. ``ageing`` moves people from band i to band i + 1 at
    1 / width_i per year (one flow, ``TraitChain.from_breakpoints``); the last band has no
    ageing exit. Background ``death`` acts at the same rate in every band, and births enter
    the youngest band. All TB processes are the same in every band and the force of
    infection is homogeneous across ages, so the totals over age are exactly those of the
    model without age groups. The Mtb-naive population starts at ``stable_age_distribution``
    for the fixed ``background_mortality_rate``. Seeding acts at the same rate in every band.

    **Demography** (``demography``, a ``tb_acf.sim_stage.demography.Demography``; needs the
    same ``age_breakpoints``): background ``death`` is age-specific and changes over time,
    from the UN deaths and population of the setting's country (``Demography.death_rate``;
    model time t is calendar year ``start_year + t``), replacing ``background_mortality_rate``.
    Births are all deaths (background and TB) plus the growth of the target population,
    ``Demography.population_growth``, so the population follows the target (to about 0.1%, the
    interpolation of dP/dt between years). The model
    starts at the target population in ``start_year`` (``population`` is then ignored), all
    Mtb-naive, at the country's age distribution in ``start_year``.

    **Age mixing** (with age groups; ``tb_acf.sim_stage.mixing``): the force of infection is
    frequency-dependent and computed per age group, lambda_i = ``contact_rate`` * sum_j c_ij I_j / N_j,
    with the contact matrix C(t) = S diag(p(t)) from the per-pair contact matrix S and the current
    age distribution p(t); evaluated as the identical (``contact_rate`` / N) * sum_j s_ij I_j.
    By default S has ``within_age_mixing`` (d) on the diagonal and 1 elsewhere
    (``within_age_s_matrix``); at its fixed value d = 1, S is flat, so every group has the
    homogeneous force of infection ``contact_rate`` * I / N and the totals match the model without
    age groups. ``s_matrix`` replaces S (rows the group being infected, in age-trait order; an
    array, or a rate expression such as one built from parameters).

    Outputs: ``incidence`` (progression to active TB per year), ``tb_deaths`` (untreated TB
    deaths plus TB deaths on treatment, per year), ``notifications`` (detections per year),
    ``active``, ``on_treatment``, ``population``, ``active_prevalence``, and the survey-style
    targets ``prevalence_per_100k``, ``tb_mortality_per_100k`` (TB deaths per 100k per year),
    ``notifications_per_100k`` (per year) and ``far_advanced_share`` (the share of prevalent TB
    in the far-advanced columns, 0 before there is any), each also as ``log_<name>`` with a floor (``LOG_FLOOR``) where
    TB dies out.

    With age groups, also ``adult_pulmonary_prevalence_per_100k`` (and its log): active TB
    outside the extrapulmonary focus row (``tb_acf.active_course.EXTRAPULMONARY_TRAIT``) among
    people aged ``ADULT_AGE`` (15) and over, per 100k people aged 15 and over, the quantity
    national prevalence surveys report. The surveys count bacteriologically confirmed
    pulmonary TB, which the model cannot yet tell apart from other pulmonary TB (TASKS.md B1),
    so this counts all pulmonary TB. The adult bands are those whose lower bound is at least
    15; if 15 is not a breakpoint, no band starts there and the output is left out (rather
    than raising, so models with other age bands still build), and a target that uses it
    fails with a missing-output error.

    ``far_advanced_from`` is the first extent column counted as far-advanced in the
    ``far_advanced_share`` output (default: the last third of the columns).
    """
    state = Property("state", STATES)
    pmap = stratify_active(state, focus, extent)
    age = None
    if age_breakpoints is not None:
        age = age_property(age_breakpoints)
        pmap = pmap.stratify(age)
    model = FlowModel(pmap)
    extent_low = extent.traits[0]

    # Infectiousness needs both load and airway access: weight x * y at each cell centre.
    if age is None:
        # Homogeneous, frequency-dependent mixing over the whole population
        foi = ForceOfInfection(
            "foi",
            infectious=state["active"],
            contact_rate=Param("contact_rate"),
            infectiousness=infectiousness_pairs(focus, extent),
        )
    else:
        # Frequency-dependent mixing between age groups, lambda_i = (beta / N) sum_j s_ij I_j: the
        # same as beta sum_j c_ij I_j / N_j with C(t) = S diag(p(t)), but with the constant S as
        # the matrix, so nothing is rebuilt at each step (tb_acf.sim_stage.mixing).
        # kind=DENSITY only tells summer4 not to divide each I_j by N_j; dividing by the total N
        # in the contact rate makes the transmission frequency-dependent (lambda is unchanged
        # when every N_j and I_j is scaled by the same factor).
        contacts = within_age_s_matrix(len(age.traits), Param("within_age_mixing")) if s_matrix is None else s_matrix
        foi = ForceOfInfection(
            "foi",
            infectious=state["active"],
            contact_rate=Param("contact_rate") / Reduce(),
            infectiousness=infectiousness_pairs(focus, extent),
            group_by=age,
            kind=FOIKind.DENSITY,
            mixing=MixingMatrix(age, contacts, normalize=MixingNormalize.NONE),
        )

    # Susceptibility relative to Mtb-naive people (the reference, so their flow has no adjustment)
    rel_susceptibility = {
        "mtb_naive": None,
        "contained": Param("rel_susceptibility_contained"),
        "cleared": Param("rel_susceptibility_cleared"),
        "recovered": Param("rel_susceptibility_recovered"),
    }
    for comp in INFECTABLE:
        model.add_flow(
            TransitionFlow(
                f"infect_{comp}", state[comp], state["incipient"], foi,
                adjust=[] if rel_susceptibility[comp] is None else [Multiply(rel_susceptibility[comp])],
            )
        )

    model.add_flow(TransitionFlow("containment", state["incipient"], state["contained"], Param("containment_rate")))
    model.add_flow(TransitionFlow("clearance", state["contained"], state["cleared"], Param("clearance_rate")))
    model.add_flow(TransitionFlow("breakdown", state["contained"], state["incipient"], Param("containment_breakdown_rate")))
    model.add_flow(
        TransitionFlow(
            "progression",
            state["incipient"],
            state["active"] & extent[extent_low],
            Param("progression_rate"),
            split=entry_focus_split(focus),
        )
    )

    tb_death = add_active_course(model, state, focus, extent)
    if demography is not None:
        if age is None:
            raise ValueError("demography needs age groups: pass age_breakpoints")
        if start_year is not None and start_year != demography.start_year:
            raise ValueError(f"start_year {start_year} differs from the demography's {demography.start_year}")
        start_year = demography.start_year
        background_death_rate = demography.death_rate(age)
    else:
        background_death_rate = Param("background_mortality_rate")
    if start_year is None:
        start_year = DEFAULT_START_YEAR
    model.add_flow(TransitionFlow("seeding", state["mtb_naive"], state["incipient"], seeding_rate(start_year)))
    add_detection(model, state, focus, extent, start_year)
    rx_death = add_treatment(model, state, focus, extent, background_death_rate)
    death = model.add_flow(ExitFlow("death", state.present(), background_death_rate))
    all_deaths = death.sum_by() + tb_death.sum_by() + rx_death.sum_by()
    if age is None:
        model.add_flow(EntryFlow("birth", state["mtb_naive"], all_deaths))
        model.set_initial_population({state["mtb_naive"]: population})
    else:
        # Ageing: band i -> band i + 1 at 1 / width_i per year, within each disease state and cell
        model.add_flow(
            TransitionFlow("ageing", age.present(), age.present(), 1.0, pairing=TraitChain.from_breakpoints(age))
        )
        youngest = age.traits[0]
        births = all_deaths
        if demography is not None:
            births = births + demography.population_growth()
            naive, shares = demography.start_population, demography.initial_shares
        else:
            naive = population
            shares = stable_age_distribution(age_breakpoints, FIXED_PARAMS["background_mortality_rate"])
        model.add_flow(EntryFlow("birth", state["mtb_naive"] & age[youngest], births))
        model.set_initial_population({state["mtb_naive"] & age[a]: naive * share for a, share in shares.items()})
    compiled = model.compile()

    n_extent = len(extent.traits)
    first_far = far_advanced_from if far_advanced_from is not None else n_extent - n_extent // 3 + 1
    far = [e for e in extent.traits if int(e) >= first_far]

    outputs = OutputSet()
    outputs["incidence"] = FlowMass("progression").sum_by()
    outputs["tb_deaths"] = FlowMass("tb_death").sum_by() + FlowMass("rx_death").sum_by()
    outputs["notifications"] = FlowMass("detection").sum_by()
    outputs["active"] = Compartments(where=state["active"]).sum_by()
    outputs["on_treatment"] = Compartments(where=state["treatment"]).sum_by()
    outputs["population"] = Compartments().sum_by()
    outputs["active_prevalence"] = outputs.ref("active") / outputs.ref("population")
    # Survey-style quantities for synthetic targets
    outputs["prevalence_per_100k"] = 1e5 * outputs.ref("active_prevalence")
    outputs["tb_mortality_per_100k"] = 1e5 * outputs.ref("tb_deaths") / outputs.ref("population")
    outputs["notifications_per_100k"] = 1e5 * outputs.ref("notifications") / outputs.ref("population")
    outputs["far_advanced"] = Compartments(where=state["active"] & IsIn(extent.name, tuple(far))).sum_by()
    # 0 before TB emerges (no active TB), where a plain ratio would be 0 / 0
    outputs["far_advanced_share"] = defer(_share, name="share_far")(outputs.ref("far_advanced"), outputs.ref("active"))
    # Log scale, for log-normal targets (relative survey error; informative gradients even
    # where TB has nearly died out, unlike a likelihood on the natural scale)
    outputs["log_prevalence_per_100k"] = defer(_log_floor, name="log_floor_prev")(outputs.ref("prevalence_per_100k"))
    outputs["log_tb_mortality_per_100k"] = defer(_log_floor, name="log_floor_mort")(outputs.ref("tb_mortality_per_100k"))
    outputs["log_notifications_per_100k"] = defer(_log_floor, name="log_floor_notif")(outputs.ref("notifications_per_100k"))
    outputs["log_far_advanced_share"] = defer(_log_floor, name="log_floor_far")(outputs.ref("far_advanced_share"))
    if age is not None and ADULT_AGE in age_breakpoints:
        adult = IsIn(age.name, tuple(f"{b:g}" for b in age_breakpoints if b >= ADULT_AGE))
        pulmonary = IsIn(focus.name, axis_traits(focus))
        outputs["adult_population"] = Compartments(where=adult).sum_by()
        outputs["adult_pulmonary_active"] = Compartments(where=state["active"] & pulmonary & adult).sum_by()
        # Floored denominator, as far_advanced_share, so gradients stay finite
        outputs["adult_pulmonary_prevalence_per_100k"] = 1e5 * defer(_share, name="share_adult_pulm")(
            outputs.ref("adult_pulmonary_active"), outputs.ref("adult_population")
        )
        outputs["log_adult_pulmonary_prevalence_per_100k"] = defer(_log_floor, name="log_floor_adult_pulm")(
            outputs.ref("adult_pulmonary_prevalence_per_100k")
        )
    return PopulationModel(compiled, outputs, state, focus, extent, age)
