"""The sim-stage population model: transmission, latency and the active-TB landscape.

The structure: latency stages, the focus x extent active grid (``add_active_course``),
homogeneous frequency-dependent infection weighted by focus x extent, background deaths
replaced by births. Outputs include survey-style quantities used as calibration targets
(prevalence, TB mortality, far-advanced share), each also on the log scale.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    TransitionFlow,
    defer,
)

from summer4.epi import ForceOfInfection

from tb_acf.active_course import (
    add_active_course,
    infectiousness_pairs,
    stratify_active,
    uniform_focus_split,
)


# Disease states. Mtb-naive people are infected into "incipient" (recent infection), which
# becomes "contained" or progresses to "active" (the focus x extent grid); contained infection
# is "cleared" or breaks down to incipient again; active TB heals to "recovered" or kills.
STATES = ["mtb_naive", "incipient", "contained", "cleared", "active", "recovered"]


INFECTABLE = ["mtb_naive", "contained", "cleared", "recovered"]


LOG_FLOOR = 1e-9  # keeps log outputs finite where TB has died out


def _log_floor(o):
    return jnp.log(jnp.maximum(o.values, LOG_FLOOR))


@dataclass(frozen=True)
class PopulationModel:
    """The compiled population model and what defines it.

    Attributes:
        compiled: the compiled summer4 model.
        outputs: derived outputs, including the calibration targets and their logs.
        state: the disease-state property (``STATES``).
        focus, extent: the grid properties (rows and columns of the active grid).
    """

    compiled: CompiledModel
    outputs: OutputSet
    state: Property
    focus: Property
    extent: Property


def build_population_model(
    focus: Property,
    extent: Property,
    *,
    population: float = 10000.0,
    seed_active: float = 100.0,
    far_advanced_from: int | None = None,
) -> PopulationModel:
    """Build and compile the population model on the given focus x extent grid.

    Flows (all rates per year; parameters in ``tb_acf.parameters``):

    - infection ``infect_<state>``: Mtb-naive, contained, cleared and recovered people to
      incipient, at the force of infection times their relative susceptibility. The force of
      infection is frequency-dependent and homogeneous: ``contact_rate`` times the
      infectiousness-weighted prevalence of active TB, a cell's infectiousness being x * y
      (extent times focus, so both pathology and airway access are needed);
    - latency: ``containment`` (incipient to contained), ``clearance`` (contained to cleared),
      ``breakdown`` (contained to incipient), ``progression`` (incipient to the active grid's
      minimal-extent column, spread evenly over the focus rows);
    - the active course (``add_active_course``): moves within the grid, ``healing`` to
      recovered and ``tb_death`` out of the last extent column;
    - demography: background ``death`` from every state, ``birth`` into Mtb-naive replacing
      all deaths, so the population stays constant.

    The initial population is ``population`` Mtb-naive people and ``seed_active`` cases in
    the airway-end, minimal-extent cell (the seed start).

    Outputs: ``incidence`` (progression to active TB per year), ``tb_deaths``, ``active``,
    ``population``, ``active_prevalence``, and the survey-style targets
    ``prevalence_per_100k``, ``tb_mortality_per_100k`` (TB deaths per 100k per year) and
    ``far_advanced_share`` (the share of prevalent TB in the far-advanced columns), each also
    as ``log_<name>`` with a floor (``LOG_FLOOR``) where TB dies out.

    ``far_advanced_from`` is the first extent column counted as far-advanced in the
    ``far_advanced_share`` output (default: the last third of the columns).
    """
    state = Property("state", STATES)
    model = FlowModel(stratify_active(state, focus, extent))
    focus_high = focus.traits[-1]
    extent_low = extent.traits[0]

    # Infectiousness needs both load and airway access: weight x * y at each cell centre.
    # Homogeneous, frequency-dependent mixing over the whole population.
    foi = ForceOfInfection(
        "foi",
        infectious=state["active"],
        contact_rate=Param("contact_rate"),
        infectiousness=infectiousness_pairs(focus, extent),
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
            split=uniform_focus_split(focus),
        )
    )

    tb_death = add_active_course(model, state, focus, extent)
    death = model.add_flow(ExitFlow("death", state.present(), Param("background_mortality_rate")))
    model.add_flow(EntryFlow("birth", state["mtb_naive"], death.sum_by() + tb_death.sum_by()))

    model.set_initial_population(
        {
            state["mtb_naive"]: population,
            state["active"] & focus[focus_high] & extent[extent_low]: seed_active,
        }
    )
    compiled = model.compile()

    n_extent = len(extent.traits)
    first_far = far_advanced_from if far_advanced_from is not None else n_extent - n_extent // 3 + 1
    far = [e for e in extent.traits if int(e) >= first_far]

    outputs = OutputSet()
    outputs["incidence"] = FlowMass("progression").sum_by()
    outputs["tb_deaths"] = FlowMass("tb_death").sum_by()
    outputs["active"] = Compartments(where=state["active"]).sum_by()
    outputs["population"] = Compartments().sum_by()
    outputs["active_prevalence"] = outputs.ref("active") / outputs.ref("population")
    # Survey-style quantities for synthetic targets
    outputs["prevalence_per_100k"] = 1e5 * outputs.ref("active_prevalence")
    outputs["tb_mortality_per_100k"] = 1e5 * outputs.ref("tb_deaths") / outputs.ref("population")
    outputs["far_advanced"] = Compartments(where=state["active"] & IsIn(extent.name, tuple(far))).sum_by()
    outputs["far_advanced_share"] = outputs.ref("far_advanced") / outputs.ref("active")
    # Log scale, for log-normal targets (relative survey error; informative gradients even
    # where TB has nearly died out, unlike a likelihood on the natural scale)
    outputs["log_prevalence_per_100k"] = defer(_log_floor, name="log_floor_prev")(outputs.ref("prevalence_per_100k"))
    outputs["log_tb_mortality_per_100k"] = defer(_log_floor, name="log_floor_mort")(outputs.ref("tb_mortality_per_100k"))
    outputs["log_far_advanced_share"] = defer(_log_floor, name="log_floor_far")(outputs.ref("far_advanced_share"))
    return PopulationModel(compiled, outputs, state, focus, extent)
