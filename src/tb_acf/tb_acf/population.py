"""The population TB model of notebooks/01-TBModel.ipynb (Stage 2), as a function.

The structure is the notebook's, unchanged: latency stages, the focus x extent active grid
(``add_active_course``), homogeneous frequency-dependent infection weighted by focus x
extent, background deaths replaced by births. Outputs add two survey-style quantities used
as synthetic multi-setting targets (see notebooks/04-MultiSetting.ipynb).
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

STAGES = ["mtb_naive", "incipient", "contained", "cleared", "active", "recovered"]
INFECTABLE = ["mtb_naive", "contained", "cleared", "recovered"]
LOG_FLOOR = 1e-9  # keeps log outputs finite where TB has died out

# The notebook's fixed parameters (natural history except extent_drift_high, which is estimated)
FIXED_PARAMS = {
    "rel_sus_mtb_naive": 1.0,
    "rel_sus_contained": 0.55,
    "rel_sus_cleared": 0.8,
    "containment_rate": 2.0,
    "progression_rate": 0.1,
    "clearance_rate": 0.088,
    "breakdown_rate": 0.05,
    "extent_drift_low": -0.15,
    "extent_diffusion": 0.13,
    "focus_diffusion": 0.003,
    "focus_pull": 0.3,
    "mu": 1.0 / 70.0,
}


def _log_floor(o):
    return jnp.log(jnp.maximum(o.values, LOG_FLOOR))


@dataclass(frozen=True)
class PopulationModel:
    compiled: CompiledModel
    outputs: OutputSet
    stage: Property
    focus: Property
    extent: Property


def grid(n_focus: int = 6, n_extent: int = 6) -> tuple[Property, Property]:
    """Focus rows (1 = extrapulmonary) by extent columns (1 = minimal), as in the notebook."""
    focus = Property("pulmonary_focus", [str(i) for i in range(1, n_focus + 1)])
    extent = Property("extent", [str(j) for j in range(1, n_extent + 1)])
    return focus, extent


def build_population_model(
    focus: Property,
    extent: Property,
    *,
    population: float = 10000.0,
    seed_active: float = 100.0,
    far_advanced_from: int | None = None,
) -> PopulationModel:
    """Build and compile the notebook's population model.

    ``far_advanced_from`` is the first extent column counted as far-advanced in the
    ``far_advanced_share`` output (default: the last third of the columns).
    """
    stage = Property("stage", STAGES)
    model = FlowModel(stratify_active(stage, focus, extent))
    focus_high = focus.traits[-1]
    extent_low = extent.traits[0]

    # Infectiousness needs both load and airway access: weight x * y at each cell centre.
    # Homogeneous, frequency-dependent mixing over the whole population.
    foi = ForceOfInfection(
        "foi",
        infectious=stage["active"],
        contact_rate=Param("contact_rate"),
        infectiousness=infectiousness_pairs(focus, extent),
    )

    rel_sus = {
        "mtb_naive": Param("rel_sus_mtb_naive"),
        "contained": Param("rel_sus_contained"),
        "cleared": Param("rel_sus_cleared"),
        "recovered": Param("rel_sus_cleared"),
    }
    for comp in INFECTABLE:
        model.add_flow(
            TransitionFlow(f"infect_{comp}", stage[comp], stage["incipient"], foi, adjust=[Multiply(rel_sus[comp])])
        )

    model.add_flow(TransitionFlow("containment", stage["incipient"], stage["contained"], Param("containment_rate")))
    model.add_flow(TransitionFlow("clearance", stage["contained"], stage["cleared"], Param("clearance_rate")))
    model.add_flow(TransitionFlow("breakdown", stage["contained"], stage["incipient"], Param("breakdown_rate")))
    model.add_flow(
        TransitionFlow(
            "progression",
            stage["incipient"],
            stage["active"] & extent[extent_low],
            Param("progression_rate"),
            split=uniform_focus_split(focus),
        )
    )

    tb_death = add_active_course(model, stage, focus, extent)
    death = model.add_flow(ExitFlow("death", stage.present(), Param("mu")))
    model.add_flow(EntryFlow("birth", stage["mtb_naive"], death.sum_by() + tb_death.sum_by()))

    model.set_initial_population(
        {
            stage["mtb_naive"]: population,
            stage["active"] & focus[focus_high] & extent[extent_low]: seed_active,
        }
    )
    compiled = model.compile()

    n_extent = len(extent.traits)
    first_far = far_advanced_from if far_advanced_from is not None else n_extent - n_extent // 3 + 1
    far = [e for e in extent.traits if int(e) >= first_far]

    outputs = OutputSet()
    outputs["incidence"] = FlowMass("progression").sum_by()
    outputs["tb_deaths"] = FlowMass("tb_death").sum_by()
    outputs["active"] = Compartments(where=stage["active"]).sum_by()
    outputs["population"] = Compartments().sum_by()
    outputs["active_prevalence"] = outputs.ref("active") / outputs.ref("population")
    outputs["stages"] = Compartments().sum_by(stage)
    # Survey-style quantities for synthetic targets
    outputs["prevalence_per_100k"] = 1e5 * outputs.ref("active_prevalence")
    outputs["tb_mortality_per_100k"] = 1e5 * outputs.ref("tb_deaths") / outputs.ref("population")
    outputs["far_advanced"] = Compartments(where=stage["active"] & IsIn(extent.name, tuple(far))).sum_by()
    outputs["far_advanced_share"] = outputs.ref("far_advanced") / outputs.ref("active")
    # Log scale, for log-normal targets (relative survey error; informative gradients even
    # where TB has nearly died out, unlike a likelihood on the natural scale)
    outputs["log_prevalence_per_100k"] = defer(_log_floor, name="log_floor_prev")(outputs.ref("prevalence_per_100k"))
    outputs["log_tb_mortality_per_100k"] = defer(_log_floor, name="log_floor_mort")(outputs.ref("tb_mortality_per_100k"))
    outputs["log_far_advanced_share"] = defer(_log_floor, name="log_floor_far")(outputs.ref("far_advanced_share"))
    return PopulationModel(compiled, outputs, stage, focus, extent)
