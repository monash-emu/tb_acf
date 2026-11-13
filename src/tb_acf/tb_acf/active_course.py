"""Untreated pathologically active TB course (focus x extent grid).

The ``active`` stage is people with macroscopic pathology. That does not
necessarily mean they are symptomatic; clinical disease is a related but
separate idea.
"""

from __future__ import annotations

from summer4 import (
    ExitFlow,
    FlowModel,
    Param,
    Property,
    PropertyMap,
    TraitChain,
    TransitionFlow,
)


def consecutive(prop: Property) -> tuple[tuple[str, str], ...]:
    """Adjacent trait pairs in declaration order: (t0, t1), (t1, t2), ..."""
    t = prop.traits
    return tuple((t[k], t[k + 1]) for k in range(len(t) - 1))


def consecutive_rev(prop: Property) -> tuple[tuple[str, str], ...]:
    """Adjacent trait pairs in reverse: (t1, t0), (t2, t1), ..."""
    t = prop.traits
    return tuple((t[k + 1], t[k]) for k in range(len(t) - 1))


def stratify_active(stage_prop: Property, focus: Property, extent: Property) -> PropertyMap:
    """Compartment structure with ``stage_prop['active']`` split into a focus x extent grid.

    Focus is stratified before extent, so active compartments are ordered row-major.
    Use this for every model that carries the active course (population and cohort),
    so they share exactly the same grid.
    """
    return (
        PropertyMap.from_property(stage_prop)
        .stratify(focus, where=stage_prop["active"])
        .stratify(extent, where=stage_prop["active"])
    )


def add_active_course(
    m: FlowModel,
    stage_prop: Property,
    focus: Property,
    extent: Property,
):
    """Add untreated active-course flows on ``stage_prop['active']``.

    Progress/regress along ``focus`` and ``extent``, self-recovery from the
    lowest extent band, and TB death from the highest. Returns the TB-death
    FlowRef.
    """
    extent_low, extent_high = extent.traits[0], extent.traits[-1]

    m.add_flow(
        TransitionFlow(
            "progress_focus",
            stage_prop["active"],
            stage_prop["active"],
            Param("prog_focus"),
            pairing=TraitChain(focus, consecutive(focus)),
        )
    )
    m.add_flow(
        TransitionFlow(
            "regress_focus",
            stage_prop["active"],
            stage_prop["active"],
            Param("regress_focus"),
            pairing=TraitChain(focus, consecutive_rev(focus)),
        )
    )
    m.add_flow(
        TransitionFlow(
            "progress_extent",
            stage_prop["active"],
            stage_prop["active"],
            Param("prog_extent"),
            pairing=TraitChain(extent, consecutive(extent)),
        )
    )
    m.add_flow(
        TransitionFlow(
            "regress_extent",
            stage_prop["active"],
            stage_prop["active"],
            Param("regress_extent"),
            pairing=TraitChain(extent, consecutive_rev(extent)),
        )
    )
    m.add_flow(
        TransitionFlow(
            "self_recovery",
            stage_prop["active"] & extent[extent_low],
            stage_prop["recovered"],
            Param("self_recovery_rate"),
        )
    )
    return m.add_flow(
        ExitFlow("tb_death", stage_prop["active"] & extent[extent_high], Param("mu_tb"))
    )
