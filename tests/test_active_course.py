"""The active-course structure is shared by the population and cohort models."""

from summer4 import ExitFlow, FlowModel, Param, Property

from tb_acf import add_active_course, stratify_active

FOCUS = Property("pulmonary_focus", ["1", "2", "3"])
EXTENT = Property("extent", ["1", "2", "3"])


def _active_labels(stage):
    return [lab for lab in stratify_active(stage, FOCUS, EXTENT).labels() if "active" in lab]


def test_population_and_cohort_share_active_grid():
    population = Property(
        "stage", ["mtb_naive", "incipient", "contained", "cleared", "active", "recovered"]
    )
    cohort = Property("stage", ["active", "recovered"])
    pop_active = _active_labels(population)
    assert len(pop_active) == len(FOCUS.traits) * len(EXTENT.traits)
    assert pop_active == _active_labels(cohort)


def test_cohort_model_compiles_and_runs():
    stage = Property("stage", ["active", "recovered"])
    model = FlowModel(stratify_active(stage, FOCUS, EXTENT))
    add_active_course(model, stage, FOCUS, EXTENT)
    model.add_flow(ExitFlow("death", stage.present(), Param("mu")))
    model.set_initial_population({stage["active"] & FOCUS["3"] & EXTENT["3"]: 1.0})
    params = {
        "prog_focus": 0.35, "regress_focus": 1.0, "prog_extent": 1.85, "regress_extent": 1.0,
        "self_recovery_rate": 0.4, "mu": 1 / 70, "mu_tb": 0.2,
    }
    run = model.compile().run(params, t0=0.0, t1=5.0, dt=0.1)
    assert run.solver.ok
