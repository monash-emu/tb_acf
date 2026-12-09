"""Progression stage: progression from infection, estimated from contact cohorts.

Fitted after the cohort stage, whose landscape of active disease it takes as given, and before
the simulation stage. Method: ``docs/progression-stage.md``; structure:
``docs/progression-from-infection-structure.md``.

- ``model``: the progression cohort model (infection states, the active landscape, detection
  specific to contact cohorts) and its cumulative-diagnosis curve.
"""
