"""The natural history of untreated active TB: the landscape model, and its fit to historical cohorts."""

import os

# jax 0.6.2 on CPU miscompiles some of the package's functions: its fusion pass merges a linear solve with the
# operations around it, and compiled prevalence, O shares and starts came out wrong (30-250%) with no error. The pass
# is switched off here, before JAX starts; tests/test_landscape_stage.py compares compiled with uncompiled results.
_NO_FUSION = "--xla_disable_hlo_passes=fusion"
if _NO_FUSION not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {_NO_FUSION}".strip()

from tb_landscape.active_course import (
    LANDSCAPE_PARAMS,
    add_active_course,
    cell_centres,
    consecutive,
    consecutive_rev,
    focus_band_weights,
    infectiousness_pairs,
    infectiousness_weights,
    diagnosed_start,
    point_start,
    stratify_active,
    entry_focus_split,
)
from tb_landscape.inspect import print_flow_edges
from tb_landscape.plotting import plot_cohort_fits

__version__ = "0.1.0"

__all__ = [
    "LANDSCAPE_PARAMS",
    "add_active_course",
    "cell_centres",
    "consecutive",
    "consecutive_rev",
    "focus_band_weights",
    "infectiousness_pairs",
    "infectiousness_weights",
    "diagnosed_start",
    "plot_cohort_fits",
    "point_start",
    "print_flow_edges",
    "stratify_active",
    "entry_focus_split",
]
