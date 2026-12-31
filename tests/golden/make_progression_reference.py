"""Write ``progression_reference.json``: the progression likelihood at fixed parameter values.

Recorded before the progression stage moves to its own repository (docs/repo-split.md), to show that the move
changes nothing. Every parameter value is saved with the results, so later changes to defaults do not matter.

    pixi run python tests/golden/make_progression_reference.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tb_acf.active_course import grid
from tb_acf.progression_stage.fit import INIT_VALUES, theta_from_sites
from tb_acf.progression_stage.likelihood import ProgressionLikelihood, all_intervals
from tb_acf.progression_stage.model import build_progression_cohort_model

OUT = Path(__file__).with_name("progression_reference.json")
GRID_SIZE = 4
CURVE_EVERY = 26  # keep every 26th weekly value of the cumulative proportion diagnosed

if __name__ == "__main__":
    model = build_progression_cohort_model(*grid(GRID_SIZE, GRID_SIZE))
    likelihood = ProgressionLikelihood(model, all_intervals())
    theta = {k: float(v) for k, v in theta_from_sites(INIT_VALUES).items()}
    reference = {
        "grid_size": GRID_SIZE,
        "fixed": {k: float(v) for k, v in model.fixed.items()},
        "theta": theta,
        "loglik_by_source": {k: float(v) for k, v in likelihood.loglik_by_source(theta).items()},
        "curve_every": CURVE_EVERY,
        "curves": {k: np.asarray(v)[::CURVE_EVERY].tolist() for k, v in likelihood.curves(theta).items()},
    }
    OUT.write_text(json.dumps(reference, indent=1) + "\n")
    print(reference["loglik_by_source"])
