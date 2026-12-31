"""The progression likelihood matches values recorded before the repository was split (docs/repo-split.md)."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from tb_acf.active_course import grid
from tb_acf.progression_stage.likelihood import ProgressionLikelihood, all_intervals
from tb_acf.progression_stage.model import build_progression_cohort_model

REFERENCE = json.loads((Path(__file__).parent / "golden" / "progression_reference.json").read_text())


def test_progression_likelihood_matches_reference():
    size = REFERENCE["grid_size"]
    model = replace(build_progression_cohort_model(*grid(size, size)), fixed=REFERENCE["fixed"])
    likelihood = ProgressionLikelihood(model, all_intervals())
    logliks = likelihood.loglik_by_source(REFERENCE["theta"])
    assert logliks.keys() == REFERENCE["loglik_by_source"].keys()
    for source, expected in REFERENCE["loglik_by_source"].items():
        np.testing.assert_allclose(logliks[source], expected, rtol=1e-8, err_msg=source)
    curves = likelihood.curves(REFERENCE["theta"])
    assert curves.keys() == REFERENCE["curves"].keys()
    for group, expected in REFERENCE["curves"].items():
        np.testing.assert_allclose(curves[group][:: REFERENCE["curve_every"]], expected, atol=1e-10, err_msg=group)
