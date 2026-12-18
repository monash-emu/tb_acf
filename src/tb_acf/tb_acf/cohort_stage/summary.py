"""Where the cohort-stage fit is saved, and the command that makes it."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
# The cohort-stage fit that notebook 03 and the progression stage read (not committed; written by tools/run_cohort_stage.py, about 4 hours)
COHORT_STAGE_RESULTS = ROOT / "results" / "cohort_stage" / "dev_100x100"
COHORT_STAGE_COMMAND = ("pixi run python tools/run_cohort_stage.py --warmup 100 --samples 100 "
                        "--out results/cohort_stage/dev_100x100")
