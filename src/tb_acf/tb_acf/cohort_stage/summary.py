"""Where the cohort-stage fit is saved, and the command that makes it."""

from __future__ import annotations

import os

from tb_acf.runs import run_path

# The cohort-stage fit that notebook 03 and the progression stage read (not committed; written by
# tools/run_cohort_stage.py, or on M3 by tools/m3/launch.sh): the newest finished run in
# results/cohort_stage, or the run (ID or folder name) in $TB_ACF_COHORT_RUN.
COHORT_STAGE_RUN = os.environ.get("TB_ACF_COHORT_RUN", "latest")
COHORT_STAGE_RESULTS = run_path("cohort_stage", COHORT_STAGE_RUN)
COHORT_STAGE_COMMAND = ("pixi run python tools/run_cohort_stage.py --warmup 100 --samples 100 "
                        "(or on M3: tools/m3/launch.sh 12:00:00 --warmup 100 --samples 100, then copy the run folder here)")
