"""Where the landscape-stage fit is saved, and the command that makes it."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tb_landscape.active_course import EXTRAPULMONARY_TRAIT, grid
from tb_landscape.runs import is_run_id, read_manifest, results_root, run_path

# The pulmonary grid (focus rows = extent columns) of the main analysis, and of its coarser versions
# (4 since 1 January 2027: the accepted structure has only been fitted on 4 x 4; back to 6 once it is fitted there)
MAIN_GRID_SIZE = 4
GRID_SIZES = (2, 4, 6)


def run_grid(path: Path):
    """The focus and extent properties of a saved run (its ``meta.json``), with an extrapulmonary row
    only if the run had one."""
    saved = json.loads((Path(path) / "meta.json").read_text())["grid"]
    rows = [r for r in saved["focus_rows"] if r != EXTRAPULMONARY_TRAIT]
    return grid(len(rows), saved["n_extent"], extrapulmonary=len(rows) < len(saved["focus_rows"]))


def latest_main_run() -> Path:
    """The newest finished run on the main analysis's grid (``MAIN_GRID_SIZE``), so that runs on coarser
    grids are read only when asked for; if there is none, a path that does not exist."""
    stage = results_root() / "landscape_stage"
    for path in sorted((p for p in stage.glob("*") if is_run_id(p.name)), reverse=True):
        if read_manifest(path).get("status") == "finished" and (path / "meta.json").exists():
            if len(run_grid(path)[1].traits) == MAIN_GRID_SIZE:
                return path
    return stage / "latest"


# The landscape-stage fit that notebook 03 reads (not committed; written by tools/run_landscape_stage.py, or on
# M3 by tools/m3/launch.sh): latest_main_run(), or the run (ID or folder name) in $TB_LANDSCAPE_RUN.
LANDSCAPE_STAGE_RUN = os.environ.get("TB_LANDSCAPE_RUN", "latest")
LANDSCAPE_STAGE_RESULTS = latest_main_run() if LANDSCAPE_STAGE_RUN == "latest" else run_path("landscape_stage", LANDSCAPE_STAGE_RUN)
LANDSCAPE_STAGE_COMMAND = ("pixi run python tools/run_landscape_stage.py --warmup 100 --samples 100 "
                        "(or on M3: tools/m3/launch.sh 12:00:00 --warmup 100 --samples 100, then copy the run folder here)")
