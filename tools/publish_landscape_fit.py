"""Publish a finished landscape-stage run, so that other projects get it with the tb_landscape package.

    pixi run python tools/publish_landscape_fit.py RUN_ID main
    pixi run python tools/publish_landscape_fit.py RUN_ID main --replace       # a new fit under the same name
    pixi run python tools/publish_landscape_fit.py RUN_ID --check              # only check that this code reproduces it

Copies the run's files to ``src/tb_landscape/tb_landscape/landscape_stage/published/<name>/`` (``tb_landscape.landscape_stage.published``), if
the run finished, started from committed code, and is reproduced by the present code. Commit the folder afterwards.
See docs/remote-running.md.
"""

import argparse
import json
import sys

from tb_landscape.landscape_stage.published import publish, reproduce
from tb_landscape.runs import run_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run ID under results/landscape_stage")
    ap.add_argument("name", nargs="?", help="what the fit is for: main, or a sensitivity analysis")
    ap.add_argument("--check", action="store_true", help="check only; publish nothing")
    ap.add_argument("--replace", action="store_true", help="replace the fit already published under this name")
    ap.add_argument("--code-note", help="for a run that started with uncommitted changes: what code it ran, and how that is known")
    args = ap.parse_args()
    if not args.check and not args.name:
        ap.error("give a name to publish under, or --check")
    run = run_path("landscape_stage", args.run)
    try:
        result = reproduce(run) if args.check else publish(run, args.name, code_note=args.code_note, replace=args.replace)
    except ValueError as e:
        sys.exit(str(e))
    print(json.dumps(result, indent=2))
