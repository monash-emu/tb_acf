"""Refresh the Ragonnet historical-cohort CSVs in data/.

    pixi run extract-cohorts [--ref REF]

Ragonnet's cohort data lives in R code, not a data file: upstream
``load_data.R`` (romain-ragonnet/tb_natural_history) is a series of
``inputs$add_cohort(...)`` calls. This script downloads it at ``REF`` (a branch,
tag or commit; default ``master``), drops the lines that need the rest of that
repository (``setwd``, ``source('review_classes.R')``) and everything from its
"Preliminary work" section on, inserts it into the stub
``tools/extract_ragonnet_cohorts.R`` (a minimal ``Inputs`` collector), and runs
it with ``Rscript``. That writes two CSVs to ``data/``, stamped with the UTC
time of the run:

- ``ragonnet_cohorts_<stamp>.csv``: one row per cohort;
- ``ragonnet_observations_<stamp>.csv``: cumulative % dead per cohort and time.

``notebooks/02-HistoricalCohorts.ipynb`` reads the newest pair. Run this only to
refresh them on purpose, then commit the new pair. The ``extract`` pixi
environment provides ``Rscript``; the default environment does not.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUB = ROOT / "tools" / "extract_ragonnet_cohorts.R"
PLACEHOLDER = "# PLACEHOLDER_SOURCE_LOAD_DATA"
URL = "https://raw.githubusercontent.com/romain-ragonnet/tb_natural_history/{ref}/load_data.R"


def cohort_definitions(body: str) -> str:
    """Keep only the add_cohort definitions from upstream load_data.R."""
    body = re.sub(r"(?m)^setwd\(.*\)\s*\n", "", body)
    body = re.sub(r"(?m)^#?source\(['\"]review_classes\.R['\"]\)\s*\n", "", body)
    return re.split(r"(?m)^#\s*-+\s*\n#\s*Preliminary work\b", body, maxsplit=1)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ref", default="master", help="upstream branch, tag or commit")
    parser.add_argument("--out", type=Path, default=ROOT / "data", help="output folder")
    args = parser.parse_args()

    if shutil.which("Rscript") is None:
        sys.exit("Rscript not found: run this as `pixi run extract-cohorts`.")

    url = URL.format(ref=args.ref)
    body = urllib.request.urlopen(url).read().decode()
    script = STUB.read_text()
    if PLACEHOLDER not in script:
        sys.exit(f"{STUB} has no {PLACEHOLDER!r} line.")
    script = script.replace(PLACEHOLDER, cohort_definitions(body))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run.R"
        path.write_text(script)
        env = {**os.environ, "RAGONNET_OUT_DIR": str(args.out.resolve()), "RAGONNET_STAMP": stamp}
        subprocess.run(["Rscript", str(path)], cwd=tmp, env=env, check=True)

    print(f"from {url}")
    for kind in ("cohorts", "observations"):
        print(f"wrote {args.out / f'ragonnet_{kind}_{stamp}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
