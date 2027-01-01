"""Download the mortality data Ragonnet et al. used for the cohorts' background mortality into data/.

    pixi run download-mortality [--ref REF]

From romain-ragonnet/tb_natural_history at ``REF`` (default: the commit pinned below), writes two
CSVs to ``data/``, stamped with the UTC time of the run:

- ``ragonnet_life_tables_<stamp>.csv``: all-cause death rates by sex, single year of age (0-100)
  and calendar year (1905-1940), from upstream ``data/male_mortality.csv`` and
  ``data/female_mortality.csv`` (England and Wales period life tables, Office for National
  Statistics, 2016-based past and projected data). Columns ``sex``, ``age``, ``year``, ``rate``
  (per year).
- ``ragonnet_tb_mortality_<stamp>.csv``: population-level TB mortality in Sweden (1901-1935,
  Berg 1939) and Denmark (1925-1934, Lindhart 1939), parsed from the ``tb_mortality_data`` list
  in upstream ``review_classes.R``. Columns ``country``, ``year``, ``rate`` (per year).

``tb_landscape.landscape_stage.background_mortality`` reads the newest pair. Run this only to refresh
them on purpose, then commit the new pair.
"""

from __future__ import annotations

import argparse
import io
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# Upstream's latest commit when this was written (2020-02-20)
REF = "0b2e90e68422b4c3d73dc882eb4cbcb5ffd0ab4c"
URL = "https://raw.githubusercontent.com/romain-ragonnet/tb_natural_history/{ref}/{path}"


def fetch(ref: str, path: str) -> str:
    return urllib.request.urlopen(URL.format(ref=ref, path=path)).read().decode("utf-8-sig")


def life_tables(ref: str) -> pd.DataFrame:
    """Upstream's two wide tables (age x mu_<year>) as one long table."""
    parts = []
    for sex in ("male", "female"):
        wide = pd.read_csv(io.StringIO(fetch(ref, f"data/{sex}_mortality.csv"))).rename(columns=lambda c: c.strip())
        long = wide.melt(id_vars="Age", var_name="year", value_name="rate").rename(columns={"Age": "age"})
        long["year"] = long["year"].str.removeprefix("mu_").astype(int)
        parts.append(long.assign(sex=sex))
    table = pd.concat(parts)[["sex", "age", "year", "rate"]]
    ages = sorted(table["age"].unique())
    if ages != list(range(ages[-1] + 1)):
        raise ValueError("life tables should have every single year of age from 0")
    return table


def tb_mortality(ref: str) -> pd.DataFrame:
    """The Sweden and Denmark series hard-coded in upstream review_classes.R."""
    source = fetch(ref, "review_classes.R")
    rows = []
    for country in ("Sweden", "Denmark"):
        m = re.search(rf"'{country}'\s*=\s*list\('values'\s*=\s*([\d.]+)\*c\(([^)]*)\),\s*'years'\s*=\s*seq\((\d+),\s*(\d+),\s*by=1\)\)",
                      source)
        if m is None:
            raise ValueError(f"no {country} series in review_classes.R")
        scale, values, first, last = float(m[1]), [float(v) for v in m[2].split(",")], int(m[3]), int(m[4])
        years = range(first, last + 1)
        if len(years) != len(values):
            raise ValueError(f"{country}: {len(values)} values for {len(years)} years")
        rows += [{"country": country, "year": y, "rate": scale * v} for y, v in zip(years, values)]
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ref", default=REF, help="upstream branch, tag or commit")
    parser.add_argument("--out", type=Path, default=ROOT / "data", help="output folder")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("life_tables", life_tables(args.ref)), ("tb_mortality", tb_mortality(args.ref))):
        path = args.out / f"ragonnet_{name}_{stamp}.csv"
        table.to_csv(path, index=False)
        print(f"wrote {path} ({len(table)} rows)")
    print(f"from romain-ragonnet/tb_natural_history at {args.ref}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
