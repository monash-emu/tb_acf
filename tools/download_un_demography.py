"""Download UN World Population Prospects 2024 demography for the countries we may model.

    pixi run download-demography [--iso3 VNM IDN ...]

Source: https://population.un.org/wpp/downloads?folder=Standard%20Projections&group=CSV%20format
(the same files ``../tb_macroeconomics/notebooks/01-Inputs.ipynb`` used, but by single year of
age for population as well as deaths, so any age breakpoints aggregate exactly):

- "Population on 01 January, by single age", 1950-2023 and 2024-2100 (medium variant);
- "Deaths, by single age", 1950-2023 and 2024-2100 (medium variant).

The four files are about 220 MB compressed; they are read in chunks and filtered to the
countries listed, then population and deaths are joined into one CSV in ``data/``, stamped with
the UTC time of the run: ``un_demography_<stamp>.csv``. Columns keep the UN's names and units:
``ISO3_code``, ``Time`` (calendar year), ``AgeGrpStart`` (single year of age; 100 is 100+),
``PopTotal`` (thousands, on 1 January of ``Time``), ``DeathTotal`` (thousands, during ``Time``).

``tb_acf.sim_stage.demography`` reads the newest file. Run this only to refresh it or add
countries on purpose, then commit the new file.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/CSV_FILES/"
FILES = {
    "PopTotal": ("WPP2024_Population1JanuaryBySingleAgeSex_Medium_1950-2023.csv.gz",
                 "WPP2024_Population1JanuaryBySingleAgeSex_Medium_2024-2100.csv.gz"),
    "DeathTotal": ("WPP2024_DeathsBySingleAgeSex_Medium_1950-2023.csv.gz",
                   "WPP2024_DeathsBySingleAgeSex_Medium_2024-2100.csv.gz"),
}
# High-burden countries with case-finding programmes, and those of tb_macroeconomics
DEFAULT_ISO3 = ("VNM", "IDN", "PHL", "KIR", "IND", "CHN", "ZAF", "BRA", "RUS", "KHM", "MMR", "BGD", "PAK", "NGA")
KEY = ["ISO3_code", "Time", "AgeGrpStart"]


def read_filtered(url: str, value: str, iso3: set[str]) -> pd.DataFrame:
    """One UN file, filtered to the countries and the columns we keep."""
    chunks = pd.read_csv(url, usecols=KEY + ["Variant", value], chunksize=500_000, low_memory=False)
    keep = [c[c["ISO3_code"].isin(iso3)] for c in chunks]
    data = pd.concat(keep, ignore_index=True)
    variants = set(data["Variant"].unique())
    assert variants == {"Medium"}, f"unexpected variants in {url}: {variants}"
    return data.drop(columns="Variant")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--iso3", nargs="+", default=list(DEFAULT_ISO3), help="countries to keep (ISO3 codes)")
    args = parser.parse_args()
    iso3 = set(args.iso3)

    tables = []
    for value, files in FILES.items():
        parts = []
        for f in files:
            print(f"downloading {f} ...", flush=True)
            parts.append(read_filtered(BASE_URL + f, value, iso3))
        tables.append(pd.concat(parts, ignore_index=True))
    data = tables[0].merge(tables[1], on=KEY, how="outer").sort_values(KEY)
    missing = iso3 - set(data["ISO3_code"])
    if missing:
        raise SystemExit(f"not found in WPP 2024: {sorted(missing)}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / "data" / f"un_demography_{stamp}.csv"
    data.to_csv(path, index=False)
    print(f"wrote {path.relative_to(ROOT)}: {len(data)} rows, {data['ISO3_code'].nunique()} countries, "
          f"years {data['Time'].min()}-{data['Time'].max()}")


if __name__ == "__main__":
    main()
