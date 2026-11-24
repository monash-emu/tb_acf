"""Demography of a setting from UN World Population Prospects 2024 (task A4).

Ported from ``../tb_macroeconomics`` (``tb_macro/demography.py`` and ``inputs.py``), in the
same three conceptual steps:

1. **Deaths.** Age-specific background death rates come from the reported deaths: deaths in each
   age band during a calendar year, divided by the band's mid-year population (the mean of its
   1 January populations of that year and the next). Implemented: ``death_rates``.
2. **Deaths replaced by births.** Each death (background or TB) is replaced by a birth into the
   youngest, Mtb-naive band, so the population stays closed at its starting size while its
   age-specific mortality follows the data. Implemented: ``build_population_model(...,
   demography=...)``. This is the step the model now runs.
3. **Net entries (not implemented).** To follow a setting's real population size, the
   template adds an entry flow of ``dP/dt`` people per year on top of the replacement births,
   where ``P`` is the target population (``prepare_pop_data_for_entries``: year-on-year
   increments of the UN total, as a step function). Total births are then deaths + dP/dt.

   The issue with step 3: ``dP/dt`` is negative when the population shrinks (Vietnam's
   1 January total falls from 110.0 million in 2050 to 91.5 million in 2101 in the medium
   variant), so the "entry" flow becomes an outflow from the youngest Mtb-naive band. That
   stays harmless only while total births, deaths + dP/dt, stay positive. In
   tb_macroeconomics they always did, but nothing guarantees it: emigration larger than births,
   a census revision (a jump in the series), or a short window where the model's own deaths
   differ from the data's could each make deaths + dP/dt negative, and an outflow that is not per
   capita can then drive that compartment below zero. For the 14 countries in the data file,
   deaths + dP/dt stays positive in every year of 1950-2100, at lowest 3.3 per 1,000 per year
   (Russia, 1992; then South Africa 2016 and Kiribati 1977, about 5), so the problem is
   hypothetical for now, but thin margins. Options, when we need it: (a) treat a
   shrinking population as extra per-capita exits from every compartment (emigration) rather
   than negative births; (b) take births directly from the UN births series and put the residual
   (migration) in as per-capita flows in both directions; (c) clip entries at zero and accept
   a population that tracks the target only while it grows. (b) is the most faithful and the
   only one that keeps births, deaths and migration separately interpretable.

Data: ``data/un_demography_<stamp>.csv``, the newest of which is read
(``tools/download_un_demography.py`` writes it). Population is on 1 January, deaths during the
year, both in thousands, by single year of age (100 is 100+).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from summer4 import Property, TableInterp
from summer4.data import Data

ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = ROOT / "data"


def un_demography_path() -> Path:
    """The newest UN demography file in ``data/``."""
    paths = sorted(DATA_DIR.glob("un_demography_*.csv"))
    if not paths:
        raise FileNotFoundError("no data/un_demography_*.csv: run `pixi run download-demography`")
    return paths[-1]


@lru_cache(maxsize=4)
def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def band_names(breakpoints: Sequence[float]) -> list[str]:
    """Age-band trait names, as in ``tb_acf.sim_stage.model.age_property``."""
    return [f"{b:g}" for b in breakpoints]


def _by_band(iso3: str, breakpoints: Sequence[float], column: str, path: Path | None) -> pd.DataFrame:
    """UN ``column`` for one country in persons, summed over single ages into the bands
    [b_i, b_(i+1)), the last band open-ended. Rows: calendar year; columns: band names."""
    data = _read(path or un_demography_path())
    data = data[data["ISO3_code"] == iso3]
    if data.empty:
        raise KeyError(f"{iso3} is not in the UN demography file; add it with `pixi run download-demography --iso3 ...`")
    bins = list(breakpoints) + [np.inf]
    band = pd.cut(data["AgeGrpStart"], bins=bins, labels=band_names(breakpoints), right=False)
    table = (1000.0 * data[column]).groupby([data["Time"], band], observed=False).sum(min_count=1).unstack()
    return table[band_names(breakpoints)].dropna(how="all")


def population_by_band(iso3: str, breakpoints: Sequence[float], path: Path | None = None) -> pd.DataFrame:
    """Population on 1 January of each calendar year (persons), by age band (1950-2101)."""
    return _by_band(iso3, breakpoints, "PopTotal", path)


def deaths_by_band(iso3: str, breakpoints: Sequence[float], path: Path | None = None) -> pd.DataFrame:
    """Deaths during each calendar year (persons), by age band (1950-2100)."""
    return _by_band(iso3, breakpoints, "DeathTotal", path)


def death_rates(iso3: str, breakpoints: Sequence[float], path: Path | None = None) -> pd.DataFrame:
    """Background death rates per person per year, by age band (step 1).

    Deaths during calendar year y over the band's mid-year population, approximated by the
    mean of its 1 January populations in y and y + 1 (person-years lived in the band during y).
    Indexed by the middle of the year, y + 0.5 (calendar years, 1950.5-2100.5).

    These are crude band rates: within a wide or open-ended band the hazard rises with age, and
    the model applies one constant hazard to the whole band, so the model's distribution within
    and across bands drifts from the data's. tb_macroeconomics doubles the oldest band's rate
    to correct for this (``inflate_oldest_death_rates``); not done here yet. Narrower bands
    reduce the problem.
    """
    pop = population_by_band(iso3, breakpoints, path)
    deaths = deaths_by_band(iso3, breakpoints, path)
    mid_pop = 0.5 * (pop + pop.shift(-1))
    rates = (deaths / mid_pop.loc[deaths.index]).dropna()
    rates.index = rates.index.astype(float) + 0.5
    rates.index.name = "year"
    return rates


def age_shares(iso3: str, breakpoints: Sequence[float], year: int, path: Path | None = None) -> dict[str, float]:
    """Share of the population in each age band on 1 January of ``year`` (clamped to the
    data's years, 1950-2101), keyed by band name."""
    pop = population_by_band(iso3, breakpoints, path)
    row = pop.loc[int(np.clip(year, pop.index.min(), pop.index.max()))]
    return (row / row.sum()).to_dict()


@dataclass(frozen=True)
class Demography:
    """A setting's demography: which country's data, and the calendar year of model time 0.

    Attributes:
        iso3: country code in the UN demography file.
        start_year: calendar year at model time 0 (model time is in years).
        breakpoints: lower bounds of the age bands (years), as the model's ``age_breakpoints``.
        rates: background death rates per year by band (``death_rates``), indexed by calendar
            time.
        initial_shares: age distribution on 1 January of ``start_year`` (``age_shares``),
            the starting distribution of the Mtb-naive population. Before 1950 this is the 1950
            distribution.
    """

    iso3: str
    start_year: float
    breakpoints: tuple[float, ...]
    rates: pd.DataFrame
    initial_shares: dict[str, float]

    @classmethod
    def from_un(cls, iso3: str, start_year: float, breakpoints: Sequence[float], path: Path | None = None) -> "Demography":
        bp = tuple(float(b) for b in breakpoints)
        return cls(iso3, float(start_year), bp, death_rates(iso3, bp, path), age_shares(iso3, bp, int(start_year), path))

    def death_rate(self, age: Property) -> TableInterp:
        """The background death rate as a summer4 rate: one column per age band, linear in
        model time (calendar time minus ``start_year``) between mid-years, held at the first
        and last values outside 1950.5-2100.5."""
        if tuple(age.traits) != tuple(self.rates.columns):
            raise ValueError(f"age bands {age.traits} do not match the demography's {tuple(self.rates.columns)}")
        times = self.rates.index.to_numpy() - self.start_year
        return Data.table(times, self.rates.to_numpy(), over=age).interp()
