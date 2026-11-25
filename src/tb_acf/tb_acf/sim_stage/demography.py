"""Demography of a setting from UN World Population Prospects 2024 (task A4).

Ported from ``../tb_macroeconomics`` (``tb_macro/demography.py`` and ``inputs.py``), in three
steps:

1. **Deaths.** Age-specific background death rates come from the reported deaths: deaths in each
   age band during a calendar year, divided by the band's mid-year population (the mean of its
   1 January populations of that year and the next). ``death_rates``.
2. **Deaths replaced by births.** Each death in the model (background or TB) is replaced by a
   birth into the youngest, Mtb-naive band. On its own this keeps the population closed.
3. **Net entries.** Births are increased by the target population's growth, dP/dt, so total
   births are the model's deaths + dP/dt and the model's population follows the target exactly
   (dN/dt = dP/dt), whether it is growing or shrinking. ``target_population``.

   The target P is the UN total on 1 January of each year. Before 1950 (the first UN year) the
   1 January series is extended backwards geometrically at the mean annual growth factor of
   ``BACKCAST_FROM`` (1950-1960), so the population grows exponentially, year by year, up to the
   data. dP/dt is linear in time between each year's increment, P(y + 1) - P(y), placed at
   mid-year (``growth_knots``), and held at the end values beyond them. Between 1 January values
   the model's population therefore departs from the data by about an eighth of the change in
   the increments (their second difference), locally and without accumulating. Measured for
   the 14 countries in the data file from 1925: at most 0.34% (South Africa, 2016) and usually
   about 0.1% (Vietnam 0.11%, 2006), except Cambodia, 1.6% in 1979 (the collapse and rebound of
   the late 1970s). Two alternatives were tried. A step function
   (each year's increment held through the year) is exact but its yearly jumps cost the
   adaptive solver about 2.5 times the steps. Knots chosen so that each year integrates exactly
   (a tridiagonal solve) are exact and smooth, but overshoot where the UN increments jump (to
   0.61-1.09 of the increment for Vietnam), which made South Africa's 2016 births negative
   although its data's are not.

   Births are negative only if the population shrinks faster than people die (net emigration
   above births). Nothing in the model guards against that; instead ``check_births`` raises
   while the data are processed if the data's deaths + dP/dt are not positive at every knot
   (the extremes of a piecewise-linear function are at its knots). Before 1950 the deaths are
   taken at the 1950 crude death rate. The model's own deaths differ from the data's (TB deaths,
   its own age structure), so the model's births are also checked in the tests
   (``tests/test_demography.py``).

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

# Calendar years whose mean annual growth factor extends the population backwards before the data
BACKCAST_FROM = (1950, 1960)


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


def target_population(iso3: str, start_year: float, path: Path | None = None) -> pd.Series:
    """The population the model follows: persons on 1 January of each calendar year, from the
    start year (rounded down) to the last year of the data (2101).

    UN totals from 1950. Before that, P(y) = P(1950) g^(y - 1950), where g is the mean annual
    growth factor over ``BACKCAST_FROM``, (P(1960) / P(1950))^(1/10).
    """
    total = population_by_band(iso3, (0,), path).iloc[:, 0]
    first = int(total.index.min())
    a, b = BACKCAST_FROM
    growth = (total.loc[b] / total.loc[a]) ** (1.0 / (b - a))
    early = range(int(np.floor(start_year)), first)
    backcast = pd.Series([total.loc[first] * growth ** (y - first) for y in early], index=list(early), dtype=float)
    target = pd.concat([backcast, total.loc[max(first, int(np.floor(start_year))):]])
    target.index.name = "year"
    return target


def growth_knots(target: pd.Series) -> pd.Series:
    """dP/dt of the target population at the middle of each calendar year (persons per year): that
    year's increment, P(y + 1) - P(y), indexed by calendar time (y + 0.5)."""
    return pd.Series(np.diff(target.to_numpy()), index=target.index.to_numpy(float)[:-1] + 0.5, name="dP/dt")


def check_births(iso3: str, target: pd.Series, path: Path | None = None) -> None:
    """Raise if total births implied by the data, deaths + dP/dt, are not positive at every knot
    of dP/dt (``growth_knots``): the population shrinking faster than people die.

    Deaths at the middle of year y are the crude death rate (all ages, ``death_rates`` with one
    band) times the mean of P(y) and P(y + 1); before the data, the first year's crude rate.
    """
    knots = growth_knots(target)
    crude = death_rates(iso3, (0,), path).iloc[:, 0].reindex(knots.index).bfill().ffill()
    mid_pop = 0.5 * (target.to_numpy()[:-1] + target.to_numpy()[1:])
    births = crude * mid_pop + knots
    bad = births[births <= 0]
    if len(bad):
        raise ValueError(
            f"{iso3}: the population shrinks faster than people die in {list(bad.index)} "
            f"(deaths + dP/dt = {bad.round(0).tolist()} per year), which would need negative births. "
            "The model has no migration; see tb_acf.sim_stage.demography."
        )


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
        population: the target population on 1 January of each year (``target_population``).
    """

    iso3: str
    start_year: float
    breakpoints: tuple[float, ...]
    rates: pd.DataFrame
    initial_shares: dict[str, float]
    population: pd.Series

    @classmethod
    def from_un(cls, iso3: str, start_year: float, breakpoints: Sequence[float], path: Path | None = None) -> "Demography":
        """Read and process the data, raising if they would need negative births (``check_births``)."""
        bp = tuple(float(b) for b in breakpoints)
        target = target_population(iso3, start_year, path)
        check_births(iso3, target, path)
        return cls(iso3, float(start_year), bp, death_rates(iso3, bp, path), age_shares(iso3, bp, int(start_year), path), target)

    @property
    def start_population(self) -> float:
        """The target population at model time 0 (persons)."""
        years = self.population.index.to_numpy(float)
        return float(np.interp(self.start_year, years, self.population.to_numpy()))

    def population_growth(self):
        """dP/dt of the target population as a summer4 rate (persons per year, a function of model
        time): linear between the mid-year knots of ``growth_knots``, held at the end knots."""
        knots = growth_knots(self.population)
        return Data(knots.index.to_numpy() - self.start_year, knots.to_numpy()).interp()

    def death_rate(self, age: Property) -> TableInterp:
        """The background death rate as a summer4 rate: one column per age band, linear in
        model time (calendar time minus ``start_year``) between mid-years, held at the first
        and last values outside 1950.5-2100.5."""
        if tuple(age.traits) != tuple(self.rates.columns):
            raise ValueError(f"age bands {age.traits} do not match the demography's {tuple(self.rates.columns)}")
        times = self.rates.index.to_numpy() - self.start_year
        return Data.table(times, self.rates.to_numpy(), over=age).interp()
