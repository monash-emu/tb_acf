"""Each historical cohort's background (non-TB) mortality rate, as Ragonnet et al. (CID 2021) set it.

Supplement section 3, and the code it describes (romain-ragonnet/tb_natural_history:
``Cohort$work_out_mortality`` in ``review_classes.R``, and
``random_effect_model_fitted_mu_substracted_tb_mortality.stan``). For cohort ``i``,

    mu_i = psi_i - pi_i,

with ``psi_i`` the all-cause mortality rate of people like the cohort's and ``pi_i`` the
population-level TB mortality rate of its time, both per year and both constant over the cohort's
follow-up. Ragonnet et al. estimated ``psi_i`` (gamma prior) and ``pi_i`` (through ``a`` and ``b``
below) in their MCMC; here they are fixed:

- ``psi_i`` at the mean of Ragonnet et al.'s gamma prior (``all_cause_mortality``): the
  age-weighted all-cause death rate from the England and Wales life tables for the cohort's sex
  (``cohort_sex``) in the year ``floor(mean(year_start, year_end))``; ``UNKNOWN_AGE_RATE`` for a
  cohort without an age distribution. Their prior SDs (``PRIOR_SD_*``) are recorded but unused.
- ``pi_i`` (``TBMortalityDecline.average``): ``pi(t) = a exp(-b (t - 1900))`` in calendar year ``t``,
  averaged over the recruitment period,
  ``pi_i = (1 / (t_end - t_start)) * integral from t_start to t_end of pi(t) dt``.
  ``a`` and ``b`` are fitted to TB mortality in Sweden (1901-1935) and Denmark (1925-1934), each
  data point Normal about ``pi(t)`` with a common SD (``fit_tb_mortality_decline``). With
  Ragonnet et al.'s flat priors, the least-squares fit is that model's maximum-likelihood
  (and posterior-mode) estimate of ``a`` and ``b``.

Ragonnet et al.'s choices are kept as they are, for consistency with their analysis, including
three that are approximations: an open-ended age band ``lo-100`` counts as the ten single years
``lo``-``lo + 10`` (``OPEN_BAND_YEARS``); ``psi_i`` is read at one calendar year while ``pi_i``
averages over the recruitment period; and a cohort of unknown age gets ``UNKNOWN_AGE_RATE`` whatever
its period. Neither rate changes as the cohort ages or as calendar time passes during follow-up.

Data (``tools/download_ragonnet_mortality.py``): ``data/ragonnet_life_tables_<stamp>.csv`` and
``data/ragonnet_tb_mortality_<stamp>.csv``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

DATA_DIR = Path(__file__).resolve().parents[4] / "data"

# All-cause mortality (per year) of a cohort without an age distribution: representative of the
# adult population in the first half of the 20th century (Ragonnet et al., supplement Figure S3)
UNKNOWN_AGE_RATE = 0.01
# SDs of Ragonnet et al.'s gamma priors on psi_i (per year), for cohorts with and without an age
# distribution; recorded for reference, since psi_i is fixed here
PRIOR_SD_KNOWN_AGE, PRIOR_SD_UNKNOWN_AGE = 0.001, 0.002
# An open-ended age band "lo-100" counts as the single years lo, ..., lo + OPEN_BAND_YEARS
OPEN_BAND_YEARS = 10
# Calendar year at which pi(t) = a
TB_MORTALITY_ORIGIN = 1900


def newest(pattern: str, data_dir: Path = DATA_DIR) -> Path:
    """The newest-stamped file in ``data_dir`` matching ``pattern``."""
    paths = sorted(Path(data_dir).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no {pattern} in {data_dir}; run: pixi run download-mortality")
    return paths[-1]


def load_life_tables(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """All-cause death rates (per year) as age x calendar-year tables, for ``"male"``,
    ``"female"`` and ``"all"`` (the mean of the two, as Ragonnet et al. took it)."""
    long = pd.read_csv(newest("ragonnet_life_tables_*.csv", data_dir))
    tables = {s: long[long["sex"] == s].pivot(index="age", columns="year", values="rate") for s in ("male", "female")}
    tables["all"] = 0.5 * (tables["male"] + tables["female"])
    return tables


def load_tb_mortality(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Population-level TB mortality (per year): ``country``, ``year``, ``rate``."""
    return pd.read_csv(newest("ragonnet_tb_mortality_*.csv", data_dir))


def cohort_sex(cohort_name) -> str:
    """The life table for a cohort, from its name as Ragonnet et al. read it: ``"female"`` if it
    contains "women", ``"male"`` if it contains "men" otherwise (any case), ``"all"`` if neither."""
    name = "" if pd.isna(cohort_name) else str(cohort_name).lower()
    return "female" if "women" in name else "male" if "men" in name else "all"


def age_bands(age_distribution: str) -> list[tuple[int, int, float]]:
    """``"lo-hi:weight;..."`` as (first age, last age, weight) bands, with an open-ended band
    ``lo-100`` cut to ``lo``-``lo + OPEN_BAND_YEARS``. Weights are counts or percentages."""
    bands = []
    for part in age_distribution.split(";"):
        ages, weight = part.split(":")
        lo, hi = (int(a) for a in ages.split("-"))
        bands.append((lo, lo + OPEN_BAND_YEARS if hi == 100 else hi, float(weight)))
    return bands


def all_cause_mortality(cohort: pd.Series, life_tables: dict[str, pd.DataFrame]) -> float:
    """``psi_i``: the cohort's all-cause death rate (per year), the mean of Ragonnet et al.'s prior.

    The weighted mean, over single years of age, of the life-table death rate for the cohort's
    sex in calendar year ``floor((year_start + year_end) / 2)``, each band's weight spread evenly
    over its single years of age; ``UNKNOWN_AGE_RATE`` if the cohort has no age distribution.
    """
    if pd.isna(cohort["age_distribution"]):
        return UNKNOWN_AGE_RATE
    rates = life_tables[cohort_sex(cohort["cohort_name"])][int(np.floor((cohort["year_start"] + cohort["year_end"]) / 2))]
    bands = age_bands(cohort["age_distribution"])
    total = sum(w for _, _, w in bands)
    return float(sum(w / (hi - lo + 1) * rates.loc[lo:hi].sum() for lo, hi, w in bands) / total)


@dataclass(frozen=True)
class TBMortalityDecline:
    """Population-level TB mortality ``pi(t) = a exp(-b (t - TB_MORTALITY_ORIGIN))`` (per year),
    in calendar year ``t``."""

    a: float
    b: float

    def rate(self, year):
        return self.a * np.exp(-self.b * (np.asarray(year, float) - TB_MORTALITY_ORIGIN))

    def average(self, start, end):
        """``pi_i``: ``pi(t)`` averaged over calendar years ``start`` to ``end``,
        ``a (exp(-b (start - 1900)) - exp(-b (end - 1900))) / (b (end - start))``."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        return self.a * (np.exp(-self.b * (start - TB_MORTALITY_ORIGIN)) - np.exp(-self.b * (end - TB_MORTALITY_ORIGIN))) / (
            self.b * (end - start))


def fit_tb_mortality_decline(tb_mortality: pd.DataFrame) -> TBMortalityDecline:
    """``a`` and ``b`` by least squares on every data point (both countries together): the
    maximum-likelihood estimate of Ragonnet et al.'s model, each point Normal about ``pi(t)`` with a
    common SD."""
    years, rates = tb_mortality["year"].to_numpy(float), tb_mortality["rate"].to_numpy(float)
    (a, b), _ = curve_fit(lambda t, a, b: TBMortalityDecline(a, b).rate(t), years, rates, p0=(rates.max(), 0.02))
    return TBMortalityDecline(float(a), float(b))


def background_mortality_table(cohorts: pd.DataFrame, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """For each cohort (rows of the cohort CSV, indexed by ``cohort_id``): its life table
    (``sex``), the year it is read at (``life_table_year``), ``all_cause_mortality_rate`` (``psi_i``),
    ``population_tb_mortality_rate`` (``pi_i``) and ``background`` (``mu_i = psi_i - pi_i``), all per year."""
    tables = load_life_tables(data_dir)
    decline = fit_tb_mortality_decline(load_tb_mortality(data_dir))
    known = cohorts["age_distribution"].notna()
    out = pd.DataFrame(index=cohorts.index)
    out["sex"] = [cohort_sex(n) if k else None for n, k in zip(cohorts["cohort_name"], known)]
    out["life_table_year"] = np.where(known, np.floor((cohorts["year_start"] + cohorts["year_end"]) / 2), np.nan)
    out["all_cause_mortality_rate"] = [all_cause_mortality(row, tables) for _, row in cohorts.iterrows()]
    out["population_tb_mortality_rate"] = decline.average(cohorts["year_start"], cohorts["year_end"])
    out["background"] = out["all_cause_mortality_rate"] - out["population_tb_mortality_rate"]
    return out
