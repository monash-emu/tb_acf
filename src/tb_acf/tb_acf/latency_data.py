"""Data on progression to TB after recent infection, from three contact cohorts.

These are the data for estimating the latency parameters (containment, progression, breakdown)
by age. Each study followed contacts of pulmonary TB patients, judged to have been infected by
that exposure, until diagnosis of TB:

- **Trauer et al. 2016** (CHEST 149:516-525; Victoria, Australia, 2005-2013). 613 close contacts
  infected by a TST conversion, or TST >= 10 mm / IGRA+ if born in a low-endemic country. Time zero
  is the exposure date (the index case's first specimen). Follow-up censored at 31 Dec 2013 and
  otherwise assumed complete ("raw" analysis). Source: Figure 2, lower-left panel (Kaplan-Meier
  curves by age, raw data), digitised from the PDF's vector paths.
- **Sloot et al. 2014** (AJRCCM 190:1044-1052; Amsterdam, 2002-2011). 739 contacts with evidence of
  infection (IGRA+ or TST >= 10 mm), whatever their birthplace, so some infections are remote.
  Time zero is the index case's diagnosis. Source: Figure 3, the life table under it (people at
  risk and cases per interval, by age) and the Kaplan-Meier steps of the < 5 and 5-14 curves.
  The >= 15 curve is drawn simplified (sloped segments), so only its life table is used.
- **Reichler et al. 2018** (J Infect Dis 218:1000-1008; 7 US and 2 Canadian sites, 2002-2006).
  499 contacts with TST >= 5 mm who took no treatment for latent infection, all ages together. Time zero is the
  start of the index case's treatment. Source: Table 3 (cases and contacts observed by month to
  12 months, then by year to 8 years).

In all three, cases include those found by contact screening soon after time zero
("coprevalent"), so the event is diagnosis, mostly by screening, not passive detection.

All three are raw risks: nobody is censored for death or emigration. Trauer and Sloot include
contacts who took preventive therapy, which a model must allow for (as censoring or as a
protected fraction); the papers give only cohort-wide counts, not counts by age
(``TRAUER_PREVENTIVE_THERAPY``, ``SLOOT_PREVENTIVE_THERAPY``). Reichler's cohort took none.
Censoring otherwise: Trauer, at 31 Dec 2013 only (individual dates are not published);
Sloot, at 6 Oct 2012 or on being named a contact again (the life table's at-risk counts
include it); Reichler, as registry matching ended after 4 to 8 years (its contacts-observed
counts include it).

The CSVs are written by ``tools/extract_latency_cohorts.py`` (``pixi run extract-latency``) from
the PDFs listed in ``SOURCES``; the PDFs are kept out of the repository (``data/sources/`` is
gitignored). Each file is stamped with the UTC time of extraction, and the newest is read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
SOURCES_DIR = DATA_DIR / "sources"


@dataclass(frozen=True)
class Source:
    """A published paper the data are extracted from: ``page`` (0-based) is the page read, and
    ``fingerprint`` pins its content (``page_fingerprint`` in ``tools/extract_latency_cohorts.py``:
    a hash of its text and vector paths, unaffected by re-saving or re-downloading the PDF)."""

    citation: str
    doi: str
    pdf: str
    page: int
    fingerprint: str
    extracted: str


SOURCES: dict[str, Source] = {
    "trauer2016": Source(
        "Trauer JM, Moyo N, Tay EL, et al. Risk of active tuberculosis in the five years following "
        "infection . . . 15%? Chest 2016;149(2):516-525",
        "10.1016/j.chest.2015.11.017",
        "PIIS0012369215002494.pdf",
        6,
        "e508c3da308292a9229f0d406e4c78f0300c160a944f24515afc58f8f88a679a",
        "Figure 2 (page 7), lower-left panel 'By age group, raw data'",
    ),
    "sloot2014": Source(
        "Sloot R, Schim van der Loeff MF, Kouw PM, Borgdorff MW. Risk of tuberculosis after recent "
        "exposure. A 10-year follow-up study of contacts in Amsterdam. Am J Respir Crit Care Med "
        "2014;190(9):1044-1052",
        "10.1164/rccm.201406-1159OC",
        "ajrccm_190_9_1044.pdf",
        7,
        "8aa3a96136d774cdecf384f7a54b265405ce5f237493fc93943243a72a720824",
        "Figure 3 (page 8): life table under the figure, and the < 5 and 5-14 curves",
    ),
    "reichler2018": Source(
        "Reichler MR, Khan A, Sterling TR, et al. Risk and timing of tuberculosis among close "
        "contacts of persons with infectious tuberculosis. J Infect Dis 2018;218(6):1000-1008 "
        "(PMC author manuscript NIHMS1016587)",
        "10.1093/infdis/jiy265",
        "nihms-1016587.pdf",
        15,
        "b8b3308a639467600b90cb688aa64c068be60bfcd1da1b6b7820364446f7f432",
        "Table 3 (page 16 of the author manuscript)",
    ),
}

AGE_GROUPS = ("0-4", "5-14", "15+")
"""Age groups (years at infection or exposure) used by Trauer and Sloot."""

# --- Published numbers the extracted data must reproduce (checked in tests) ------------------

TRAUER_CONTACTS = {"0-4": 81, "5-14": 136, "15+": 396}
"""Infected contacts by age (Trauer Table 2)."""
TRAUER_CASES = {"0-4": 29, "5-14": 27, "15+": 11}
"""Contacts developing TB by age (Trauer, Results: '29 of 81 ... 27 of 136 ... 11 of 396')."""
TRAUER_RAW_KM = {"0-4": (144, 36.2), "5-14": (906, 20.7), "15+": (1650, 3.4)}
"""Raw Kaplan-Meier cumulative risk (%) at the last time shown, by age: (day, %) (Trauer Table 1)."""
TRAUER_FOLLOW_UP_DAYS = 3287
"""Length of the enrolment window (1 Jan 2005 to 31 Dec 2013), after which follow-up was censored."""

TRAUER_PREVENTIVE_THERAPY = {
    "isoniazid_resistant_index": 44,
    "not_completed": 121,
    "developed_tb": 67,
    "completed": 65,
    "started_completion_uncertain": 134,
    "status_unknown": 182,
}
"""Preventive-therapy status of Trauer's 613 contacts, all ages (Methods, Censorship Imputation,
and Figure 1). The first three groups were treated as unprotected. Trauer's imputation took
efficacy as 87.5% and completion as 85%, with protection starting at the treatment date where
known (83%) and otherwise at an average of 100 days after infection."""

SLOOT_PREVENTIVE_THERAPY = {
    "coprevalent": 57,
    "ltbi_no_therapy": 372,
    "ltbi_started_therapy": 309,
    "incident_no_therapy": 10,
    "incident_started_therapy": 4,
}
"""Sloot's 739 infected contacts, all ages (Results and Figure 1A). Coprevalent cases were
diagnosed within 180 days of the index case's diagnosis; 681 had latent infection and were at
risk after 180 days; one more was censored within 180 days (named in a later contact
investigation). Incident cases are diagnoses after 180 days."""

REICHLER_CONTACTS = 499
"""Untreated contacts with TST >= 5 mm (Reichler Table 3)."""


# --- Loaders -----------------------------------------------------------------------------------


def newest(prefix: str, data_dir: Path = DATA_DIR) -> Path:
    """The newest ``data/<prefix>_<stamp>.csv``."""
    paths = sorted(Path(data_dir).glob(f"{prefix}_*.csv"))
    if not paths:
        raise FileNotFoundError(f"no data/{prefix}_*.csv: run `pixi run extract-latency`")
    return paths[-1]


def trauer_steps(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Trauer's raw Kaplan-Meier steps by age: one row per step of the curve.

    Columns: ``age_group``; ``day`` (days from exposure); ``cum_pct`` (cumulative risk after the
    step as drawn, %); ``step_pct`` (height of the step as drawn); ``events`` (whole cases assigned
    to the step); ``fit`` (drawn height / height expected for ``events``: near 1 if the drawing is
    faithful). Times are good to a few days; heights are only approximate (the figure is a
    publisher's redraw), so ``events`` is the height rounded to whole cases, constrained to the
    published totals (``TRAUER_CASES``). Censoring times are not in the figure.
    """
    return pd.read_csv(newest("trauer2016_steps", data_dir))


def sloot_life_table(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Sloot's life table by age: people at risk at the start of each interval and cases in it.

    Columns: ``age_group``, ``start_year``, ``end_year`` (years from the index case's diagnosis),
    ``at_risk``, ``cases``.
    """
    return pd.read_csv(newest("sloot2014_lifetable", data_dir))


def sloot_steps(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Sloot's Kaplan-Meier steps for ages < 5 and 5-14 (exact: the curves are the original plot).

    Columns as ``trauer_steps``, with ``day`` from the index case's diagnosis and ``cum_risk`` a
    proportion. ``events`` sum, within each life-table interval, to that interval's cases.
    """
    return pd.read_csv(newest("sloot2014_steps", data_dir))


def reichler_life_table(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Reichler's Table 3: untreated TST-positive contacts, cases by month then year.

    Columns: ``interval`` (as printed); ``start_month``, ``end_month`` (inclusive; months from the
    start of the index case's treatment, where month 0 is day 0 and month k is days 30k - 29 to 30k;
    the "<0" row, cases diagnosed before the index case's treatment, has both set to -1);
    ``cases``; ``observed`` (contacts observed in the interval, i.e. still at risk and followed:
    in the first year each month's is the last month's less its cases); ``cum_risk_pct`` (the
    paper's cumulative risk, %, which is 1 - prod(1 - cases / observed) except in months 3-6, where
    the paper's figures are 0.6 too low).
    """
    return pd.read_csv(newest("reichler2018_lifetable", data_dir))
