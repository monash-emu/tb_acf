"""Movement between C and O: untreated people whose bacteriology was repeated.

Conversion (C to O) informs how long C disease lasts, which the deaths alone barely identify; reversion (O to C
or healed) informs whether people move back (docs/landscape-stage.md section 6). The likelihoods are
``CohortLikelihood.conversion_loglik`` and ``CohortLikelihood.reversion_loglik``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tb_landscape.landscape_stage.model import OPEN_FOCUS_MIN


@dataclass(frozen=True)
class ConversionStudy:
    """A cohort with active disease on X-ray and negative bacteriology, untreated, retested on a schedule.

    Attributes:
        name, source: the study, and where its numbers were read.
        size: people followed from baseline (the denominator at every time).
        years: whole years since baseline at which conversions are reported, increasing.
        cumulative_positive: people who had turned positive by each of ``years``.
        positive_focus_min: the focus ``y`` at and above which someone tests positive. Everyone starts
            below it, and converts on first reaching it. Must be a row boundary of the grid.
    """

    name: str
    source: str
    size: int
    years: tuple[int, ...]
    cumulative_positive: tuple[int, ...]
    positive_focus_min: float = OPEN_FOCUS_MIN

    @property
    def outcome_counts(self) -> np.ndarray:
        """People first positive in each interval between reports, then those never positive."""
        return np.diff([0, *self.cumulative_positive, self.size])


# The untreated arm of a trial in Madanapalle, south India (1960-61): people aged 15 or over found by an
# X-ray survey, with probable active TB on X-ray according to two readers, and smear- and culture-negative
# (sputum and laryngeal swab). Retested every 3 months for 3 years. Positive is by smear OR culture, so
# taking it as O (smear-positive-like) overstates conversion to O. Read from the review, not yet the
# original paper (TASKS C10): deaths, losses and smear results are not known.
FRIMODT_MOLLER = ConversionStudy(
    name="Frimodt-Moller 1965",
    source="Sossen et al., Lancet Respir Med 2023, supplementary appendix, study 10 "
           "(Frimodt-Moller, Parthasarathy and Thomas 1965)",
    size=86, years=(1, 2, 3), cumulative_positive=(11, 18, 25),
)


@dataclass(frozen=True)
class ReversionStudy:
    """People with positive bacteriology found by a survey, untreated, whose state is known at one later time.

    Attributes:
        name, source: the study, and where its numbers were read.
        years: time from baseline to the second examination (years).
        dead, positive, negative: people in each state then; together, everyone followed.
        positive_focus_min: the focus ``y`` at and above which someone tests positive. Everyone starts there;
            people below it, or healed, are negative. Must be a row boundary of the grid.
    """

    name: str
    source: str
    years: float
    dead: int
    positive: int
    negative: int
    positive_focus_min: float = OPEN_FOCUS_MIN

    @property
    def outcome_counts(self) -> np.ndarray:
        """People dead, positive and negative at ``years``."""
        return np.array([self.dead, self.positive, self.negative])


# The National Tuberculosis Institute's survey of 119 villages in Bangalore district, first round 1961-62: the smear-positive
# people who also had suggestive shadows on X-ray, at the second round. There was no organised treatment. The summary gives
# 34% dead, 35% sputum positive and 31% culture negative of 62, and only these counts round to those. Culture
# negative is stricter than smear negative, so "negative" understates the people who left O. Not included: scanty
# smears (1 to 3 bacilli) and smear positives with normal X-rays, few of which were confirmed.
RAJ_NARAIN = ReversionStudy(
    name="Raj Narain 1966",
    source="Raj Narain, Ramanatha Rao, Chandrasekhar and Pyare Lal, Fate of cases diagnosed in a survey, Proc Natl TB & Chest "
           "Dis Workers' Conf, Calcutta, 1966, 72-78; read from Summaries of NTI Studies, no. 011 (nti.gov.in)",
    years=1.5, dead=21, positive=22, negative=19,
)
