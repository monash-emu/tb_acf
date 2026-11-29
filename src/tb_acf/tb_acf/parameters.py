"""Every model parameter, defined once: what it represents, its units, and its fixed value.

Model time is in years, so every rate is per year. Each entry of ``PARAMETERS`` gives:

- ``symbol``: the symbol used in the docs (Markdown maths), where there is one;
- ``meaning``: what the parameter represents;
- ``units``;
- ``value``: the fixed value, or ``None`` if the parameter is estimated;
- ``source``: where the value comes from, or how it is estimated.

``FIXED_PARAMS`` (name -> value of every fixed parameter) is what the models are run with;
estimated parameters are added to it per draw.

The cohort stage's hyperparameters and the sim stage's per-setting sites are described where
their priors are defined (``tb_acf.cohort_stage.fit`` and ``tb_acf.sim_stage.joint``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParameterInfo:
    symbol: str
    meaning: str
    units: str
    value: float | None
    source: str


NOT_YET_DOCUMENTED = "placeholder value; source not yet documented"

PARAMETERS: dict[str, ParameterInfo] = {
    # --- Transmission (sim stage) -------------------------------------------------------------
    "contact_rate": ParameterInfo(
        r"$\beta$",
        "effective contacts per year made by one person with maximal infectiousness (an active-TB "
        "cell's infectiousness is x * y, its extent times its focus coordinate, so at most about 1); "
        "frequency-dependent, homogeneous mixing",
        "per year", None, "estimated in the sim stage, one value per setting",
    ),
    "within_age_mixing": ParameterInfo(
        r"$d$", "per-pair contact rate between two people in the same age group, relative to two people "
        "in different age groups (the diagonal of the per-pair contact matrix S, whose off-diagonal "
        "entries are 1; tb_acf.sim_stage.mixing); 1 is homogeneous mixing, above 1 assortative. Used "
        "only with age groups",
        "ratio", 1.0, "homogeneous for now; to be estimated with a uniform prior on [1, 2]",
    ),
    "rel_susceptibility_contained": ParameterInfo(
        "", "susceptibility to reinfection of people with contained infection, relative to Mtb-naive people",
        "ratio", 0.55, NOT_YET_DOCUMENTED,
    ),
    "rel_susceptibility_cleared": ParameterInfo(
        "", "susceptibility to reinfection of people who have cleared infection, relative to Mtb-naive people",
        "ratio", 0.8, NOT_YET_DOCUMENTED,
    ),
    "rel_susceptibility_recovered": ParameterInfo(
        "", "susceptibility to reinfection of people who have recovered from active TB, relative to "
        "Mtb-naive people (until the restructure this reused rel_susceptibility_cleared; same value)",
        "ratio", 0.8, NOT_YET_DOCUMENTED,
    ),
    # --- Infection and latency (sim stage) ----------------------------------------------------
    "containment_rate": ParameterInfo(
        "", "rate at which incipient (recent) infection becomes contained", "per year", 2.0, NOT_YET_DOCUMENTED,
    ),
    "containment_breakdown_rate": ParameterInfo(
        "", "rate at which contained infection breaks down to incipient infection again", "per year", 0.05,
        NOT_YET_DOCUMENTED,
    ),
    "clearance_rate": ParameterInfo(
        "", "rate at which contained infection is cleared", "per year", 0.088, NOT_YET_DOCUMENTED,
    ),
    "progression_rate": ParameterInfo(
        "", "rate at which incipient infection progresses to active TB (entering the minimal-extent "
        "column, spread evenly over the focus rows)", "per year", 0.1, NOT_YET_DOCUMENTED,
    ),
    # --- Active-TB landscape (both stages; docs/active-tb-landscape.md) -------------------------
    "extent_drift_extrapul": ParameterInfo(
        r"$v_\text{low}$", "drift towards greater extent at the extrapulmonary end of the focus axis (y = 0)",
        "per year", -1.8,
        "cohort-stage posterior mean (results/cohort_stage/nuts_200x200: tools/run_cohort_stage.py, 4 chains of 200 draws, notebooks/03-CohortStage.ipynb); fixed at that value in the sim stage until it takes the cohort-stage posterior as its prior. In the cohort stage it varies between cohorts (mean extrapul_drift_mean, SD "
        "extrapul_drift_between_sd, moved by the same cohort effect as extent_drift_airway); it sets how much more "
        "slowly smear-negative cohorts die than smear-positive ones",
    ),
    "extent_drift_airway": ParameterInfo(
        r"$v_\text{high}$", "drift towards greater extent at the airway end of the focus axis (y = 1); "
        "drift in a row interpolates linearly between the two ends",
        "per year", None,
        "estimated: in the cohort stage it varies between cohorts (mean airway_drift_mean, SD "
        "airway_drift_between_sd); in the sim stage each setting has its own value",
    ),
    "extent_diffusion": ParameterInfo(
        r"$D_x$", "waxing and waning of extent (diffusion along the extent axis, which has length 1)",
        "per year", 0.038,
        "cohort-stage posterior mean (results/cohort_stage/nuts_200x200: tools/run_cohort_stage.py, 4 chains of 200 draws, notebooks/03-CohortStage.ipynb); fixed at that value in the sim stage until it takes the cohort-stage posterior as its prior. Lognormal prior (median 0.05): below about 0.01 the 6 x 6 grid's numerical diffusion swamps it",
    ),
    "focus_diffusion": ParameterInfo(
        r"$D_y$", "leakage between focus rows (diffusion along the focus axis, which has length 1)",
        "per year", 0.010, "cohort-stage posterior mean (results/cohort_stage/nuts_200x200: tools/run_cohort_stage.py, 4 chains of 200 draws, notebooks/03-CohortStage.ipynb); fixed at that value in the sim stage until it takes the cohort-stage posterior as its prior",
    ),
    "airway_pull": ParameterInfo(
        r"$c$", "drift towards the airways at maximal extent (focus drift in a column is c * x)",
        "per year", 0.03,
        "cohort-stage posterior mean (results/cohort_stage/nuts_200x200: tools/run_cohort_stage.py, 4 chains of 200 draws, notebooks/03-CohortStage.ipynb); fixed at that value in the sim stage until it takes the cohort-stage posterior as its prior. The cohorts give it only an upper bound (posterior 89% interval 0.001-0.10)",
    ),
    # --- Passive case detection and treatment (sim stage; docs/case-detection.md) -----------
    "detect_rate_current": ParameterInfo(
        r"$r$", "effective passive detection rate of the most severe disease (far-advanced, and at the "
        "airway end once detect_focus_floor < 1) from 2014: presentation and diagnosis together. Earlier "
        "rates scale up to it from zero in 1957 (tb_acf.sim_stage.health_system.passive_detection_rate)",
        "per year", 2.0,
        "placeholder, set with detect_extent_power by a rough manual sweep so the demo settings give "
        "plausible notifications and TB deaths (tb_macroeconomics' Vietnam value, 0.861, was the rate for "
        "all clinical TB and left TB deaths about equal to notifications here)",
    ),
    "rel_detect_2007": ParameterInfo(
        "", "passive detection rate in 2007 relative to detect_rate_current", "ratio", 0.6,
        "placeholder: tb_macroeconomics' value for Vietnam",
    ),
    "rel_detect_1986": ParameterInfo(
        "", "passive detection rate in 1986 relative to the 2007 rate", "ratio", 0.6,
        "placeholder: tb_macroeconomics' value for Vietnam",
    ),
    "detect_extent_power": ParameterInfo(
        r"$k$", "curvature of passive detection along extent, g(x) = x^k: above 1, detection stays low "
        "until disease is extensive. Expected to be above 1 in almost every setting, because presenting "
        "for care has a symptom threshold (a prior, not a constraint)",
        "none", 1.0,
        "placeholder, set with detect_rate_current by a rough manual sweep (2 detected too little before "
        "far-advanced disease); to be estimated from the subclinical share of prevalent TB",
    ),
    "detect_focus_floor": ParameterInfo(
        r"$a$", "passive detection rate of extrapulmonary disease (y = 0) relative to airway disease "
        "(y = 1) at the same extent, h(y) = a + (1 - a) y; 1 means focus has no effect",
        "ratio", 1.0, "no effect of focus for now; could be estimated from notifications by type",
    ),
    "rx_duration": ParameterInfo(
        "", "duration of a course of treatment", "years", 0.5, "standard six-month regimen",
    ),
    "treatment_success_rate": ParameterInfo(
        "", "proportion of treatment courses ending in success (cured or completed)", "proportion", 0.9,
        "placeholder: Vietnam, WHO outcomes 2018-2021 (0.90-0.91)",
    ),
    "prop_unsuccessful_death": ParameterInfo(
        "", "proportion of unsuccessful treatment outcomes that are deaths (the rest relapse)",
        "proportion", 0.4, "placeholder: Vietnam, WHO outcomes 2018-2021 (0.35-0.43)",
    ),
    # --- Demography (both stages) -------------------------------------------------------------
    "background_mortality_rate": ParameterInfo(
        "", "death rate from causes other than TB (1 / life expectancy of 70 years); in the sim stage "
        "births replace all deaths. With age groups it is the same in every band", "per year", 1.0 / 70.0, NOT_YET_DOCUMENTED,
    ),
    "cohort_background_mortality_rate": ParameterInfo(
        "", "death rate from causes other than TB in the historical cohorts (cohort stage only), the same "
        "for every cohort", "per year", 0.0085,
        "Ragonnet et al. (CID 2021) supplement, section 3: all-cause mortality of about 0.01 per year for "
        "adults in the first half of the 20th century (England and Wales life tables), less population-level "
        "TB mortality of about 0.0005-0.002 per year (Sweden, Denmark, 1900-1935)",
    ),
}

FIXED_PARAMS: dict[str, float] = {name: p.value for name, p in PARAMETERS.items() if p.value is not None}
ESTIMATED_PARAMS: tuple[str, ...] = tuple(name for name, p in PARAMETERS.items() if p.value is None)


def parameter_table(values: dict[str, float] | None = None) -> str:
    """Markdown table of parameters: name, symbol, value, units and meaning.

    ``values`` picks the parameters and their values to show; by default, every fixed parameter.
    """
    values = FIXED_PARAMS if values is None else values
    lines = ["| Parameter | Symbol | Value | Units | Meaning |", "|---|---|---|---|---|"]
    for name, value in values.items():
        p = PARAMETERS[name]
        lines.append(f"| `{name}` | {p.symbol} | {value:g} | {p.units} | {p.meaning} |")
    return "\n".join(lines)
