"""Every model parameter, defined once: what it represents, its units, and its fixed value.

Model time is in years, so every rate is per year. Each entry of ``PARAMETERS`` gives:

- ``symbol``: the symbol used in the docs (Markdown maths), where there is one;
- ``meaning``: what the parameter represents;
- ``units``;
- ``value``: the fixed value, or ``None`` if the parameter is estimated;
- ``source``: where the value comes from, or how it is estimated.

``FIXED_PARAMS`` (name -> value of every fixed parameter) is what the models are run with;
estimated parameters are added to it per draw.

The cohort stage's hyperparameters and the simulation stage's per-setting sites are described where
their priors are defined (``tb_acf.cohort_stage.fit`` and ``tb_acf.sim_stage.joint``).
The historical cohorts' background death rates are fixed per cohort, from data
(``tb_acf.cohort_stage.background_mortality``).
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
    # --- Transmission (the simulation stage) -------------------------------------------------------------
    "contact_rate": ParameterInfo(
        r"$\beta$",
        "effective contacts per year made by one person with maximal infectiousness (an active-TB "
        "cell's infectiousness is x * y, its extent times its focus coordinate, so at most about 1); "
        "frequency-dependent, homogeneous mixing",
        "per year", None, "estimated in the simulation stage, one value per setting",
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
    # --- Infection and latency (the simulation stage) ----------------------------------------------------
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
        "column, split over the focus rows by extrapulmonary_share)", "per year", 0.1, NOT_YET_DOCUMENTED,
    ),
    # --- Active-TB landscape (both stages; docs/active-tb-landscape.md) -------------------------
    "extent_drift_closed": ParameterInfo(
        r"$v_C$", "drift towards greater extent at the C end of the pulmonary focus axis (y = 0), "
        "furthest from the airways; drift in a pulmonary row interpolates linearly between this and "
        "extent_drift_open",
        "per year", -1.30,
        "estimated in the cohort stage, where it varies between cohorts (mean extent_drift_closed_mean, SD "
        "extent_drift_closed_sd, moved by the same cohort effect as extent_drift_open); it sets how much more "
        "slowly C cohorts die than O ones. Fixed in the simulation stage; value: placeholder until the cohort stage is refitted with the extrapulmonary row: the posterior mean of the fit without it (results/cohort_stage/nuts_200x200), re-expressed on the pulmonary focus axis (which was 0.8 of the earlier axis, 0.2 <= y <= 1) "
        "(the earlier drift at y = 0.2, -1.8 * 0.8 + 0.71 * 0.2)",
    ),
    "extent_drift_open": ParameterInfo(
        r"$v_O$", "drift towards greater extent at the O end of the pulmonary focus axis (y = 1)",
        "per year", None,
        "estimated: in the cohort stage it varies between cohorts (mean extent_drift_open_mean, SD "
        "extent_drift_open_sd); in the simulation stage each setting has its own value",
    ),
    "extent_diffusion": ParameterInfo(
        r"$D_x$", "waxing and waning of extent (diffusion along the extent axis, which has length 1)",
        "per year", 0.038,
        "estimated in the cohort stage (lognormal prior, median 0.05: below about 0.01 the 6 x 6 grid's numerical "
        f"diffusion swamps it). Fixed in the simulation stage; value: placeholder until the cohort stage is refitted with the extrapulmonary row: the posterior mean of the fit without it (results/cohort_stage/nuts_200x200), re-expressed on the pulmonary focus axis (which was 0.8 of the earlier axis, 0.2 <= y <= 1) (unchanged, extent is not rescaled)",
    ),
    "focus_diffusion": ParameterInfo(
        r"$D_y$", "leakage between focus rows (diffusion along the pulmonary focus axis, which has length 1, and "
        "between the extrapulmonary row and the first pulmonary row)",
        "per year", 0.016,
        f"estimated in the cohort stage. Fixed in the simulation stage; value: placeholder until the cohort stage is refitted with the extrapulmonary row: the posterior mean of the fit without it (results/cohort_stage/nuts_200x200), re-expressed on the pulmonary focus axis (which was 0.8 of the earlier axis, 0.2 <= y <= 1) (0.010 / 0.8^2)",
    ),
    "focus_drift": ParameterInfo(
        r"$v_F$", "drift towards the airways at maximal extent between pulmonary rows (focus drift in a column is v_F * x)",
        "per year", 0.038,
        "estimated in the cohort stage, which bounds it only from above. Fixed in the simulation stage; value: "
        f"placeholder until the cohort stage is refitted with the extrapulmonary row: the posterior mean of the fit without it (results/cohort_stage/nuts_200x200), re-expressed on the pulmonary focus axis (which was 0.8 of the earlier axis, 0.2 <= y <= 1) (0.03 / 0.8)",
    ),
    "extent_drift_extrapulmonary": ParameterInfo(
        r"$v_E$", "drift towards greater extent (severity) in the extrapulmonary row",
        "per year", -0.12,
        "chosen so that extrapulmonary disease is about 17% of passive detections in demo setting B (6 x 6 grid, "
        "with the placeholder detection parameters; 12% at -0.2, 19% at -0.1), as in most settings' notifications. "
        "No cohort is extrapulmonary, so the cohort stage cannot estimate it; to be refined with programme data "
        "in the simulation stage",
    ),
    "extrapulmonary_share": ParameterInfo(
        "", "share of new active TB that starts extrapulmonary (the rest is spread evenly over the pulmonary rows)",
        "proportion", 0.2,
        "the share in the earlier landscape (extrapulmonary disease was the band y < 0.2, with even entry over "
        "focus); extrapulmonary TB is about 15-20% of notified TB in most settings",
    ),
    # --- Passive case detection and treatment (the simulation stage; docs/case-detection.md) -----------
    "detect_rate_current": ParameterInfo(
        r"$r$", "effective passive detection rate of the most severe disease (far-advanced, and at the "
        "O end once detect_focus_floor < 1) from 2014: presentation and diagnosis together. Earlier "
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
        "", "death rate from causes other than TB (1 / life expectancy of 70 years); in the simulation stage "
        "births replace all deaths. With age groups it is the same in every band", "per year", 1.0 / 70.0, NOT_YET_DOCUMENTED,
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
