"""Every model parameter, defined once: what it represents, its units, and its fixed value.

Model time is in years, so every rate is per year. Each entry of ``PARAMETERS`` gives:

- ``symbol``: the symbol used in the docs (Markdown maths), where there is one;
- ``meaning``: what the parameter represents;
- ``units``;
- ``value``: the fixed value, or ``None`` if the parameter is estimated;
- ``source``: where the value comes from, or how it is estimated.

``FIXED_PARAMS`` (name -> value of every fixed parameter) is what the models are run with;
estimated parameters are added to it per draw.

The cohort stage's hyperparameters are described where their priors are defined
(``tb_acf.cohort_stage.fit``); the progression stage's sampled parameters and contact detection in
``tb_acf.progression_stage.model``.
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
    # --- Infection and progression (the progression stage) ----------------------------------------------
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
        "extent_drift_closed_sd, moved by the cohort effect of the C cohorts only); it sets how much more "
        "slowly C cohorts die than O ones. Fixed in the progression stage; value: placeholder until the cohort stage is refitted with the extrapulmonary row: the posterior mean of the fit without it (results/cohort_stage/nuts_200x200), re-expressed on the pulmonary focus axis (which was 0.8 of the earlier axis, 0.2 <= y <= 1) "
        "(the earlier drift at y = 0.2, -1.8 * 0.8 + 0.71 * 0.2)",
    ),
    "extent_drift_open": ParameterInfo(
        r"$v_O$", "drift towards greater extent at the O end of the pulmonary focus axis (y = 1)",
        "per year", None,
        "estimated: in the cohort stage it varies between cohorts (mean extent_drift_open_mean, SD "
        "extent_drift_open_sd, moved by the cohort effect of the O cohorts only); the progression stage fixes it at its posterior mean (tb_acf.progression_stage.model)",
    ),
    "extent_diffusion_closed": ParameterInfo(
        r"$D_C$", "waxing and waning of extent (diffusion along the extent axis, which has length 1) at the middle of "
        "the C half of the pulmonary focus axis (y = 0.25); diffusion in a pulmonary row interpolates linearly on the log "
        "scale between this and extent_diffusion_open",
        "per year", 0.038,
        "estimated in the cohort stage (tb_acf.cohort_stage.fit). Fixed in the progression stage; value: placeholder until the cohort stage is refitted with the extrapulmonary row: the posterior mean of the fit without it (results/cohort_stage/nuts_200x200), re-expressed on the pulmonary focus axis (which was 0.8 of the earlier axis, 0.2 <= y <= 1) (unchanged, extent is not rescaled); that fit had one extent "
        "diffusion for every pulmonary row",
    ),
    "extent_diffusion_open": ParameterInfo(
        r"$D_O$", "waxing and waning of extent (diffusion along the extent axis, which has length 1) at the middle of "
        "the O half of the pulmonary focus axis (y = 0.75)",
        "per year", 0.038,
        "estimated in the cohort stage. Fixed in the progression stage; value: as extent_diffusion_closed",
    ),
    "focus_diffusion": ParameterInfo(
        r"$D_y$", "leakage between focus rows (diffusion along the pulmonary focus axis, which has length 1)",
        "per year", 0.016,
        f"estimated in the cohort stage. Fixed in the progression stage; value: placeholder until the cohort stage is refitted with the extrapulmonary row: the posterior mean of the fit without it (results/cohort_stage/nuts_200x200), re-expressed on the pulmonary focus axis (which was 0.8 of the earlier axis, 0.2 <= y <= 1) (0.010 / 0.8^2)",
    ),
    "focus_drift": ParameterInfo(
        r"$v_F$", "drift towards the airways at maximal extent between pulmonary rows (focus drift in a column is v_F * x)",
        "per year", 0.038,
        "estimated in the cohort stage, which bounds it only from above. Fixed in the progression stage; value: "
        f"placeholder until the cohort stage is refitted with the extrapulmonary row: the posterior mean of the fit without it (results/cohort_stage/nuts_200x200), re-expressed on the pulmonary focus axis (which was 0.8 of the earlier axis, 0.2 <= y <= 1) (0.03 / 0.8)",
    ),
    "extent_drift_extrapulmonary": ParameterInfo(
        r"$v_E$", "drift towards greater extent (severity) in the extrapulmonary row",
        "per year", -0.38,
        "placeholder, set with extent_diffusion_extrapulmonary and extrapulmonary_to_pulmonary (the three solved together at the cohort stage's posterior medians, typical cohort, 6 x 6 grid; docs/active-tb-landscape.md section 3.1) so that an extrapulmonary entrant has a 20% chance of TB death (as for untreated smear-negative pulmonary TB, Tiemersma et al. 2011; no cohort data exist for untreated extrapulmonary TB, Ragonnet et al. 2021), a 10% chance of becoming pulmonary, and extrapulmonary disease is 20% of prevalence, its share of entry (so it lasts about as long as pulmonary disease from entry, 0.63 years against 0.60). No cohort is extrapulmonary, so the cohort stage cannot estimate them; to be revisited in the progression stage",
    ),
    "extent_diffusion_extrapulmonary": ParameterInfo(
        r"$D_E$", "waxing and waning of extent (severity) in the extrapulmonary row",
        "per year", 0.30,
        "placeholder, set with extent_drift_extrapulmonary (see there); about four times the pulmonary extent diffusion of the fit without the split: "
        "extrapulmonary courses vary more, from quickly fatal (meningitis) to self-limiting (most pleural and lymph "
        "node disease)",
    ),
    "extrapulmonary_to_pulmonary": ParameterInfo(
        r"$k_E$", "rate at which extrapulmonary disease becomes pulmonary (into the first pulmonary row, at the "
        "same extent)",
        "per year", 0.16,
        "placeholder, set with extent_drift_extrapulmonary (see there). Pulmonary TB that follows resolved "
        "pleurisy (Roper and Waring 1955: 92 of 141 untreated within about 5 years) is relapse after recovery, "
        "not this rate",
    ),
    "extrapulmonary_share": ParameterInfo(
        "", "share of new active TB that starts extrapulmonary (the rest starts in the first pulmonary row, at "
        "the C end of the focus axis)",
        "proportion", 0.2,
        "the share in the earlier landscape (extrapulmonary disease was the band y < 0.2, with even entry over "
        "focus); extrapulmonary TB is about 15-20% of notified TB in most settings",
    ),
    "diagnosis_rate": ParameterInfo(
        "$r$", "rate of diagnosis at full extent before the cohorts were diagnosed (hazard r * x on the landscape); "
        "it depletes the undiagnosed population, so it shapes only where the historical cohorts start "
        "(tb_acf.active_course.diagnosed_distribution), and is not a flow of any model",
        "per year", 0.0,
        "0 (no depletion: patients are diagnosed in proportion to time spent in a cell times its extent) in the "
        "main analysis; estimated in the other main analysis (Uniform(0, 2), tb_acf.cohort_stage.fit; "
        "docs/cohort-stage.md)",
    ),
    # --- Background mortality ----------------------------------------------------------------
    "background_mortality_rate": ParameterInfo(
        "", "death rate from causes other than TB (1 / life expectancy of 70 years), where a model needs one "
        "fixed value; the historical cohorts each have their own (tb_acf.cohort_stage.background_mortality)",
        "per year", 1.0 / 70.0, NOT_YET_DOCUMENTED,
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
