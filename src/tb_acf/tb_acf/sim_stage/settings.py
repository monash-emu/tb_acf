"""What a setting is: its own model build, time window, targets and observations.

Each setting is one population with its own transmission (``contact_rate``) and its own
natural history (``extent_drift_open``). Like real settings, they differ in time window and
in which data they have, so each gets its own model build and its own ``BayesianModel``:
there is no batching across settings. Targets are survey-style quantities, all fitted on
the log scale (relative survey error).

Every setting starts free of TB at time 0 and is run to the end of its window; TB emerges
through the seeding pulse (``tb_acf.sim_stage.model.seeding_rate``), whose timing is one of the
setting's own fixed parameters (``SettingDesign.params``), so the run covers the epidemic's
history, not only the observations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from summer4 import Property, Target, TargetSet
from summer4.epi import BayesianModel, LogNormal, NormalLikelihood, NormalPrior

from tb_acf._jax_helpers import model_solver
from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.model import PopulationModel, build_population_model


# summer4's default solver (adaptive Tsit5, rtol 1e-6, atol 1e-9) with its steps capped at one year
# (tb_acf._jax_helpers.model_solver), so that it cannot step over the seeding pulse while the
# population is still free of TB; dt is the first step and the save spacing. Its steps are set by
# stability, not accuracy (about 780 per 100 years on the 6 x 6 grid at any tolerance from 1e-4 to
# 1e-6), so looser tolerances buy nothing.
SOLVER = dict(t0=0.0, dt=0.2, solver=model_solver())


# Prior for each setting's contact rate: wide on the log scale, median 180, 95% about 55-590.
# The demo settings' contact rates are 170-200 with the natural history from Stage 1
# (tb_acf.sim_stage.demo). (The median was 60 under the earlier placeholder natural history; an
# earlier Uniform(5, 80) truncated the posterior when extent_drift_open is low.)
CONTACT_PRIOR = dict(loc=float(np.log(180.0)), scale=0.6)


@dataclass(frozen=True)
class TargetSpec:
    """One kind of calibration target in a setting.

    Attributes:
        output: the population model's output (an ``OutputSet`` name, for example
            ``"prevalence_per_100k"``). The target is fitted to ``log_<output>``.
        times: observation times (model years).
        log_sd: SD of one observation on the log scale, so roughly its relative error
            (0.15 is about 15%). The likelihood is Normal on the log scale.
    """

    output: str
    times: tuple[float, ...]
    log_sd: float


@dataclass(frozen=True)
class SettingDesign:
    """A synthetic setting: its true parameters, time window and targets.

    Real settings will replace ``truth`` and ``seed`` with observed data.

    Attributes:
        name: short label, used in site names (``contact_rate_<name>``).
        truth: the true ``contact_rate`` and ``extent_drift_open``, from which the synthetic
            observations are simulated.
        t1: end of the setting's time window (model years). Every setting starts at 0,
            free of TB.
        targets: what is observed, and when.
        seed: random seed of the observation noise.
        note: a description of the setting's data, for tables.
        start_year: calendar year at model time 0, which places the seeding pulse and the
            passive detection scale-up (``build_population_model``); None for the model's
            default.
        params: fixed parameter values of this setting alone, replacing those in
            ``FIXED_PARAMS`` in its runs and its ``BayesianModel`` (for example
            ``seed_peak_time``, when TB emerged there).
    """

    name: str
    truth: dict
    t1: float
    targets: tuple[TargetSpec, ...]
    seed: int
    note: str = ""
    start_year: float | None = None
    params: dict = field(default_factory=dict)


@dataclass
class Setting:
    """A setting ready to fit: its own model build, observations and targets.

    Attributes:
        design: what the setting is (``SettingDesign``).
        population_model: this setting's own build of the population model.
        observations: one row per observation (``output``, ``time``, ``true``, ``observed``,
            ``log_sd``).
        targets: the summer4 targets (log observations, Normal likelihood on the log scale).
        run_kwargs: solver arguments for this setting's run (``t0``, ``t1``, ``dt``, ``solver``).
    """

    design: SettingDesign
    population_model: PopulationModel
    observations: pd.DataFrame
    targets: TargetSet
    run_kwargs: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.design.name


def simulate(population_model: PopulationModel, params: dict, run_kwargs: dict, check: bool = True):
    """Run one setting at ``params`` (merged into FIXED_PARAMS) and evaluate its outputs.

    ``params`` should include the setting's own fixed values (``SettingDesign.params``, such as its
    ``seed_peak_time``): ``{**design.params, **free_params}``.

    ``check=False`` skips the host-side solver check, so it can be traced (jit, vmap).
    """
    p = {**FIXED_PARAMS, **params}
    run = population_model.compiled.run(p, save=population_model.outputs.plan(), **run_kwargs)
    if check and not bool(run.solver.ok):
        raise RuntimeError(f"solve failed at {params}")
    return population_model.outputs.evaluate(run, p)


def build_setting(design: SettingDesign, focus: Property, extent: Property, age_breakpoints=None, demography=None) -> Setting:
    """Its own model build, its synthetic observations (log-normal noise), its targets.

    ``age_breakpoints`` adds age groups to the population model, and ``demography`` (a
    ``tb_acf.sim_stage.demography.Demography`` on the same bands) its data-driven death rates
    (``build_population_model``).
    """
    start_year = design.start_year if demography is None else None
    population_model = build_population_model(
        focus, extent, age_breakpoints=age_breakpoints, demography=demography, start_year=start_year
    )
    run_kwargs = {**SOLVER, "t1": design.t1}
    res = simulate(population_model, {**design.params, **design.truth}, run_kwargs)
    rng = np.random.default_rng(design.seed)
    rows, targets = [], []
    for spec in design.targets:
        times = np.asarray(spec.times, float)
        true = np.asarray(res[spec.output].at_times(times).values).ravel()
        obs = true * np.exp(rng.normal(0.0, spec.log_sd, size=true.shape))
        rows += [dict(setting=design.name, output=spec.output, time=t, true=v, observed=o, log_sd=spec.log_sd)
                 for t, v, o in zip(times, true, obs)]
        targets.append(Target(f"log_{spec.output}", times=times, values=np.log(obs),
                              likelihood=NormalLikelihood(spec.log_sd, "sum")))
    return Setting(design, population_model, pd.DataFrame(rows), TargetSet(tuple(targets)), run_kwargs)


def setting_model(setting: Setting, extent_drift_open_prior: NormalPrior, outputs=None, solver=None) -> BayesianModel:
    """The setting's own summer4 ``BayesianModel``: contact_rate and extent_drift_open free.

    Its ``log_likelihood`` is what the joint model adds up across settings. Priors:
    ``contact_rate`` log-Normal (``CONTACT_PRIOR``); ``extent_drift_open`` as given, for a
    single-setting fit (the joint model replaces it with the hierarchical link). Fixed values are
    ``FIXED_PARAMS`` with the setting's own (``SettingDesign.params``). The fixed values
    of the two free parameters only set the model's defaults, never a fit.

    ``outputs`` restricts the targets to those outputs (default: all of the setting's).
    ``solver`` replaces the default solver, e.g. :func:`hessian_solver` for an exact Hessian.
    """
    targets = setting.targets
    if outputs is not None:
        targets = TargetSet(tuple(t for t in targets.targets if t.key.removeprefix("log_") in outputs))
    priors = [LogNormal("contact_rate", **CONTACT_PRIOR), extent_drift_open_prior]
    fixed = {**FIXED_PARAMS, **setting.design.params, "contact_rate": 180.0, "extent_drift_open": 0.71}
    run_kwargs = setting.run_kwargs if solver is None else {**setting.run_kwargs, "solver": solver}
    return BayesianModel(setting.population_model.compiled, fixed, priors, targets, outputs=setting.population_model.outputs, run_kwargs=run_kwargs)
