"""What a setting is: its own model build, time window, targets and observations.

Each setting is one population with its own transmission (``contact_rate``) and its own
natural history (``extent_drift_airway``). Like real settings, they differ in time window and
in which data they have, so each gets its own model build and its own ``BayesianModel``:
there is no batching across settings. Targets are survey-style quantities, all fitted on
the log scale (relative survey error).

Two ways to start a setting (``start=``):

- ``"seed"`` (default): from 100 active cases in 10,000 people at time 0, run to the end of
  the window. The seed is above equilibrium, so prevalence decays towards it over decades,
  and most of the solve is that transient.
- ``"equilibrium"``: the setting is at its endemic equilibrium (for its own parameters) one
  year before its first observation; only the observation window is solved. The
  equilibrium comes from :func:`tb_acf.sim_stage.equilibrium.equilibrium_state`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from summer4 import Property, Target, TargetSet
from summer4.epi import BayesianModel, LogNormal, NormalLikelihood, NormalPrior

from tb_acf.parameters import FIXED_PARAMS
from tb_acf.sim_stage.equilibrium import EQUILIBRIUM_ITERATIONS, EquilibriumStartModel, _equilibrium_state_jit
from tb_acf.sim_stage.model import PopulationModel, build_population_model


# summer4's default solver (adaptive Tsit5, rtol 1e-6, atol 1e-9); dt is the first step and
# the save spacing. Its steps are set by stability, not accuracy (about 780 per 100 years
# on the 6 x 6 grid at any tolerance from 1e-4 to 1e-6), so looser tolerances buy nothing.
SOLVER = dict(t0=0.0, dt=0.2)


START_MODES = ("seed", "equilibrium")  # how a setting's run starts (module docstring)
EQUILIBRIUM_LEAD = 1.0  # equilibrium start: years at equilibrium before the first observation


# Prior for each setting's contact rate: wide on the log scale, median 60, 95% about 18-200.
# (An earlier Uniform(5, 80) truncated the posterior when extent_drift_airway is low.)
CONTACT_PRIOR = dict(loc=float(np.log(60.0)), scale=0.6)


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
        truth: the true ``contact_rate`` and ``extent_drift_airway``, from which the synthetic
            observations are simulated.
        t1: end of the setting's time window (model years). With the seed start every
            setting starts at 0 from the same seed.
        targets: what is observed, and when.
        seed: random seed of the observation noise.
        note: a description of the setting's data, for tables.
    """

    name: str
    truth: dict
    t1: float
    targets: tuple[TargetSpec, ...]
    seed: int
    note: str = ""


@dataclass
class Setting:
    """A setting ready to fit: its own model build, observations and targets.

    Attributes:
        design: what the setting is (``SettingDesign``).
        population_model: this setting's own build of the population model.
        observations: one row per observation (``output``, ``time``, ``true``, ``observed``,
            ``log_sd``).
        targets: the summer4 targets (log observations, Normal likelihood on the log scale).
        run_kwargs: solver arguments for this setting's window (``t0``, ``t1``, ``dt``).
        start: ``"seed"`` or ``"equilibrium"`` (module docstring).
    """

    design: SettingDesign
    population_model: PopulationModel
    observations: pd.DataFrame
    targets: TargetSet
    run_kwargs: dict = field(default_factory=dict)
    start: str = "seed"

    @property
    def name(self) -> str:
        return self.design.name


def window_start(design: SettingDesign) -> float:
    """Equilibrium start: the time the setting is put at equilibrium."""
    return min(t for spec in design.targets for t in spec.times) - EQUILIBRIUM_LEAD


def simulate(population_model: PopulationModel, params: dict, run_kwargs: dict, start: str = "seed", check: bool = True):
    """Run one setting at ``params`` (merged into FIXED_PARAMS) and evaluate its outputs.

    ``check=False`` skips the host-side solver check, so it can be traced (jit, vmap).
    """
    p = {**FIXED_PARAMS, **params}
    y0 = _equilibrium_state_jit(population_model.compiled, p, EQUILIBRIUM_ITERATIONS) if start == "equilibrium" else None
    run = population_model.compiled.run(p, y0, save=population_model.outputs.plan(), **run_kwargs)
    if check and not bool(run.solver.ok):
        raise RuntimeError(f"solve failed at {params}")
    return population_model.outputs.evaluate(run, p)


def run_kwargs_for(design: SettingDesign, start: str) -> dict:
    """Solver arguments for a setting's run: from time 0 (seed start) or from just before its
    first observation (equilibrium start) to the end of its window."""
    if start not in START_MODES:
        raise ValueError(f"start must be one of {START_MODES}, got {start!r}")
    t0 = window_start(design) if start == "equilibrium" else SOLVER["t0"]
    return {**SOLVER, "t0": t0, "t1": design.t1}


def build_setting(
    design: SettingDesign, focus: Property, extent: Property, start: str = "seed", age_breakpoints=None
) -> Setting:
    """Its own model build, its synthetic observations (log-normal noise), its targets.

    ``start`` is ``"seed"`` or ``"equilibrium"`` (see the module docstring); the observations
    are simulated with the same start the model is fitted with. ``age_breakpoints`` adds age
    groups to the population model (``build_population_model``).
    """
    population_model = build_population_model(focus, extent, age_breakpoints=age_breakpoints)
    run_kwargs = run_kwargs_for(design, start)
    res = simulate(population_model, design.truth, run_kwargs, start)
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
    return Setting(design, population_model, pd.DataFrame(rows), TargetSet(tuple(targets)), run_kwargs, start)


def setting_model(setting: Setting, airway_drift_prior: NormalPrior, outputs=None, solver=None) -> BayesianModel:
    """The setting's own summer4 ``BayesianModel``: contact_rate and extent_drift_airway free.

    Its ``log_likelihood`` is what the joint model adds up across settings. Priors:
    ``contact_rate`` log-Normal (``CONTACT_PRIOR``); ``extent_drift_airway`` as given, for a
    single-setting fit (the joint model replaces it with the hierarchical link). The fixed values
    of the two free parameters only set the model's defaults, never a fit.

    ``outputs`` restricts the targets to those outputs (default: all of the setting's).
    ``solver`` replaces the default solver, e.g. :func:`hessian_solver` for a Laplace metric.
    """
    targets = setting.targets
    if outputs is not None:
        targets = TargetSet(tuple(t for t in targets.targets if t.key.removeprefix("log_") in outputs))
    priors = [LogNormal("contact_rate", **CONTACT_PRIOR), airway_drift_prior]
    fixed = {**FIXED_PARAMS, "contact_rate": 60.0, "extent_drift_airway": 0.08}
    run_kwargs = setting.run_kwargs if solver is None else {**setting.run_kwargs, "solver": solver}
    cls = EquilibriumStartModel if setting.start == "equilibrium" else BayesianModel
    return cls(setting.population_model.compiled, fixed, priors, targets, outputs=setting.population_model.outputs, run_kwargs=run_kwargs)
