"""Synthetic multi-setting calibration demo (notebooks/04-MultiSetting.ipynb).

Each *setting* is one population with its own transmission (``contact_rate``) and its own
natural history (``extent_drift_high``). Like real settings, they differ in time window and
in which data they have, so each gets its own model build and its own ``BayesianModel``:
there is no batching across settings. Targets are survey-style quantities, all fitted on
the log scale (relative survey error):

- ``prevalence_per_100k``: a prevalence survey;
- ``tb_mortality_per_100k``: annual TB deaths per 100k (vital registration);
- ``far_advanced_share``: share of prevalent TB that is far-advanced on CXR.

Prevalence alone cannot separate transmission from natural history (it is not monotonic in
``extent_drift_high``). The mortality to prevalence ratio and the far-advanced share depend
almost only on ``extent_drift_high``, so either breaks that tie, mortality more strongly.

Settings' ``extent_drift_high`` values are draws from the between-cohort distribution that
Stage 1 estimated (``v_high_mean``, ``v_high_between_sd``). The joint model puts the Stage 1
posterior on those two hyperparameters and samples each setting's offset (non-centred).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from summer4 import Property, Target, TargetSet
from summer4.epi import BayesianModel, LogNormal, NormalLikelihood, NormalPrior

from tb_acf.population import FIXED_PARAMS, PopulationModel, build_population_model

# summer4's default solver (adaptive Tsit5, rtol 1e-6, atol 1e-9); dt is the first step and
# the save spacing. Its steps are set by stability, not accuracy (about 780 per 100 years
# on the 6 x 6 grid at any tolerance from 1e-4 to 1e-6), so looser tolerances buy nothing.
SOLVER = dict(t0=0.0, dt=0.2)

# Prior for each setting's contact rate: wide on the log scale, median 60, 95% about 18-200.
# (Notebook 01's Uniform(5, 80) truncated the posterior when extent_drift_high is low.)
CONTACT_PRIOR = dict(loc=float(np.log(60.0)), scale=0.6)


@dataclass(frozen=True)
class TargetSpec:
    output: str  # an OutputSet name; the target is fitted to log_<output>
    times: tuple[float, ...]
    log_sd: float  # relative error of one observation


@dataclass(frozen=True)
class SettingDesign:
    name: str
    truth: dict  # contact_rate, extent_drift_high
    t1: float  # end of the setting's time window (all start at 0 from the same seed)
    targets: tuple[TargetSpec, ...]
    seed: int  # for the observation noise
    note: str = ""


# extent_drift_high sits near the 15th, 50th and 85th percentiles of a new cohort under
# Stage 1 (about Normal(0.074, 0.144)); contact rates give prevalence of about 400 per 100k
# at the end of each window (391, 421 and 435). Prevalence climbs steeply with contact rate
# here (A: 100 at 40, 1260 at 70), so these sit above the near-extinction region.
DESIGNS = (
    SettingDesign(
        "A", {"contact_rate": 50.0, "extent_drift_high": -0.07}, 100.0,
        (TargetSpec("prevalence_per_100k", (100.0,), 0.15),
         TargetSpec("tb_mortality_per_100k", (96.0, 97.0, 98.0, 99.0, 100.0), 0.20)),
        seed=1, note="one prevalence survey, five years of vital registration",
    ),
    SettingDesign(
        "B", {"contact_rate": 40.0, "extent_drift_high": 0.08}, 80.0,
        (TargetSpec("prevalence_per_100k", (70.0, 80.0), 0.15),
         TargetSpec("tb_mortality_per_100k", (76.0, 77.0, 78.0, 79.0, 80.0), 0.20)),
        seed=2, note="earlier window; two prevalence surveys, five years of vital registration",
    ),
    SettingDesign(
        "C", {"contact_rate": 38.0, "extent_drift_high": 0.23}, 110.0,
        (TargetSpec("prevalence_per_100k", (110.0,), 0.15),
         TargetSpec("far_advanced_share", (110.0,), 0.12)),
        seed=3, note="later window; one survey with CXR grading, no vital registration",
    ),
)


@dataclass(frozen=True)
class Stage1Summary:
    """Stage 1 posterior summarised for the settings: v_high_mean and v_high_between_sd."""

    v_mean_loc: float
    v_mean_scale: float
    log_between_sd_loc: float
    log_between_sd_scale: float
    correlation: float
    source: str

    @classmethod
    def from_posterior(cls, path: str | Path) -> "Stage1Summary":
        import xarray as xr

        post = xr.open_dataset(Path(path) / "posterior.nc")
        m = post["v_high_mean"].values.ravel()
        s = post["v_high_between_sd"].values.ravel()
        return cls(
            float(m.mean()), float(m.std()), float(np.log(s).mean()), float(np.log(s).std()),
            float(np.corrcoef(m, s)[0, 1]), str(path),
        )

    def new_setting_prior(self, name: str = "extent_drift_high") -> NormalPrior:
        """Normal summary of a new draw from the between-cohort distribution."""
        between_var = np.exp(2 * self.log_between_sd_loc + 2 * self.log_between_sd_scale**2)
        return NormalPrior(name, self.v_mean_loc, float(np.sqrt(self.v_mean_scale**2 + between_var)))


@dataclass
class Setting:
    design: SettingDesign
    pm: PopulationModel
    observations: pd.DataFrame
    targets: TargetSet
    run_kwargs: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.design.name


def simulate(pm: PopulationModel, params: dict, run_kwargs: dict):
    """Run one setting at ``params`` (merged into FIXED_PARAMS) and evaluate its outputs."""
    p = {**FIXED_PARAMS, **params}
    run = pm.compiled.run(p, save=pm.outputs.plan(), **run_kwargs)
    if not bool(run.solver.ok):
        raise RuntimeError(f"solve failed at {params}")
    return pm.outputs.evaluate(run, p)


def build_setting(design: SettingDesign, focus: Property, extent: Property) -> Setting:
    """Its own model build, its synthetic observations (log-normal noise), its targets."""
    pm = build_population_model(focus, extent)
    run_kwargs = {**SOLVER, "t1": design.t1}
    res = simulate(pm, design.truth, run_kwargs)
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
    return Setting(design, pm, pd.DataFrame(rows), TargetSet(tuple(targets)), run_kwargs)


def setting_model(setting: Setting, v_high_prior: NormalPrior, outputs=None, solver=None) -> BayesianModel:
    """Single-setting BayesianModel: contact_rate and extent_drift_high free.

    ``outputs`` restricts the targets to those outputs (default: all of the setting's).
    ``solver`` replaces the default solver, e.g. :func:`hessian_solver` for a Laplace metric.
    """
    targets = setting.targets
    if outputs is not None:
        targets = TargetSet(tuple(t for t in targets.targets if t.key.removeprefix("log_") in outputs))
    priors = [LogNormal("contact_rate", **CONTACT_PRIOR), v_high_prior]
    fixed = {**FIXED_PARAMS, "contact_rate": 60.0, "extent_drift_high": 0.08}
    run_kwargs = setting.run_kwargs if solver is None else {**setting.run_kwargs, "solver": solver}
    return BayesianModel(setting.pm.compiled, fixed, priors, targets, outputs=setting.pm.outputs,
                         run_kwargs=run_kwargs)


def hessian_solver():
    """The default solver with diffrax's DirectAdjoint, for second derivatives.

    The default adjoint (RecursiveCheckpointAdjoint) is reverse-mode only, so jax.hessian
    (forward over reverse, as in summer4's laplace_metric) fails through it. DirectAdjoint
    supports both modes at a higher cost, so use it for the Laplace step only.
    """
    import diffrax
    from summer4.solvers import Diffrax

    return Diffrax(diffrax.Tsit5(), stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-9),
                   adjoint=diffrax.DirectAdjoint())


def multisetting_model(models: dict[str, BayesianModel], stage1: Stage1Summary):
    """Joint numpyro model over settings, each scored by its own BayesianModel.

    Sites: v_high_mean, v_high_between_sd (Stage 1 posterior as prior), and per setting
    contact_rate_<s> and v_high_z_<s>; all independent a priori, so summer4's lhs stratifies
    every one. extent_drift_high_<s> = v_high_mean + v_high_between_sd * v_high_z_<s> is a
    deterministic site.
    """

    def model():
        v_mean = numpyro.sample("v_high_mean", dist.Normal(stage1.v_mean_loc, stage1.v_mean_scale))
        between_sd = numpyro.sample(
            "v_high_between_sd", dist.LogNormal(stage1.log_between_sd_loc, stage1.log_between_sd_scale)
        )
        for s, bm in models.items():
            cr = numpyro.sample(f"contact_rate_{s}", dist.LogNormal(CONTACT_PRIOR["loc"], CONTACT_PRIOR["scale"]))
            z = numpyro.sample(f"v_high_z_{s}", dist.Normal(0.0, 1.0))
            v = numpyro.deterministic(f"extent_drift_high_{s}", v_mean + between_sd * z)
            numpyro.factor(f"loglik_{s}", bm.log_likelihood({"contact_rate": cr, "extent_drift_high": v}))

    return model
