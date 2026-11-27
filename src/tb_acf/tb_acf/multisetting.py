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

Two ways to start a setting (``start=``):

- ``"seed"`` (default): from 100 active cases in 10,000 people at time 0, run to the end of
  the window. The seed is above equilibrium, so prevalence decays towards it over decades,
  and most of the solve is that transient.
- ``"equilibrium"``: the setting is at its endemic equilibrium (for its own parameters) one
  year before its first observation; only the observation window is solved. The
  equilibrium comes from :func:`equilibrium_state`. The synthetic observations are
  generated the same way, so the two modes have different data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from summer4 import Property, Target, TargetSet
from summer4.jax.propertydata import PropertyData
from summer4.epi import BayesianModel, LogNormal, NormalLikelihood, NormalPrior

from tb_acf.population import FIXED_PARAMS, PopulationModel, build_population_model

# summer4's default solver (adaptive Tsit5, rtol 1e-6, atol 1e-9); dt is the first step and
# the save spacing. Its steps are set by stability, not accuracy (about 780 per 100 years
# on the 6 x 6 grid at any tolerance from 1e-4 to 1e-6), so looser tolerances buy nothing.
SOLVER = dict(t0=0.0, dt=0.2)

START_MODES = ("seed", "equilibrium")
EQUILIBRIUM_ITERATIONS = 25  # converged to |dy/dt| < 1e-11 over the prior range; 15 is not (7e-5)
EQUILIBRIUM_LEAD = 1.0  # years at equilibrium before the first observation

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
    t1: float  # end of the setting's time window (seed start: all start at 0 from the same seed)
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
    start: str = "seed"

    @property
    def name(self) -> str:
        return self.design.name


def equilibrium_state(compiled, params, iterations: int = EQUILIBRIUM_ITERATIONS) -> PropertyData:
    """The equilibrium the model reaches from its initial population, at ``params``.

    Pseudo-transient continuation: implicit-Euler steps ``y += (I/h - J)^-1 dy/dt`` from the
    initial population, ``h`` doubling from half a year. Implicit Euler keeps the total
    population and follows the dynamics, so it lands on the attracting equilibrium: endemic
    where TB persists, disease-free where it dies out (as a long solve would). The gradient
    with respect to ``params`` comes from the implicit function theorem (``lax.custom_root``)
    on ``dy/dt + (N - sum y) / n``, which pins the total so the Jacobian is not singular.
    Traceable: use it inside jit and grad.
    """
    pmap = compiled.pmap
    y_seed = compiled.initial_state(params).data
    n = y_seed.shape[-1]
    total = jnp.sum(y_seed)

    def field_(y):
        return compiled.vector_field(0.0, PropertyData(pmap, y), params).data

    def pinned(y):
        return field_(y) + (total - jnp.sum(y)) / n

    def solve(_, y0):
        def step(carry, _):
            y, h = carry
            J = jax.jacfwd(field_)(y)
            return (y + jnp.linalg.solve(jnp.eye(n) / h - J, field_(y)), 2.0 * h), None

        (y, _), _ = jax.lax.scan(step, (y0, 0.5), None, length=iterations)
        return y

    def tangent_solve(g, b):
        return jnp.linalg.solve(jax.jacfwd(g)(jnp.zeros_like(b)), b)

    return PropertyData(pmap, jax.lax.custom_root(pinned, y_seed, solve, tangent_solve))


# CompiledModel is static (hashable by digest), so it goes in as a static argument
_equilibrium_state_jit = jax.jit(equilibrium_state, static_argnums=(0, 2))


class EquilibriumStartModel(BayesianModel):
    """A ``BayesianModel`` whose run starts from :func:`equilibrium_state` at each draw's parameters.

    Overrides ``BayesianModel._resolve_y0`` (summer4 has no hook for a parameter-dependent
    ``y0``). summer4's ``posterior_runs`` does not call it, so it would start from the seed:
    use :func:`simulate` for forward runs instead.
    """

    def _resolve_y0(self, params):
        return equilibrium_state(self.compiled, params)


class CallbackLikelihood:
    """A ``BayesianModel``'s ``log_likelihood``, compiled once and called through a host callback.

    ``value_and_grad`` of the likelihood is compiled on its own, at construction. Inside a
    jitted program (NUTS's warm-up and sampling, Newton, lhs evaluation) the likelihood is
    an opaque ``pure_callback`` with a custom VJP that returns the stored gradient, so those
    programs don't inline the model and each compiles in seconds. The cost is a host
    round trip per call, and every call runs on CPU device 0. Only first derivatives:
    ``jax.hessian`` through it fails, so take an exact Hessian from the model itself.
    """

    def __init__(self, bm: BayesianModel, names=("contact_rate", "extent_drift_high")):
        self.names = tuple(names)
        n = len(self.names)
        self.value_and_grad = jax.jit(jax.value_and_grad(
            lambda x: bm.log_likelihood({k: x[i] for i, k in enumerate(self.names)})))
        jax.block_until_ready(self.value_and_grad(jnp.asarray(
            [float(bm.fixed_params[k]) for k in self.names], jnp.float64)))  # compile now
        vg = self.value_and_grad
        shapes = (jax.ShapeDtypeStruct((), jnp.float64), jax.ShapeDtypeStruct((n,), jnp.float64))

        def host(x):
            v, g = vg(np.asarray(x))
            return np.asarray(v), np.asarray(g)

        def call(x):
            return jax.pure_callback(host, shapes, x, vmap_method="sequential")

        @jax.custom_vjp
        def ll(x):
            return call(x)[0]

        def ll_bwd(g, ct):
            return (ct * g,)

        ll.defvjp(call, ll_bwd)
        self._ll = ll

    def log_likelihood(self, draws) -> jax.Array:
        return self._ll(jnp.stack([jnp.asarray(draws[k], jnp.float64) for k in self.names]))


def window_start(design: SettingDesign) -> float:
    """Equilibrium start: the time the setting is put at equilibrium."""
    return min(t for spec in design.targets for t in spec.times) - EQUILIBRIUM_LEAD


def simulate(pm: PopulationModel, params: dict, run_kwargs: dict, start: str = "seed", check: bool = True):
    """Run one setting at ``params`` (merged into FIXED_PARAMS) and evaluate its outputs.

    ``check=False`` skips the host-side solver check, so it can be traced (jit, vmap).
    """
    p = {**FIXED_PARAMS, **params}
    y0 = _equilibrium_state_jit(pm.compiled, p, EQUILIBRIUM_ITERATIONS) if start == "equilibrium" else None
    run = pm.compiled.run(p, y0, save=pm.outputs.plan(), **run_kwargs)
    if check and not bool(run.solver.ok):
        raise RuntimeError(f"solve failed at {params}")
    return pm.outputs.evaluate(run, p)


def run_kwargs_for(design: SettingDesign, start: str) -> dict:
    if start not in START_MODES:
        raise ValueError(f"start must be one of {START_MODES}, got {start!r}")
    t0 = window_start(design) if start == "equilibrium" else SOLVER["t0"]
    return {**SOLVER, "t0": t0, "t1": design.t1}


def build_setting(design: SettingDesign, focus: Property, extent: Property, start: str = "seed") -> Setting:
    """Its own model build, its synthetic observations (log-normal noise), its targets.

    ``start`` is ``"seed"`` or ``"equilibrium"`` (see the module docstring); the observations
    are simulated with the same start the model is fitted with.
    """
    pm = build_population_model(focus, extent)
    run_kwargs = run_kwargs_for(design, start)
    res = simulate(pm, design.truth, run_kwargs, start)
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
    return Setting(design, pm, pd.DataFrame(rows), TargetSet(tuple(targets)), run_kwargs, start)


def setting_model(setting: Setting, v_high_prior: NormalPrior, outputs=None, solver=None) -> BayesianModel:
    """Single-setting BayesianModel: contact_rate and extent_drift_high free.

    ``outputs`` restricts the targets to those outputs (default: all of the setting's).
    ``solver`` replaces the default solver, e.g. :func:`hessian_solver` for an exact Hessian.
    """
    targets = setting.targets
    if outputs is not None:
        targets = TargetSet(tuple(t for t in targets.targets if t.key.removeprefix("log_") in outputs))
    priors = [LogNormal("contact_rate", **CONTACT_PRIOR), v_high_prior]
    fixed = {**FIXED_PARAMS, "contact_rate": 60.0, "extent_drift_high": 0.08}
    run_kwargs = setting.run_kwargs if solver is None else {**setting.run_kwargs, "solver": solver}
    cls = EquilibriumStartModel if setting.start == "equilibrium" else BayesianModel
    return cls(setting.pm.compiled, fixed, priors, targets, outputs=setting.pm.outputs, run_kwargs=run_kwargs)


def hessian_solver():
    """The default solver with diffrax's DirectAdjoint, for second derivatives.

    The default adjoint (RecursiveCheckpointAdjoint) is reverse-mode only, so jax.hessian
    (forward over reverse, as in summer4's laplace_metric) fails through it. DirectAdjoint
    supports both modes at a higher cost. summer4's ``laplace_metric(hessian="fd")`` (or
    ``"auto"``) works through the default adjoint, so this is only for an exact cross-check.
    """
    import diffrax
    from summer4.solvers import Diffrax

    return Diffrax(diffrax.Tsit5(), stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-9),
                   adjoint=diffrax.DirectAdjoint())


def multisetting_model(models: dict[str, BayesianModel], stage1: Stage1Summary):
    """Joint numpyro model over settings, each scored by its own BayesianModel (or anything with
    its ``log_likelihood``, such as a :class:`CallbackLikelihood`).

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
