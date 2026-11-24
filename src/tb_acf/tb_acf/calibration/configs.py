"""Named configurations of the calibration pipeline (mode -> metric -> NUTS)."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from tb_acf.constants import AGE_BREAKPOINTS
from tb_acf.sim_stage.settings import START_MODES

CHAINS = 4  # one CPU device each (numpyro.set_host_device_count(4) before JAX starts)


MAX_WARMUP = 800  # warmup_until doubles from num_warmup up to this


@dataclass(frozen=True)
class Config:
    """One calibration pipeline configuration for the ``all`` stage (mode -> metric -> NUTS).

    ``optimizer="newton"`` refines the best lhs points with :func:`newton_modes` and takes the
    Laplace metric from its last Hessian (``laplace`` is then ignored). ``laplace`` picks how the starting metric's Hessian is taken: ``"fd"`` by central
    differences of the ordinary reverse-mode gradient (2 x 8 gradients), ``"exact"`` by
    jax.hessian through the DirectAdjoint twin (slow to compile and run).
    ``grow_warmup`` doubles the warm-up with ``warmup_until`` until ``WarmupRule`` passes (up to
    ``max_warmup``); otherwise there is one round of ``num_warmup``.
    ``start`` is how each setting starts (``START_MODES``): ``"seed"`` runs from the seed at
    time 0, ``"equilibrium"`` from the setting's equilibrium just before its observations. The
    synthetic data are simulated the same way, so fits under the two starts aren't comparable.
    ``likelihood="callback"`` compiles each setting's likelihood gradient once and calls it
    from NUTS, Newton and the lhs through a host callback, so their programs compile in
    seconds; it pays off when the likelihood is slow to compile but quick to run (the
    equilibrium start). The exact Laplace metric still goes through the inline twin.
    """

    name: str
    grid: int  # focus rows = extent columns; the synthetic data are simulated on the same grid
    lhs_points: int
    n_starts: int
    optimizer: str  # "newton" (FD-Hessian Newton, here) or "adam" (wf.optimize)
    opt_max_steps: int  # adam steps, or newton iterations
    laplace: str
    nuts: dict
    num_warmup: int
    grow_warmup: bool
    max_warmup: int
    chunk: int  # draws per chain between StopRule checks
    rhat: float
    ess: float
    max_samples: int
    n_runs: int  # posterior runs per setting
    start: str = "seed"
    likelihood: str = "inline"  # "inline", or "callback" (CallbackLikelihood)
    age_breakpoints: tuple[float, ...] | None = None  # age groups in the population model (None: no age)


CONFIGS = {
    # Fast iteration while developing the model or trying settings.
    "dev": Config("dev", grid=6, lhs_points=64, n_starts=4, optimizer="newton", opt_max_steps=30, laplace="fd",
                  nuts={"dense_mass": True, "target_accept_prob": 0.9}, num_warmup=150,
                  grow_warmup=False, max_warmup=150, chunk=25, rhat=1.05, ess=100.0,
                  max_samples=2000, n_runs=50),
    # Results to report (AGENTS.md: R-hat <= 1.01).
    "report": Config("report", grid=6, lhs_points=256, n_starts=8, optimizer="adam", opt_max_steps=1500, laplace="exact",
                     nuts={"dense_mass": True, "target_accept_prob": 0.9}, num_warmup=200,
                     grow_warmup=True, max_warmup=800, chunk=100, rhat=1.01, ess=400.0,
                     max_samples=4000, n_runs=200),
}


# dev with the equilibrium start, its likelihood behind callbacks (docs section 6.3)
CONFIGS["dev_eq"] = replace(CONFIGS["dev"], name="dev_eq", start="equilibrium", likelihood="callback")
# dev_eq with the project's age groups (AGE_BREAKPOINTS; TB processes the same at every age)
CONFIGS["dev_eq_age"] = replace(CONFIGS["dev_eq"], name="dev_eq_age", age_breakpoints=AGE_BREAKPOINTS)


def parse_overrides(cfg: Config, items: list[str]) -> Config:
    """``key=value`` overrides, e.g. ``num_warmup=100`` or ``nuts.target_accept_prob=0.95``."""
    changes, nuts = {}, dict(cfg.nuts)
    for item in items:
        key, value = item.split("=", 1)
        parsed = value if value in ("fd", "exact", "newton", "adam", "inline", "callback", *START_MODES) else json.loads(value)
        if key.startswith("nuts."):
            nuts[key[5:]] = parsed
        else:
            changes[key] = parsed
    return replace(cfg, nuts=nuts, **changes)
