"""Published landscape-stage fits: the ones other analyses use, committed inside the package (utilities).

``results/`` is not committed, so a project that installs ``tb_landscape`` cannot see it. A run that something else depends on
is *published*: its files are copied, unchanged, to ``landscape_stage/published/<name>/`` (``tools/publish_landscape_fit.py``),
and read with ``load_published(name)``. The name says what the fit is for (``main``, or a sensitivity analysis); which
run it is, and how it was checked, is in ``provenance.json`` beside it. See docs/remote-running.md.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
from pathlib import Path

import jax
import numpy as np
import xarray as xr
from numpyro.infer.util import potential_energy

from tb_landscape.landscape_stage.conversion import FRIMODT_MOLLER, RAJ_NARAIN
from tb_landscape.landscape_stage.data import load_cohorts
from tb_landscape.landscape_stage.fit import cohort_end_drifts, flat_posterior, hierarchical_model, shared_natural_history
from tb_landscape.landscape_stage.model import FIT_DT, CohortLikelihood, build_cohort_model
from tb_landscape.landscape_stage.summary import run_grid
from tb_landscape.runs import LABEL_PATTERN, git_state, read_manifest

PUBLISHED_DIR = Path(__file__).with_name("published")
# The whole InferenceData (one file per group), and how it was made. Left out: draws.npz (the same draws), the sampler
# state, and tables and figures that can be made again
GROUPS = ("posterior", "sample_stats")
FILES = (*(f"{g}.nc" for g in GROUPS), "meta.json", "settings.json", "run.json", "summary.csv")
RELATIVE_TOLERANCE = 1e-6


def published_fits() -> list[str]:
    """The names of the published fits."""
    return sorted(p.parent.name for p in PUBLISHED_DIR.glob("*/provenance.json"))


def published_path(name: str = "main") -> Path:
    """The folder of a published fit."""
    path = PUBLISHED_DIR / name
    if not (path / "provenance.json").exists():
        raise FileNotFoundError(f"no published fit {name!r}; there are: {', '.join(published_fits()) or 'none'}")
    return path


def read_idata(path: Path):
    """The InferenceData of a run folder or published fit, whole: every draw of every site, by chain, and the sampler's
    statistics. Undoes what NetCDF3 could not hold (``tb_landscape.io.save_idata``)."""
    attrs = json.loads((Path(path) / "meta.json").read_text())["idata_group_attrs"]
    groups = {}
    for group in GROUPS:
        with xr.open_dataset(Path(path) / f"{group}.nc", engine="scipy") as ds:
            groups[group] = ds.load().assign_attrs(attrs.get(group, {}))
    if "diverging" in groups["sample_stats"]:
        groups["sample_stats"]["diverging"] = groups["sample_stats"]["diverging"].astype(bool)
    return xr.DataTree.from_dict(groups)


def load_published(name: str = "main"):
    """A published fit as InferenceData (``read_idata``)."""
    return read_idata(published_path(name))


def load_published_meta(name: str = "main") -> dict:
    """How a published fit was made: its ``meta.json`` (grid, fixed parameters, priors, settings, diagnostics)."""
    return json.loads((published_path(name) / "meta.json").read_text())


def likelihood_of(path: Path) -> CohortLikelihood:
    """The likelihood a saved run was fitted with, rebuilt by the present code from the run's own settings."""
    meta = json.loads((Path(path) / "meta.json").read_text())
    settings = meta["settings"]
    return CohortLikelihood(
        build_cohort_model(*run_grid(path), meta["fixed_params"]), load_cohorts(), dt=FIT_DT,
        conversion=FRIMODT_MOLLER if settings.get("conversion", False) else None,
        reversion=RAJ_NARAIN if settings.get("reversion", False) else None)


def _largest_relative_difference(saved, now) -> float:
    return float(np.max(np.abs(np.asarray(now) - saved) / np.maximum(np.abs(saved), 1e-8)))


def reproduce(path: Path, n_draws: int = 40) -> dict[str, float]:
    """How far the present code is from what a run saved: the largest relative difference in each quantity.

    - ``conversion_curve`` and ``reversion_outcome``, the model's predictions for the two studies, at ``n_draws``
      draws (if the run used the studies);
    - ``log_density``, the whole model's (every likelihood and prior), at each chain's last draw, from the sampler's
      saved state (``state.pkl``; a published fit does not have it)."""
    path, likelihood = Path(path), likelihood_of(path)
    post = flat_posterior(read_idata(path))
    draws = np.linspace(0, len(post["focus_drift"]) - 1, n_draws).astype(int)
    shared = {k: v for k, v in post.items() if v.ndim == 1}
    out = {}
    for site, effect, cohort_type in (("conversion_curve", "z_conversion", "C"), ("reversion_outcome", "z_reversion", "O")):
        if site in post:
            predict = jax.jit(getattr(likelihood, site))
            now = [predict(*cohort_end_drifts({k: v[j] for k, v in shared.items()}, cohort_type, post[effect][j]),
                           shared_natural_history(post, j)) for j in draws]
            out[site] = _largest_relative_difference(post[site][draws], np.stack(now))
    if (path / "state.pkl").exists():
        with open(path / "state.pkl", "rb") as f:
            state = pickle.load(f)
        estimated = json.loads((path / "settings.json").read_text()).get("estimate_diagnosis_rate", False)
        model = hierarchical_model(likelihood, estimated)
        energy = jax.jit(lambda z: potential_energy(model, (), {}, z))
        chains = range(len(state.potential_energy))
        now = [energy(jax.tree.map(lambda v: v[c], state.z)) for c in chains]
        out["log_density"] = _largest_relative_difference(np.asarray(state.potential_energy), np.array(now))
    return out


def fingerprints(path: Path) -> dict[str, str]:
    """SHA-256 of each of ``FILES`` in ``path``."""
    return {f: hashlib.sha256((Path(path) / f).read_bytes()).hexdigest() for f in FILES}


def publish(run: Path, name: str, *, code_note: str | None = None, replace: bool = False, to: Path = PUBLISHED_DIR) -> dict:
    """Copy a finished run to ``to/<name>/`` once the present code reproduces it; return its provenance.

    Refuses a run that did not finish, or that started with uncommitted changes unless ``code_note`` says what code it
    ran, and an existing name unless ``replace``."""
    run, target, manifest = Path(run), Path(to) / name, read_manifest(run)
    if not LABEL_PATTERN.match(name):
        raise ValueError(f"name {name!r}: use letters, digits, '_' and '.' only")
    if manifest.get("status") != "finished":
        raise ValueError(f"{run.name} has not finished (status {manifest.get('status')})")
    if missing := [f for f in FILES if not (run / f).exists()]:
        raise ValueError(f"{run.name} has no {', '.join(missing)}")
    if manifest.get("dirty") and not code_note:
        raise ValueError(f"{run.name} started with uncommitted changes, so its commit does not say what code ran")
    if target.exists() and not replace:
        raise ValueError(f"{name!r} is already published")
    differences = reproduce(run)
    if not differences:
        raise ValueError(f"{run.name} saved nothing to check the present code against")
    if bad := {k: d for k, d in differences.items() if not d <= RELATIVE_TOLERANCE}:
        raise ValueError(f"the present code does not reproduce {run.name}: relative differences {bad}")
    state = git_state()
    provenance = {
        "name": name, "run_id": run.name, "run_commit": manifest["commit"], "run_started_dirty": manifest.get("dirty"),
        "code_note": code_note,
        "reproduced_by": {"commit": state["commit"], "dirty": state["dirty"], "largest_relative_differences": differences},
        "sha256": fingerprints(run),
    }
    target.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copyfile(run / f, target / f)
    (target / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance
