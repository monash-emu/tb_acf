"""Finding the posterior mode and the Laplace metric that starts NUTS.

A Latin hypercube over the priors picks starting points; damped Newton (with a
finite-difference Hessian) climbs from each to the mode; the Hessian at the best mode gives
the Laplace approximation, whose covariance starts NUTS's dense metric.
"""

from __future__ import annotations

import time

import jax
import numpy as np
from summer4.epi.calibration import workflow as wf


def laplace_summary(laplace) -> dict:
    C = laplace.covariance
    d = np.sqrt(np.diag(C))
    R = C / np.outer(d, d)
    names = list(laplace.element_names)
    return {
        "sd_unconstrained": dict(zip(names, map(float, laplace.std))),
        "eigenvalues": list(map(float, laplace.eigenvalues)),
        "condition_number": float(laplace.eigenvalues.max() / laplace.eigenvalues.min()),
        "clipped": int(laplace.clipped),
        "strong_correlations": [
            (names[a], names[b], float(R[a, b])) for a in range(len(d)) for b in range(a + 1, len(d)) if abs(R[a, b]) > 0.5
        ],
    }


class FlatDensity:
    """The posterior's log density and gradient on a flat unconstrained vector (jitted)."""

    def __init__(self, post, cand):
        from jax.flatten_util import ravel_pytree

        z = cand.z
        template = {s: np.asarray(z[s])[0] for s in sorted(z)}
        self.flat0, self.unravel = ravel_pytree(template)
        self.sites = tuple(sorted(template))
        self.shapes = {s: tuple(np.shape(template[s])) for s in self.sites}
        f = lambda v: post.log_density(self.unravel(v))
        self.value = jax.jit(f)
        self.value_and_grad = jax.jit(jax.value_and_grad(f))
        self.post = post

    def row(self, cand, i) -> np.ndarray:
        from jax.flatten_util import ravel_pytree

        return np.asarray(ravel_pytree({s: np.asarray(cand.z[s])[i] for s in self.sites})[0])

    def hessian(self, x, h=1e-4) -> np.ndarray:
        """Central differences of the reverse-mode gradient (2 x dim evaluations)."""
        g = lambda v: np.asarray(self.value_and_grad(v)[1])
        cols = [(g(x + h * e) - g(x - h * e)) / (2 * h) for e in np.eye(x.size)]
        H = np.stack(cols, axis=1)
        return 0.5 * (H + H.T)


def clipped_covariance(hessian, min_var=1e-4, max_var=25.0):
    """Inverse negative Hessian with variances clipped, as ``wf.laplace_metric`` does."""
    vals, vecs = np.linalg.eigh(-hessian)
    with np.errstate(divide="ignore"):
        raw = np.where(vals > 0, 1.0 / np.where(vals > 0, vals, 1.0), np.inf)
    var = np.clip(raw, min_var, max_var)
    clipped = int(np.sum((vals <= 0) | (raw < min_var) | (raw > max_var)))
    return (vecs * var) @ vecs.T, vals, clipped


def laplace_from_hessian(fd: FlatDensity, x, hessian):
    cov, vals, clipped = clipped_covariance(hessian)
    point = {s: np.asarray(v) for s, v in fd.unravel(x).items()}
    return wf.LaplaceMetric(sites=fd.sites, shapes=fd.shapes, mode=point, covariance=cov,
                            eigenvalues=vals, clipped=clipped)


def fd_laplace_metric(post, cand):
    """``wf.laplace_metric`` at the best candidate, with a finite-difference Hessian.

    Uses the posterior's own reverse-mode gradient, so no second adjoint, no
    forward-over-reverse compile, and no DirectAdjoint twin.
    """
    fd = FlatDensity(post, cand)
    x = fd.row(cand.best(1), 0)
    return laplace_from_hessian(fd, x, fd.hessian(x))


def newton_modes(post, cand, *, max_iter=30, tol=1e-4):
    """Damped Newton ascent from each candidate, with finite-difference Hessians.

    Each step is ``C g``, with ``C`` the clipped inverse negative Hessian (so it always goes
    uphill), halved until the log density rises. Stops when the Newton decrement
    ``g' C g / 2`` falls below ``tol``. Returns per start: final point, log density, iterations,
    converged; and the Laplace metric at the best end (its Hessian is already computed).
    """
    fd = FlatDensity(post, cand)
    ends = []
    for i in range(int(np.asarray(cand.z[fd.sites[0]]).shape[0])):
        x = fd.row(cand, i)
        f, g = (np.asarray(a) for a in fd.value_and_grad(x))
        converged, it = False, 0
        for it in range(1, max_iter + 1):
            if not np.isfinite(f):
                break
            H = fd.hessian(x)
            C = clipped_covariance(H)[0]
            step = C @ g
            if 0.5 * g @ step < tol:
                converged = True
                break
            x_new = None
            # Newton direction first; if it never goes uphill (Hessian noise far from the
            # mode), fall back to the gradient direction, capped at unit length.
            for direction in (step, g / max(1.0, float(np.linalg.norm(g)))):
                for alpha in 0.5 ** np.arange(16):
                    f_try = float(fd.value(x + alpha * direction))
                    if np.isfinite(f_try) and f_try > f:
                        x_new = x + alpha * direction
                        break
                if x_new is not None:
                    break
            if x_new is None:
                break  # no uphill step found
            x = x_new
            f, g = (np.asarray(a) for a in fd.value_and_grad(x))
        ends.append(dict(x=x, log_density=float(f), iterations=it, converged=converged, hessian=H))
    best = max(ends, key=lambda e: e["log_density"] if np.isfinite(e["log_density"]) else -np.inf)
    laplace = laplace_from_hessian(fd, best["x"], best["hessian"])
    z = {s: np.stack([np.asarray(fd.unravel(e["x"])[s]) for e in ends]) for s in fd.sites}
    starts = wf.Candidates.from_z(post, z)
    return ends, laplace, starts


def pipeline_to_mode(post, hess_post, m_design=256, n_starts=16, max_steps=1000, seed=0):
    """lhs -> evaluate -> optimize -> laplace_metric, with diagnostics.

    ``hess_post`` is the same posterior through a solver adjoint that supports
    second derivatives (the Laplace step's jax.hessian); ``post`` does the rest.
    """
    t0 = time.time()
    design = wf.evaluate(post, wf.lhs(post, m_design, seed=seed))
    ok = np.asarray(design.ok)
    grads = jax.jit(jax.vmap(jax.grad(post.log_density)))(design.z)
    gfin = np.all(np.stack([np.all(np.isfinite(np.asarray(v)).reshape(m_design, -1), axis=1) for v in grads.values()]), axis=0)
    run = wf.optimize(post, design.best(n_starts), max_steps=max_steps, seed=seed)
    ends = run.candidates.to_frame()
    laplace = wf.laplace_metric(hess_post, run.candidates)
    best = {k: float(np.asarray(v)) for k, v in run.best_params.items()}
    ld = ends["log_density"].to_numpy(float)
    summary = {
        "design_ok_frac": float(ok.mean()),
        "design_finite_grad_frac": float(gfin.mean()),
        "design_log_density_range": [float(np.nanmin(np.asarray(design.log_density))), float(np.nanmax(np.asarray(design.log_density)))],
        "starts": int(n_starts),
        "converged": int(np.asarray(run.converged).sum()),
        "restarts": int(np.asarray(run.restarts).sum()),
        "end_log_density_range": [float(np.nanmin(ld)), float(np.nanmax(ld))],
        "starts_within_0.1_of_best": int((ld > np.nanmax(ld) - 0.1).sum()),
        "map": best,
        "laplace": laplace_summary(laplace),
        "seconds": time.time() - t0,
    }
    return summary, run, laplace, ends
