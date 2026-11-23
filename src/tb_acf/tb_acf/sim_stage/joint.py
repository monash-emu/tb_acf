"""The joint model across settings, with natural history shared through the cohort stage."""

from __future__ import annotations

import numpyro
import numpyro.distributions as dist
from summer4.epi import BayesianModel
from summer4.epi.calibration import workflow as wf

from tb_acf._jax_helpers import CallbackLikelihood, hessian_solver
from tb_acf.cohort_stage.summary import Stage1Summary
from tb_acf.sim_stage.settings import CONTACT_PRIOR, setting_model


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


def joint_posterior(s1, settings, solver=None, likelihood="inline"):
    """The joint posterior and the per-setting BayesianModels. ``likelihood="callback"`` scores
    each setting through an ``CallbackLikelihood`` (the returned models stay BayesianModels)."""
    models = {n: setting_model(st, s1.new_setting_prior(), solver=solver) for n, st in settings.items()}
    scorers = models if likelihood == "inline" else {n: CallbackLikelihood(bm) for n, bm in models.items()}
    return wf.NumpyroPosterior(multisetting_model(scorers, s1), seed=0), models


def hessian_twin(s1, settings):
    """The joint posterior through DirectAdjoint: same density, supports jax.hessian."""
    return joint_posterior(s1, settings, solver=hessian_solver())[0]
