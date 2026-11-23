"""The joint model across settings, with natural history shared through the cohort stage."""

from __future__ import annotations

import numpyro
import numpyro.distributions as dist
from summer4.epi import BayesianModel
from summer4.epi.calibration import workflow as wf

from tb_acf._jax_helpers import CallbackLikelihood, hessian_solver
from tb_acf.cohort_stage.summary import CohortStageSummary
from tb_acf.sim_stage.settings import CONTACT_PRIOR, setting_model


def joint_model(models: dict[str, BayesianModel], stage1: CohortStageSummary):
    """Joint numpyro model over settings, each scored by its own BayesianModel (or anything with
    its ``log_likelihood``, such as a :class:`CallbackLikelihood`).

    Sites: airway_drift_mean, airway_drift_between_sd (Stage 1 posterior as prior), and per setting
    contact_rate_<s> and airway_drift_z_<s>; all independent a priori, so summer4's lhs stratifies
    every one. extent_drift_airway_<s> = airway_drift_mean + airway_drift_between_sd * airway_drift_z_<s> is a
    deterministic site.
    """

    def model():
        airway_drift_mean = numpyro.sample("airway_drift_mean", dist.Normal(stage1.airway_drift_mean_loc, stage1.airway_drift_mean_scale))
        between_sd = numpyro.sample(
            "airway_drift_between_sd", dist.LogNormal(stage1.log_between_sd_loc, stage1.log_between_sd_scale)
        )
        for s, bayesian_model in models.items():
            cr = numpyro.sample(f"contact_rate_{s}", dist.LogNormal(CONTACT_PRIOR["loc"], CONTACT_PRIOR["scale"]))
            z = numpyro.sample(f"airway_drift_z_{s}", dist.Normal(0.0, 1.0))
            v = numpyro.deterministic(f"extent_drift_airway_{s}", airway_drift_mean + between_sd * z)
            numpyro.factor(f"loglik_{s}", bayesian_model.log_likelihood({"contact_rate": cr, "extent_drift_airway": v}))

    return model


def joint_posterior(cohort_stage_summary, settings, solver=None, likelihood="inline"):
    """The joint posterior and the per-setting BayesianModels. ``likelihood="callback"`` scores
    each setting through an ``CallbackLikelihood`` (the returned models stay BayesianModels)."""
    models = {n: setting_model(setting, cohort_stage_summary.new_setting_prior(), solver=solver) for n, setting in settings.items()}
    scorers = models if likelihood == "inline" else {n: CallbackLikelihood(bayesian_model) for n, bayesian_model in models.items()}
    return wf.NumpyroPosterior(joint_model(scorers, cohort_stage_summary), seed=0), models


def hessian_twin(cohort_stage_summary, settings):
    """The joint posterior through DirectAdjoint: same density, supports jax.hessian."""
    return joint_posterior(cohort_stage_summary, settings, solver=hessian_solver())[0]
