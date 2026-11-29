"""The joint model across settings, with natural history shared through the cohort stage.

The hierarchical link: each setting s has its own drift towards far-advanced disease at the
airway end, ``extent_drift_airway_s``, drawn from the same between-cohort distribution the
cohort stage estimated, Normal(airway_drift_mean, airway_drift_between_sd). The cohort stage's
posterior for those two hyperparameters (``CohortStageSummary``) is their prior here, and the
settings' data can update them. Each setting also has its own ``contact_rate_s``.

Sampled sites (all independent a priori):

=============================  ===================================================================
``airway_drift_mean``          Normal, from the cohort-stage posterior
``airway_drift_between_sd``    log-Normal, from the cohort-stage posterior
``contact_rate_<s>``           log-Normal, median 180, log-scale SD 0.6 (``CONTACT_PRIOR``)
``airway_drift_z_<s>``         Normal(0, 1), the setting's standardised offset
=============================  ===================================================================

``extent_drift_airway_<s> = airway_drift_mean + airway_drift_between_sd * airway_drift_z_<s>``
is a deterministic site. Sampling the offset rather than the drift itself (a non-centred
parameterisation) avoids the funnel-shaped posterior a hierarchical SD otherwise produces.
"""

from __future__ import annotations

import numpyro
import numpyro.distributions as dist
from summer4.epi import BayesianModel
from summer4.epi.calibration import workflow as wf

from tb_acf._jax_helpers import CallbackLikelihood, hessian_solver
from tb_acf.cohort_stage.summary import CohortStageSummary
from tb_acf.sim_stage.settings import CONTACT_PRIOR, setting_model


def joint_model(models: dict[str, BayesianModel], cohort_stage_summary: CohortStageSummary):
    """The joint numpyro model over settings (sites in the module docstring).

    Each setting is scored by its own ``BayesianModel`` (or anything with its ``log_likelihood``,
    such as a :class:`CallbackLikelihood`), and the log-likelihoods add up. The sites are all
    independent a priori, so summer4's Latin hypercube stratifies every one.
    """
    summary = cohort_stage_summary

    def model():
        airway_drift_mean = numpyro.sample(
            "airway_drift_mean", dist.Normal(summary.airway_drift_mean_loc, summary.airway_drift_mean_scale)
        )
        between_sd = numpyro.sample(
            "airway_drift_between_sd", dist.LogNormal(summary.log_between_sd_loc, summary.log_between_sd_scale)
        )
        for s, bayesian_model in models.items():
            contact_rate = numpyro.sample(f"contact_rate_{s}", dist.LogNormal(CONTACT_PRIOR["loc"], CONTACT_PRIOR["scale"]))
            z = numpyro.sample(f"airway_drift_z_{s}", dist.Normal(0.0, 1.0))
            drift = numpyro.deterministic(f"extent_drift_airway_{s}", airway_drift_mean + between_sd * z)
            numpyro.factor(f"loglik_{s}", bayesian_model.log_likelihood({"contact_rate": contact_rate, "extent_drift_airway": drift}))

    return model


def joint_posterior(cohort_stage_summary, settings, solver=None, likelihood="inline"):
    """The joint posterior (a summer4 ``NumpyroPosterior``) and the per-setting BayesianModels.

    ``likelihood="callback"`` scores each setting through a ``CallbackLikelihood``, which is
    faster to compile (the returned models stay BayesianModels). ``solver`` replaces each
    setting's solver (see :func:`hessian_twin`).
    """
    models = {n: setting_model(setting, cohort_stage_summary.new_setting_prior(), solver=solver) for n, setting in settings.items()}
    scorers = models if likelihood == "inline" else {n: CallbackLikelihood(bayesian_model) for n, bayesian_model in models.items()}
    return wf.NumpyroPosterior(joint_model(scorers, cohort_stage_summary), seed=0), models


def hessian_twin(cohort_stage_summary, settings):
    """The joint posterior through DirectAdjoint: same density, supports jax.hessian.

    Only for ``laplace="exact"`` (a cross-check): summer4's ``laplace_metric(hessian="fd")``
    works through the ordinary posterior and agrees with it."""
    return joint_posterior(cohort_stage_summary, settings, solver=hessian_solver())[0]
