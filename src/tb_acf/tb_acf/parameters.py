"""Fixed parameter values shared by the cohort stage and the sim stage."""

# Natural history, except extent_drift_high, which is estimated
FIXED_PARAMS = {
    "rel_sus_mtb_naive": 1.0,
    "rel_sus_contained": 0.55,
    "rel_sus_cleared": 0.8,
    "containment_rate": 2.0,
    "progression_rate": 0.1,
    "clearance_rate": 0.088,
    "breakdown_rate": 0.05,
    "extent_drift_low": -0.15,
    "extent_diffusion": 0.13,
    "focus_diffusion": 0.003,
    "focus_pull": 0.3,
    "mu": 1.0 / 70.0,
}
