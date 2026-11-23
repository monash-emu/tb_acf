"""Fixed parameter values shared by the cohort stage and the sim stage."""

# Natural history, except extent_drift_airway, which is estimated
FIXED_PARAMS = {
    "rel_susceptibility_contained": 0.55,
    "rel_susceptibility_cleared": 0.8,
    "rel_susceptibility_recovered": 0.8,
    "containment_rate": 2.0,
    "progression_rate": 0.1,
    "clearance_rate": 0.088,
    "containment_breakdown_rate": 0.05,
    "extent_drift_extrapul": -0.15,
    "extent_diffusion": 0.13,
    "focus_diffusion": 0.003,
    "airway_pull": 0.3,
    "background_mortality_rate": 1.0 / 70.0,
}
