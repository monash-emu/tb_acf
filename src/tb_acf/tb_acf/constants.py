"""Structural constants shared across the project: defined once here, overridden locally if needed.

Model parameters (rates, proportions) are in ``tb_acf.parameters``; this module holds choices of
model structure.
"""

# Age groups of the population model: lower bounds in years, so (0, 5, 15) gives 0-4, 5-14 and
# 15+. Passed as ``age_breakpoints`` to ``build_population_model``; a notebook or config may pass
# its own instead.
AGE_BREAKPOINTS: tuple[float, ...] = (0, 5, 15)
