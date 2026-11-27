"""Structural constants shared across the project: defined once here, overridden locally if needed.

Model parameters (rates, proportions) are in ``tb_acf.parameters``; this module holds choices of
model structure.
"""

# Age groups of the population model: lower bounds in years, so (0, 5, 15) gives 0-4, 5-14 and
# 15+. Passed as ``age_breakpoints`` to ``build_population_model``; a notebook or config may pass
# its own instead.
AGE_BREAKPOINTS: tuple[float, ...] = (0, 5, 15)

# Calendar year at model time 0 for a population model not placed in calendar time by its setting
# or demography. It only matters for the passive detection scale-up (none before 1957), so a run of
# 125 years or more from here covers the whole of it. Passed as ``start_year`` to
# ``build_population_model``.
DEFAULT_START_YEAR: float = 1900.0
