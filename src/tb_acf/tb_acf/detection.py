"""How detection depends on position on the active-TB landscape (docs/case-detection.md).

Only the extent effect is here: the progression stage's detection in contact cohorts uses it. The
simulation stage's passive detection and treatment were built on the same form (on ``main``).
"""

from __future__ import annotations

from summer4 import Param, Property


def extent_detection_weights(extent: Property, power: str) -> dict[str, object]:
    """Relative detection rate of each extent column: g(x) = x^k averaged over the column, where k
    is the parameter named ``power`` (dimensionless; above 1, detection stays low until disease is
    extensive).

    Column j covers [lo, hi] = [(j - 1)/n, j/n]; its average of x^k is
    n (hi^(k+1) - lo^(k+1)) / (k + 1) (docs/case-detection.md, section 8). The lo = 0 term of the
    first column is left out (it is zero), which keeps the gradient in k finite there.
    """
    n = len(extent.traits)
    k1 = Param(power) + 1.0
    weights = {}
    for j, e in enumerate(extent.traits):
        lo, hi = j / n, (j + 1) / n
        upper = hi**k1
        weights[e] = n * (upper if j == 0 else upper - lo**k1) / k1
    return weights
