"""The calibration algorithm, independent of any particular model.

The simulation stage is fitted in three steps:

1. **Mode** (``mode``): a Latin hypercube over the priors, then damped Newton (with a
   finite-difference Hessian) from the best points to the posterior mode.
2. **Metric** (``mode``): the Hessian at the mode gives the Laplace approximation, a Gaussian
   with the posterior's scales and correlations, which starts NUTS's dense mass matrix.
3. **NUTS** (``nuts``): a warm-up to tune the step size and refine the metric, then sampling
   in chunks until R-hat and ESS pass.

``configs`` names the settings of each step (``dev`` and ``dev_age`` for development, ``report``
for reported results).
"""
