Kernels
=======

Bayesian search uses a Matérn kernel with ``nu=2.5`` by default. Both kernels
are ARD: they accept a scalar or per-dimension length scale. Bayesian search
maintains and tunes per-dimension length scales in optimizer state, in
unit-cube coordinates. A length scale passed to the kernel is the initial
value; when omitted, the search starts at the mode of its length-scale prior.

.. code-block:: python

   from hyperoptax import BayesianSearch, Matern, RBF

   state, optimizer = BayesianSearch.init(
       space,
       n_max=80,
       kernel=Matern(nu=1.5),
   )

   rbf = RBF(length_scale=0.5)  # initial scale: half the width of each dimension

The supported Matérn smoothness values are ``0.5``, ``1.5``, ``2.5``, and
``float("inf")``. The infinite-smoothness case is equivalent to RBF.

For search spaces containing :class:`~hyperoptax.spaces.CategoricalSpace`
leaves, :class:`~hyperoptax.bayesian.BayesianSearch` automatically uses
:class:`~hyperoptax.kernels.CategoricalKernel` (exponential Hamming overlap)
or :class:`~hyperoptax.kernels.MixedKernel` (CoCaBO-style convex sum and
product combination of the continuous and categorical kernels).

API
---

.. automodule:: hyperoptax.kernels
   :members:
   :show-inheritance:
