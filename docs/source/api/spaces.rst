Search spaces
=============

Search spaces are JAX PyTree leaves and may be nested in dicts, lists, tuples,
or other PyTree containers. Candidate batches preserve the same structure and
add a leading ``n_parallel`` axis to every leaf.

.. code-block:: python

   import jax
   import jax.numpy as jnp

   from hyperoptax import (
       CategoricalSpace,
       DiscreteSpace,
       LinearSpace,
       LogSpace,
       QLinearSpace,
       QLogSpace,
   )

   activations = CategoricalSpace((jax.nn.relu, jax.nn.gelu, jax.nn.silu))

   space = {
       "optimizer": {
           "learning_rate": LogSpace(1e-5, 1e-1),
           "weight_decay": LinearSpace(0.0, 0.1),
       },
       "depth": QLinearSpace(2, 8, datatype=jnp.int32),
       "width": QLogSpace(32, 1024, datatype=jnp.int32),
       "batch_size": DiscreteSpace((32, 64, 128, 256)),
       "activation": activations,
   }

``DiscreteSpace`` models ordered numeric values, whereas ``CategoricalSpace``
models unordered choices (strings, callables, enums, etc.) as ``int32`` indices.
Inside a traced objective, call ``activations.apply(params["activation"], x)``
to dispatch with ``jax.lax.switch``, or use ``decode_params(space, params)`` on
the host.

API
---

.. automodule:: hyperoptax.spaces
   :members:
   :exclude-members: datatype
   :show-inheritance:
