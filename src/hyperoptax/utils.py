import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import PyTree
from scipy.stats import qmc

from hyperoptax import kernels
from hyperoptax import spaces as sp

MASK_VARIANCE = 1e12  # large diagonal added to masked rows to isolate them from GP fit
SOBOL_BITS = 30  # scipy's default Sobol resolution: points are multiples of 2**-30


def _safe_sqrt(x: jax.Array) -> jax.Array:
    """``sqrt(clip(x, 0))`` with finite zero gradient at ``x <= 0``."""
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Surrogate:
    """Fitted Gaussian Process surrogate stored as a JAX pytree."""

    X: jax.Array  # (n_max, d) training inputs
    y: jax.Array  # (n_max,) targets
    mask: jax.Array  # (n_max,) bool, True for valid entries
    length_scale: jax.Array  # (d,) or () ARD length scales
    noise: jax.Array  # () observation-noise variance
    L: jax.Array  # (n_max, n_max) Cholesky factor of K
    alpha: jax.Array  # (n_max,) K^{-1} (y - ymean)
    ymean: jax.Array  # () exact GLS / profile-MLE constant prior mean
    kernel: kernels.BaseKernel = dataclasses.field(metadata=dict(static=True))
    jitter: float = dataclasses.field(default=1e-6, metadata=dict(static=True))
    kernel_params: dict | None = None

    @classmethod
    def fit(
        cls,
        X: jax.Array,
        y: jax.Array,
        mask: jax.Array,
        kernel: kernels.BaseKernel,
        length_scale: jax.Array,
        noise: jax.Array | float = 0.0,
        jitter: float = 1e-6,
        kernel_params: dict | None = None,
    ) -> "Surrogate":
        """Fit a GP with exact closed-form GLS / profile-MLE constant prior mean."""
        dtype = X.dtype
        y = jnp.asarray(y, dtype=dtype)
        mask = jnp.asarray(mask, dtype=bool)
        length_scale = jnp.asarray(length_scale, dtype=dtype)
        noise = jnp.asarray(noise, dtype=dtype)
        m = mask.astype(dtype)
        k_kwargs = {} if kernel_params is None else kernel_params
        K = kernel(X, X, length_scale=length_scale, **k_kwargs)
        K = K * jnp.outer(m, m) + jitter * jnp.eye(X.shape[0], dtype=dtype)
        K = K + jnp.diag(m * noise + (1.0 - m) * MASK_VARIANCE)
        L = jnp.linalg.cholesky(K)
        rhs = jnp.stack([y * m, m], axis=-1)  # (N, 2)
        sol = jax.scipy.linalg.cho_solve((L, True), rhs)
        Kinv_y, Kinv_1 = sol[:, 0], sol[:, 1]
        denom = jnp.sum(m * Kinv_1)
        ymean = jnp.where(
            denom > 0.0, jnp.sum(m * Kinv_y) / jnp.maximum(denom, 1e-12), 0.0
        )
        alpha = Kinv_y - ymean * Kinv_1
        return cls(
            X=X,
            y=y,
            mask=mask,
            length_scale=length_scale,
            noise=noise,
            L=L,
            alpha=alpha,
            ymean=ymean,
            kernel=kernel,
            jitter=jitter,
            kernel_params=kernel_params,
        )

    @property
    def y_max(self) -> jax.Array:
        """Best observed value over valid entries."""
        return jnp.max(self.y, where=self.mask, initial=-jnp.inf)

    def neg_log_marginal_likelihood(self) -> jax.Array:
        """Profile negative log marginal likelihood (up to an additive constant)."""
        y_c = (self.y - self.ymean) * self.mask
        return 0.5 * y_c @ self.alpha + jnp.sum(jnp.log(jnp.diag(self.L)))

    def predict(self, X_test: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Marginal posterior ``(mean, std)`` of the latent function at ``X_test``."""
        m = self.mask.astype(self.X.dtype)
        k_kwargs = {} if self.kernel_params is None else self.kernel_params
        K_star = (
            self.kernel(X_test, self.X, length_scale=self.length_scale, **k_kwargs)
            * m[None, :]
        )
        mean = K_star @ self.alpha + self.ymean
        V = jax.scipy.linalg.solve_triangular(self.L, K_star.T, lower=True)
        var = 1.0 - jnp.sum(V * V, axis=0)
        return mean, _safe_sqrt(var)


@functools.lru_cache(maxsize=8)
def _sobol_base(m: int, d: int) -> np.ndarray:
    """Unscrambled Sobol points as integers, shape ``(2**m, d)``.

    Built on the host, so inside a traced function it becomes a constant.
    """
    points = qmc.Sobol(d, scramble=False, bits=SOBOL_BITS).random_base2(m)
    return (points * 2**SOBOL_BITS).astype(np.uint32)


def sobol_shift(key: jax.random.PRNGKey, d: int) -> jax.Array:
    """Random digital shift for :func:`sobol`, shape ``(d,)``."""
    return jax.random.bits(key, (d,), jnp.uint32) >> (32 - SOBOL_BITS)


def sobol(n: int, d: int, shift: jax.Array) -> jax.Array:
    """First ``n`` points of a randomised Sobol sequence, shape ``(n, d)``.

    The points are XOR-ed with ``shift`` (a random digital shift, which keeps
    the low-discrepancy structure) and lie in ``[0, 1]``. The same ``shift``
    always gives the same design, so callers can take consecutive rows of it
    across calls.
    """
    m = int(np.ceil(np.log2(max(n, 1))))
    base = jnp.asarray(_sobol_base(m, d)[:n])
    points = (base ^ shift).astype(jnp.result_type(float))
    return points * 2.0**-SOBOL_BITS


def make_key_tree(
    pytree: PyTree,
    subkey: jax.random.PRNGKey,
) -> PyTree:
    """Split ``subkey`` into a pytree of PRNGKeys matching the structure of ``pytree``.

    :class:`~hyperoptax.spaces.Space` objects are treated as leaves, so the
    returned tree has one key per space in the search-space pytree.

    Args:
        pytree: A pytree whose structure determines how many keys are produced.
        subkey: PRNGKey to split.

    Returns:
        A pytree with the same structure as ``pytree`` where each leaf is a
        fresh PRNGKey.
    """
    tree = jax.tree_util.tree_structure(
        pytree, is_leaf=lambda x: isinstance(x, sp.Space)
    )
    keys = jax.random.split(subkey, tree.num_leaves)
    return jax.tree_util.tree_unflatten(tree, keys)


def sample_space_pytree(
    space: PyTree,
    key: jax.random.PRNGKey,
    n: int,
) -> PyTree:
    """Sample ``n`` configurations from a pytree of Space leaves.

    Per-leaf dispatch to the correct ``Space.sample`` method is handled by a
    static :func:`jax.tree.map`; the ``n`` samples axis is parallelised with
    :func:`jax.vmap` over PRNG keys.

    Args:
        space: A pytree whose leaves are :class:`~hyperoptax.spaces.Space`
            instances. Heterogeneous Space types may be freely mixed.
        key: PRNGKey used to seed sampling.
        n: Number of independent configurations to draw.

    Returns:
        A pytree with the same structure as ``space`` where each Space leaf is
        replaced by a JAX array of shape ``(n,)`` containing that parameter's
        ``n`` samples.
    """

    def sample_once(k):
        subkeys = make_key_tree(space, k)
        return jax.tree.map(
            lambda x, sk: x.sample(sk).squeeze(),
            space,
            subkeys,
            is_leaf=lambda x: isinstance(x, sp.Space),
        )

    keys = jax.random.split(key, n)
    return jax.vmap(sample_once)(keys)


def sample_space_array(
    space: PyTree,
    key: jax.random.PRNGKey,
    n: int,
) -> jax.Array:
    """Sample ``n`` configurations stacked as a flat ``(n, n_params)`` array.

    Convenience wrapper around :func:`sample_space_pytree` that flattens the
    per-leaf result tree into a single 2-D array. Leaf order matches
    ``jax.tree.leaves(space, is_leaf=...)``.
    """
    samples = sample_space_pytree(space, key, n)
    leaves = jax.tree.leaves(samples)
    return jnp.stack(leaves, axis=-1)
