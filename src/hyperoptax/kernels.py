from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp


def cdist(x: jax.Array, y: jax.Array) -> jax.Array:
    """Pairwise Euclidean distance (``cdist``) between two 2-D arrays.

    Uses the centred quadratic-form expansion ``||x - y||^2 = ||xc||^2 + ||yc||^2
    - 2 xc @ yc.T`` for multi-point pairs so memory stays ``O(N*M + (N+M)*D)``
    instead of materialising an ``(N, M, D)`` difference tensor. Single-point
    queries use direct subtraction, which has no extra memory cost and avoids
    cancellation when querying near training points.

    Parameters
    ----------
    x, y : jax.Array
        Arrays with shape ``(N, D)`` and ``(M, D)``, respectively.

    Returns
    -------
    jax.Array
        A distance matrix of shape ``(N, M)``.
    """
    if x.shape[0] <= 1 or y.shape[0] <= 1:
        d2 = jnp.sum((x[:, None] - y[None, :]) ** 2, axis=-1)
    else:
        same = x is y
        center = (
            jnp.mean(x, axis=0)
            if same
            else 0.5 * (jnp.mean(x, axis=0) + jnp.mean(y, axis=0))
        )
        center = jax.lax.stop_gradient(center)
        xc = x - center
        yc = xc if same else y - center
        x_sq = jnp.sum(xc * xc, axis=-1, keepdims=True)
        y_sq = x_sq.T if same else jnp.sum(yc * yc, axis=-1)[None, :]
        d2 = x_sq + y_sq - 2.0 * jnp.matmul(
            xc, yc.T, precision=jax.lax.Precision.HIGHEST
        )
        if same:
            d2 = jnp.where(jnp.eye(x.shape[0], dtype=bool), 0.0, d2)
    # Double-where trick: zero out tiny negative roundoff and avoid inf grad at 0.
    non_pos = d2 <= 0.0
    safe_d2 = jnp.where(non_pos, jnp.ones_like(d2), d2)
    return jnp.where(non_pos, jnp.zeros_like(d2), jnp.sqrt(safe_d2))


class BaseKernel(ABC):
    """Abstract base class for positive-definite kernels.

    Kernels are ARD: ``length_scale`` may be a scalar or a per-dimension array
    of shape ``(D,)``. The constructor value is only an initial/default scale;
    ``None`` means "unset" (``1.0`` when the kernel is called on its own).
    """

    length_scale: float | None = None

    @abstractmethod
    def __call__(self, x: jax.Array, y: jax.Array, length_scale=None) -> jax.Array:
        raise NotImplementedError

    def _scaled_dists(self, x: jax.Array, y: jax.Array, length_scale) -> jax.Array:
        """Pairwise distances after dividing each dimension by its length scale."""
        ls = self.length_scale if length_scale is None else length_scale
        if ls is None:
            return cdist(x, y)
        if x is y:
            x_scaled = x / ls
            return cdist(x_scaled, x_scaled)
        return cdist(x / ls, y / ls)


# TODO: add basic operations between kernels
class RBF(BaseKernel):
    """Radial basis function (RBF) / squared-exponential kernel."""

    def __init__(self, length_scale: float | None = None):
        self.length_scale = length_scale

    def __call__(self, x: jax.Array, y: jax.Array, length_scale=None) -> jax.Array:
        return jnp.exp(-(self._scaled_dists(x, y, length_scale) ** 2) / 2)


class Matern(BaseKernel):
    """Matern kernel family.

    Parameters
    ----------
    length_scale : float, optional
        Characteristic length scale (scalar, or per-dimension when called).
    nu : float, default = 2.5
        Controls smoothness (``nu`` ∈ {0.5, 1.5, 2.5, ∞}).
    """

    _VALID_NU = {0.5, 1.5, 2.5, float("inf")}

    def __init__(self, length_scale: float | None = None, nu: float = 2.5):
        if nu not in self._VALID_NU:
            valid = sorted(v for v in self._VALID_NU if v != float("inf"))
            raise ValueError(
                f"Matern kernel with nu={nu} is not supported. "
                f"Choose from {valid} or inf."
            )
        self.length_scale = length_scale
        self.nu = nu  # controls smoothness of the kernel, lower is less smooth

    def __call__(self, x: jax.Array, y: jax.Array, length_scale=None) -> jax.Array:
        dists = self._scaled_dists(x, y, length_scale)
        if self.nu == 0.5:
            return jnp.exp(-dists)
        elif self.nu == 1.5:
            K = jnp.sqrt(3) * dists
            return (1 + K) * jnp.exp(-K)
        elif self.nu == 2.5:
            K = jnp.sqrt(5) * dists
            return (1 + K + K**2 / 3) * jnp.exp(-K)
        else:  # nu == inf: RBF kernel
            return jnp.exp(-(dists**2) / 2)
