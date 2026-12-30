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
        d2 = (
            x_sq
            + y_sq
            - 2.0 * jnp.matmul(xc, yc.T, precision=jax.lax.Precision.HIGHEST)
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


class CategoricalKernel(BaseKernel):
    """ARD exponential Hamming (overlap) kernel for categorical inputs.

    Computes ``exp(-sum_d (x_d != y_d) / length_scale_d)`` where inputs are
    compared by rounded integer category index. Strictly positive definite with
    unit diagonal for any positive length scales.
    """

    def __init__(self, length_scale: float | None = None):
        self.length_scale = length_scale

    def __eq__(self, other) -> bool:
        return type(self) is type(other) and self.length_scale == other.length_scale

    def __hash__(self) -> int:
        return hash((type(self), self.length_scale))

    def __call__(self, x: jax.Array, y: jax.Array, length_scale=None) -> jax.Array:
        ls = self.length_scale if length_scale is None else length_scale
        if ls is None:
            ls = 1.0
        dtype = jnp.result_type(x, y, float)
        diff = (jnp.round(x)[:, None, :] != jnp.round(y)[None, :, :]).astype(dtype)
        inv_ls = 1.0 / jnp.asarray(ls, dtype=dtype)
        if inv_ls.ndim == 0:
            dist = jnp.sum(diff, axis=-1) * inv_ls
        else:
            dist = jnp.tensordot(diff, inv_ls, axes=([-1], [0]))
        return jnp.exp(-dist)


class MixedKernel(BaseKernel):
    """Mixed continuous-categorical kernel (CoCaBO / BoTorch style).

    Combines a continuous kernel over ``cont_dims`` and a categorical kernel
    over ``cat_dims`` via a convex sum-and-product mixture::

        k = (1 - mix) * 0.5 * (k_cont + k_cat) + mix * (k_cont * k_cat)

    With ``mix=1.0`` this reduces to the pure product ``k_cont * k_cat``; with
    ``mix=0.0`` it is purely additive. Both component kernels have unit
    diagonal, so ``k(z, z) = 1`` for any ``mix`` in ``[0, 1]``.
    """

    def __init__(
        self,
        cont_dims: tuple[int, ...],
        cat_dims: tuple[int, ...],
        continuous_kernel: BaseKernel | None = None,
        categorical_kernel: BaseKernel | None = None,
        mix: float = 0.5,
    ):
        self.cont_dims = tuple(cont_dims)
        self.cat_dims = tuple(cat_dims)
        self.continuous_kernel = (
            Matern(nu=2.5) if continuous_kernel is None else continuous_kernel
        )
        self.categorical_kernel = (
            CategoricalKernel() if categorical_kernel is None else categorical_kernel
        )
        self.mix = float(mix)
        self.length_scale = self.continuous_kernel.length_scale

    def __eq__(self, other) -> bool:
        return (
            type(self) is type(other)
            and self.cont_dims == other.cont_dims
            and self.cat_dims == other.cat_dims
            and self.continuous_kernel == other.continuous_kernel
            and self.categorical_kernel == other.categorical_kernel
            and self.mix == other.mix
        )

    def __hash__(self) -> int:
        return hash(
            (
                type(self),
                self.cont_dims,
                self.cat_dims,
                self.continuous_kernel,
                self.categorical_kernel,
                self.mix,
            )
        )

    def __call__(
        self,
        x: jax.Array,
        y: jax.Array,
        length_scale=None,
        mix=None,
    ) -> jax.Array:
        ls = self.length_scale if length_scale is None else length_scale
        if not self.cat_dims:
            return self.continuous_kernel(x, y, length_scale=ls)
        if not self.cont_dims:
            return self.categorical_kernel(x, y, length_scale=ls)

        cont_idx = jnp.asarray(self.cont_dims, dtype=jnp.int32)
        cat_idx = jnp.asarray(self.cat_dims, dtype=jnp.int32)

        ls_arr = None if ls is None else jnp.asarray(ls)
        if ls_arr is None or ls_arr.ndim == 0:
            ls_cont, ls_cat = ls, ls
        else:
            ls_cont = ls_arr[cont_idx]
            ls_cat = ls_arr[cat_idx]

        x_cont = x[:, cont_idx]
        y_cont = x_cont if x is y else y[:, cont_idx]
        x_cat = x[:, cat_idx]
        y_cat = x_cat if x is y else y[:, cat_idx]

        k_cont = self.continuous_kernel(x_cont, y_cont, length_scale=ls_cont)
        k_cat = self.categorical_kernel(x_cat, y_cat, length_scale=ls_cat)
        m = self.mix if mix is None else mix
        return (1.0 - m) * 0.5 * (k_cont + k_cat) + m * (k_cont * k_cat)
