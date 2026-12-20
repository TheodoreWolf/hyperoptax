import math

import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_H_BOUND = -3.5
_LOG_H_CF_TERMS = 36


def _log_h(z: jax.Array) -> jax.Array:
    """Compute ``log(phi(z) + z * Phi(z))`` stably across all real ``z``.

    For ``z > -3.5``, uses the direct expression ``log(phi(z) + z * Phi(z))``.
    For ``z <= -3.5``, rewrites ``(phi(-t) - t * Phi(-t)) / phi(-t)`` using
    Laplace's continued fraction for the Mills ratio with strictly positive
    terms, eliminating catastrophic cancellation and underflow in both values
    and gradients.
    """
    z_hi = jnp.where(z > _LOG_H_BOUND, z, _LOG_H_BOUND)
    log_hi = jnp.log(norm.pdf(z_hi) + z_hi * norm.cdf(z_hi))

    z_lo = jnp.where(z <= _LOG_H_BOUND, z, _LOG_H_BOUND)
    t = -z_lo
    inv_t2 = (1.0 / t) ** 2
    cf = jnp.zeros_like(inv_t2)
    for k in range(_LOG_H_CF_TERMS, 1, -1):
        cf = (k * inv_t2) / (1.0 + cf)
    log_lo = (
        -0.5 * t * t - _HALF_LOG_2PI - 2.0 * jnp.log(t) - jnp.log1p(inv_t2 + cf)
    )
    return jnp.where(z > _LOG_H_BOUND, log_hi, log_lo)


class BaseAcquisition:
    """Base class for acquisition functions.

    :class:`~hyperoptax.bayesian.BayesianSearch` evaluates these on standardized
    outputs, so ``mean``, ``std``, ``y_max`` and offsets such as ``xi`` are in
    units of the observed outputs' standard deviation.
    """

    def __call__(self, mean: jax.Array, std: jax.Array, y_max=None):
        """Compute the acquisition value for a given mean and standard deviation.

        Args:
            mean (N,): The mean of the Gaussian process.
            std (N,): The standard deviation of the Gaussian process.
            y_max: Optional pre-computed reference value (e.g. best observed mean).
                   Used by EI/PI to ensure consistency when evaluating a single point.

        Returns:
            (N,): The acquisition value for the given mean and standard deviation.
        """
        raise NotImplementedError

    @staticmethod
    def _resolve_y_max(mean: jax.Array, y_max) -> jax.Array:
        """Return y_max if provided, else fall back to max(mean).

        Note: the fallback is only appropriate for standalone/exploratory use.
        Always pass y_max explicitly when observed data is available.
        """
        return jnp.max(mean) if y_max is None else y_max

    def _sort_acq_vals(self, mean: jax.Array, std: jax.Array, seen_mask: jax.Array):
        acq_vals = self(mean, std)  # shape (N,)
        masked_acq = jnp.where(seen_mask, -jnp.inf, acq_vals)
        return jnp.argsort(masked_acq)

    def get_argmax(
        self, mean: jax.Array, std: jax.Array, seen_mask: jax.Array, n_points: int = 1
    ):
        return self._sort_acq_vals(mean, std, seen_mask)[-n_points:]


class UCB(BaseAcquisition):
    """Upper Confidence Bound acquisition function."""

    def __init__(self, kappa: float = 2.0):
        self.kappa = kappa

    def __call__(self, mean: jax.Array, std: jax.Array, y_max=None):
        return mean + self.kappa * std


class EI(BaseAcquisition):
    """Expected Improvement acquisition function."""

    def __init__(self, xi: float = 0.01):
        self.xi = xi

    def __call__(self, mean: jax.Array, std: jax.Array, y_max=None):
        _y_max = self._resolve_y_max(mean, y_max)
        a = mean - self.xi - _y_max
        z = a / std
        return a * norm.cdf(z) + std * norm.pdf(z)


class LogEI(BaseAcquisition):
    """Log Expected Improvement acquisition function (Ament et al., 2023).

    Computes ``log(EI(mean, std, y_max))`` without underflow or vanishing
    gradients when the standardized improvement ``z`` is strongly negative.
    """

    def __init__(self, xi: float = 0.0):
        self.xi = xi

    def __call__(self, mean: jax.Array, std: jax.Array, y_max=None):
        _y_max = self._resolve_y_max(mean, y_max)
        a = mean - self.xi - _y_max
        pos_std = std > 0.0
        safe_std = jnp.where(pos_std, std, jnp.ones_like(std))
        z = a / safe_std
        log_ei = jnp.log(safe_std) + _log_h(z)
        pos_a = a > 0.0
        zero_std_val = jnp.where(
            pos_a,
            jnp.log(jnp.where(pos_a, a, jnp.ones_like(a))),
            -jnp.inf,
        )
        return jnp.where(pos_std, log_ei, zero_std_val)


class PI(BaseAcquisition):
    """Probability of Improvement acquisition function."""

    def __init__(self, xi: float = 0.01):
        self.xi = xi

    def __call__(self, mean: jax.Array, std: jax.Array, y_max=None):
        _y_max = self._resolve_y_max(mean, y_max)
        z = (mean - self.xi - _y_max) / std
        return norm.cdf(z)


class BaseHallucination:
    """Base class for Kriging Believer hallucination strategies.

    Any callable with signature ``(mean, std, key, y_max) -> scalar`` can be
    used as a hallucination strategy — subclassing is optional.
    """


class MeanHallucination(BaseHallucination):
    """Classical Kriging Believer: hallucinate with GP posterior mean."""

    def __call__(self, mean, std, key, y_max):
        return mean[0]


class SampleHallucination(BaseHallucination):
    """Randomized Kriging Believer (RKB): hallucinate with a posterior sample.

    arXiv 2603.01470.
    """

    def __call__(self, mean, std, key, y_max):
        return mean[0] + std[0] * jax.random.normal(key)


class UCBHallucination(BaseHallucination):
    """Optimistic hallucination: mean + kappa * std."""

    def __init__(self, kappa: float = 2.0):
        self.kappa = kappa

    def __call__(self, mean, std, key, y_max):
        return mean[0] + self.kappa * std[0]


class ConstantHallucination(BaseHallucination):
    """Ginsbourger et al. 2010: hallucinate with y_max or a fixed constant.

    If value is None, uses the current best observed value (y_max).
    Otherwise uses the fixed value regardless of observations. A fixed value
    is in standardized, higher-is-better output units.
    """

    def __init__(self, value: float | None = None):
        self.value = value

    def __call__(self, mean, std, key, y_max):
        if self.value is None:
            return y_max
        return jnp.asarray(self.value, dtype=mean.dtype)
