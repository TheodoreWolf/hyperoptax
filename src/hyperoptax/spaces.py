import functools
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp


# transformation between logs
def log_transform(x: float, base: float) -> float:
    return jnp.log(x) / jnp.log(base)


@dataclass(frozen=True)
class Space(ABC):
    """Abstract base class for hyperparameter search spaces."""

    @abstractmethod
    def sample(self, key: jax.random.PRNGKey) -> jax.Array:
        raise NotImplementedError

    def transform(self, value):
        return value

    def to_unit(self, value) -> jax.Array:
        """Map a value in the space to model coordinates in ``[0, 1]``."""
        raise NotImplementedError

    def from_unit(self, u) -> jax.Array:
        """Inverse of :meth:`to_unit` (before :meth:`transform` is applied)."""
        raise NotImplementedError

    def from_uniform(self, u) -> jax.Array:
        """Map a uniform/Sobol coordinate in ``[0, 1]`` to a valid space value."""
        return self.transform(self.from_unit(u))

    def decode(self, value):
        """Convert an optimizer value into a host-side user value."""
        return value


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LinearSpace(Space):
    """Uniform continuous space over ``[lower_bound, upper_bound]``.

    Attributes:
        lower_bound: Inclusive lower bound of the interval.
        upper_bound: Exclusive upper bound of the interval.
    """

    lower_bound: float = field(metadata=dict(static=True))
    upper_bound: float = field(metadata=dict(static=True))

    def __post_init__(self):
        assert self.lower_bound < self.upper_bound, (
            "lower_bound is greater or equal to upper_bound."
        )

    def sample(self, key: jax.random.PRNGKey) -> float:
        return self.transform(
            jax.random.uniform(
                key, shape=(1,), minval=self.lower_bound, maxval=self.upper_bound
            )
        )

    def to_unit(self, value) -> jax.Array:
        span = self.upper_bound - self.lower_bound
        return (jnp.asarray(value, dtype=float) - self.lower_bound) / span

    def from_unit(self, u) -> jax.Array:
        return self.lower_bound + u * (self.upper_bound - self.lower_bound)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DiscreteSpace(Space):
    """Discrete space over a fixed set of values.

    Samples uniformly from ``values``. ``transform`` snaps any continuous
    value to the nearest element, which is useful when discrete candidates
    are generated via continuous optimization (e.g. in ``BayesianSearch``).

    Attributes:
        values: Tuple of candidate values to sample from.
    """

    values: tuple = field(metadata=dict(static=True))

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(self.values))
        if len(self.values) == 0:
            raise ValueError("DiscreteSpace requires at least one value.")

    @property
    def lower_bound(self) -> float:
        return float(min(self.values))

    @property
    def upper_bound(self) -> float:
        return float(max(self.values))

    def sample(self, key: jax.random.PRNGKey) -> float:
        return self.transform(
            jax.random.choice(key, jnp.array(self.values), shape=(1,))
        )

    def transform(self, value) -> jax.Array:
        vals = jnp.array(self.values)
        value = jnp.asarray(value)
        flat = jnp.ravel(value)
        snapped = vals[jnp.argmin(jnp.abs(vals[:, None] - flat[None, :]), axis=0)]
        return snapped.reshape(value.shape)

    def to_unit(self, value) -> jax.Array:
        # A single-valued space has zero span; any unit coordinate maps back to it.
        span = (self.upper_bound - self.lower_bound) or 1.0
        return (jnp.asarray(value, dtype=float) - self.lower_bound) / span

    def from_unit(self, u) -> jax.Array:
        return self.lower_bound + u * (self.upper_bound - self.lower_bound)

    def from_uniform(self, u) -> jax.Array:
        vals = jnp.array(self.values)
        k = len(self.values)
        idx = jnp.clip(jnp.floor(jnp.asarray(u) * k).astype(jnp.int32), 0, k - 1)
        return vals[idx]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CategoricalSpace(Space):
    """Unordered categorical space over an arbitrary sequence of choices.

    Choices may be any hashable Python objects (strings, callables such as
    activation functions, enums, numbers, etc.). Optimizers represent
    candidates as ``jnp.int32`` category indices in ``0 .. len(values) - 1``
    so they remain compatible with ``jax.jit``, ``jax.vmap``, and
    ``jax.lax.scan``.

    Use :meth:`apply` to dispatch callable choices inside a traced objective
    (via ``jax.lax.switch``), or :meth:`decode` / :func:`decode_params` to map
    indices back to Python values on the host.

    Attributes:
        values: Tuple of unique candidate choices.
    """

    values: tuple = field(metadata=dict(static=True))

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(self.values))
        if len(self.values) == 0:
            raise ValueError("CategoricalSpace requires at least one value.")
        try:
            unique_count = len(set(self.values))
        except TypeError as exc:
            raise TypeError(
                "CategoricalSpace values must be hashable so the space is a "
                "valid JAX pytree."
            ) from exc
        if unique_count != len(self.values):
            raise ValueError("CategoricalSpace values must be unique.")

    @property
    def n_values(self) -> int:
        return len(self.values)

    @property
    def lower_bound(self) -> float:
        return 0.0

    @property
    def upper_bound(self) -> float:
        return float(len(self.values) - 1)

    def sample(self, key: jax.random.PRNGKey) -> jax.Array:
        return jax.random.randint(
            key, shape=(1,), minval=0, maxval=len(self.values), dtype=jnp.int32
        )

    def transform(self, value) -> jax.Array:
        idx = jnp.round(jnp.asarray(value)).astype(jnp.int32)
        return jnp.clip(idx, 0, len(self.values) - 1)

    def to_unit(self, value) -> jax.Array:
        span = max(len(self.values) - 1, 1)
        return jnp.asarray(self.transform(value), dtype=float) / span

    def from_unit(self, u) -> jax.Array:
        span = max(len(self.values) - 1, 1)
        return jnp.asarray(u) * span

    def from_uniform(self, u) -> jax.Array:
        k = len(self.values)
        return jnp.clip(jnp.floor(jnp.asarray(u) * k).astype(jnp.int32), 0, k - 1)

    def decode(self, value):
        arr = jnp.asarray(value)
        if arr.ndim == 0:
            return self.values[int(arr)]
        return [self.decode(v) for v in arr]

    def apply(self, index, *args, **kwargs):
        """Dispatch callable choices with ``jax.lax.switch``.

        All entries in :attr:`values` must be callables accepting ``*args``
        (and ``**kwargs``) and returning arrays/PyTrees with identical shapes
        and dtypes. Under ``jax.vmap``, XLA evaluates all branches and selects
        the active one.
        """
        if not all(callable(v) for v in self.values):
            raise TypeError(
                "CategoricalSpace.apply requires all values to be callable."
            )
        branches = (
            tuple(functools.partial(fn, **kwargs) for fn in self.values)
            if kwargs
            else self.values
        )
        return jax.lax.switch(jnp.asarray(index, dtype=jnp.int32), branches, *args)


def decode_params(space, params):
    """Map a parameter pytree from optimizer coordinates to host-side values.

    Replaces :class:`CategoricalSpace` integer indices with their corresponding
    entries from ``values``; leaves all other spaces unchanged. Works on single
    configurations as well as batched or stacked parameter histories.
    """
    return jax.tree.map(
        lambda s, v: s.decode(v),
        space,
        params,
        is_leaf=lambda x: isinstance(x, Space),
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LogSpace(LinearSpace):
    """Log-uniform continuous space over ``[lower_bound, upper_bound]``.

    Samples uniformly in log space so that each order of magnitude receives
    equal probability mass. Useful for learning rates and other scale
    parameters that span several orders of magnitude.

    Attributes:
        lower_bound: Inclusive lower bound (in original scale, e.g. ``1e-5``).
        upper_bound: Exclusive upper bound (in original scale, e.g. ``1e-1``).
        base: Logarithm base (default ``10``). Must be greater than 1.
    """

    base: float = field(default=10, metadata=dict(static=True))

    def __post_init__(self):
        super().__post_init__()
        assert self.base > 1, "Log base must be greater than 1"

    def sample(self, key: jax.random.PRNGKey) -> jax.Array:
        return self.transform(
            self.base
            ** jax.random.uniform(
                key,
                shape=(1,),
                minval=log_transform(self.lower_bound, self.base),
                maxval=log_transform(self.upper_bound, self.base),
            )
        )

    def to_unit(self, value) -> jax.Array:
        # Affine in log space, so equal steps in u are equal ratios in value.
        log_lower, log_upper = math.log(self.lower_bound), math.log(self.upper_bound)
        return (jnp.log(jnp.asarray(value, dtype=float)) - log_lower) / (
            log_upper - log_lower
        )

    def from_unit(self, u) -> jax.Array:
        log_lower, log_upper = math.log(self.lower_bound), math.log(self.upper_bound)
        return jnp.exp(log_lower + u * (log_upper - log_lower))


# TODO: maybe use something more robust than astype?
# TODO: can we do something with mixins? Currently hitting some ordering problems
@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class QLinearSpace(LinearSpace):
    """Quantized (integer) variant of :class:`LinearSpace`.

    Samples uniformly from ``[lower_bound, upper_bound]`` and rounds to the
    nearest integer. Use this for discrete integer hyperparameters with a
    uniform prior (e.g. number of layers, batch size).

    Attributes:
        lower_bound: Inclusive lower bound.
        upper_bound: Exclusive upper bound.
        datatype: Integer dtype used after rounding (default ``jnp.int32``).
    """

    datatype: type = field(default=jnp.int32, metadata=dict(static=True))

    def transform(self, value) -> jax.Array:
        return jnp.round(value).astype(self.datatype)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class QLogSpace(LogSpace):
    """Quantized (integer) variant of :class:`LogSpace`.

    Samples in log space and rounds to the nearest integer. Use this for
    integer hyperparameters whose scale spans orders of magnitude
    (e.g. number of hidden units, number of warmup steps).
    """

    datatype: type = field(default=jnp.int32, metadata=dict(static=True))

    def transform(self, value) -> jax.Array:
        return jnp.round(value).astype(self.datatype)
