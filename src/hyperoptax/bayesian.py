import dataclasses
import functools
import math
import warnings

import jax
import jax.numpy as jnp
import optax

from hyperoptax import acquisition as acq
from hyperoptax import base, kernels, utils
from hyperoptax import spaces as sp

# Hyperparameter floors and default priors follow BoTorch's SingleTaskGP
# (Hvarfner et al. 2024, "Vanilla Bayesian Optimization Performs Great in High
# Dimensions"). They assume unit-cube inputs and standardized outputs.
MIN_LENGTH_SCALE = 2.5e-2
MIN_NOISE = 1e-4
MIN_STD = 1e-8  # below this the outputs are treated as constant (no rescaling)
MIN_LOGIT_MIX = -6.0
MAX_LOGIT_MIX = 6.0
LOGIT_MIX_PRIOR_SCALE = 2.0


@dataclasses.dataclass(frozen=True)
class LogNormalPrior:
    """Log-normal prior on a positive GP hyperparameter (for MAP fitting)."""

    loc: float
    scale: float

    def log_prob(self, x: jax.Array) -> jax.Array:
        """Log density at ``x``, up to an additive constant."""
        log_x = jnp.log(x)
        return -log_x - (log_x - self.loc) ** 2 / (2 * self.scale**2)

    @property
    def mode(self) -> float:
        return math.exp(self.loc - self.scale**2)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BayesianSearchState(base.OptimizerState):
    """State for :class:`BayesianSearch`.

    All arrays are fixed-size (shape determined by ``n_max`` at init time) to
    satisfy JAX's static-shape requirement. The ``mask`` field tracks which
    entries have been written.

    Attributes:
        X: Observation inputs in the user's coordinates, shape
            ``(n_max, n_params)``, zero-padded.
        y: Observed results, shape ``(n_max,)``, zero-padded, stored as raw
            (un-negated) values regardless of ``maximize``.
        mask: Boolean validity mask, shape ``(n_max,)``; ``True`` for slots
            that contain real observations.
        log_length_scale: Per-dimension ARD length scales in log space,
            shape ``(n_params,)``, in unit-cube coordinates. Tuned by L-BFGS
            each iteration.
        log_noise: Observation-noise variance in log space (standardized
            output units), shape ``()``. Tuned alongside the length scales.
        sobol_shift: Digital shift of the Sobol initial design, shape
            ``(n_params,)``. Fixed at init so warmup calls share one design.
        logit_mix: Logit of the CoCaBO sum/product kernel mixing weight for
            mixed continuous-categorical spaces; ``None`` otherwise.
    """

    X: jax.Array  # (n_max, n_params) padded with zeros
    y: jax.Array  # (n_max,) padded with zeros — raw (un-negated) results
    mask: jax.Array  # (n_max,) bool, True for valid entries
    log_length_scale: jax.Array  # (n_params,) per-dimension ARD length scales
    log_noise: jax.Array  # () observation-noise variance
    sobol_shift: jax.Array  # (n_params,) uint32 shift of the initial design
    logit_mix: jax.Array | None = None  # () mixed-kernel weight logit


@dataclasses.dataclass(eq=False)
class BayesianSearch(base.Optimizer):
    """Bayesian optimisation with a Gaussian Process surrogate.

    Uses a GP (ARD Matérn 5/2 kernel by default) to model the objective and
    selects the next batch of candidates by maximising an acquisition function
    (EI by default). Parallel batches are generated via the Kriging Believer
    hallucination strategy.

    The GP is fitted in model space: inputs are mapped to the unit cube
    (log-scaled for log spaces) and outputs are standardized at every fit.
    ARD length scales and a homoskedastic noise variance are tuned with L-BFGS
    each iteration by MAP when priors are set (the :meth:`init` default) and
    by maximum likelihood otherwise. The first ``n_warmup`` evaluations follow
    a randomised Sobol design.

    The GP uses JAX's default float precision; enable ``jax_enable_x64`` for
    float64. Proposed float parameters are always returned as float32.

    Attributes:
        jitter: Small diagonal added to the kernel matrix for numerical
            stability (default ``1e-6``). Separate from the learned noise.
        kernel: Kernel function (default :class:`~hyperoptax.kernels.Matern`
            with ``nu=2.5``). An explicit ``length_scale`` is the initial
            value, in unit-cube coordinates.
        acquisition: Acquisition function (default
            :class:`~hyperoptax.acquisition.EI` with ``xi=0.01``, in
            standardized output units).
        n_candidates: Number of Sobol candidates screened before gradient
            refinement (default ``1024``).
        n_restarts: Number of gradient-refinement restarts seeded from top
            candidates (default ``2``).
        n_lbfgs_steps: Gradient steps per acquisition-refinement restart
            (default ``10``).
        lbfgs_memory_size: History length for L-BFGS hyperparameter fitting
            (default ``10``).
        n_hparam_steps: L-BFGS steps used to tune length scales and noise each
            iteration (default ``20``). Set to ``0`` to freeze both.
        n_warmup: Number of Sobol-design evaluations before the GP is used
            (default ``1``).
        maximize: Set ``False`` to minimise the objective (default ``True``).
        n_parallel: Number of parallel candidates per iteration (default ``4``).
        hallucination: Hallucination strategy for Kriging Believer parallel
            selection (default :class:`~hyperoptax.acquisition.SampleHallucination`).
        acq_learning_rate: Initial learning rate for box-projected cosine-decayed
            Adam acquisition refinement in unit-cube coordinates (default ``0.05``).
        length_scale_prior: Prior on each length scale; ``None`` disables it.
            :meth:`init` defaults to BoTorch's dimension-scaled
            ``LogNormal(sqrt(2) + log(d) / 2, sqrt(3))``.
        noise_prior: Prior on the noise variance; ``None`` disables it.
            :meth:`init` defaults to BoTorch's ``LogNormal(-4, 1)``.
        cat_mix: Mixing weight in ``[0, 1]`` between additive and product
            kernels for mixed continuous-categorical spaces (``1.0`` is pure
            product, ``0.0`` is pure additive). ``None`` (default) learns it by
            MAP alongside length scales and noise.
        max_exact_discrete: Maximum total categorical combinations
            ``prod(K_j)`` enumerated exactly during acquisition optimization.
            Larger categorical spaces use alternating continuous/discrete
            coordinate ascent.
        n_discrete_sweeps: Number of alternating continuous and categorical
            coordinate-ascent sweeps when ``prod(K_j) > max_exact_discrete``.
    """

    jitter: float = 1e-6
    kernel: kernels.BaseKernel = dataclasses.field(
        default_factory=lambda: kernels.Matern(nu=2.5)
    )
    acquisition: acq.BaseAcquisition = dataclasses.field(
        default_factory=lambda: acq.EI(xi=0.01)
    )
    n_candidates: int = 1024
    n_restarts: int = 2
    n_lbfgs_steps: int = 10
    lbfgs_memory_size: int = 10
    n_hparam_steps: int = 20
    n_warmup: int = 1
    maximize: bool = True
    n_parallel: int = 4
    hallucination: acq.BaseHallucination = dataclasses.field(
        default_factory=acq.SampleHallucination
    )
    acq_learning_rate: float = 0.05
    length_scale_prior: LogNormalPrior | None = None
    noise_prior: LogNormalPrior | None = None
    cat_mix: float | None = None
    max_exact_discrete: int = 32
    n_discrete_sweeps: int = 2

    def __post_init__(self):
        if self.cat_mix is not None and not (0.0 <= self.cat_mix <= 1.0):
            raise ValueError(f"cat_mix must be in [0, 1], got {self.cat_mix}.")

    @classmethod
    def init(cls, space, n_max=200, key=None, **kwargs):
        """Create the initial state and optimizer.

        Args:
            space: Pytree of :class:`~hyperoptax.spaces.Space` leaves.
            n_max: Capacity of the observation buffers.
            key: PRNG key that randomises the Sobol initial design. Pass a
                different key per seed; defaults to ``PRNGKey(0)``.
            **kwargs: :class:`BayesianSearch` fields. Unless given, the priors
                default to BoTorch's (pass ``None`` for maximum likelihood).
        """
        leaves = jax.tree.leaves(space, is_leaf=lambda x: isinstance(x, sp.Space))
        d = len(leaves)
        kwargs.setdefault(
            "length_scale_prior",
            LogNormalPrior(math.sqrt(2) + 0.5 * math.log(d), math.sqrt(3)),
        )
        kwargs.setdefault("noise_prior", LogNormalPrior(-4.0, 1.0))
        optimizer = cls(**kwargs)
        if not jax.config.jax_enable_x64:
            warnings.warn(
                "BayesianSearch is fitting its GP in float32. For float64, call "
                "jax.config.update('jax_enable_x64', True) before creating arrays.",
                stacklevel=2,
            )
        # An explicit kernel length scale wins; otherwise start at the prior mode.
        length_scale = optimizer.kernel.length_scale
        if length_scale is None:
            prior = optimizer.length_scale_prior
            length_scale = 1.0 if prior is None else prior.mode
        prior = optimizer.noise_prior
        noise = MIN_NOISE if prior is None else prior.mode
        has_cat = any(isinstance(leaf, sp.CategoricalSpace) for leaf in leaves)
        has_cont = any(not isinstance(leaf, sp.CategoricalSpace) for leaf in leaves)
        logit_mix = (
            jnp.asarray(0.0)
            if (has_cat and has_cont and optimizer.cat_mix is None)
            else None
        )
        state = BayesianSearchState(
            space=space,
            X=jnp.zeros((n_max, d)),
            y=jnp.zeros(n_max),
            mask=jnp.zeros(n_max, dtype=bool),
            log_length_scale=jnp.full(d, math.log(float(length_scale))),
            log_noise=jnp.asarray(math.log(noise)),
            sobol_shift=utils.sobol_shift(
                jax.random.PRNGKey(0) if key is None else key, d
            ),
            logit_mix=logit_mix,
        )
        return state, optimizer

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def best_result(self, state: BayesianSearchState) -> jax.Array:
        """Return the best observed raw result (max if maximize, min if minimize)."""
        if self.maximize:
            return jnp.max(state.y, where=state.mask, initial=-jnp.inf)
        return jnp.min(state.y, where=state.mask, initial=jnp.inf)

    def best_params(self, state: BayesianSearchState, decode: bool = True):
        """Return the parameter pytree that achieved the best observed result.

        Args:
            state: Optimizer state holding the observation buffers.
            decode: If ``True`` (default), decode
                :class:`~hyperoptax.spaces.CategoricalSpace` leaves back to
                their Python choices. Pass ``False`` to keep raw ``int32``
                indices suitable for passing back into a traced objective.
        """
        if self.maximize:
            best_n = int(jnp.argmax(jnp.where(state.mask, state.y, -jnp.inf)))
        else:
            best_n = int(jnp.argmin(jnp.where(state.mask, state.y, jnp.inf)))
        x_best = state.X[best_n]
        leaves, treedef = jax.tree.flatten(
            state.space, is_leaf=lambda x: isinstance(x, sp.Space)
        )
        values = []
        for i, leaf in enumerate(leaves):
            val = leaf.transform(x_best[i])
            if decode:
                val = leaf.decode(val)
            values.append(val)
        return treedef.unflatten(values)

    # ------------------------------------------------------------------
    # Space helpers
    # ------------------------------------------------------------------

    def _partition_dims(self, space):
        """Statically partition search-space leaves into continuous and categorical."""
        leaves = jax.tree.leaves(space, is_leaf=lambda x: isinstance(x, sp.Space))
        cont_dims = tuple(
            i
            for i, leaf in enumerate(leaves)
            if not isinstance(leaf, sp.CategoricalSpace)
        )
        cat_dims = tuple(
            i for i, leaf in enumerate(leaves) if isinstance(leaf, sp.CategoricalSpace)
        )
        cat_sizes = tuple(leaves[i].n_values for i in cat_dims)
        discrete_cont_dims = tuple(
            i
            for i in cont_dims
            if isinstance(leaves[i], (sp.DiscreteSpace, sp.QLinearSpace, sp.QLogSpace))
        )
        return leaves, cont_dims, cat_dims, cat_sizes, discrete_cont_dims

    def _kernel_for_space(self, space) -> kernels.BaseKernel:
        """Select the continuous, categorical, or mixed kernel for ``space``."""
        _, cont_dims, cat_dims, _, _ = self._partition_dims(space)
        if not cat_dims:
            return self.kernel
        if not cont_dims:
            return kernels.CategoricalKernel(length_scale=self.kernel.length_scale)
        return kernels.MixedKernel(
            cont_dims=cont_dims,
            cat_dims=cat_dims,
            continuous_kernel=self.kernel,
            categorical_kernel=kernels.CategoricalKernel(),
            mix=0.5 if self.cat_mix is None else float(self.cat_mix),
        )

    @staticmethod
    def _kernel_params(logit_mix: jax.Array | None) -> dict | None:
        if logit_mix is None:
            return None
        return {"mix": jax.nn.sigmoid(logit_mix)}

    def _space_bounds(self, space):
        """Return ``(lowers, uppers)`` arrays of shape ``(n_params,)``."""
        leaves = jax.tree.leaves(space, is_leaf=lambda x: isinstance(x, sp.Space))
        lowers = jnp.array([leaf.lower_bound for leaf in leaves])
        uppers = jnp.array([leaf.upper_bound for leaf in leaves])
        return lowers, uppers

    def _to_unit(self, space, X):
        """Map raw-coordinate rows ``(n, n_params)`` to the unit cube."""
        leaves = jax.tree.leaves(space, is_leaf=lambda x: isinstance(x, sp.Space))
        return jnp.stack(
            [leaf.to_unit(X[:, i]) for i, leaf in enumerate(leaves)], axis=-1
        )

    def _to_model(self, space, X):
        """Map raw-coordinate rows ``(n, n_params)`` to GP model coordinates.

        Continuous and ordered discrete dims live in ``[0, 1]``; categorical
        dims stay as category indices ``0 .. K - 1`` in floating dtype.
        """
        dtype = jnp.result_type(X, float)
        leaves = jax.tree.leaves(space, is_leaf=lambda x: isinstance(x, sp.Space))
        cols = [
            leaf.transform(X[:, i]).astype(dtype)
            if isinstance(leaf, sp.CategoricalSpace)
            else leaf.to_unit(X[:, i]).astype(dtype)
            for i, leaf in enumerate(leaves)
        ]
        return jnp.stack(cols, axis=-1)

    def _from_model_columns(self, space, X_model):
        """Convert model-coordinate rows ``(n, n_params)`` to per-leaf arrays."""
        leaves = jax.tree.leaves(space, is_leaf=lambda x: isinstance(x, sp.Space))
        columns = []
        for i, leaf in enumerate(leaves):
            if isinstance(leaf, sp.CategoricalSpace):
                col = leaf.transform(X_model[:, i])
            else:
                col = leaf.transform(leaf.from_unit(X_model[:, i]))
                # The GP may run in float64; proposed float parameters stay float32.
                if jnp.issubdtype(col.dtype, jnp.floating):
                    col = col.astype(jnp.float32)
            columns.append(col)
        return columns

    def _uniform_to_model(self, space, U):
        """Map uniform/Sobol points in ``[0, 1]^d`` into valid model coordinates."""
        leaves = jax.tree.leaves(space, is_leaf=lambda x: isinstance(x, sp.Space))
        cols = []
        for i, leaf in enumerate(leaves):
            u = U[:, i]
            if isinstance(leaf, sp.CategoricalSpace):
                cols.append(leaf.from_uniform(u).astype(U.dtype))
            elif isinstance(leaf, sp.DiscreteSpace):
                cols.append(leaf.to_unit(leaf.from_uniform(u)).astype(U.dtype))
            else:
                cols.append(u)
        return jnp.stack(cols, axis=-1)

    def _snap_model(self, space, X_model):
        """Snap discrete/quantized/categorical columns in model coordinates."""
        leaves, _, cat_dims, _, discrete_cont_dims = self._partition_dims(space)
        if not cat_dims and not discrete_cont_dims:
            return X_model
        cols = []
        for i, leaf in enumerate(leaves):
            col = X_model[..., i]
            if isinstance(leaf, sp.CategoricalSpace):
                finite = jnp.isfinite(col)
                safe = jnp.where(finite, col, 0.0)
                snapped = leaf.transform(safe).astype(col.dtype)
                cols.append(jnp.where(finite, snapped, col))
            elif isinstance(leaf, (sp.DiscreteSpace, sp.QLinearSpace, sp.QLogSpace)):
                finite = jnp.isfinite(col)
                safe = jnp.where(finite, col, 0.0)
                snapped = leaf.to_unit(leaf.transform(leaf.from_unit(safe))).astype(
                    col.dtype
                )
                cols.append(jnp.where(finite, snapped, col))
            else:
                cols.append(col)
        return jnp.stack(cols, axis=-1)

    def _model_data(self, state: BayesianSearchState):
        """Observations in model space.

        Returns ``(X_model, y_std, mu, sigma)``: model-space inputs, and outputs
        in 'higher is better' orientation standardized by ``(y - mu) / sigma``.
        Padded rows hold a valid dummy point and a zero target.
        """
        mask = state.mask
        lowers, _ = self._space_bounds(state.space)
        # Padded rows are zeros, which log spaces cannot map; use a valid point.
        X_model = self._to_model(state.space, jnp.where(mask[:, None], state.X, lowers))
        y = self._effective_y(state)
        n = mask.sum()
        mu = jnp.sum(jnp.where(mask, y, 0.0)) / jnp.maximum(n, 1)
        var = jnp.sum(jnp.where(mask, (y - mu) ** 2, 0.0)) / jnp.maximum(n - 1, 1)
        is_spread = var > MIN_STD**2
        sigma = jnp.where(is_spread, jnp.sqrt(jnp.where(is_spread, var, 1.0)), 1.0)
        return X_model, jnp.where(mask, (y - mu) / sigma, 0.0), mu, sigma

    # ------------------------------------------------------------------
    # GP helpers
    # ------------------------------------------------------------------

    def _effective_y(self, state: BayesianSearchState) -> jax.Array:
        """Return ``y`` in 'higher is better' orientation for GP fitting."""
        return state.y if self.maximize else -state.y

    def _fit_surrogate(
        self,
        X,
        y,
        mask,
        length_scale,
        noise=0.0,
        kernel=None,
        kernel_params=None,
    ) -> utils.Surrogate:
        """Fit a GP surrogate with our kernel and jitter."""
        return utils.Surrogate.fit(
            X,
            y,
            mask,
            self.kernel if kernel is None else kernel,
            length_scale,
            noise=noise,
            jitter=self.jitter,
            kernel_params=kernel_params,
        )

    def get_gp_posterior(self, X, y, mask, X_test, length_scale, noise=0.0):
        """Convenience: fit + predict in one call, on the arrays as given."""
        return self._fit_surrogate(X, y, mask, length_scale, noise).predict(X_test)

    def predict(self, state: BayesianSearchState, X: jax.Array):
        """Posterior mean and std of the objective at ``X``.

        Args:
            state: Current :class:`BayesianSearchState`.
            X: Points in the user's coordinates, shape ``(m, n_params)``.

        Returns:
            ``(mean, std)``, each of shape ``(m,)``, in the objective's
            original units. ``std`` is the uncertainty of the noise-free
            function, so it excludes the observation noise.
        """
        X_model, y, mu, sigma = self._model_data(state)
        gp = self._fit_surrogate(
            X_model,
            y,
            state.mask,
            jnp.exp(state.log_length_scale),
            jnp.exp(state.log_noise),
            kernel=self._kernel_for_space(state.space),
            kernel_params=self._kernel_params(state.logit_mix),
        )
        X_test = self._to_model(state.space, jnp.atleast_2d(X).astype(state.X.dtype))
        mean, std = gp.predict(X_test)
        mean = mean * sigma + mu
        return (mean if self.maximize else -mean), std * sigma

    def _tune_hparams(self, state: BayesianSearchState):
        """Tune GP hyperparameters by bound-projected L-BFGS."""
        X, y, _, _ = self._model_data(state)
        mask = state.mask
        kernel = self._kernel_for_space(state.space)
        tune_mix = state.logit_mix is not None
        if tune_mix:
            floors = (math.log(MIN_LENGTH_SCALE), math.log(MIN_NOISE), MIN_LOGIT_MIX)
            ceilings = (math.inf, math.inf, MAX_LOGIT_MIX)
            p0 = (state.log_length_scale, state.log_noise, state.logit_mix)
        else:
            floors = (math.log(MIN_LENGTH_SCALE), math.log(MIN_NOISE))
            ceilings = (math.inf, math.inf)
            p0 = (state.log_length_scale, state.log_noise)

        def neg_log_posterior(params):
            ls = jnp.exp(jnp.maximum(params[0], floors[0]))
            noise = jnp.exp(jnp.maximum(params[1], floors[1]))
            k_params = (
                {
                    "mix": jax.nn.sigmoid(
                        jnp.clip(params[2], MIN_LOGIT_MIX, MAX_LOGIT_MIX)
                    )
                }
                if tune_mix
                else None
            )
            gp = self._fit_surrogate(
                X, y, mask, ls, noise, kernel=kernel, kernel_params=k_params
            )
            loss = gp.neg_log_marginal_likelihood()
            if self.length_scale_prior is not None:
                loss -= jnp.sum(self.length_scale_prior.log_prob(ls))
                if tune_mix:
                    logit_m = jnp.clip(params[2], MIN_LOGIT_MIX, MAX_LOGIT_MIX)
                    loss += 0.5 * (logit_m / LOGIT_MIX_PRIOR_SCALE) ** 2
            if self.noise_prior is not None:
                loss -= self.noise_prior.log_prob(noise)
            return loss

        solver = optax.lbfgs(memory_size=self.lbfgs_memory_size)
        v0 = neg_log_posterior(p0)

        def lbfgs_step(carry, _):
            p, s, best_p, best_v = carry
            val, grad = jax.value_and_grad(neg_log_posterior)(p)
            grad_proj = tuple(
                jnp.where(
                    ((pi <= fl) & (gi > 0.0)) | ((pi >= hi) & (gi < 0.0)),
                    0.0,
                    gi,
                )
                for pi, gi, fl, hi in zip(p, grad, floors, ceilings)
            )
            u, ns = solver.update(
                grad_proj, s, p, value=val, grad=grad_proj, value_fn=neg_log_posterior
            )
            p_cand = tuple(
                jnp.clip(pi + ui, fl, hi)
                for pi, ui, fl, hi in zip(p, u, floors, ceilings)
            )
            finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(pc)) for pc in p_cand]))
            p_next = tuple(jnp.where(finite, pc, pb) for pc, pb in zip(p_cand, best_p))
            v_next = neg_log_posterior(p_next)
            improved = jnp.isfinite(v_next) & (v_next < best_v)
            best_p = tuple(
                jnp.where(improved, pn, pb) for pn, pb in zip(p_next, best_p)
            )
            best_v = jnp.where(improved, v_next, best_v)
            return (p_next, ns, best_p, best_v), None

        (_, _, best_p, _), _ = jax.lax.scan(
            lbfgs_step,
            (p0, solver.init(p0), p0, v0),
            None,
            length=self.n_hparam_steps,
        )
        if tune_mix:
            return best_p[0], best_p[1], best_p[2]
        return best_p[0], best_p[1], None

    # ------------------------------------------------------------------
    # Parameter selection
    # ------------------------------------------------------------------

    def _warmup_select(self, state):
        """Next ``n_parallel`` rows of the Sobol initial design in model coords."""
        design = utils.sobol(
            self.n_warmup + self.n_parallel, state.X.shape[1], state.sobol_shift
        ).astype(state.X.dtype)
        rows = design[state.mask.sum() + jnp.arange(self.n_parallel)]
        return self._uniform_to_model(state.space, rows)

    def _refine_box_single(self, neg_acq, x0):
        """Refine one point in ``[0, 1]^D`` via box-projected cosine-decayed Adam."""
        sched = optax.cosine_decay_schedule(
            self.acq_learning_rate, max(self.n_lbfgs_steps, 1), alpha=0.02
        )
        solver = optax.adam(sched)

        def adam_step(carry, _):
            x, s = carry
            grad = jax.grad(neg_acq)(x)
            updates, new_s = solver.update(grad, s, x)
            return (jnp.clip(optax.apply_updates(x, updates), 0.0, 1.0), new_s), None

        (x_refined, _), _ = jax.lax.scan(
            adam_step, (x0, solver.init(x0)), None, length=self.n_lbfgs_steps
        )
        return x_refined

    def _refine_box(self, neg_acq, X_seeds):
        """Refine seed points in ``[0, 1]^D`` via box-projected cosine-decayed Adam."""
        return jax.vmap(lambda x0: self._refine_box_single(neg_acq, x0))(X_seeds)

    def _refine_cont(self, score, seeds, cont_dims, cat_dims):
        """Refine only ``cont_dims`` in ``[0, 1]`` while holding ``cat_dims`` fixed."""
        cont_idx = jnp.asarray(cont_dims)
        cat_idx = jnp.asarray(cat_dims)
        n_params = seeds.shape[1]
        dtype = seeds.dtype

        def refine_one(seed):
            x_cont0 = seed[cont_idx]
            x_cat = seed[cat_idx]

            def assemble(xc):
                full = jnp.zeros((n_params,), dtype=dtype)
                full = full.at[cont_idx].set(xc)
                full = full.at[cat_idx].set(x_cat)
                return full

            xc_ref = self._refine_box_single(
                lambda xc: -score(assemble(xc)[None])[0], x_cont0
            )
            return assemble(xc_ref)

        return jax.vmap(refine_one)(seeds)

    def _cat_coord_ascent(self, score, seeds, cat_dims, cat_sizes):
        """One coordinate-ascent sweep over categorical dims for each seed."""
        dtype = seeds.dtype

        def sweep_one(x):
            for col, k in zip(cat_dims, cat_sizes):
                levels = jnp.arange(k, dtype=dtype)
                neighbors = jnp.broadcast_to(x, (k, x.shape[0])).at[:, col].set(levels)
                vals = score(neighbors)
                valid = jnp.isfinite(vals)
                best_k = jnp.argmax(jnp.where(valid, vals, -jnp.inf))
                x = jnp.where(jnp.any(valid), x.at[col].set(best_k.astype(dtype)), x)
            return x

        return jax.vmap(sweep_one)(seeds)

    @staticmethod
    def _select_best_from_pool(score, pool):
        finite_pts = jnp.all(jnp.isfinite(pool), axis=-1)
        safe_pool = jnp.where(finite_pts[:, None], pool, 0.0)
        vals = score(safe_pool)
        valid = finite_pts & jnp.isfinite(vals)
        best = safe_pool[jnp.argmax(jnp.where(valid, vals, -jnp.inf))]
        return jnp.where(jnp.any(valid), best, jnp.full_like(best, jnp.nan))

    def _maximize_acquisition(
        self, gp: utils.Surrogate, X_cands: jax.Array, space=None
    ):
        """Multi-start argmax of ``self.acquisition`` on ``gp`` in model space."""

        def score(X):
            mean, std = gp.predict(X)
            return self.acquisition(mean, std, y_max=gp.y_max)

        if space is None:
            cont_dims, cat_dims, cat_sizes, discrete_cont_dims = (), (), (), ()
        else:
            _, cont_dims, cat_dims, cat_sizes, discrete_cont_dims = (
                self._partition_dims(space)
            )

        if not cat_dims:
            cand_vals = score(X_cands)
            valid_cands = jnp.all(jnp.isfinite(X_cands), axis=-1) & jnp.isfinite(
                cand_vals
            )
            safe_cand_vals = jnp.where(valid_cands, cand_vals, -jnp.inf)
            n_restarts = min(self.n_restarts, X_cands.shape[0])
            seed_idxs = jnp.argsort(safe_cand_vals)[-n_restarts:]
            X_seeds = X_cands[seed_idxs]

            X_refined = self._refine_box(lambda x: -score(x[None])[0], X_seeds)
            pool = jnp.concatenate([X_seeds, X_refined], axis=0)
            if discrete_cont_dims:
                pool = self._snap_model(space, pool)
            return self._select_best_from_pool(score, pool)

        dtype = X_cands.dtype
        n_params = X_cands.shape[1]
        n_cat_combos = math.prod(cat_sizes)

        if n_cat_combos <= self.max_exact_discrete:
            grids = jnp.meshgrid(
                *[jnp.arange(k, dtype=dtype) for k in cat_sizes], indexing="ij"
            )
            cat_grid = jnp.stack([g.ravel() for g in grids], axis=-1)  # (C, d_cat)

            if not cont_dims:
                return self._select_best_from_pool(score, cat_grid)

            C = n_cat_combos
            n_per_combo = max(
                1,
                min(
                    X_cands.shape[0],
                    max(self.n_candidates // C, self.n_restarts),
                ),
            )
            cont_idx = jnp.asarray(cont_dims)
            cat_idx = jnp.asarray(cat_dims)
            U_cont = X_cands[:n_per_combo, cont_idx]  # (n_per_combo, d_cont)

            all_cands = jnp.zeros((C, n_per_combo, n_params), dtype=dtype)
            all_cands = all_cands.at[:, :, cont_idx].set(U_cont[None, :, :])
            all_cands = all_cands.at[:, :, cat_idx].set(cat_grid[:, None, :])

            cand_vals = score(all_cands.reshape(-1, n_params)).reshape(C, n_per_combo)
            valid_cands = jnp.all(jnp.isfinite(all_cands), axis=-1) & jnp.isfinite(
                cand_vals
            )
            safe_cand_vals = jnp.where(valid_cands, cand_vals, -jnp.inf)
            restarts_per_combo = max(
                1, min(n_per_combo, self.n_restarts if C <= 8 else 1)
            )
            seed_idxs = jnp.argsort(safe_cand_vals, axis=-1)[
                :, -restarts_per_combo:
            ]  # (C, r)
            seeds = jnp.take_along_axis(
                all_cands, seed_idxs[:, :, None], axis=1
            ).reshape(C * restarts_per_combo, n_params)

            refined = self._refine_cont(score, seeds, cont_dims, cat_dims)
            pool = jnp.concatenate([seeds, refined], axis=0)
            if discrete_cont_dims:
                pool = self._snap_model(space, pool)
            return self._select_best_from_pool(score, pool)

        # Large discrete product: screen mixed candidates + alternating refinement.
        cand_vals = score(X_cands)
        valid_cands = jnp.all(jnp.isfinite(X_cands), axis=-1) & jnp.isfinite(cand_vals)
        safe_cand_vals = jnp.where(valid_cands, cand_vals, -jnp.inf)
        n_restarts = min(self.n_restarts, X_cands.shape[0])
        seed_idxs = jnp.argsort(safe_cand_vals)[-n_restarts:]
        X_seeds = X_cands[seed_idxs]

        X_curr = X_seeds
        for _ in range(max(self.n_discrete_sweeps, 1)):
            if cont_dims:
                X_curr = self._refine_cont(score, X_curr, cont_dims, cat_dims)
            X_curr = self._cat_coord_ascent(score, X_curr, cat_dims, cat_sizes)

        pool = jnp.concatenate([X_seeds, X_curr], axis=0)
        if discrete_cont_dims:
            pool = self._snap_model(space, pool)
        return self._select_best_from_pool(score, pool)

    def _gp_select(self, state, key):
        """Select ``n_parallel`` model-space points via Kriging Believer."""
        X_model, y_std, _, _ = self._model_data(state)
        length_scale = jnp.exp(state.log_length_scale)
        noise = jnp.exp(state.log_noise)
        kernel = self._kernel_for_space(state.space)
        k_params = self._kernel_params(state.logit_mix)
        n_max, n_params = state.X.shape

        key_cand, key_sel = jax.random.split(key)
        U_cands = utils.sobol(
            self.n_candidates, n_params, utils.sobol_shift(key_cand, n_params)
        ).astype(X_model.dtype)
        X_cands = self._uniform_to_model(state.space, U_cands)

        X_ext = jnp.concatenate(
            [X_model, jnp.zeros((self.n_parallel, n_params), dtype=X_model.dtype)],
            axis=0,
        )
        y_ext = jnp.concatenate(
            [y_std, jnp.zeros(self.n_parallel, dtype=y_std.dtype)], axis=0
        )
        mask_ext = jnp.concatenate(
            [state.mask, jnp.zeros(self.n_parallel, dtype=bool)], axis=0
        )

        def hallucinate_step(carry, i):
            X_ext, y_ext, mask_ext, key = carry
            key, key_liar = jax.random.split(key)

            gp = self._fit_surrogate(
                X_ext,
                y_ext,
                mask_ext,
                length_scale,
                noise,
                kernel=kernel,
                kernel_params=k_params,
            )
            best_x = self._maximize_acquisition(gp, X_cands, space=state.space)

            mean_i, std_i = gp.predict(best_x[None])
            y_liar = self.hallucination(mean_i, std_i, key_liar, gp.y_max)
            X_ext = X_ext.at[n_max + i].set(best_x)
            y_ext = y_ext.at[n_max + i].set(y_liar)
            mask_ext = mask_ext.at[n_max + i].set(True)
            return (X_ext, y_ext, mask_ext, key), best_x

        _, xs_raw = jax.lax.scan(
            hallucinate_step,
            (X_ext, y_ext, mask_ext, key_sel),
            jnp.arange(self.n_parallel),
        )
        return xs_raw  # (n_parallel, n_params)

    def get_next_params(self, state, key, params=None, results=None):
        """Select the next batch of ``n_parallel`` candidates.

        Until ``n_warmup`` observations exist, candidates follow the Sobol
        initial design. Afterwards, the GP posterior is used to maximise the
        acquisition function via multi-start box-constrained refinement (with
        exact enumeration or alternating coordinate ascent on categorical dims).
        """
        _, treedef = jax.tree.flatten(
            state.space, is_leaf=lambda x: isinstance(x, sp.Space)
        )

        xs_model = jax.lax.cond(
            state.mask.sum() < self.n_warmup,
            lambda k: self._warmup_select(state),
            lambda k: self._gp_select(state, k),
            key,
        )

        columns = self._from_model_columns(state.space, xs_model)
        return treedef.unflatten(columns)

    def _write_observation_batch(self, state, x_new, results, n):
        """Write n_parallel observations to the padded state buffers starting at slot n.

        Uses fori_loop to avoid unrolling into n_parallel separate cond nodes in the
        XLA graph (prevents linear compile-time growth with n_parallel).
        """
        n_max = state.X.shape[0]
        n_params = state.X.shape[1]
        n_parallel = results.shape[0]

        def body(i, s):
            slot = n + i
            x_row = jax.lax.dynamic_slice(x_new, (i, 0), (1, n_params))
            y_scalar = jax.lax.dynamic_slice(results, (i,), (1,))
            return jax.lax.cond(
                slot < n_max,
                lambda s: s.replace(
                    X=jax.lax.dynamic_update_slice(s.X, x_row, (slot, 0)),
                    y=jax.lax.dynamic_update_slice(s.y, y_scalar, (slot,)),
                    mask=jax.lax.dynamic_update_slice(
                        s.mask, jnp.ones(1, dtype=bool), (slot,)
                    ),
                ),
                lambda s: s,
                s,
            )

        return jax.lax.fori_loop(0, n_parallel, body, state)

    @functools.partial(jax.jit, static_argnums=(0,))
    def update_state(self, state, key, results, params):
        """Record new observations and update the GP hyperparameters.

        Writes the batch of results into the fixed-size state buffers and,
        if ``n_hparam_steps > 0``, runs L-BFGS to tune ``log_length_scale``
        and ``log_noise``.

        Args:
            state: Current :class:`BayesianSearchState`.
            key: PRNG key (unused but kept for API consistency).
            results: Array of shape ``(n_parallel,)`` with observed objective
                values.
            params: Either the batched params pytree returned by
                :meth:`get_next_params` (each leaf shape ``(n_parallel,)``), or
                a raw ``(n_parallel, n_params)`` flat array.
        """
        results = jnp.atleast_1d(jnp.squeeze(results)).astype(state.y.dtype)
        n_parallel = results.shape[0]  # static Python int
        if isinstance(params, jax.Array):
            x_new = jnp.atleast_2d(params)
        else:
            x_new = jnp.atleast_2d(jnp.stack(jax.tree.leaves(params), axis=-1))
        x_new = x_new.astype(state.X.dtype)
        n = state.mask.sum()  # dynamic JAX scalar

        state = self._write_observation_batch(state, x_new, results, n)

        if self.n_hparam_steps > 0:
            log_ls, log_noise, logit_mix = jax.lax.cond(
                n + n_parallel >= 2,
                self._tune_hparams,
                lambda s: (s.log_length_scale, s.log_noise, s.logit_mix),
                state,
            )
            state = state.replace(
                log_length_scale=log_ls,
                log_noise=log_noise,
                logit_mix=logit_mix,
            )
        return state

    def _n_iterations(self, state):
        """Number of optimize iterations derived from buffer capacity and n_parallel.

        Note: int(state.mask.sum()) forces a device sync — acceptable here since
        optimize() is a Python loop.
        """
        remaining = state.X.shape[0] - int(state.mask.sum())
        n_full = remaining // self.n_parallel
        has_overflow = (remaining % self.n_parallel) > 0
        return n_full + (1 if has_overflow else 0)

    def optimize(self, state, key, func, n_iterations=None):
        if n_iterations is None:
            n_iterations = self._n_iterations(state)
        return super().optimize(state, key, func, n_iterations)

    def optimize_scan(self, state, key, func, n_iterations=None):
        if n_iterations is None:
            n_iterations = self._n_iterations(state)
        return super().optimize_scan(state, key, func, n_iterations)
