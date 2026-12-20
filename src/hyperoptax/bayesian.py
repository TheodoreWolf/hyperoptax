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
    """

    X: jax.Array  # (n_max, n_params) padded with zeros
    y: jax.Array  # (n_max,) padded with zeros — raw (un-negated) results
    mask: jax.Array  # (n_max,) bool, True for valid entries
    log_length_scale: jax.Array  # (n_params,) per-dimension ARD length scales
    log_noise: jax.Array  # () observation-noise variance
    sobol_shift: jax.Array  # (n_params,) uint32 shift of the initial design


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

    def best_params(self, state: BayesianSearchState):
        """Return the parameter pytree that achieved the best observed result."""
        if self.maximize:
            best_n = int(jnp.argmax(jnp.where(state.mask, state.y, -jnp.inf)))
        else:
            best_n = int(jnp.argmin(jnp.where(state.mask, state.y, jnp.inf)))
        x_best = state.X[best_n]
        _, treedef = jax.tree.flatten(
            state.space, is_leaf=lambda x: isinstance(x, sp.Space)
        )
        return treedef.unflatten([x_best[i] for i in range(treedef.num_leaves)])

    # ------------------------------------------------------------------
    # Space helpers
    # ------------------------------------------------------------------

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

    def _model_data(self, state: BayesianSearchState):
        """Observations in model space.

        Returns ``(X_unit, y_std, mu, sigma)``: unit-cube inputs, and outputs in
        'higher is better' orientation standardized by ``(y - mu) / sigma``.
        Padded rows hold a valid dummy point and a zero target.
        """
        mask = state.mask
        lowers, _ = self._space_bounds(state.space)
        # Padded rows are zeros, which log spaces cannot map; use a valid point.
        X_unit = self._to_unit(state.space, jnp.where(mask[:, None], state.X, lowers))
        y = self._effective_y(state)
        n = mask.sum()
        mu = jnp.sum(jnp.where(mask, y, 0.0)) / jnp.maximum(n, 1)
        var = jnp.sum(jnp.where(mask, (y - mu) ** 2, 0.0)) / jnp.maximum(n - 1, 1)
        is_spread = var > MIN_STD**2
        sigma = jnp.where(is_spread, jnp.sqrt(jnp.where(is_spread, var, 1.0)), 1.0)
        return X_unit, jnp.where(mask, (y - mu) / sigma, 0.0), mu, sigma

    # ------------------------------------------------------------------
    # GP helpers
    # ------------------------------------------------------------------

    def _effective_y(self, state: BayesianSearchState) -> jax.Array:
        """Return ``y`` in 'higher is better' orientation for GP fitting."""
        return state.y if self.maximize else -state.y

    def _fit_surrogate(self, X, y, mask, length_scale, noise=0.0) -> utils.Surrogate:
        """Fit a GP surrogate with our kernel and jitter."""
        return utils.Surrogate.fit(
            X, y, mask, self.kernel, length_scale, noise=noise, jitter=self.jitter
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
        X_unit, y, mu, sigma = self._model_data(state)
        gp = self._fit_surrogate(
            X_unit,
            y,
            state.mask,
            jnp.exp(state.log_length_scale),
            jnp.exp(state.log_noise),
        )
        mean, std = gp.predict(self._to_unit(state.space, jnp.atleast_2d(X)))
        mean = mean * sigma + mu
        return (mean if self.maximize else -mean), std * sigma

    def _tune_hparams(self, state: BayesianSearchState):
        """Tune ``(log_length_scale, log_noise)`` by floor-projected L-BFGS."""
        X, y, _, _ = self._model_data(state)
        mask = state.mask
        floors = (math.log(MIN_LENGTH_SCALE), math.log(MIN_NOISE))

        def neg_log_posterior(params):
            ls = jnp.exp(jnp.maximum(params[0], floors[0]))
            noise = jnp.exp(jnp.maximum(params[1], floors[1]))
            gp = self._fit_surrogate(X, y, mask, ls, noise)
            loss = gp.neg_log_marginal_likelihood()
            if self.length_scale_prior is not None:
                loss -= jnp.sum(self.length_scale_prior.log_prob(ls))
            if self.noise_prior is not None:
                loss -= self.noise_prior.log_prob(noise)
            return loss

        p0 = (state.log_length_scale, state.log_noise)
        solver = optax.lbfgs(memory_size=self.lbfgs_memory_size)
        v0 = neg_log_posterior(p0)

        def lbfgs_step(carry, _):
            p, s, best_p, best_v = carry
            val, grad = jax.value_and_grad(neg_log_posterior)(p)
            grad_proj = tuple(
                jnp.where((pi <= fl) & (gi > 0.0), 0.0, gi)
                for pi, gi, fl in zip(p, grad, floors)
            )
            u, ns = solver.update(
                grad_proj, s, p, value=val, grad=grad_proj, value_fn=neg_log_posterior
            )
            p_cand = tuple(
                jnp.maximum(pi + ui, fl) for pi, ui, fl in zip(p, u, floors)
            )
            finite = jnp.all(jnp.isfinite(p_cand[0])) & jnp.isfinite(p_cand[1])
            p_next = tuple(
                jnp.where(finite, pc, pb) for pc, pb in zip(p_cand, best_p)
            )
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
        return best_p

    # ------------------------------------------------------------------
    # Parameter selection
    # ------------------------------------------------------------------

    def _warmup_select(self, state):
        """Next ``n_parallel`` rows of the Sobol initial design (unit cube)."""
        design = utils.sobol(
            self.n_warmup + self.n_parallel, state.X.shape[1], state.sobol_shift
        )
        return design[state.mask.sum() + jnp.arange(self.n_parallel)]

    def _refine_box(self, neg_acq, X_seeds):
        """Refine seed points in ``[0, 1]^D`` via box-projected cosine-decayed Adam."""
        sched = optax.cosine_decay_schedule(
            self.acq_learning_rate, max(self.n_lbfgs_steps, 1), alpha=0.02
        )
        solver = optax.adam(sched)

        def adam_step(carry, _):
            x, s = carry
            grad = jax.grad(neg_acq)(x)
            updates, new_s = solver.update(grad, s, x)
            return (jnp.clip(optax.apply_updates(x, updates), 0.0, 1.0), new_s), None

        def refine(x0):
            (x_refined, _), _ = jax.lax.scan(
                adam_step, (x0, solver.init(x0)), None, length=self.n_lbfgs_steps
            )
            return x_refined

        return jax.vmap(refine)(X_seeds)

    def _maximize_acquisition(self, gp: utils.Surrogate, X_cands: jax.Array):
        """Multi-start argmax of ``self.acquisition`` on ``gp`` in ``[0, 1]^D``."""

        def score(X):
            mean, std = gp.predict(X)
            return self.acquisition(mean, std, y_max=gp.y_max)

        cand_vals = score(X_cands)
        valid_cands = jnp.all(jnp.isfinite(X_cands), axis=-1) & jnp.isfinite(cand_vals)
        safe_cand_vals = jnp.where(valid_cands, cand_vals, -jnp.inf)
        n_restarts = min(self.n_restarts, X_cands.shape[0])
        seed_idxs = jnp.argsort(safe_cand_vals)[-n_restarts:]
        X_seeds = X_cands[seed_idxs]

        X_refined = self._refine_box(lambda x: -score(x[None])[0], X_seeds)
        pool = jnp.concatenate([X_seeds, X_refined], axis=0)
        finite_pts = jnp.all(jnp.isfinite(pool), axis=-1)
        safe_pool = jnp.where(finite_pts[:, None], pool, 0.0)
        vals = score(safe_pool)
        valid = finite_pts & jnp.isfinite(vals)
        best = safe_pool[jnp.argmax(jnp.where(valid, vals, -jnp.inf))]
        return jnp.where(jnp.any(valid), best, jnp.full_like(best, jnp.nan))

    def _gp_select(self, state, key):
        """Select ``n_parallel`` unit-cube points via Kriging Believer hallucination."""
        X_unit, y_std, _, _ = self._model_data(state)
        length_scale = jnp.exp(state.log_length_scale)
        noise = jnp.exp(state.log_noise)
        n_max, n_params = state.X.shape

        key_cand, key_sel = jax.random.split(key)
        X_cands = utils.sobol(
            self.n_candidates, n_params, utils.sobol_shift(key_cand, n_params)
        ).astype(X_unit.dtype)

        X_ext = jnp.concatenate(
            [X_unit, jnp.zeros((self.n_parallel, n_params), dtype=X_unit.dtype)],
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

            gp = self._fit_surrogate(X_ext, y_ext, mask_ext, length_scale, noise)
            best_x = self._maximize_acquisition(gp, X_cands)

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
        acquisition function via multi-start box-constrained refinement.
        """
        leaves = jax.tree.leaves(state.space, is_leaf=lambda x: isinstance(x, sp.Space))
        _, treedef = jax.tree.flatten(
            state.space, is_leaf=lambda x: isinstance(x, sp.Space)
        )

        xs_unit = jax.lax.cond(
            state.mask.sum() < self.n_warmup,
            lambda k: self._warmup_select(state),
            lambda k: self._gp_select(state, k),
            key,
        )

        columns = [
            leaf.transform(leaf.from_unit(xs_unit[:, i]))
            for i, leaf in enumerate(leaves)
        ]
        # The GP may run in float64; the objective always receives float32.
        xs_out = jnp.stack(
            [
                x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x
                for x in columns
            ],
            axis=-1,
        )  # (n_parallel, n_params)

        return treedef.unflatten([xs_out[:, i] for i in range(treedef.num_leaves)])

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
            x_new = jnp.stack(jax.tree.leaves(params), axis=-1)
        x_new = x_new.astype(state.X.dtype)
        n = state.mask.sum()  # dynamic JAX scalar

        state = self._write_observation_batch(state, x_new, results, n)

        if self.n_hparam_steps > 0:
            log_ls, log_noise = jax.lax.cond(
                n + n_parallel >= 2,
                self._tune_hparams,
                lambda s: (s.log_length_scale, s.log_noise),
                state,
            )
            state = state.replace(log_length_scale=log_ls, log_noise=log_noise)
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
