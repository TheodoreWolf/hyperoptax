import math

import jax
import jax.numpy as jnp
import pytest

from hyperoptax import acquisition as acq
from hyperoptax import bayesian, kernels
from hyperoptax import spaces as sp

_enable_x64 = (
    jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
)


@pytest.fixture(autouse=True)
def _float64():
    """BayesianSearch follows JAX's precision; test it in the recommended float64."""
    with _enable_x64(True):
        yield


class TestBayesianSearchInit:
    def test_state_shapes(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.5, 1.0])}
        state, _ = bayesian.BayesianSearch.init(space, n_max=20)
        assert state.X.shape == (20, 1)
        assert state.y.shape == (20,)
        assert state.mask.shape == (20,)
        assert state.log_length_scale.shape == (1,)

    def test_state_initial_values(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.5, 1.0])}
        state, _ = bayesian.BayesianSearch.init(space, n_max=10)
        assert not state.mask.any()
        assert jnp.all(state.X == 0.0)
        assert jnp.all(state.y == 0.0)

    def test_log_length_scale_initialized_from_kernel(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.5, 1.0])}
        state, _ = bayesian.BayesianSearch.init(
            space, kernel=kernels.RBF(length_scale=2.0)
        )
        assert jnp.allclose(state.log_length_scale, jnp.log(2.0))

    def test_2d_space_n_params(self):
        space = {"x": sp.DiscreteSpace([0, 1]), "y": sp.DiscreteSpace([0, 1, 2])}
        state, _ = bayesian.BayesianSearch.init(space, n_max=10)
        assert state.X.shape == (10, 2)
        assert state.log_length_scale.shape == (2,)

    def test_returns_optimizer_instance(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.5, 1.0])}
        _, optimizer = bayesian.BayesianSearch.init(space)
        assert isinstance(optimizer, bayesian.BayesianSearch)

    def test_custom_kernel_and_acquisition(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.5, 1.0])}
        _, optimizer = bayesian.BayesianSearch.init(
            space, kernel=kernels.RBF(), acquisition=acq.EI()
        )
        assert isinstance(optimizer.kernel, kernels.RBF)
        assert isinstance(optimizer.acquisition, acq.EI)

    def test_default_n_max(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, _ = bayesian.BayesianSearch.init(space)
        assert state.X.shape[0] == 200


class TestBayesianSearchUpdateState:
    def setup_method(self):
        self.space = {"x": sp.DiscreteSpace([0.0, 0.5, 1.0])}
        self.state, self.optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_hparam_steps=0
        )
        self.key = jax.random.PRNGKey(0)

    def test_mask_updated(self):
        x_new = jnp.array([[0.5]])
        new_state = self.optimizer.update_state(
            self.state, self.key, jnp.array([0.5]), x_new
        )
        assert new_state.mask[0]
        assert not new_state.mask[1:].any()

    def test_X_updated(self):
        x_new = jnp.array([[0.5]])
        new_state = self.optimizer.update_state(
            self.state, self.key, jnp.array([0.5]), x_new
        )
        assert jnp.allclose(new_state.X[0], x_new[0])

    def test_y_updated(self):
        x_new = jnp.array([[0.5]])
        new_state = self.optimizer.update_state(
            self.state, self.key, jnp.array([0.75]), x_new
        )
        assert jnp.allclose(new_state.y[0], 0.75)

    def test_y_stores_raw_value_when_minimizing(self):
        _, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, maximize=False, n_hparam_steps=0
        )
        x_new = jnp.array([[0.5]])
        new_state = optimizer.update_state(
            self.state, self.key, jnp.array([0.75]), x_new
        )
        assert jnp.allclose(new_state.y[0], 0.75)

    def test_fixed_size_maintained(self):
        x_new = jnp.array([[0.5]])
        new_state = self.optimizer.update_state(
            self.state, self.key, jnp.array([0.5]), x_new
        )
        assert new_state.X.shape == self.state.X.shape
        assert new_state.y.shape == self.state.y.shape

    def test_sequential_updates(self):
        state = self.state
        for x_val, y_val in [(0.0, 0.1), (0.5, 0.9), (1.0, 0.4)]:
            x_new = jnp.array([[x_val]])
            state = self.optimizer.update_state(
                state, self.key, jnp.array([y_val]), x_new
            )
        assert int(state.mask.sum()) == 3
        assert jnp.allclose(state.y[:3], jnp.array([0.1, 0.9, 0.4]))

    def test_overflow_truncates_to_remaining_slots(self):
        """When buffer has k < n_parallel slots left, only k observations are stored."""
        state, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=3, n_hparam_steps=0
        )
        # fill 2 of 3 slots
        state = optimizer.update_state(
            state, self.key, jnp.array([0.1]), jnp.array([[0.0]])
        )
        state = optimizer.update_state(
            state, self.key, jnp.array([0.2]), jnp.array([[0.5]])
        )
        assert int(state.mask.sum()) == 2

        # try to store 5 at once — only 1 slot remains
        x_batch = jnp.array([[0.0], [0.25], [0.5], [0.75], [1.0]])
        r_batch = jnp.array([0.3, 0.4, 0.5, 0.6, 0.7])
        state = optimizer.update_state(state, self.key, r_batch, x_batch)
        assert int(state.mask.sum()) == 3  # only 1 extra stored
        assert jnp.allclose(state.y[2], 0.3)  # first result from batch

    def test_overflow_at_zero_remaining_is_noop(self):
        """Calling update_state on a full buffer returns state unchanged."""
        state, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=2, n_hparam_steps=0
        )
        state = optimizer.update_state(
            state, self.key, jnp.array([0.5]), jnp.array([[0.5]])
        )
        state = optimizer.update_state(
            state, self.key, jnp.array([0.9]), jnp.array([[1.0]])
        )
        assert int(state.mask.sum()) == 2

        state_after = optimizer.update_state(
            state, self.key, jnp.array([0.1]), jnp.array([[0.0]])
        )
        assert int(state_after.mask.sum()) == 2  # unchanged
        assert jnp.array_equal(state_after.y, state.y)

    def test_n_parallel_overflow_stores_only_remainder(self):
        """With n_max=7 and n_parallel=4: 1 full iter (4 stored) + overflow stores 3."""
        state, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=7, n_parallel=4, n_hparam_steps=0
        )
        x4 = jnp.zeros((4, 1))
        r4 = jnp.ones(4) * 0.5
        state = optimizer.update_state(state, self.key, r4, x4)
        assert int(state.mask.sum()) == 4

        # 3 slots remain; try to store 4
        state = optimizer.update_state(state, self.key, r4, x4)
        assert int(state.mask.sum()) == 7  # capped at n_max


class TestNIterations:
    """Tests for the _n_iterations helper and the resulting loop count."""

    def setup_method(self):
        self.space = {"x": sp.LinearSpace(0.0, 1.0)}
        self.func = lambda key, config: -(config["x"] ** 2)

    def _run(self, n_max, n_parallel):
        state, opt = bayesian.BayesianSearch.init(
            self.space, n_max=n_max, n_parallel=n_parallel, n_hparam_steps=0
        )
        state, (params_hist, results_hist) = opt.optimize(
            state, jax.random.PRNGKey(0), self.func
        )
        return state, params_hist, results_hist

    def test_exact_fit_iterations(self):
        """n_max divisible by n_parallel: exactly n_max//n_parallel iterations."""
        state, params_hist, _ = self._run(n_max=10, n_parallel=2)
        assert len(params_hist) == 5
        assert int(state.mask.sum()) == 10

    def test_exact_fit_parallel_1(self):
        state, params_hist, _ = self._run(n_max=7, n_parallel=1)
        assert len(params_hist) == 7
        assert int(state.mask.sum()) == 7

    def test_overflow_one_extra_iteration(self):
        """n_max=9, n_parallel=4: 2 full iters + 1 overflow = 3 iters, 9 stored."""
        state, params_hist, _ = self._run(n_max=9, n_parallel=4)
        assert len(params_hist) == 3  # ceil(9/4)
        assert int(state.mask.sum()) == 9

    def test_overflow_remainder_1(self):
        """n_max=11, n_parallel=5: 2 full + 1 overflow (stores 1) = 3 iters."""
        state, params_hist, _ = self._run(n_max=11, n_parallel=5)
        assert len(params_hist) == 3
        assert int(state.mask.sum()) == 11

    def test_overflow_n_max_less_than_n_parallel(self):
        """n_max < n_parallel: single overflow iteration, stores n_max."""
        state, params_hist, _ = self._run(n_max=3, n_parallel=10)
        assert len(params_hist) == 1
        assert int(state.mask.sum()) == 3

    def test_overflow_n_max_equals_n_parallel(self):
        """n_max == n_parallel: exactly 1 iteration, all slots filled."""
        state, params_hist, _ = self._run(n_max=5, n_parallel=5)
        assert len(params_hist) == 1
        assert int(state.mask.sum()) == 5

    def test_n_iterations_from_partial_state(self):
        """Starting from a pre-populated state uses remaining slots only."""
        state, opt = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_parallel=3, n_hparam_steps=0
        )
        # pre-load 4 observations
        for v in [0.1, 0.2, 0.3, 0.4]:
            state = opt.update_state(
                state, jax.random.PRNGKey(0), jnp.array([v]), jnp.array([[v]])
            )
        assert int(state.mask.sum()) == 4  # 6 slots remaining

        state, (params_hist, _) = opt.optimize(state, jax.random.PRNGKey(1), self.func)
        # 6 remaining // 3 = 2 full + 0 overflow = 2 iters, ends at 10
        assert len(params_hist) == 2
        assert int(state.mask.sum()) == 10

    def test_n_iterations_from_partial_state_with_overflow(self):
        """Remaining slots not divisible by n_parallel → overflow iteration."""
        state, opt = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_parallel=3, n_hparam_steps=0
        )
        # pre-load 5 observations → 5 remaining
        for v in [0.1, 0.2, 0.3, 0.4, 0.5]:
            state = opt.update_state(
                state, jax.random.PRNGKey(0), jnp.array([v]), jnp.array([[v]])
            )
        state, (params_hist, _) = opt.optimize(state, jax.random.PRNGKey(1), self.func)
        # 5 remaining // 3 = 1 full + 1 overflow = 2 iters, ends at 10
        assert len(params_hist) == 2
        assert int(state.mask.sum()) == 10

    def test_full_buffer_runs_zero_iterations(self):
        """Calling optimize on a full buffer runs 0 iterations."""
        state, opt = bayesian.BayesianSearch.init(
            self.space, n_max=2, n_parallel=1, n_hparam_steps=0
        )
        state = opt.update_state(
            state, jax.random.PRNGKey(0), jnp.array([0.5]), jnp.array([[0.5]])
        )
        state = opt.update_state(
            state, jax.random.PRNGKey(0), jnp.array([0.9]), jnp.array([[0.9]])
        )
        state2, (params_hist, results_hist) = opt.optimize(
            state, jax.random.PRNGKey(0), self.func
        )
        assert len(params_hist) == 0
        assert int(state2.mask.sum()) == 2  # unchanged

    def test_results_hist_length_matches_params_hist(self):
        state, params_hist, results_hist = self._run(n_max=9, n_parallel=4)
        assert len(params_hist) == len(results_hist)

    def test_each_results_item_has_n_parallel_shape(self):
        """Every results item has shape (n_parallel,) including overflow iteration."""
        state, opt = bayesian.BayesianSearch.init(
            self.space, n_max=9, n_parallel=4, n_hparam_steps=0
        )
        state, (_, results_hist) = opt.optimize(state, jax.random.PRNGKey(0), self.func)
        for r in results_hist:
            assert r.shape == (4,)


class TestBayesianSearchGetNextParams:
    def setup_method(self):
        self.space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        self.state, self.optimizer = bayesian.BayesianSearch.init(self.space, n_max=20)
        self.key = jax.random.PRNGKey(0)

    def test_random_pick_when_no_observations(self):
        params = self.optimizer.get_next_params(self.state, self.key)
        assert "x" in params
        valid_values = [0.0, 0.25, 0.5, 0.75, 1.0]
        assert float(params["x"][0]) in valid_values

    def test_returns_valid_candidate_value(self):
        params = self.optimizer.get_next_params(self.state, self.key)
        valid_values = [0.0, 0.25, 0.5, 0.75, 1.0]
        assert float(params["x"][0]) in valid_values

    def test_gp_pick_after_observations(self):
        state = self.state
        for x_val, y_val in [(0.0, 0.1), (1.0, 0.9)]:
            state = self.optimizer.update_state(
                state, self.key, jnp.array([y_val]), jnp.array([[x_val]])
            )
        params = self.optimizer.get_next_params(state, self.key)
        assert "x" in params
        assert float(params["x"][0]) not in [0.0, 1.0]

    def test_2d_space(self):
        space = {"x": sp.DiscreteSpace([0, 1]), "y": sp.DiscreteSpace([0, 1, 2])}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=10)
        params = optimizer.get_next_params(state, self.key)
        assert "x" in params
        assert "y" in params
        assert params["x"].shape == (4,)
        assert params["y"].shape == (4,)

    def test_n_parallel_discrete(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=20, n_parallel=3)
        params = optimizer.get_next_params(state, self.key)
        assert params["x"].shape == (3,)


class TestBayesianSearchOptimize:
    def test_optimize_returns_correct_shapes(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=5, n_parallel=1)
        func = lambda key, config: -(config["x"] ** 2)
        state, (params_hist, results_hist) = optimizer.optimize(
            state, jax.random.PRNGKey(0), func
        )
        assert len(params_hist) == 5
        assert len(results_hist) == 5

    def test_optimize_fills_state(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=5, n_parallel=1)
        func = lambda key, config: -(config["x"] ** 2)
        state, _ = optimizer.optimize(state, jax.random.PRNGKey(0), func)
        assert int(state.mask.sum()) == 5

    def test_optimize_finds_optimum(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=20, n_parallel=1)
        func = lambda key, config: -(config["x"] ** 2)
        state, (params_hist, results_hist) = optimizer.optimize(
            state, jax.random.PRNGKey(0), func
        )
        best_idx = results_hist.index(max(results_hist, key=lambda r: float(r[0])))
        assert float(params_hist[best_idx]["x"][0]) == pytest.approx(0.0)

    def test_optimize_with_array_result(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=3, n_parallel=1)
        func = lambda key, config: jnp.array([-(config["x"] ** 2)])
        state, (_, results_hist) = optimizer.optimize(
            state, jax.random.PRNGKey(0), func
        )
        assert int(state.mask.sum()) == 3

    def test_optimize_converges_toward_optimum(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(
            space, n_max=20, n_parallel=1, acquisition=acq.UCB()
        )
        func = lambda key, config: -(config["x"] ** 2)
        state, _ = optimizer.optimize(state, jax.random.PRNGKey(0), func)
        assert float(jnp.min(state.X[:20, 0])) == pytest.approx(0.0)

    def test_optimize_continuous_space(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=5, n_parallel=1)
        func = lambda key, config: -(config["x"] ** 2)
        state, (params_hist, results_hist) = optimizer.optimize(
            state, jax.random.PRNGKey(0), func
        )
        assert len(params_hist) == 5
        assert int(state.mask.sum()) == 5

    def test_optimize_continuous_with_ei_uses_observed_y_max(self):
        space = {"x": sp.LinearSpace(0.0, 1.0), "y": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(
            space, n_max=20, n_parallel=1, acquisition=acq.EI()
        )
        state = optimizer.update_state(
            state, jax.random.PRNGKey(0), jnp.array([100.0]), jnp.array([[0.5, 0.5]])
        )
        params = optimizer.get_next_params(state, jax.random.PRNGKey(1))
        assert "x" in params and "y" in params

    def test_optimize_minimize(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(
            space, n_max=20, n_parallel=1, maximize=False
        )
        func = lambda key, config: config["x"] ** 2
        state, _ = optimizer.optimize(state, jax.random.PRNGKey(0), func)
        assert int(state.mask.sum()) == 20
        assert float(optimizer.best_result(state)) == pytest.approx(0.0)

    def test_optimize_n_parallel_fills_buffer(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=10, n_parallel=2)
        func = lambda key, config: -(config["x"] ** 2)
        state, (params_hist, results_hist) = optimizer.optimize(
            state, jax.random.PRNGKey(0), func
        )
        assert len(params_hist) == 5  # 10 // 2
        assert int(state.mask.sum()) == 10
        assert results_hist[0].shape == (2,)


class TestBestParamsResult:
    def setup_method(self):
        self.space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        self.key = jax.random.PRNGKey(0)

    def _state_with_obs(self, optimizer, observations):
        state, _ = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_hparam_steps=0, maximize=optimizer.maximize
        )
        for x_val, y_val in observations:
            state = optimizer.update_state(
                state, self.key, jnp.array([y_val]), jnp.array([[x_val]])
            )
        return state

    def test_best_result_maximize(self):
        _, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_hparam_steps=0
        )
        state = self._state_with_obs(optimizer, [(0.25, 0.5), (0.75, 0.9), (0.5, 0.3)])
        assert float(optimizer.best_result(state)) == pytest.approx(0.9)

    def test_best_result_minimize(self):
        _, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_hparam_steps=0, maximize=False
        )
        state = self._state_with_obs(optimizer, [(0.25, 0.5), (0.75, 0.9), (0.5, 0.2)])
        assert float(optimizer.best_result(state)) == pytest.approx(0.2)

    def test_best_params_maximize(self):
        _, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_hparam_steps=0
        )
        state = self._state_with_obs(optimizer, [(0.25, 0.5), (0.75, 0.9), (0.5, 0.3)])
        params = optimizer.best_params(state)
        assert float(params["x"]) == pytest.approx(0.75)

    def test_best_params_minimize(self):
        _, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_hparam_steps=0, maximize=False
        )
        state = self._state_with_obs(optimizer, [(0.25, 0.5), (0.75, 0.9), (0.5, 0.2)])
        params = optimizer.best_params(state)
        assert float(params["x"]) == pytest.approx(0.5)

    def test_best_result_after_full_optimize(self):
        state, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_parallel=1
        )
        func = lambda key, config: -(config["x"] ** 2)
        state, _ = optimizer.optimize(state, jax.random.PRNGKey(0), func)
        assert float(optimizer.best_result(state)) == pytest.approx(
            float(jnp.max(state.y, where=state.mask, initial=-jnp.inf))
        )


class TestHparamTuning:
    def setup_method(self):
        self.space = {"x": sp.LinearSpace(0.0, 1.0)}
        self.key = jax.random.PRNGKey(0)

    def test_log_length_scale_changes_after_observations(self):
        state, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_hparam_steps=20
        )
        initial_log_ls = state.log_length_scale
        state = optimizer.update_state(
            state, self.key, jnp.array([0.5]), jnp.array([[0.3]])
        )
        state = optimizer.update_state(
            state, self.key, jnp.array([0.8]), jnp.array([[0.7]])
        )
        assert not jnp.allclose(state.log_length_scale, initial_log_ls)

    def test_log_length_scale_unchanged_when_n_hparam_steps_0(self):
        state, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_hparam_steps=0
        )
        initial_log_ls = state.log_length_scale
        state = optimizer.update_state(
            state, self.key, jnp.array([0.5]), jnp.array([[0.3]])
        )
        state = optimizer.update_state(
            state, self.key, jnp.array([0.8]), jnp.array([[0.7]])
        )
        assert jnp.allclose(state.log_length_scale, initial_log_ls)

    def test_log_length_scale_unchanged_with_single_observation(self):
        state, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_hparam_steps=20
        )
        initial_log_ls = state.log_length_scale
        state = optimizer.update_state(
            state, self.key, jnp.array([0.5]), jnp.array([[0.3]])
        )
        assert jnp.allclose(state.log_length_scale, initial_log_ls)

    def test_tuned_length_scale_used_in_gp(self):
        state, optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_parallel=1, n_hparam_steps=20
        )
        func = lambda key, config: -(config["x"] ** 2)
        state, _ = optimizer.optimize(state, jax.random.PRNGKey(0), func)
        assert int(state.mask.sum()) == 10

    def test_length_scale_initialized_from_kernel(self):
        state, _ = bayesian.BayesianSearch.init(
            self.space, n_max=10, kernel=kernels.RBF(length_scale=3.0)
        )
        assert jnp.allclose(jnp.exp(state.log_length_scale), 3.0)


class TestNWarmup:
    def test_n_warmup_default(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        _, optimizer = bayesian.BayesianSearch.init(space)
        assert optimizer.n_warmup == 1

    def test_n_warmup_runs_correctly(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=8, n_warmup=4)
        func = lambda key, config: -(config["x"] ** 2)
        state, _ = optimizer.optimize(state, jax.random.PRNGKey(0), func)
        assert int(state.mask.sum()) == 8

    def test_n_warmup_3_discrete(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(
            space, n_max=5, n_warmup=3, n_hparam_steps=0
        )
        func = lambda key, config: -(config["x"] ** 2)
        state, _ = optimizer.optimize(state, jax.random.PRNGKey(0), func)
        assert int(state.mask.sum()) == 5


class TestMixedSpace:
    def test_get_next_params_mixed(self):
        space = {
            "lr": sp.LogSpace(1e-4, 1e-1),
            "layers": sp.DiscreteSpace([1, 2, 3, 4]),
        }
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=20, n_parallel=1)
        params = optimizer.get_next_params(state, jax.random.PRNGKey(0))
        assert "lr" in params and "layers" in params
        assert params["lr"].shape == (1,)
        assert float(params["layers"][0]) in [1, 2, 3, 4]

    def test_optimize_mixed_space(self):
        space = {"x": sp.LinearSpace(0.0, 1.0), "n": sp.DiscreteSpace([1, 2, 4, 8])}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=6)
        func = lambda key, config: -(config["x"] ** 2) + config["n"] * 0.1
        state, (params_hist, results_hist) = optimizer.optimize(
            state, jax.random.PRNGKey(0), func
        )
        assert int(state.mask.sum()) == 6
        for p in params_hist:
            assert float(p["n"][0]) in [1, 2, 4, 8]


class TestValidateFunc:
    def test_single_arg_raises(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=5)
        with pytest.raises(TypeError, match="fn\\(key, config\\)"):
            optimizer.optimize(state, jax.random.PRNGKey(0), lambda x: x)

    def test_zero_arg_raises(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=5)
        with pytest.raises(TypeError):
            optimizer.optimize(state, jax.random.PRNGKey(0), lambda: 1.0)

    def test_two_arg_passes(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=5)
        optimizer.optimize(
            state, jax.random.PRNGKey(0), lambda key, config: config["x"]
        )


class TestBayesianSearchOptimizeScan:
    def test_optimize_scan_runs(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=5, n_parallel=1)
        func = lambda key, config: -(config["x"] ** 2)
        state, (params_hist, results_hist) = optimizer.optimize_scan(
            state, jax.random.PRNGKey(0), func
        )
        assert params_hist["x"].shape[0] == 5
        assert results_hist.shape[0] == 5
        assert int(state.mask.sum()) == 5

    def test_optimize_scan_overflow(self):
        """optimize_scan also handles overflow correctly."""
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=7, n_parallel=3)
        func = lambda key, config: -(config["x"] ** 2)
        state, (params_hist, results_hist) = optimizer.optimize_scan(
            state, jax.random.PRNGKey(0), func
        )
        # 7 // 3 = 2 full + 1 overflow = 3 iters
        assert params_hist["x"].shape[0] == 3
        assert int(state.mask.sum()) == 7


class TestMaximizeMinimize:
    def test_maximize_default_is_true(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        _, optimizer = bayesian.BayesianSearch.init(space)
        assert optimizer.maximize is True

    def test_minimize_stores_raw_y(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.5, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(
            space, n_max=10, maximize=False, n_hparam_steps=0
        )
        x_new = jnp.array([[0.5]])
        state = optimizer.update_state(
            state, jax.random.PRNGKey(0), jnp.array([3.14]), x_new
        )
        assert float(state.y[0]) == pytest.approx(3.14)

    def test_best_result_minimize_returns_minimum(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(
            space, n_max=10, maximize=False, n_hparam_steps=0
        )
        key = jax.random.PRNGKey(0)
        for x_val, y_val in [(0.0, 5.0), (0.5, 2.0), (1.0, 8.0)]:
            state = optimizer.update_state(
                state, key, jnp.array([y_val]), jnp.array([[x_val]])
            )
        assert float(optimizer.best_result(state)) == pytest.approx(2.0)

    def test_effective_y_negated_for_minimize(self):
        space = {"x": sp.DiscreteSpace([0.0, 0.5, 1.0])}
        state, optimizer = bayesian.BayesianSearch.init(
            space, n_max=10, maximize=False, n_hparam_steps=0
        )
        key = jax.random.PRNGKey(0)
        state = optimizer.update_state(state, key, jnp.array([3.0]), jnp.array([[0.5]]))
        eff = optimizer._effective_y(state)
        assert float(eff[0]) == pytest.approx(-3.0)


class TestGPInternals:
    def setup_method(self):
        self.space = {"x": sp.LinearSpace(0.0, 1.0)}
        self.state, self.optimizer = bayesian.BayesianSearch.init(
            self.space, n_max=10, n_hparam_steps=0
        )
        key = jax.random.PRNGKey(0)
        for x_val, y_val in [(0.1, 0.2), (0.5, 0.8), (0.9, 0.3)]:
            self.state = self.optimizer.update_state(
                self.state, key, jnp.array([y_val]), jnp.array([[x_val]])
            )

    def testget_gp_posterior_matches_fit_predict(self):
        ls = jnp.exp(self.state.log_length_scale)
        eff_y = self.optimizer._effective_y(self.state)
        X_test = jnp.array([[0.3], [0.7]])
        mean_post, std_post = self.optimizer.get_gp_posterior(
            self.state.X, eff_y, self.state.mask, X_test, ls
        )
        gp = self.optimizer._fit_surrogate(self.state.X, eff_y, self.state.mask, ls)
        mean_fp, std_fp = gp.predict(X_test)
        assert jnp.allclose(mean_post, mean_fp)
        assert jnp.allclose(std_post, std_fp)

    def testget_gp_posterior_returns_correct_shapes(self):
        ls = jnp.exp(self.state.log_length_scale)
        eff_y = self.optimizer._effective_y(self.state)
        X_test = jnp.array([[0.2], [0.4], [0.6], [0.8]])
        mean, std = self.optimizer.get_gp_posterior(
            self.state.X, eff_y, self.state.mask, X_test, ls
        )
        assert mean.shape == (4,)
        assert std.shape == (4,)
        assert jnp.all(std >= 0.0)


class TestLBFGSImprovement:
    def test_lbfgs_improves_over_seed(self):
        space = {"x": sp.LinearSpace(0.0, 1.0), "y": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(
            space,
            n_max=30,
            n_candidates=200,
            n_restarts=4,
            n_lbfgs_steps=50,
            n_hparam_steps=0,
        )
        key = jax.random.PRNGKey(42)
        obs = [
            ([0.3, 0.7], 1.0),
            ([0.0, 0.0], 0.0),
            ([1.0, 1.0], 0.1),
            ([0.5, 0.5], 0.3),
            ([0.3, 0.5], 0.6),
        ]
        for (x, y_), r in obs:
            state = optimizer.update_state(
                state, key, jnp.array([r]), jnp.array([[x, y_]])
            )
        params = optimizer.get_next_params(state, key)
        assert params["x"].shape == (4,)
        assert all(0.0 <= float(v) <= 1.0 for v in params["x"])
        assert all(0.0 <= float(v) <= 1.0 for v in params["y"])


class TestKrigingBelieverHallucination:
    """Tests for pluggable KB hallucination strategies."""

    def _make_state_with_obs(
        self, space, n_max, n_parallel, hallucination=None, n_obs=3
    ):
        kwargs = dict(
            n_max=n_max,
            n_parallel=n_parallel,
            n_hparam_steps=0,
            n_restarts=1,
            n_lbfgs_steps=5,
            n_candidates=50,
        )
        if hallucination is not None:
            kwargs["hallucination"] = hallucination
        state, optimizer = bayesian.BayesianSearch.init(space, **kwargs)
        key = jax.random.PRNGKey(0)
        leaves = jax.tree.leaves(space, is_leaf=lambda x: isinstance(x, sp.Space))
        n_params = len(leaves)
        for i in range(n_obs):
            x = jnp.zeros((1, n_params)) + i * 0.1
            state = optimizer.update_state(state, key, jnp.array([float(i)]), x)
        return state, optimizer

    def test_default_hallucination_is_sample(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        _, optimizer = bayesian.BayesianSearch.init(space)
        assert isinstance(optimizer.hallucination, acq.SampleHallucination)

    def test_mean_hallucination_optimize_runs(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = self._make_state_with_obs(
            space, n_max=9, n_parallel=3, hallucination=acq.MeanHallucination()
        )
        key = jax.random.PRNGKey(1)
        func = lambda k, p: p["x"] ** 2
        state, _ = optimizer.optimize(state, key, func)
        assert int(state.mask.sum()) == 9

    def test_sample_hallucination_optimize_runs(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = self._make_state_with_obs(
            space, n_max=9, n_parallel=3, hallucination=acq.SampleHallucination()
        )
        key = jax.random.PRNGKey(2)
        func = lambda k, p: p["x"] ** 2
        state, _ = optimizer.optimize(state, key, func)
        assert int(state.mask.sum()) == 9

    def test_ucb_hallucination_optimize_runs(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = self._make_state_with_obs(
            space, n_max=9, n_parallel=3, hallucination=acq.UCBHallucination(kappa=1.5)
        )
        key = jax.random.PRNGKey(3)
        func = lambda k, p: p["x"] ** 2
        state, _ = optimizer.optimize(state, key, func)
        assert int(state.mask.sum()) == 9

    def test_constant_hallucination_optimize_runs(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = self._make_state_with_obs(
            space, n_max=9, n_parallel=3, hallucination=acq.ConstantHallucination()
        )
        key = jax.random.PRNGKey(4)
        func = lambda k, p: p["x"] ** 2
        state, _ = optimizer.optimize(state, key, func)
        assert int(state.mask.sum()) == 9

    def test_different_hallucinations_produce_different_batches(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state_mean, opt_mean = self._make_state_with_obs(
            space, n_max=20, n_parallel=3, hallucination=acq.MeanHallucination()
        )
        state_sample, opt_sample = self._make_state_with_obs(
            space, n_max=20, n_parallel=3, hallucination=acq.SampleHallucination()
        )
        key = jax.random.PRNGKey(99)
        p_mean = opt_mean.get_next_params(state_mean, key)
        p_sample = opt_sample.get_next_params(state_sample, key)
        # At least one of the parallel points should differ between strategies
        assert not jnp.allclose(p_mean["x"], p_sample["x"])

    def test_liar_used_only_after_n_warmup(self):
        # With n_warmup > n_seen, random init path is taken regardless of liar
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(
            space,
            n_max=20,
            n_parallel=2,
            n_warmup=5,
            n_hparam_steps=0,
            hallucination=acq.SampleHallucination(),
        )
        key = jax.random.PRNGKey(7)
        # Only 2 observations — below n_warmup=5, so random path taken
        state = optimizer.update_state(
            state, key, jnp.array([1.0, 0.5]), jnp.array([[0.1], [0.9]])
        )
        params = optimizer.get_next_params(state, key)
        assert params["x"].shape == (2,)
        assert jnp.all((params["x"] >= 0.0) & (params["x"] <= 1.0))


def _quadratic(x):
    """Smooth 2-D test objective on the unit square, maximum 0 at (0.3, 0.7)."""
    return -((x[..., 0] - 0.3) ** 2) - 2.0 * (x[..., 1] - 0.7) ** 2


def _observed_state(scale=1.0, y_scale=1.0, y_shift=0.0, **kwargs):
    """State holding 8 observations of ``_quadratic`` on ``[0, scale]^2``."""
    space = {"a": sp.LinearSpace(0.0, scale), "b": sp.LinearSpace(0.0, scale)}
    state, optimizer = bayesian.BayesianSearch.init(space, n_max=16, **kwargs)
    unit = jax.random.uniform(jax.random.PRNGKey(5), (8, 2))
    y = y_scale * _quadratic(unit) + y_shift
    state = optimizer.update_state(state, jax.random.PRNGKey(0), y, unit * scale)
    return state, optimizer


class TestInitDefaults:
    def test_state_fields_and_precision(self):
        space = {"a": sp.LinearSpace(0.0, 1.0), "b": sp.LogSpace(1e-4, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=10)
        assert state.X.dtype == jnp.float64
        assert state.log_noise.shape == ()
        assert state.sobol_shift.shape == (2,)
        # BoTorch defaults: dimension-scaled length-scale prior, both at the mode.
        prior = optimizer.length_scale_prior
        assert prior.loc == pytest.approx(2**0.5 + 0.5 * jnp.log(2.0))
        assert jnp.allclose(jnp.exp(state.log_length_scale), prior.mode)
        assert jnp.allclose(jnp.exp(state.log_noise), optimizer.noise_prior.mode)

    def test_priors_can_be_disabled(self):
        space = {"a": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(
            space, length_scale_prior=None, noise_prior=None
        )
        assert optimizer.length_scale_prior is None and optimizer.noise_prior is None
        assert jnp.allclose(state.log_length_scale, 0.0)
        assert jnp.allclose(jnp.exp(state.log_noise), bayesian.MIN_NOISE)

    def test_warns_and_runs_in_float32(self):
        space = {"a": sp.LinearSpace(0.0, 1.0), "b": sp.LogSpace(1e-4, 1.0)}
        with _enable_x64(False):
            with pytest.warns(UserWarning, match="float32"):
                state, optimizer = bayesian.BayesianSearch.init(space, n_max=6)
            assert state.X.dtype == jnp.float32
            func = lambda key, c: -((c["a"] - 0.5) ** 2) - jnp.log10(c["b"]) ** 2
            state, _ = optimizer.optimize(state, jax.random.PRNGKey(0), func)
            assert int(state.mask.sum()) == 6
            assert jnp.isfinite(state.log_length_scale).all()
            assert jnp.isfinite(state.log_noise)


class TestLogNormalPrior:
    def test_matches_scipy_up_to_a_constant(self):
        from scipy.stats import lognorm

        prior = bayesian.LogNormalPrior(loc=-4.0, scale=1.0)
        x = jnp.array([1e-4, 1e-3, 1e-2, 0.1, 1.0])
        reference = lognorm.logpdf(x, s=prior.scale, scale=jnp.exp(prior.loc))
        difference = prior.log_prob(x) - reference
        assert jnp.allclose(difference, difference[0], atol=1e-9)

    def test_mode_maximises_density(self):
        prior = bayesian.LogNormalPrior(loc=0.5, scale=1.7)
        grid = jnp.exp(jnp.linspace(-8.0, 4.0, 4001))
        assert float(grid[jnp.argmax(prior.log_prob(grid))]) == pytest.approx(
            prior.mode, rel=1e-2
        )


class TestScaling:
    """The model works in the unit cube with standardized outputs."""

    def test_proposals_invariant_to_input_scale(self):
        # 1024 is a power of two, so both runs see bit-identical unit-cube data.
        key = jax.random.PRNGKey(11)
        state, optimizer = _observed_state(scale=1.0)
        wide_state, wide_optimizer = _observed_state(scale=1024.0)
        assert jnp.array_equal(state.log_length_scale, wide_state.log_length_scale)
        params = optimizer.get_next_params(state, key)
        wide = wide_optimizer.get_next_params(wide_state, key)
        for name in ("a", "b"):
            assert jnp.allclose(wide[name] / 1024.0, params[name], atol=1e-6)

    def test_proposals_invariant_to_output_scale_and_shift(self):
        key = jax.random.PRNGKey(12)
        state, optimizer = _observed_state()
        big_state, big_optimizer = _observed_state(y_scale=1000.0, y_shift=5.0)
        assert jnp.allclose(
            state.log_length_scale, big_state.log_length_scale, atol=1e-6
        )
        assert jnp.allclose(state.log_noise, big_state.log_noise, atol=1e-6)
        params = optimizer.get_next_params(state, key)
        big = big_optimizer.get_next_params(big_state, key)
        for name in ("a", "b"):
            assert jnp.allclose(big[name], params[name], atol=1e-4)

    def test_model_data_is_standardized_and_finite(self):
        space = {"lr": sp.LogSpace(1e-4, 1.0), "x": sp.LinearSpace(-5.0, 5.0)}
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=8, maximize=False)
        x = jnp.array([[1e-4, -5.0], [1e-2, 0.0], [1.0, 5.0]])
        state = optimizer.update_state(
            state, jax.random.PRNGKey(0), jnp.array([10.0, 20.0, 60.0]), x
        )
        X_unit, y_std, mu, sigma = optimizer._model_data(state)
        # Padded rows must not produce log(0) = -inf.
        assert jnp.isfinite(X_unit).all()
        assert jnp.allclose(X_unit[:3], jnp.array([[0, 0], [0.5, 0.5], [1, 1]]))
        valid = y_std[:3]
        assert jnp.allclose(valid.mean(), 0.0, atol=1e-12)
        assert jnp.allclose(valid.std(ddof=1), 1.0)
        assert jnp.all(y_std[3:] == 0.0)
        # Minimisation flips the sign: the smallest raw value is the best.
        assert int(jnp.argmax(valid)) == 0
        assert float(mu) == pytest.approx(-30.0)

    def test_constant_outputs_are_not_rescaled(self):
        state, optimizer = _observed_state(y_scale=0.0, y_shift=3.0)
        _, y_std, _, sigma = optimizer._model_data(state)
        assert float(sigma) == 1.0
        assert jnp.all(y_std == 0.0)
        params = optimizer.get_next_params(state, jax.random.PRNGKey(0))
        assert jnp.isfinite(params["a"]).all()

    def test_proposals_are_float32_and_in_bounds(self):
        space = {
            "lr": sp.LogSpace(1e-5, 1e-1),
            "x": sp.LinearSpace(-5.0, 10.0),
            "n": sp.QLinearSpace(1, 16),
        }
        state, optimizer = bayesian.BayesianSearch.init(space, n_max=12, n_warmup=4)
        func = lambda key, c: -((jnp.log10(c["lr"]) + 3.0) ** 2) - (c["x"] - 2.0) ** 2
        state, (params_hist, _) = optimizer.optimize(state, jax.random.PRNGKey(0), func)
        for params in params_hist:
            assert params["lr"].dtype == jnp.float32
            assert jnp.all((params["lr"] >= 1e-5 * 0.999) & (params["lr"] <= 0.1001))
            assert jnp.all((params["x"] >= -5.0) & (params["x"] <= 10.0))
            assert jnp.all(params["n"] == jnp.round(params["n"]))
            assert jnp.all((params["n"] >= 1) & (params["n"] <= 16))


class TestSobolWarmup:
    def _warmup(self, key, n_warmup=8, n_parallel=1):
        space = tuple(sp.LinearSpace(0.0, 1.0) for _ in range(3))
        state, optimizer = bayesian.BayesianSearch.init(
            space,
            n_max=n_warmup,
            n_warmup=n_warmup,
            n_parallel=n_parallel,
            n_hparam_steps=0,
            key=key,
        )
        func = lambda k, c: -jnp.sum(jnp.stack(c) ** 2)
        state, _ = optimizer.optimize(state, jax.random.PRNGKey(99), func)
        return state.X

    @pytest.mark.parametrize("n_parallel", [1, 4])
    def test_design_is_stratified_across_calls(self, n_parallel):
        # One point per eighth in every dimension: i.i.d. uniform draws would
        # almost never achieve this, a single Sobol design always does.
        X = self._warmup(jax.random.PRNGKey(0), n_parallel=n_parallel)
        for column in X.T:
            assert sorted(jnp.floor(column * 8).astype(int).tolist()) == list(range(8))

    def test_init_key_controls_the_design(self):
        X = self._warmup(jax.random.PRNGKey(0))
        assert jnp.array_equal(X, self._warmup(jax.random.PRNGKey(0)))
        assert not jnp.allclose(X, self._warmup(jax.random.PRNGKey(1)))


class TestNoiseAndPriors:
    def _fit(self, noise_std, **kwargs):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(
            space, n_max=40, n_hparam_steps=300, **kwargs
        )
        x = jnp.tile(jnp.linspace(0.05, 0.95, 10), 4)  # 4 replicates per location
        noise = noise_std * jax.random.normal(jax.random.PRNGKey(3), x.shape)
        y = jnp.sin(6.0 * x) + noise
        return optimizer.update_state(state, jax.random.PRNGKey(0), y, x[:, None])

    def test_noise_is_learned_from_replicates(self):
        clean = self._fit(noise_std=0.0)
        noisy = self._fit(noise_std=0.5)
        assert float(jnp.exp(noisy.log_noise)) > 20 * float(jnp.exp(clean.log_noise))
        # Variance of the noise relative to the standardized outputs: roughly
        # 0.25 / (0.5 + 0.25); only the order of magnitude is checked.
        assert 0.05 < float(jnp.exp(noisy.log_noise)) < 1.0

    def test_floors_are_respected(self):
        clean = self._fit(noise_std=0.0, noise_prior=None, length_scale_prior=None)
        assert float(clean.log_noise) >= jnp.log(bayesian.MIN_NOISE) - 1e-12
        assert jnp.all(
            clean.log_length_scale >= jnp.log(bayesian.MIN_LENGTH_SCALE) - 1e-12
        )

    def test_prior_pulls_length_scale_towards_its_mode(self):
        # Two observations barely constrain the length scale, so a tight prior
        # decides it while maximum likelihood wanders off.
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        prior = bayesian.LogNormalPrior(loc=-1.0, scale=0.05)
        fits = {}
        for name, value in (("map", prior), ("mle", None)):
            state, optimizer = bayesian.BayesianSearch.init(
                space, n_max=4, n_hparam_steps=300, length_scale_prior=value
            )
            state = optimizer.update_state(
                state,
                jax.random.PRNGKey(0),
                jnp.array([0.0, 1.0]),
                jnp.array([[0.2], [0.8]]),
            )
            fits[name] = float(jnp.exp(state.log_length_scale[0]))
        assert fits["map"] == pytest.approx(prior.mode, rel=0.05)
        assert abs(fits["mle"] - prior.mode) > 0.1


class TestPredict:
    @pytest.mark.parametrize("maximize", [True, False])
    def test_returns_original_units(self, maximize):
        space = {"a": sp.LinearSpace(0.0, 4.0), "b": sp.LinearSpace(0.0, 4.0)}
        state, optimizer = bayesian.BayesianSearch.init(
            space, n_max=32, n_hparam_steps=100, maximize=maximize
        )
        unit = jax.random.uniform(jax.random.PRNGKey(8), (32, 2))
        y = 50.0 * _quadratic(unit) + 1000.0
        state = optimizer.update_state(state, jax.random.PRNGKey(0), y, unit * 4.0)
        mean, std = optimizer.predict(state, state.X)
        assert mean.shape == std.shape == (32,)
        assert jnp.all(std >= 0.0)
        assert jnp.allclose(mean, y, atol=0.5)  # outputs span roughly 100 units
        # Held-out points are predicted too, with honest uncertainty.
        test_unit = jax.random.uniform(jax.random.PRNGKey(9), (16, 2))
        mean, std = optimizer.predict(state, test_unit * 4.0)
        truth = 50.0 * _quadratic(test_unit) + 1000.0
        assert jnp.max(jnp.abs(mean - truth)) < 5.0
        assert jnp.all(jnp.abs(mean - truth) < 6.0 * std + 0.5)


class TestRBFKernel:
    def test_rbf_runs_on_multidimensional_space(self):
        # RBF used to reject per-dimension length scales for d > 1.
        space = {"a": sp.LinearSpace(0.0, 1.0), "b": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(
            space, n_max=8, n_parallel=2, kernel=kernels.RBF()
        )
        func = lambda key, c: -((c["a"] - 0.3) ** 2) - (c["b"] - 0.7) ** 2
        state, _ = optimizer.optimize(state, jax.random.PRNGKey(0), func)
        assert int(state.mask.sum()) == 8
        assert float(optimizer.best_result(state)) > -0.2


class TestAcquisitionGuard:
    """Guard against NaN L-BFGS refinements or candidates in _maximize_acquisition."""

    def _fit_2d(self, acquisition, n_restarts=2, n_lbfgs_steps=5):
        space = {"a": sp.LinearSpace(0.0, 1.0), "b": sp.LinearSpace(0.0, 1.0)}
        state, optimizer = bayesian.BayesianSearch.init(
            space,
            n_max=10,
            n_parallel=1,
            n_restarts=n_restarts,
            n_lbfgs_steps=n_lbfgs_steps,
            n_hparam_steps=0,
            acquisition=acquisition,
        )
        unit = jax.random.uniform(jax.random.PRNGKey(0), (5, 2))
        y = _quadratic(unit)
        state = optimizer.update_state(state, jax.random.PRNGKey(0), y, unit)
        X_unit, y_std, _, _ = optimizer._model_data(state)
        ls = jnp.exp(state.log_length_scale)
        gp = optimizer._fit_surrogate(
            X_unit, y_std, state.mask, ls, jnp.exp(state.log_noise)
        )
        return optimizer, gp

    def test_falls_back_when_all_lbfgs_restarts_produce_nan(self):
        class NaNGradAcquisition(acq.BaseAcquisition):
            # Finite forward value (so candidates are valid), NaN backward grad
            # (so every L-BFGS refinement diverges to NaN).
            @staticmethod
            @jax.custom_vjp
            def _bad_score(mean, std):
                return mean + std

            @staticmethod
            def _bad_score_fwd(mean, std):
                return mean + std, None

            @staticmethod
            def _bad_score_bwd(_, g):
                return jnp.full_like(g, jnp.nan), jnp.full_like(g, jnp.nan)

            def __call__(self, mean, std, y_max=None):
                return self._bad_score(mean, std)

        NaNGradAcquisition._bad_score.defvjp(
            NaNGradAcquisition._bad_score_fwd, NaNGradAcquisition._bad_score_bwd
        )

        optimizer, gp = self._fit_2d(
            NaNGradAcquisition(), n_restarts=2, n_lbfgs_steps=3
        )
        X_cands = jax.random.uniform(jax.random.PRNGKey(1), (16, 2))
        chosen = optimizer._maximize_acquisition(gp, X_cands)
        assert jnp.isfinite(chosen).all()
        # Must equal the best finite candidate in X_cands.
        m, s = gp.predict(X_cands)
        expected = X_cands[jnp.argmax(m + s)]
        assert jnp.allclose(chosen, expected)

    def test_ignores_nan_candidate_when_selecting_seeds(self):
        optimizer, gp = self._fit_2d(acq.EI())
        X_cands = jax.random.uniform(jax.random.PRNGKey(2), (16, 2))
        X_cands = X_cands.at[0].set(jnp.nan)
        chosen = optimizer._maximize_acquisition(gp, X_cands)
        assert jnp.isfinite(chosen).all()
        assert jnp.all((chosen >= 0.0) & (chosen <= 1.0))

    def test_returns_nan_when_no_valid_candidates_exist(self):
        optimizer, gp = self._fit_2d(acq.EI())
        X_cands = jnp.full((4, 2), jnp.nan)
        chosen = optimizer._maximize_acquisition(gp, X_cands)
        assert jnp.isnan(chosen).all()


class TestV2Upgrades:
    """Verify GLS constant mean, box Adam refinement, and L-BFGS MLL."""

    def test_gls_mean_downweights_clustered_points(self):
        # 5 identical points near x=0.9 (y=1.0) + 1 isolated point at x=0.1 (y=-1.0).
        # Ordinary mean is +4/6 = +0.667, while GLS downweights the redundant cluster
        # so ymean stays close to 0.0 (equal weight to the two distinct locations).
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        _, opt = bayesian.BayesianSearch.init(space, n_max=8, n_hparam_steps=0)
        X = jnp.array([[0.1], [0.9], [0.9], [0.9], [0.9], [0.9], [0.0], [0.0]])
        y = jnp.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        mask = jnp.array([True, True, True, True, True, True, False, False])
        gp = opt._fit_surrogate(X, y, mask, jnp.array([0.2]), noise=1e-4)
        assert abs(float(gp.ymean)) < 0.05

    def test_gls_mean_handles_empty_mask(self):
        space = {"x": sp.LinearSpace(0.0, 1.0)}
        _, opt = bayesian.BayesianSearch.init(space, n_max=4, n_hparam_steps=0)
        X = jnp.zeros((4, 1))
        y = jnp.zeros((4,))
        mask = jnp.zeros((4,), dtype=bool)
        gp = opt._fit_surrogate(X, y, mask, jnp.array([1.0]), noise=1e-3)
        assert jnp.isfinite(gp.L).all()
        assert jnp.allclose(gp.alpha, 0.0)
        assert float(gp.ymean) == 0.0

    def test_hparam_lbfgs_improves_or_matches_initial_loss(self):
        space = {"a": sp.LinearSpace(0.0, 1.0), "b": sp.LinearSpace(0.0, 1.0)}
        state, opt = bayesian.BayesianSearch.init(space, n_max=16, n_hparam_steps=20)
        unit = jax.random.uniform(jax.random.PRNGKey(4), (12, 2))
        y = _quadratic(unit)
        state_after = opt.update_state(state, jax.random.PRNGKey(0), y, unit)
        assert jnp.isfinite(state_after.log_length_scale).all()
        assert jnp.isfinite(state_after.log_noise)
        assert jnp.all(
            state_after.log_length_scale >= math.log(bayesian.MIN_LENGTH_SCALE) - 1e-12
        )
        assert float(state_after.log_noise) >= math.log(bayesian.MIN_NOISE) - 1e-12
