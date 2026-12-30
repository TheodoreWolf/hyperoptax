import jax
import jax.numpy as jnp
import pytest

import hyperoptax as hx
from hyperoptax import (
    BayesianSearch,
    CategoricalKernel,
    CategoricalSpace,
    DiscreteSpace,
    GridSearch,
    LinearSpace,
    LogSpace,
    QLinearSpace,
    RandomSearch,
    TPESearch,
    decode_params,
)

_enable_x64 = (
    jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
)


@pytest.fixture(autouse=True)
def _float64():
    with _enable_x64(True):
        yield


ACTIVATIONS = (jax.nn.relu, jax.nn.gelu, jax.nn.silu, jnp.tanh)


def _activation_objective(act_space: CategoricalSpace):
    """Toy objective where each activation has a distinct optimal continuous x.

    True maximum is at ``activation = gelu`` (index 1) and ``x = 0.75`` (score 2.0).
    """
    # Per-activation peak scores and target x positions (unordered — index 1 wins,
    # while index 0 and 2 are worse and index 3 is second-best).
    peak_scores = jnp.array([0.8, 2.0, 0.5, 1.3])
    target_xs = jnp.array([0.2, 0.75, 0.5, 0.85])
    probe = jnp.array([-1.0, 0.25, 1.0])

    def objective(key, config):
        # Exercise jax.lax.switch dispatch through CategoricalSpace.apply.
        idx = config["activation"]
        act_out = act_space.apply(idx, probe)
        # Keep act_out in the graph (tiny deterministic tie-breaker) so tracing
        # verifies full differentiation/vmap/scan compatibility.
        bonus = 1e-4 * jnp.mean(act_out)
        return peak_scores[idx] - 4.0 * (config["x"] - target_xs[idx]) ** 2 + bonus

    return objective


class TestDtypePreservation:
    """Mixed spaces must not silently upcast int32 leaves to float32."""

    def test_random_tpe_and_bayesian_preserve_per_leaf_dtypes(self):
        act_space = CategoricalSpace(ACTIVATIONS)
        space = {
            "lr": LogSpace(1e-4, 1e-1),
            "layers": QLinearSpace(1, 8),
            "width": DiscreteSpace((32, 64, 128)),
            "activation": act_space,
        }
        key = jax.random.PRNGKey(0)

        for cls, init_kwargs in (
            (RandomSearch, dict(n_parallel=3)),
            (TPESearch, dict(n_max=12, n_parallel=3, n_warmup=3)),
            (
                BayesianSearch,
                dict(n_max=12, n_parallel=3, n_warmup=3, n_hparam_steps=2),
            ),
        ):
            state, opt = cls.init(space, **init_kwargs)
            params = opt.get_next_params(state, key)
            if cls is BayesianSearch:
                assert params["lr"].dtype == jnp.float32
            else:
                assert jnp.issubdtype(params["lr"].dtype, jnp.floating)
            assert params["layers"].dtype == jnp.int32
            assert jnp.issubdtype(params["width"].dtype, jnp.integer)
            assert params["activation"].dtype == jnp.int32

            # Verify GP / TPE post-warmup branch preserves dtypes too.
            if cls is not RandomSearch:

                def fn(k, cfg):
                    h = act_space.apply(cfg["activation"], jnp.array([0.5, -0.5]))
                    return jnp.mean(h) - jnp.log10(cfg["lr"]) ** 2

                state, (params_hist, _) = opt.optimize_scan(
                    state, key, fn, n_iterations=3
                )
                if cls is BayesianSearch:
                    assert params_hist["lr"].dtype == jnp.float32
                else:
                    assert jnp.issubdtype(params_hist["lr"].dtype, jnp.floating)
                assert params_hist["layers"].dtype == jnp.int32
                assert jnp.issubdtype(params_hist["width"].dtype, jnp.integer)
                assert params_hist["activation"].dtype == jnp.int32

    def test_grid_search_preserves_mixed_discrete_and_categorical_dtypes(self):
        space = {
            "alpha": DiscreteSpace((0.1, 0.5)),
            "width": DiscreteSpace((32, 64)),
            "activation": CategoricalSpace(("relu", "gelu")),
        }
        state, opt = GridSearch.init(space, n_parallel=2)
        params = opt.get_next_params(state, jax.random.PRNGKey(0))
        assert jnp.issubdtype(params["alpha"].dtype, jnp.floating)
        assert jnp.issubdtype(params["width"].dtype, jnp.integer)
        assert params["activation"].dtype == jnp.int32


class TestRandomAndGridCategorical:
    def test_random_search_optimize_scan_with_activations(self):
        act_space = CategoricalSpace(ACTIVATIONS)
        space = {"x": LinearSpace(0.0, 1.0), "activation": act_space}
        state, opt = RandomSearch.init(space, n_parallel=4)
        func = _activation_objective(act_space)
        _, (params_hist, results_hist) = opt.optimize_scan(
            state, jax.random.PRNGKey(0), func, n_iterations=5
        )
        assert params_hist["activation"].shape == (5, 4)
        assert params_hist["activation"].dtype == jnp.int32
        assert results_hist.shape == (5, 4)
        decoded = decode_params(space, params_hist)
        assert all(fn in ACTIVATIONS for row in decoded["activation"] for fn in row)

    def test_grid_search_enumerates_all_categorical_combinations(self):
        act_space = CategoricalSpace(("relu", "gelu", "silu"))
        space = {
            "width": DiscreteSpace((32, 64)),
            "activation": act_space,
        }
        state, opt = GridSearch.init(space, n_parallel=2)
        assert state.grid.shape == (6, 2)

        def func(key, cfg):
            return cfg["width"].astype(jnp.float32) + cfg["activation"] * 100.0

        state, (params_hist, results_hist) = opt.optimize_scan(
            state, jax.random.PRNGKey(0), func, n_iterations=3
        )
        assert int(state.grid_idx) == 6
        decoded = decode_params(space, params_hist)
        visited = set()
        for i in range(3):
            for j in range(2):
                visited.add(
                    (int(params_hist["width"][i, j]), decoded["activation"][i][j])
                )
        assert visited == {
            (32, "relu"),
            (32, "gelu"),
            (32, "silu"),
            (64, "relu"),
            (64, "gelu"),
            (64, "silu"),
        }

    def test_grid_search_shuffle_categorical(self):
        space = {"act": CategoricalSpace(("a", "b", "c", "d", "e", "f"))}
        state_ord, _ = GridSearch.init(space)
        state_shuf, _ = GridSearch.init(space, shuffle=True, key=jax.random.PRNGKey(1))
        assert not jnp.array_equal(state_ord.grid, state_shuf.grid)
        assert jnp.array_equal(
            jnp.sort(state_ord.grid, axis=0), jnp.sort(state_shuf.grid, axis=0)
        )

    def test_grid_search_rejects_continuous_with_categorical(self):
        space = {"x": LinearSpace(0.0, 1.0), "act": CategoricalSpace(("a", "b"))}
        with pytest.raises(ValueError, match="DiscreteSpace or CategoricalSpace"):
            GridSearch.init(space)


class TestTPECategorical:
    def test_tpe_finds_best_activation_mixed_and_decodes(self):
        act_space = CategoricalSpace(ACTIVATIONS)
        space = {"x": LinearSpace(0.0, 1.0), "activation": act_space}
        state, opt = TPESearch.init(space, n_max=40, n_parallel=2, n_warmup=8)
        func = _activation_objective(act_space)
        state, _ = opt.optimize_scan(state, jax.random.PRNGKey(4), func)

        best_decoded = opt.best_params(state)
        best_raw = opt.best_params(state, decode=False)
        assert best_decoded["activation"] is jax.nn.gelu
        assert best_raw["activation"].dtype == jnp.int32
        assert int(best_raw["activation"]) == 1
        assert float(opt.best_result(state)) > 1.8

    def test_tpe_single_value_categorical(self):
        space = {"act": CategoricalSpace(("relu",)), "x": LinearSpace(0.0, 1.0)}
        state, opt = TPESearch.init(space, n_max=8, n_parallel=1, n_warmup=3)
        state, _ = opt.optimize(
            state, jax.random.PRNGKey(0), lambda k, c: -((c["x"] - 0.5) ** 2)
        )
        assert opt.best_params(state)["act"] == "relu"


class TestBayesianCategorical:
    def test_pure_categorical_exact_enumeration_and_permutation_invariance(self):
        scores = jnp.array([0.2, 1.5, 0.7, 0.4])
        space = {"act": CategoricalSpace(("relu", "gelu", "silu", "tanh"))}
        state, opt = BayesianSearch.init(
            space, n_max=12, n_parallel=1, n_warmup=2, n_hparam_steps=10
        )
        assert state.logit_mix is None
        assert isinstance(opt._kernel_for_space(space), CategoricalKernel)

        state, _ = opt.optimize_scan(
            state, jax.random.PRNGKey(0), lambda k, c: scores[c["act"]]
        )
        assert opt.best_params(state)["act"] == "gelu"
        assert int(opt.best_params(state, decode=False)["act"]) == 1
        assert float(opt.best_result(state)) == pytest.approx(1.5)

        # predict() in original units on integer category inputs.
        mean, std = opt.predict(state, jnp.array([[0], [1], [2], [3]]))
        assert mean.shape == std.shape == (4,)
        assert jnp.all(std >= 0.0)
        assert int(jnp.argmax(mean)) == 1

        # Permutation invariance: relabeling categories yields identical GP posterior.
        perm = [2, 0, 3, 1]
        space_p = {"act": CategoricalSpace(("silu", "relu", "tanh", "gelu"))}
        state_a, opt_a = BayesianSearch.init(space, n_max=10, n_hparam_steps=0)
        state_b, opt_b = BayesianSearch.init(space_p, n_max=10, n_hparam_steps=0)
        obs_a = jnp.array([[0.0], [1.0], [2.0]])
        obs_b = jnp.array([[float(perm[0])], [float(perm[1])], [float(perm[2])]])
        obs_y = jnp.array([0.2, 1.5, 0.7])
        state_a = opt_a.update_state(state_a, jax.random.PRNGKey(0), obs_y, obs_a)
        state_b = opt_b.update_state(state_b, jax.random.PRNGKey(0), obs_y, obs_b)
        m_a, s_a = opt_a.predict(state_a, jnp.array([[0], [1], [2], [3]]))
        m_b, s_b = opt_b.predict(
            state_b, jnp.array([[perm[0]], [perm[1]], [perm[2]], [perm[3]]])
        )
        assert jnp.allclose(m_a, m_b, atol=1e-6)
        assert jnp.allclose(s_a, s_b, atol=1e-6)

    def test_mixed_continuous_and_categorical_exact_finds_optimum(self):
        act_space = CategoricalSpace(ACTIVATIONS)
        space = {"x": LinearSpace(0.0, 1.0), "activation": act_space}
        state, opt = BayesianSearch.init(
            space,
            n_max=28,
            n_parallel=2,
            n_warmup=4,
            n_hparam_steps=15,
            key=jax.random.PRNGKey(2),
        )
        assert state.logit_mix is not None
        assert float(state.logit_mix) == 0.0

        func = _activation_objective(act_space)
        state, (params_hist, _) = opt.optimize_scan(state, jax.random.PRNGKey(3), func)

        assert params_hist["activation"].dtype == jnp.int32
        assert jnp.isfinite(state.logit_mix)
        assert float(state.logit_mix) != 0.0  # tuned by L-BFGS
        assert opt.best_params(state)["activation"] is jax.nn.gelu
        assert float(opt.best_params(state)["x"]) == pytest.approx(0.75, abs=0.1)
        assert float(opt.best_result(state)) > 1.95

        # Posterior predict at the winning point is accurate.
        mean, std = opt.predict(state, jnp.array([[0.75, 1.0], [0.5, 2.0]]))
        assert float(mean[0]) > float(mean[1]) + 1.0
        assert jnp.all(std >= 0.0)

    @pytest.mark.parametrize("cat_mix", [0.0, 0.5, 1.0])
    def test_mixed_fixed_cat_mix(self, cat_mix):
        act_space = CategoricalSpace(ACTIVATIONS)
        space = {"x": LinearSpace(0.0, 1.0), "activation": act_space}
        state, opt = BayesianSearch.init(
            space, n_max=12, n_parallel=2, n_warmup=4, cat_mix=cat_mix, n_hparam_steps=5
        )
        assert state.logit_mix is None
        func = _activation_objective(act_space)
        state, _ = opt.optimize_scan(state, jax.random.PRNGKey(0), func)
        assert int(state.mask.sum()) == 12
        assert jnp.isfinite(state.log_length_scale).all()

    def test_invalid_cat_mix_raises(self):
        space = {"x": LinearSpace(0.0, 1.0), "act": CategoricalSpace(("a", "b"))}
        with pytest.raises(ValueError, match="cat_mix"):
            BayesianSearch.init(space, cat_mix=1.5)

    def test_large_categorical_product_uses_alternating_coordinate_ascent(self):
        # 3 * 3 * 3 = 27 > max_exact_discrete=8 triggers alternating refinement.
        space = {
            "x": LinearSpace(0.0, 1.0),
            "a": CategoricalSpace(("a0", "a1", "a2")),
            "b": CategoricalSpace(("b0", "b1", "b2")),
            "c": CategoricalSpace(("c0", "c1", "c2")),
        }
        a_scores = jnp.array([0.0, 1.0, 0.2])
        b_scores = jnp.array([0.1, 0.0, 1.0])
        c_scores = jnp.array([1.0, 0.3, 0.0])

        def func(key, cfg):
            return (
                -((cfg["x"] - 0.6) ** 2)
                + a_scores[cfg["a"]]
                + b_scores[cfg["b"]]
                + c_scores[cfg["c"]]
            )

        state, opt = BayesianSearch.init(
            space,
            n_max=24,
            n_parallel=2,
            n_warmup=6,
            max_exact_discrete=8,
            n_discrete_sweeps=2,
            n_hparam_steps=10,
            key=jax.random.PRNGKey(5),
        )
        state, (params_hist, _) = opt.optimize_scan(state, jax.random.PRNGKey(6), func)
        assert int(state.mask.sum()) == 24
        for name in ("a", "b", "c"):
            assert params_hist[name].dtype == jnp.int32
            assert jnp.all((params_hist[name] >= 0) & (params_hist[name] < 3))
        assert float(opt.best_result(state)) > 2.5

    def test_pure_categorical_large_product_alternating(self):
        space = {
            "a": CategoricalSpace(("a0", "a1", "a2")),
            "b": CategoricalSpace(("b0", "b1", "b2")),
            "c": CategoricalSpace(("c0", "c1", "c2")),
        }
        state, opt = BayesianSearch.init(
            space,
            n_max=16,
            n_parallel=2,
            n_warmup=4,
            max_exact_discrete=8,
            n_hparam_steps=5,
        )

        def func(k, cfg):
            return (cfg["a"] == 2).astype(float) + (cfg["b"] == 1).astype(float)

        state, _ = opt.optimize_scan(state, jax.random.PRNGKey(0), func)
        assert int(state.mask.sum()) == 16
        assert float(opt.best_result(state)) == pytest.approx(2.0)

    def test_sobol_warmup_is_uniform_for_categorical_and_discrete(self):
        space = {
            "act": CategoricalSpace(("relu", "gelu", "silu", "tanh")),
            "width": DiscreteSpace((1, 2, 4, 8)),
        }
        state, opt = BayesianSearch.init(
            space,
            n_max=8,
            n_warmup=8,
            n_parallel=2,
            n_hparam_steps=0,
            key=jax.random.PRNGKey(7),
        )
        state, _ = opt.optimize(
            state, jax.random.PRNGKey(0), lambda k, c: c["width"].astype(float)
        )
        # 8 Sobol points over 4 values must visit every value exactly twice.
        for val in (0, 1, 2, 3):
            assert int(jnp.sum(state.X[:, 0] == val)) == 2
        for val in (1, 2, 4, 8):
            assert int(jnp.sum(state.X[:, 1] == val)) == 2

    def test_snapped_kriging_believer_explores_distinct_categories_and_discrete(self):
        # Pure 4-category space: after observing index 0, a batch of 3 parallel
        # proposals with MeanHallucination should select all 3 remaining categories.
        space = {"act": CategoricalSpace(("relu", "gelu", "silu", "tanh"))}
        state, opt = BayesianSearch.init(
            space,
            n_max=10,
            n_parallel=3,
            n_warmup=1,
            n_hparam_steps=0,
            hallucination=hx.MeanHallucination(),
        )
        state = opt.update_state(
            state, jax.random.PRNGKey(0), jnp.array([0.5]), jnp.array([[0.0]])
        )
        batch = opt.get_next_params(state, jax.random.PRNGKey(1))
        assert set(int(v) for v in batch["act"]) == {1, 2, 3}

        # Ordered DiscreteSpace: after observing 0.0 and 1.0, a batch of 3 with
        # MeanHallucination should pick all 3 remaining interior points.
        dspace = {"x": DiscreteSpace((0.0, 0.25, 0.5, 0.75, 1.0))}
        dstate, dopt = BayesianSearch.init(
            dspace,
            n_max=10,
            n_parallel=3,
            n_warmup=1,
            n_hparam_steps=0,
            hallucination=hx.MeanHallucination(),
        )
        dstate = dopt.update_state(
            dstate,
            jax.random.PRNGKey(0),
            jnp.array([0.1, 0.9]),
            jnp.array([[0.0], [1.0]]),
        )
        dbatch = dopt.get_next_params(dstate, jax.random.PRNGKey(1))
        assert set(round(float(v), 2) for v in dbatch["x"]) == {0.25, 0.5, 0.75}

    def test_single_choice_categorical_and_float32_mode(self):
        space = {"act": CategoricalSpace(("relu",)), "x": LinearSpace(0.0, 1.0)}
        with _enable_x64(False):
            with pytest.warns(UserWarning, match="float32"):
                state, opt = BayesianSearch.init(
                    space, n_max=8, n_parallel=2, n_warmup=2, n_hparam_steps=5
                )
            state, _ = opt.optimize_scan(
                state, jax.random.PRNGKey(0), lambda k, c: -((c["x"] - 0.3) ** 2)
            )
            assert opt.best_params(state)["act"] == "relu"
            assert jnp.isfinite(state.log_length_scale).all()
            assert jnp.isfinite(state.logit_mix)
