import jax
import jax.numpy as jnp
import pytest

from hyperoptax import acquisition as acq

# jax.experimental.enable_x64/disable_x64 were removed in newer JAX in favor of
# jax.enable_x64(bool); Python 3.10 stays on JAX 0.6.x which only has the former.
_enable_x64 = (
    jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
)


class TestGetArgmax:
    def test_ucb_get_argmax_selects_correct_unseen_index(self):
        ucb = acq.UCB(kappa=2.0)
        # UCB = mean + 2*std → [1.2(seen), 0.2, 0.4]; best unseen is index 2
        mean = jnp.array([1.0, 0.0, 0.0])
        std = jnp.array([0.1, 0.1, 0.2])
        seen_mask = jnp.array([True, False, False])
        idx = ucb.get_argmax(mean, std, seen_mask, n_points=1)
        assert int(idx[0]) == 2

    def test_ucb_values_match_formula(self):
        ucb = acq.UCB(kappa=2.0)
        mean = jnp.array([1.0, 0.5])
        std = jnp.array([0.2, 0.3])
        vals = ucb(mean, std)
        assert jnp.allclose(vals, mean + 2.0 * std)

    def test_ei_values_match_formula(self):
        from jax.scipy.stats import norm

        ei = acq.EI(xi=0.0)
        mean = jnp.array([1.5, 0.5])
        std = jnp.array([0.5, 0.5])
        y_max = jnp.array(1.0)
        vals = ei(mean, std, y_max=y_max)
        a = mean - y_max
        z = a / std
        expected = a * norm.cdf(z) + std * norm.pdf(z)
        assert jnp.allclose(vals, expected)


class TestUCB:
    def test_get_argmax_when_none_seen(self):
        ucb = acq.UCB(kappa=2.0)
        mean = jnp.array([1.0, 0.0])
        std = jnp.array([0.1, 0.1])
        X = jnp.array([[2.0, 2.0], [1.0, 1.0]])
        seen_mask = jnp.array([False, False])

        max_val = X[ucb.get_argmax(mean, std, seen_mask)]
        assert jnp.allclose(max_val, jnp.array([[2.0, 2.0]]))

    def test_get_argmax_excludes_seen(self):
        ucb = acq.UCB(kappa=2.0)
        mean = jnp.array([1.0, 0.0, 0.0])
        std = jnp.array([0.1, 0.1, 0.2])
        X = jnp.array([[2.0, 2.0], [1.0, 1.0], [0.0, 0.0]])
        seen_mask = jnp.array([True, False, False])

        max_val = X[ucb.get_argmax(mean, std, seen_mask)]
        assert jnp.allclose(max_val, jnp.array([[0.0, 0.0]]))

    def test_get_argmax_when_jitted(self):
        ucb = acq.UCB(kappa=2.0)
        mean = jnp.array([1.0, 0.0, 0.0])
        std = jnp.array([0.1, 0.1, 0.2])
        X = jnp.array([[2.0, 2.0], [1.0, 1.0], [0.0, 0.0]])
        seen_mask = jnp.array([True, False, False])

        argmax = jax.jit(ucb.get_argmax)(mean, std, seen_mask)
        assert jnp.allclose(X[argmax], jnp.array([[0.0, 0.0]]))


class TestEI:
    def test_get_argmax_when_none_seen(self):
        ei = acq.EI(xi=0.01)
        mean = jnp.array([1.0, 0.0])
        std = jnp.array([0.1, 0.1])
        X = jnp.array([[2.0, 2.0], [1.0, 1.0]])
        seen_mask = jnp.array([False, False])

        max_val = X[ei.get_argmax(mean, std, seen_mask)]
        assert jnp.allclose(max_val, jnp.array([[2.0, 2.0]]))

    def test_get_argmax_when_jitted(self):
        ei = acq.EI(xi=0.01)
        mean = jnp.array([1.0, 0.0, 0.0])
        std = jnp.array([0.1, 0.1, 0.2])
        X = jnp.array([[2.0, 2.0], [1.0, 1.0], [0.0, 0.0]])
        seen_mask = jnp.array([True, False, False])

        argmax = jax.jit(ei.get_argmax)(mean, std, seen_mask)
        assert jnp.allclose(X[argmax], jnp.array([[0.0, 0.0]]))


class TestLogEI:
    def test_matches_log_of_ei_where_ei_does_not_underflow(self):
        # z in [-3, 10]: plain EI has not yet lost precision in float32.
        mean = jnp.array([-1.5, -1.0, 0.0, 0.5, 2.0, 10.0])
        std = jnp.array([0.5, 0.5, 0.3, 0.4, 0.5, 1.0])
        y_max = jnp.array(0.0)
        for xi in (0.0, 0.01):
            log_ei = acq.LogEI(xi=xi)(mean, std, y_max=y_max)
            expected = jnp.log(acq.EI(xi=xi)(mean, std, y_max=y_max))
            assert jnp.allclose(log_ei, expected, rtol=1e-6, atol=1e-6)

        # In float64, plain EI is still accurate at z = -6 (crosses _LOG_H_BOUND=-3.5).
        with _enable_x64(True):
            m64 = jnp.array([-3.0, -1.75, -1.0, 0.0, 2.0], dtype=jnp.float64)
            s64 = jnp.full_like(m64, 0.5)
            y64 = jnp.array(0.0, dtype=jnp.float64)
            assert jnp.allclose(
                acq.LogEI(xi=0.0)(m64, s64, y_max=y64),
                jnp.log(acq.EI(xi=0.0)(m64, s64, y_max=y64)),
                rtol=1e-12,
                atol=1e-12,
            )

    def test_extreme_negative_tail_values_and_gradients(self):
        log_ei = acq.LogEI(xi=0.0)
        # z = -10, -50, -500, -1e4: plain EI underflows to 0.0 here.
        zs = jnp.array([-10.0, -50.0, -500.0, -1e4])
        std = jnp.ones_like(zs)
        y_max = jnp.array(0.0)

        vals = log_ei(zs, std, y_max=y_max)
        assert jnp.isfinite(vals).all()
        # Monotonically increasing in mean.
        assert jnp.all(jnp.diff(vals) < 0.0)

        # Asymptotic check: log(phi(z) / z^2) = -z^2/2 - log(2pi)/2 - 2 log|z|
        asymp = -0.5 * zs**2 - 0.5 * jnp.log(2.0 * jnp.pi) - 2.0 * jnp.log(-zs)
        assert jnp.allclose(vals[-2:], asymp[-2:], rtol=1e-5)

        # Gradients w.r.t. mean and std must stay finite and strictly positive.
        grad_m, grad_s = jax.vmap(
            jax.grad(
                lambda m, s: log_ei(m[None], s[None], y_max=y_max)[0],
                argnums=(0, 1),
            )
        )(zs, std)
        assert jnp.isfinite(grad_m).all() and jnp.all(grad_m > 0.0)
        assert jnp.isfinite(grad_s).all() and jnp.all(grad_s > 0.0)
        # Asymptotically d/dz log h(z) = Phi(z) / h(z) ~ -z.
        assert jnp.allclose(grad_m[-2:], -zs[-2:], rtol=1e-4)

    def test_float32_tail_stability(self):
        with _enable_x64(False):
            log_ei = acq.LogEI()
            zs = jnp.array([-1000.0, -100.0, -10.0, -3.5, 0.0, 5.0], dtype=jnp.float32)
            std = jnp.ones_like(zs)
            y_max = jnp.array(0.0, dtype=jnp.float32)
            vals = log_ei(zs, std, y_max=y_max)
            one = jnp.ones(1, dtype=jnp.float32)
            grad_m = jax.vmap(jax.grad(lambda m: log_ei(m[None], one, y_max=y_max)[0]))(
                zs
            )
            assert vals.dtype == jnp.float32
            assert jnp.isfinite(vals).all()
            assert jnp.isfinite(grad_m).all()
            assert jnp.all(grad_m > 0.0)

    def test_zero_std_edge_cases(self):
        log_ei = acq.LogEI(xi=0.0)
        mean = jnp.array([2.0, 1.0, 0.0])
        std = jnp.array([0.0, 0.0, 0.0])
        y_max = jnp.array(1.0)
        vals = log_ei(mean, std, y_max=y_max)
        assert float(vals[0]) == pytest.approx(0.0)  # log(2 - 1)
        assert vals[1] == -jnp.inf
        assert vals[2] == -jnp.inf

    def test_get_argmax_and_jit_and_default_y_max(self):
        log_ei = acq.LogEI(xi=0.0)
        mean = jnp.array([2.0, 1.0, 0.5])
        std = jnp.array([0.1, 0.1, 0.2])
        seen_mask = jnp.array([True, False, False])
        idx = jax.jit(log_ei.get_argmax)(mean, std, seen_mask)
        assert int(idx[0]) in (1, 2)
        assert jnp.allclose(
            log_ei(mean, std, y_max=None),
            log_ei(mean, std, y_max=jnp.max(mean)),
        )

    def test_works_with_bayesian_search(self):
        from hyperoptax import BayesianSearch, LinearSpace

        space = {"x": LinearSpace(0.0, 1.0), "y": LinearSpace(0.0, 1.0)}
        state, optimizer = BayesianSearch.init(
            space, n_max=10, n_parallel=1, acquisition=acq.LogEI()
        )
        state, _ = optimizer.optimize(
            state,
            jax.random.PRNGKey(0),
            lambda key, c: -((c["x"] - 0.3) ** 2) - (c["y"] - 0.7) ** 2,
        )
        assert int(state.mask.sum()) == 10
        assert jnp.isfinite(optimizer.best_result(state))


class TestPI:
    def test_pi_output_is_probability(self):
        pi = acq.PI(xi=0.01)
        mean = jnp.array([1.0, 0.5, 0.0])
        std = jnp.array([0.5, 0.5, 0.5])
        vals = pi(mean, std)
        assert jnp.all(vals >= 0.0) and jnp.all(vals <= 1.0)

    def test_pi_higher_for_larger_improvement(self):
        pi = acq.PI(xi=0.01)
        # y_max = max(mean) = 2.0; higher mean -> higher PI
        mean = jnp.array([2.0, 1.0, 0.0])
        std = jnp.array([0.5, 0.5, 0.5])
        vals = pi(mean, std)
        assert vals[0] > vals[1] > vals[2]

    def test_pi_with_explicit_y_max(self):
        pi = acq.PI(xi=0.01)
        mean = jnp.array([1.5, 0.5])
        std = jnp.array([0.5, 0.5])
        # With y_max=2.0, both z < 0, so PI < 0.5
        vals = pi(mean, std, y_max=jnp.array(2.0))
        assert vals[0] > vals[1]
        assert float(vals[0]) < 0.5

    def test_pi_excludes_seen(self):
        pi = acq.PI(xi=0.01)
        mean = jnp.array([1.0, 0.0, 0.0])
        std = jnp.array([0.1, 0.1, 0.2])
        X = jnp.array([[2.0, 2.0], [1.0, 1.0], [0.0, 0.0]])
        seen_mask = jnp.array([True, False, False])
        result = X[pi.get_argmax(mean, std, seen_mask)]
        # Index 0 is seen (best PI), so should return index 2 (highest unseen PI)
        assert not jnp.allclose(result, jnp.array([[2.0, 2.0]]))

    def test_pi_jitted(self):
        pi = acq.PI(xi=0.01)
        mean = jnp.array([1.0, 0.5])
        std = jnp.array([0.3, 0.3])
        vals = jax.jit(pi)(mean, std)
        assert vals.shape == (2,)


class TestBaseAcquisition:
    def test_call_raises_not_implemented(self):
        a = acq.BaseAcquisition()
        with pytest.raises(NotImplementedError):
            a(jnp.array([1.0]), jnp.array([0.1]))

    def test_ei_uses_y_max_from_mean_when_none(self):
        # EI with y_max=None uses max(mean) as reference
        ei = acq.EI(xi=0.0)
        mean = jnp.array([2.0, 1.0])
        std = jnp.array([0.5, 0.5])
        vals_auto = ei(mean, std, y_max=None)
        vals_explicit = ei(mean, std, y_max=jnp.max(mean))
        assert jnp.allclose(vals_auto, vals_explicit)

    def test_pi_uses_y_max_from_mean_when_none(self):
        pi = acq.PI(xi=0.0)
        mean = jnp.array([2.0, 1.0])
        std = jnp.array([0.5, 0.5])
        vals_auto = pi(mean, std, y_max=None)
        vals_explicit = pi(mean, std, y_max=jnp.max(mean))
        assert jnp.allclose(vals_auto, vals_explicit)


class TestHallucinationStrategies:
    def setup_method(self):
        self.mean = jnp.array([1.5])
        self.std = jnp.array([0.3])
        self.key = jax.random.PRNGKey(0)
        self.y_max = jnp.array(1.0)

    def test_mean_hallucination_returns_mean(self):
        h = acq.MeanHallucination()
        out = h(self.mean, self.std, self.key, self.y_max)
        assert jnp.allclose(out, self.mean[0])

    def test_sample_hallucination_is_stochastic(self):
        h = acq.SampleHallucination()
        key1, key2 = jax.random.split(self.key)
        out1 = h(self.mean, self.std, key1, self.y_max)
        out2 = h(self.mean, self.std, key2, self.y_max)
        assert not jnp.allclose(out1, out2)

    def test_sample_hallucination_mean_is_posterior_mean(self):
        h = acq.SampleHallucination()
        keys = jax.random.split(self.key, 5000)
        samples = jnp.array([h(self.mean, self.std, k, self.y_max) for k in keys])
        assert jnp.abs(jnp.mean(samples) - self.mean[0]) < 0.05

    def test_ucb_hallucination_formula(self):
        kappa = 3.0
        h = acq.UCBHallucination(kappa=kappa)
        out = h(self.mean, self.std, self.key, self.y_max)
        assert jnp.allclose(out, self.mean[0] + kappa * self.std[0])

    def test_constant_hallucination_uses_y_max(self):
        h = acq.ConstantHallucination()
        out = h(self.mean, self.std, self.key, self.y_max)
        assert jnp.allclose(out, self.y_max)

    def test_constant_hallucination_fixed_value(self):
        h = acq.ConstantHallucination(value=42.0)
        out = h(self.mean, self.std, self.key, self.y_max)
        assert jnp.allclose(out, jnp.array(42.0))

    def test_constant_hallucination_fixed_value_ignores_y_max(self):
        h = acq.ConstantHallucination(value=42.0)
        out1 = h(self.mean, self.std, self.key, jnp.array(0.0))
        out2 = h(self.mean, self.std, self.key, jnp.array(999.0))
        assert jnp.allclose(out1, out2)

    def test_all_hallucinations_return_scalar(self):
        strategies = [
            acq.MeanHallucination(),
            acq.SampleHallucination(),
            acq.UCBHallucination(),
            acq.ConstantHallucination(),
            acq.ConstantHallucination(value=1.0),
        ]
        for h in strategies:
            out = h(self.mean, self.std, self.key, self.y_max)
            assert out.ndim == 0, f"{type(h).__name__} did not return scalar"
