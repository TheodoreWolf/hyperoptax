import jax
import jax.numpy as jnp
import pytest

from hyperoptax import kernels

_enable_x64 = (
    jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
)

x = jnp.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
y = jnp.array([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]])
x_long = jnp.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])


class TestRBF:
    def test_rbf_with_same_points(self):
        kernel = kernels.RBF(length_scale=1.0)
        # correlation matrix should be all ones
        assert jnp.allclose(kernel(x, x), jnp.full((3, 3), 1.0))

    def test_rbf_with_different_points(self):
        kernel = kernels.RBF(length_scale=1.0)
        # correlation matrix should be all exp(-1)
        assert jnp.allclose(kernel(x, y), jnp.full((3, 3), jnp.exp(-1)))

    def test_rbf_with_different_data_sizes(self):
        kernel = kernels.RBF(length_scale=1.0)
        # correlation matrix should be all exp(-1) with shape (4, 3)
        assert jnp.allclose(kernel(x_long, y), jnp.full((4, 3), jnp.exp(-1)))

    def test_rbf_with_different_length_scales(self):
        kernel = kernels.RBF(length_scale=2.0)
        # correlation matrix should be all exp(-1/4) with shape (3, 3)
        assert jnp.allclose(kernel(x, y), jnp.full((3, 3), jnp.exp(-1 / 4)))


class TestMatern:
    def test_matern_with_same_points(self):
        kernel = kernels.Matern(length_scale=1.0)
        # correlation matrix should be all ones
        assert jnp.allclose(kernel(x, x), jnp.full((3, 3), 1.0))

    def test_matern_with_different_points(self):
        kernel = kernels.Matern(length_scale=1.0, nu=0.5)
        # correlation matrix should be all exp(-sqrt(2))
        assert jnp.allclose(kernel(x, y), jnp.full((3, 3), jnp.exp(-jnp.sqrt(2))))

    def test_matern_with_jit(self):
        kernel = kernels.Matern(length_scale=1.0, nu=0.5)
        # correlation matrix should be all exp(-sqrt(2))
        jitted_kernel = jax.jit(kernel)
        assert jnp.allclose(
            jitted_kernel(x, y), jnp.full((3, 3), jnp.exp(-jnp.sqrt(2)))
        )

    def test_matern_nu_1_5(self):
        kernel = kernels.Matern(length_scale=1.0, nu=1.5)
        d = jnp.sqrt(2.0)  # distance between x[0] and y[0]
        K = jnp.sqrt(3) * d
        expected = (1 + K) * jnp.exp(-K)
        assert jnp.allclose(kernel(x, y), jnp.full((3, 3), expected), atol=1e-6)

    def test_matern_nu_2_5(self):
        kernel = kernels.Matern(length_scale=1.0, nu=2.5)
        d = jnp.sqrt(2.0)
        K = jnp.sqrt(5) * d
        expected = (1 + K + K**2 / 3) * jnp.exp(-K)
        assert jnp.allclose(kernel(x, y), jnp.full((3, 3), expected), atol=1e-6)

    def test_matern_nu_inf(self):
        # nu=inf should be equivalent to the RBF (squared-exponential) kernel
        matern_inf = kernels.Matern(length_scale=1.0, nu=jnp.inf)
        rbf = kernels.RBF(length_scale=1.0)
        assert jnp.allclose(matern_inf(x, y), rbf(x, y), atol=1e-6)

    def test_matern_invalid_nu_raises(self):
        with pytest.raises(ValueError, match="not supported"):
            kernels.Matern(length_scale=1.0, nu=3.0)


class TestARD:
    """Per-dimension length scales equal an isotropic kernel on rescaled inputs."""

    a = jnp.array([[0.1, 2.0, -1.0], [0.4, 0.5, 3.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    b = jnp.array([[0.3, 1.0, 0.0], [2.0, -2.0, 0.5]])
    ls = jnp.array([0.5, 2.0, 4.0])

    @pytest.mark.parametrize(
        "kernel",
        [kernels.RBF(), kernels.Matern(nu=0.5), kernels.Matern(nu=2.5)],
    )
    def test_vector_length_scale(self, kernel):
        K = kernel(self.a, self.b, length_scale=self.ls)
        assert K.shape == (4, 2)
        expected = kernel(self.a / self.ls, self.b / self.ls, length_scale=1.0)
        assert jnp.allclose(K, expected, atol=1e-6)
        # ...and it really is anisotropic.
        assert not jnp.allclose(K, kernel(self.a, self.b, length_scale=1.0))

    def test_unset_length_scale_defaults_to_one(self):
        assert kernels.RBF().length_scale is None
        assert jnp.allclose(
            kernels.RBF()(self.a, self.b), kernels.RBF(length_scale=1.0)(self.a, self.b)
        )


class TestBaseKernel:
    def test_base_kernel_call_raises(self):
        class MinimalKernel(kernels.BaseKernel):
            def __call__(self, x, y, length_scale=None):
                return super().__call__(x, y, length_scale)

        with pytest.raises(NotImplementedError):
            MinimalKernel()(x, y)


def _naive_cdist(a: jax.Array, b: jax.Array) -> jax.Array:
    d2 = jnp.sum((a[:, None] - b[None, :]) ** 2, axis=-1)
    safe = jnp.where(d2 == 0, jnp.ones_like(d2), d2)
    return jnp.where(d2 == 0, jnp.zeros_like(d2), jnp.sqrt(safe))


class TestCdist:
    def test_matches_naive_values_and_gradients(self):
        k1, k2 = jax.random.split(jax.random.PRNGKey(0))
        a = jax.random.normal(k1, (12, 16))
        b = jax.random.normal(k2, (9, 16))

        assert jnp.allclose(kernels.cdist(a, b), _naive_cdist(a, b), atol=1e-6)
        assert jnp.allclose(kernels.cdist(a, a), _naive_cdist(a, a), atol=1e-6)
        assert jnp.all(jnp.diag(kernels.cdist(a, a)) == 0.0)

        # Single-point query and empty-batch edge cases.
        assert jnp.allclose(kernels.cdist(a[:1], b), _naive_cdist(a[:1], b), atol=1e-6)
        assert kernels.cdist(a[:0], b).shape == (0, 9)

        # Gradients w.r.t. inputs and ARD length scales match naive cdist.
        ls = jnp.linspace(0.5, 2.0, 16)
        kernel = kernels.Matern(nu=2.5)
        g_fast = jax.grad(lambda s: jnp.sum(kernel(a, a, length_scale=s)))(ls)

        def _naive_matern25_sum(s):
            k = jnp.sqrt(5) * _naive_cdist(a / s, a / s)
            return jnp.sum((1.0 + k + k**2 / 3.0) * jnp.exp(-k))

        g_ref = jax.grad(_naive_matern25_sum)(ls)
        assert jnp.isfinite(g_fast).all()
        assert jnp.allclose(g_fast, g_ref, rtol=1e-5, atol=1e-5)

        g_self_x = jax.grad(lambda z: jnp.sum(kernels.cdist(z, z)))(a)
        assert jnp.isfinite(g_self_x).all()
        assert jnp.allclose(
            g_self_x, jax.grad(lambda z: jnp.sum(_naive_cdist(z, z)))(a), atol=1e-5
        )

    def test_large_offset_centering_preserves_accuracy_in_float32(self):
        with _enable_x64(False):
            k1, k2 = jax.random.split(jax.random.PRNGKey(1))
            offset = 1e4
            a = offset + jax.random.uniform(k1, (8, 12), dtype=jnp.float32)
            b = offset + jax.random.uniform(k2, (6, 12), dtype=jnp.float32)
            assert jnp.allclose(kernels.cdist(a, b), _naive_cdist(a, b), atol=1e-4)
            assert jnp.all(jnp.diag(kernels.cdist(a, a)) == 0.0)

    def test_high_dimensional_self_kernel_and_grad(self):
        # 6392D (MuJoCo Humanoid dimension): must run cleanly without (N, N, D).
        a = jax.random.uniform(jax.random.PRNGKey(2), (32, 6392))
        ls = jnp.ones(6392)
        kernel = kernels.Matern(nu=2.5)
        K = kernel(a, a, length_scale=ls)
        assert K.shape == (32, 32)
        assert jnp.all(jnp.diag(K) == 1.0)
        g = jax.grad(lambda s: jnp.sum(kernel(a, a, length_scale=s)))(ls)
        assert g.shape == (6392,)
        assert jnp.isfinite(g).all()


class TestCategoricalKernel:
    def test_exact_values_and_ard(self):
        kernel = kernels.CategoricalKernel()
        c1 = jnp.array([[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
        c2 = jnp.array([[0.0, 1.0], [2.0, 1.0]])
        ls = jnp.array([0.5, 2.0])
        K = kernel(c1, c2, length_scale=ls)
        expected = jnp.array(
            [
                [1.0, jnp.exp(-1.0 / 0.5)],
                [jnp.exp(-1.0 / 0.5), jnp.exp(-1.0 / 0.5)],
                [jnp.exp(-(1.0 / 0.5 + 1.0 / 2.0)), jnp.exp(-1.0 / 2.0)],
            ]
        )
        assert jnp.allclose(K, expected, atol=1e-6)
        assert jnp.allclose(jnp.diag(kernel(c1, c1, length_scale=ls)), 1.0)

    def test_permutation_invariance_and_psd(self):
        kernel = kernels.CategoricalKernel()
        c = jnp.array([[0, 0], [0, 1], [1, 2], [2, 0], [2, 1], [3, 2]], dtype=float)
        # Arbitrary relabeling of category IDs must leave K completely unchanged.
        perm0 = jnp.array([2, 3, 0, 1], dtype=float)
        perm1 = jnp.array([1, 2, 0], dtype=float)
        c_perm = jnp.stack(
            [perm0[c[:, 0].astype(int)], perm1[c[:, 1].astype(int)]], axis=-1
        )
        ls = jnp.array([0.7, 1.3])
        K = kernel(c, c, length_scale=ls)
        K_perm = kernel(c_perm, c_perm, length_scale=ls)
        assert jnp.allclose(K, K_perm, atol=1e-7)
        eigs = jnp.linalg.eigvalsh(K)
        assert jnp.all(eigs > 0.0)

    def test_smooth_length_scale_gradient_and_jit(self):
        kernel = kernels.CategoricalKernel()
        c = jnp.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0]])
        ls = jnp.array([0.8, 1.5])
        K = jax.jit(lambda a, b, s: kernel(a, b, length_scale=s))(c, c, ls)
        assert K.shape == (3, 3)
        g = jax.grad(lambda s: jnp.sum(kernel(c, c, length_scale=s)))(ls)
        assert jnp.isfinite(g).all()
        # Larger length scale increases off-diagonal correlation.
        assert jnp.all(g > 0.0)


class TestMixedKernel:
    def _sample_data(self):
        x = jnp.array(
            [
                [0.1, 0.0, 0.8],
                [0.4, 1.0, 0.2],
                [0.9, 2.0, 0.5],
                [0.2, 0.0, 0.9],
            ]
        )
        ls = jnp.array([0.6, 1.2, 0.8])
        return x, ls

    def test_mix_endpoints_match_additive_and_product(self):
        x, ls = self._sample_data()
        cont = kernels.Matern(nu=2.5)
        cat = kernels.CategoricalKernel()
        k_cont = cont(x[:, [0, 2]], x[:, [0, 2]], length_scale=ls[jnp.array([0, 2])])
        k_cat = cat(x[:, [1]], x[:, [1]], length_scale=ls[jnp.array([1])])

        mixed_prod = kernels.MixedKernel(
            cont_dims=(0, 2), cat_dims=(1,), continuous_kernel=cont, mix=1.0
        )
        mixed_add = kernels.MixedKernel(
            cont_dims=(0, 2), cat_dims=(1,), continuous_kernel=cont, mix=0.0
        )
        assert jnp.allclose(
            mixed_prod(x, x, length_scale=ls), k_cont * k_cat, atol=1e-6
        )
        assert jnp.allclose(
            mixed_add(x, x, length_scale=ls), 0.5 * (k_cont + k_cat), atol=1e-6
        )

    def test_unit_diagonal_psd_and_gradients(self):
        x, ls = self._sample_data()
        mixed = kernels.MixedKernel(cont_dims=(0, 2), cat_dims=(1,), mix=0.5)
        K = mixed(x, x, length_scale=ls, mix=jnp.array(0.35))
        assert jnp.allclose(jnp.diag(K), 1.0, atol=1e-6)
        assert jnp.allclose(K, K.T, atol=1e-6)
        assert jnp.all(jnp.linalg.eigvalsh(K) > 0.0)

        g_ls = jax.grad(lambda s: jnp.sum(mixed(x, x, length_scale=s)))(ls)
        g_mix = jax.grad(lambda m: jnp.sum(mixed(x, x, length_scale=ls, mix=m)))(
            jnp.array(0.5)
        )
        g_x = jax.grad(lambda z: jnp.sum(mixed(z, x, length_scale=ls)))(x[:1])
        assert jnp.isfinite(g_ls).all()
        assert jnp.isfinite(g_mix)
        assert jnp.isfinite(g_x).all()
        # Categorical column gradient is zero; continuous columns have nonzero grads.
        assert float(g_x[0, 1]) == 0.0
        assert jnp.any(g_x[0, jnp.array([0, 2])] != 0.0)

    def test_equality_and_hash(self):
        cont = kernels.Matern(nu=2.5)
        k1 = kernels.MixedKernel(cont_dims=(0,), cat_dims=(1,), continuous_kernel=cont)
        k2 = kernels.MixedKernel(cont_dims=(0,), cat_dims=(1,), continuous_kernel=cont)
        assert k1 == k2
        assert hash(k1) == hash(k2)
