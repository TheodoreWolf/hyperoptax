import jax
import jax.numpy as jnp
import pytest

from hyperoptax import spaces as sp


def test_space():
    space = sp.LinearSpace(0, 1)
    assert space.sample(jax.random.PRNGKey(0)).shape == (1,)


def test_space_sample_in_pytree():
    space = {"a": sp.LinearSpace(0, 1), "b": sp.LinearSpace(2, 3)}
    key = jax.random.PRNGKey(0)
    sample = jax.tree.map(
        lambda x: x.sample(key), space, is_leaf=lambda x: isinstance(x, sp.Space)
    )
    assert sample["a"].shape == (1,)
    assert sample["b"].shape == (1,)


def test_discrete_space():
    space = sp.DiscreteSpace([0, 1, 2, 3])
    assert space.sample(jax.random.PRNGKey(0)).shape == (1,)
    assert space.sample(jax.random.PRNGKey(0)) in [0, 1, 2, 3]


def test_discrete_space_sample_in_pytree():
    space = {"a": sp.DiscreteSpace([0, 1, 2, 3]), "b": sp.DiscreteSpace([4, 5, 6, 7])}
    key = jax.random.PRNGKey(0)
    sample = jax.tree.map(
        lambda x: x.sample(key),
        space,
        is_leaf=lambda x: isinstance(x, sp.DiscreteSpace),
    )
    assert sample["a"].shape == (1,)
    assert sample["b"].shape == (1,)
    assert sample["a"] in [0, 1, 2, 3]
    assert sample["b"] in [4, 5, 6, 7]


def test_log_space():
    space = sp.LogSpace(1e-4, 1e-1)
    assert space.sample(jax.random.PRNGKey(0)).shape == (1,)
    assert space.sample(jax.random.PRNGKey(0)) > 1e-4
    assert space.sample(jax.random.PRNGKey(0)) < 1e-1


def test_log_space_sample_in_pytree():
    space = {"a": sp.LogSpace(1e-4, 1e-1), "b": sp.LogSpace(1e-3, 1e-2)}
    key = jax.random.PRNGKey(0)
    sample = jax.tree.map(
        lambda x: x.sample(key), space, is_leaf=lambda x: isinstance(x, sp.LogSpace)
    )
    assert sample["a"].shape == (1,)
    assert sample["b"].shape == (1,)
    assert sample["a"] > 1e-4
    assert sample["a"] < 1e-1
    assert sample["b"] < 1e-2
    assert sample["b"] > 1e-3


def test_logspace_with_different_bases():
    space = sp.LogSpace(2, 64, base=2)
    sample = space.sample(jax.random.PRNGKey(0))
    assert sample.shape == (1,)
    assert sample > 2
    assert sample < 64


def test_qspace():
    space = sp.QLinearSpace(0, 100)
    sample = space.sample(jax.random.PRNGKey(0))
    assert sample.shape == (1,)
    assert sample.dtype == jnp.int32
    assert sample >= 0
    assert sample <= 100


def test_qlogspace():
    space = sp.QLogSpace(2, 128, base=2)
    sample = space.sample(jax.random.PRNGKey(0))
    assert sample.shape == (1,)
    assert sample.dtype == jnp.int32
    assert sample >= 2
    assert sample <= 128


def test_space_post_init():
    sp.LogSpace(0, 10, base=2)
    with pytest.raises(AssertionError):
        sp.LogSpace(10, 0)
    with pytest.raises(AssertionError):
        sp.LogSpace(0, 10, base=1)


def test_space_base_cannot_instantiate():
    # Space.sample is abstract — subclasses must override it
    with pytest.raises(TypeError):
        sp.Space()


def test_discrete_space_lower_upper_bound():
    space = sp.DiscreteSpace([3, 1, 4, 1, 5, 9])
    assert space.lower_bound == 1.0
    assert space.upper_bound == 9.0


def test_discrete_space_transform_snaps_to_nearest():
    space = sp.DiscreteSpace([0.0, 0.25, 0.5, 0.75, 1.0])
    assert float(space.transform(jnp.array([0.1]))[0]) == pytest.approx(0.0)
    assert float(space.transform(jnp.array([0.4]))[0]) == pytest.approx(0.5)
    assert float(space.transform(jnp.array([0.9]))[0]) == pytest.approx(1.0)


def test_discrete_space_transform_preserves_shape():
    space = sp.DiscreteSpace([0, 1, 2])
    assert space.transform(jnp.array([1.4])).shape == (1,)
    assert space.transform(jnp.array(1.4)).shape == ()


def test_linear_space_lower_upper_bound():
    space = sp.LinearSpace(2.0, 8.0)
    assert space.lower_bound == 2.0
    assert space.upper_bound == 8.0


class TestUnitMapping:
    @pytest.mark.parametrize(
        "space, values",
        [
            (sp.LinearSpace(-5.0, 10.0), [-5.0, 0.0, 2.5, 10.0]),
            (sp.LogSpace(1e-5, 1e-1), [1e-5, 3e-4, 1e-1]),
            (sp.QLinearSpace(1, 16), [1, 7, 16]),
            (sp.QLogSpace(1, 1024), [1, 32, 1024]),
            (sp.DiscreteSpace((1, 2, 4, 8)), [1, 2, 4, 8]),
        ],
    )
    def test_round_trip_and_range(self, space, values):
        values = jnp.array(values)
        unit = space.to_unit(values)
        assert jnp.all((unit >= 0.0) & (unit <= 1.0))
        assert jnp.allclose(unit[0], 0.0) and jnp.allclose(unit[-1], 1.0, atol=1e-6)
        assert jnp.allclose(space.transform(space.from_unit(unit)), values, rtol=1e-5)

    def test_log_space_is_affine_in_log(self):
        space = sp.LogSpace(1e-4, 1.0)
        # The unit midpoint is the geometric mean, not the arithmetic one.
        assert jnp.allclose(space.from_unit(0.5), 1e-2, rtol=1e-5)
        assert jnp.allclose(space.to_unit(1e-3), 0.25, atol=1e-6)

    def test_single_value_discrete_space(self):
        space = sp.DiscreteSpace((3.0,))
        unit = space.to_unit(jnp.array([3.0]))
        assert jnp.isfinite(unit).all()
        assert jnp.allclose(space.transform(space.from_unit(unit)), 3.0)

    def test_discrete_from_uniform_is_balanced(self):
        # Non-uniformly spaced values should still receive equal probability
        # mass under uniform/Sobol coordinates (no endpoint half-mass bias).
        space = sp.DiscreteSpace((1, 2, 4, 8))
        u = jnp.linspace(0.0, 1.0, 400, endpoint=False)
        mapped = space.from_uniform(u)
        for val in (1, 2, 4, 8):
            assert int(jnp.sum(mapped == val)) == 100

    def test_discrete_list_coerced_to_tuple_and_jittable(self):
        space = sp.DiscreteSpace([1, 2, 4])
        assert isinstance(space.values, tuple)
        fn = jax.jit(lambda s, k: s.sample(k))
        assert int(fn(space, jax.random.PRNGKey(0))[0]) in (1, 2, 4)

    def test_discrete_empty_raises(self):
        with pytest.raises(ValueError, match="at least one value"):
            sp.DiscreteSpace([])


class TestCategoricalSpace:
    def test_validation(self):
        with pytest.raises(ValueError, match="at least one value"):
            sp.CategoricalSpace([])
        with pytest.raises(ValueError, match="unique"):
            sp.CategoricalSpace(["relu", "gelu", "relu"])
        with pytest.raises(TypeError, match="hashable"):
            sp.CategoricalSpace([{"a": 1}, {"b": 2}])

    def test_list_coerced_to_tuple_and_jittable(self):
        space = sp.CategoricalSpace(["relu", "gelu", "silu"])
        assert space.values == ("relu", "gelu", "silu")
        assert space.n_values == 3
        fn = jax.jit(lambda s, k: s.sample(k))
        out = fn(space, jax.random.PRNGKey(0))
        assert out.shape == (1,)
        assert out.dtype == jnp.int32
        assert 0 <= int(out[0]) < 3

    def test_transform_and_unit_round_trip(self):
        space = sp.CategoricalSpace(("relu", "gelu", "silu", "tanh"))
        idxs = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
        unit = space.to_unit(idxs)
        assert jnp.all((unit >= 0.0) & (unit <= 1.0))
        assert jnp.array_equal(space.transform(space.from_unit(unit)), idxs)
        # Out-of-range and fractional inputs snap & clip to valid int32 indices.
        snapped = space.transform(jnp.array([-2.0, 0.4, 1.6, 9.0]))
        assert snapped.dtype == jnp.int32
        assert jnp.array_equal(snapped, jnp.array([0, 0, 2, 3], dtype=jnp.int32))

    def test_single_value_categorical_space(self):
        space = sp.CategoricalSpace(("relu",))
        assert int(space.sample(jax.random.PRNGKey(0))[0]) == 0
        unit = space.to_unit(jnp.array([0]))
        assert jnp.isfinite(unit).all()
        assert int(space.transform(space.from_unit(unit))[0]) == 0
        assert space.decode(jnp.array(0)) == "relu"

    def test_from_uniform_is_balanced(self):
        space = sp.CategoricalSpace(("a", "b", "c", "d"))
        u = jnp.linspace(0.0, 1.0, 400, endpoint=False)
        idxs = space.from_uniform(u)
        assert idxs.dtype == jnp.int32
        for i in range(4):
            assert int(jnp.sum(idxs == i)) == 100
        # u == 1.0 clips cleanly to K - 1.
        assert int(space.from_uniform(jnp.array(1.0))) == 3

    def test_decode_and_decode_params(self):
        act_space = sp.CategoricalSpace(("relu", "gelu", "silu"))
        assert act_space.decode(jnp.array(1)) == "gelu"
        assert act_space.decode(jnp.array([0, 2, 1])) == ["relu", "silu", "gelu"]
        assert act_space.decode(jnp.array([[0, 1], [2, 0]])) == [
            ["relu", "gelu"],
            ["silu", "relu"],
        ]

        space = {
            "lr": sp.LogSpace(1e-4, 1e-1),
            "model": {"act": act_space, "width": sp.DiscreteSpace((32, 64))},
        }
        raw = {
            "lr": jnp.array(1e-3),
            "model": {"act": jnp.array(2, dtype=jnp.int32), "width": jnp.array(64)},
        }
        decoded = sp.decode_params(space, raw)
        assert decoded["model"]["act"] == "silu"
        assert float(decoded["lr"]) == pytest.approx(1e-3)
        assert int(decoded["model"]["width"]) == 64

    def test_apply_dispatches_under_jit_and_vmap(self):
        acts = sp.CategoricalSpace((jax.nn.relu, jax.nn.gelu, jax.nn.silu, jnp.tanh))
        x = jnp.array([-1.5, -0.2, 0.5, 2.0])
        idxs = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
        out = jax.jit(jax.vmap(lambda idx: acts.apply(idx, x)))(idxs)
        expected = jnp.stack([fn(x) for fn in acts.values])
        assert jnp.allclose(out, expected, atol=1e-6)

    def test_apply_supports_kwargs_and_rejects_non_callables(self):
        fns = sp.CategoricalSpace(
            (lambda x, scale=1.0: x * scale, lambda x, scale=1.0: -x * scale)
        )
        x = jnp.array([1.0, 2.0])
        assert jnp.allclose(fns.apply(1, x, scale=3.0), jnp.array([-3.0, -6.0]))

        str_space = sp.CategoricalSpace(("relu", "gelu"))
        with pytest.raises(TypeError, match="callable"):
            str_space.apply(0, x)
