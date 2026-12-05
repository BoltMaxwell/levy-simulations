import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levysim import KeyStream, stable_path, stable_variates

U = jnp.array([0.3, 1.0, 2.5])


def empirical_cf(x):
    """The real part of the empirical characteristic function at U (the law is symmetric)."""
    return np.asarray(jnp.cos(U[:, None] * x[None, :]).mean(axis=1))


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0])
def test_variates_have_the_stable_characteristic_function(alpha):
    x = stable_variates(KeyStream(0)(), (400_000,), alpha)
    assert bool(jnp.isfinite(x).all())
    # sd of each estimate is at most 1 / sqrt(n) = 0.0016
    np.testing.assert_allclose(empirical_cf(x), np.exp(-np.asarray(U) ** alpha), atol=0.008)


def test_cauchy_quartiles():
    x = stable_variates(KeyStream(1)(), (400_000,), 1.0)
    np.testing.assert_allclose(np.quantile(np.asarray(x), [0.25, 0.75]), [-1.0, 1.0], atol=0.02)


@pytest.mark.parametrize("alpha", [0.7, 1.5])
def test_path_endpoint_law_and_scale(alpha):
    """L_T has exponent -T gamma^alpha |u|^alpha whatever the grid."""
    horizon, scale = 2.0, 0.6
    keys = KeyStream(2)(50_000)
    end = jax.vmap(lambda k: stable_path(k, alpha, horizon, 64, scale)[-1])(keys)
    want = np.exp(-horizon * scale**alpha * np.asarray(U) ** alpha)
    np.testing.assert_allclose(empirical_cf(end), want, atol=0.02)


def test_path_starts_at_zero_and_has_the_grid_shape():
    path = stable_path(KeyStream(3)(), 1.5, 1.0, 100)
    assert path.shape == (101,) and float(path[0]) == 0.0
