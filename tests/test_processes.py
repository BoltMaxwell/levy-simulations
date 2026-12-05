import jax
import jax.numpy as jnp

from levysim import (
    brownian_path,
    compound_at,
    jump_diffusion_path,
    max_jumps,
    normal_jump_sizes,
    sample_jump_times,
)

N_PATHS, HORIZON, N_STEPS = 50_000, 1.0, 64
RATE, MU_J, SD_J = 10.0, 0.3, 0.5


def test_brownian_variance_and_independent_increments():
    keys = jax.random.split(jax.random.key(1), N_PATHS)
    w = jax.vmap(lambda k: brownian_path(k, HORIZON, N_STEPS))(keys)
    assert bool(jnp.all(w[:, 0] == 0.0))
    # Var W_T = T, Var W_{T/2} = T/2.
    assert abs(float(w[:, -1].var()) - 1.0) < 0.03
    assert abs(float(w[:, N_STEPS // 2].var()) - 0.5) < 0.02
    # Increments over disjoint intervals are uncorrelated.
    first, second = w[:, N_STEPS // 2], w[:, -1] - w[:, N_STEPS // 2]
    assert abs(float(jnp.corrcoef(first, second)[0, 1])) < 0.02


def test_compound_poisson_moments():
    n_max = max_jumps(RATE, HORIZON)
    taus = sample_jump_times(jax.random.key(2), RATE, N_PATHS, n_max)
    keys = jax.random.split(jax.random.key(3), N_PATHS)
    sizes = jax.vmap(lambda k: normal_jump_sizes(k, n_max, MU_J, SD_J))(keys)
    x_T = jax.vmap(compound_at, in_axes=(0, 0, None))(taus, sizes, jnp.array([HORIZON]))[:, 0]
    # E X_T = lambda T E[J];  Var X_T = lambda T E[J^2].
    mean, var = RATE * HORIZON * MU_J, RATE * HORIZON * (SD_J**2 + MU_J**2)
    assert abs(float(x_T.mean()) - mean) < 5 * (var / N_PATHS) ** 0.5
    assert abs(float(x_T.var()) - var) < 0.1


def test_compound_is_right_continuous():
    taus, sizes = jnp.array([0.2, 0.5]), jnp.array([1.0, -3.0])
    got = compound_at(taus, sizes, jnp.array([0.0, 0.2, 0.49, 0.5, 1.0]))
    assert got.tolist() == [0.0, 1.0, 1.0, -2.0, -2.0]


def test_jump_diffusion_moments():
    b, sigma = 0.7, 0.4
    n_max = max_jumps(RATE, HORIZON)
    keys = jax.random.split(jax.random.key(4), N_PATHS)
    path, n = jax.vmap(
        lambda k: jump_diffusion_path(k, b, sigma, RATE, MU_J, SD_J, HORIZON, N_STEPS, n_max)
    )(keys)
    assert bool(jnp.all(n[:, -1] < n_max))
    l_T = path[:, -1]
    # Compensated jumps have mean zero, so E L_T = bT.
    var = sigma**2 * HORIZON + RATE * HORIZON * (SD_J**2 + MU_J**2)
    assert abs(float(l_T.mean()) - b * HORIZON) < 5 * (var / N_PATHS) ** 0.5
    assert abs(float(l_T.var()) - var) < 0.1
