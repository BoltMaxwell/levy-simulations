import jax
import jax.numpy as jnp

from levysim import KeyStream, counts_at, max_jumps, sample_jump_times

RATE, HORIZON, N_PATHS = 10.0, 1.0, 50_000


def paths():
    n_max = max_jumps(RATE, HORIZON)
    return sample_jump_times(jax.random.key(0), RATE, N_PATHS, n_max)


def test_enough_jumps_drawn():
    # Every path's last drawn jump is past the horizon, so no path was cut short.
    assert bool(jnp.all(paths()[:, -1] > HORIZON))


def test_count_at_horizon_is_poisson():
    n_T = jnp.sum(paths() <= HORIZON, axis=1)
    # Poisson(rate * T): mean and variance both equal rate * T = 10.
    se = (RATE * HORIZON / N_PATHS) ** 0.5
    assert abs(float(n_T.mean()) - RATE * HORIZON) < 5 * se
    assert abs(float(n_T.var()) - RATE * HORIZON) < 0.3


def test_stationary_increments():
    j = paths()
    early = jnp.sum(j <= 0.3, axis=1)
    late = jnp.sum((j > 0.7) & (j <= 1.0), axis=1)
    se = (RATE * 0.3 / N_PATHS) ** 0.5
    assert abs(float(early.mean()) - 3.0) < 5 * se
    assert abs(float(late.mean()) - 3.0) < 5 * se


def test_counts_at_is_right_continuous():
    jumps = jnp.array([0.2, 0.5, 0.9])
    got = counts_at(jumps, jnp.array([0.0, 0.2, 0.49, 0.5, 1.0]))
    assert got.tolist() == [0, 1, 1, 2, 3]


def test_keystream_gives_distinct_keys():
    keys = KeyStream(0)
    a = jax.random.normal(keys(), (4,))
    b = jax.random.normal(keys(), (4,))
    assert not bool(jnp.allclose(a, b))
    assert keys(5).shape == (5,)
