r"""Brownian motion.

A standard Brownian motion $W = (W_t)_{0 \le t \le T}$ starts at $W_0 = 0$, has
independent and stationary increments with $W_t - W_s \sim \mathrm{Normal}(0,
t - s)$, and has continuous paths. It is the only Lévy process without jumps,
up to a drift and a scale.

Simulation on a time grid is exact at the grid points: the increments over the
grid steps are independent normal variables, and the path is their running sum.
Between grid points the path is not simulated.
"""

import jax
import jax.numpy as jnp


def time_grid(horizon, n_steps: int):
    """The `n_steps + 1` equally spaced times from $0$ to $T$."""
    return jnp.linspace(0.0, horizon, n_steps + 1)


def brownian_path(key, horizon, n_steps: int):
    """$W$ at the times of `time_grid(horizon, n_steps)`. Shape `(n_steps + 1,)`."""
    dt = horizon / n_steps
    steps = jax.random.normal(key, (n_steps,)) * jnp.sqrt(dt)
    return jnp.concatenate([jnp.zeros(1), jnp.cumsum(steps)])
