r"""The Poisson process.

A Poisson process $N = (N_t)_{0 \le t \le T}$ with rate $\lambda > 0$ starts at
$N_0 = 0$, has independent and stationary increments, and
$N_t - N_s \sim \mathrm{Poisson}(\lambda (t - s))$. It is the simplest Lévy
process with jumps: it moves only by jumps of size one.

Simulation is exact. The waiting times between jumps are independent
$\mathrm{Exp}(\lambda)$ variables, so the jump times are their running sum, and
$N_t$ is the number of jump times in $[0, t]$.

JAX needs array shapes fixed in advance, while the number of jumps in $[0, T]$
is random. So a fixed number `n_max` of jump times is drawn, chosen by
`max_jumps` to be far more than will fit in $[0, T]$; the ones past $T$ are
simply never reached.
"""

import math
from functools import partial

import jax
import jax.numpy as jnp


def max_jumps(rate: float, horizon: float) -> int:
    r"""A number of jumps that $[0, T]$ will essentially never exceed.

    $N_T$ has mean and variance $\lambda T$; this is the mean plus ten standard
    deviations, plus ten.
    """
    mean = rate * horizon
    return math.ceil(mean + 10.0 * math.sqrt(mean) + 10.0)


def jump_times(key, rate, n_max: int):
    """The first `n_max` jump times of one path, increasing. Shape `(n_max,)`."""
    waits = jax.random.exponential(key, (n_max,)) / rate
    return jnp.cumsum(waits)


@partial(jax.jit, static_argnames=("n_paths", "n_max"))
def sample_jump_times(key, rate, n_paths: int, n_max: int):
    """Jump times of `n_paths` independent paths. Shape `(n_paths, n_max)`."""
    keys = jax.random.split(key, n_paths)
    return jax.vmap(jump_times, in_axes=(0, None, None))(keys, rate, n_max)


@jax.jit
def counts_at(jumps, times):
    """$N_t$ at each of `times`, for one path's jump times: the number of jumps
    in $[0, t]$. Right-continuous, so a jump at exactly $t$ is counted."""
    return jnp.searchsorted(jumps, times, side="right")
