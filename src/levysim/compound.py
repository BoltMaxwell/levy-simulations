r"""The compound Poisson process.

$X_t = \sum_{k=1}^{N_t} J_k$, where $N$ is a Poisson process with rate
$\lambda$ and the jump sizes $J_1, J_2, \dots$ are independent with a common
distribution $F$, independent of $N$. Jumps arrive as in a Poisson process, but
each has a random size. Its Lévy measure is $\nu(dx) = \lambda F(dx)$.

Simulation is exact: draw the jump times as for a Poisson process, draw one
size per jump time, and add up the sizes of the jumps that have happened.
Here $F$ is a normal distribution.
"""

import jax
import jax.numpy as jnp

from levysim.poisson import counts_at


def normal_jump_sizes(key, n_max: int, mean, std):
    """`n_max` independent jump sizes, $J_k \\sim \\mathrm{Normal}(\\mu_J, \\sigma_J^2)$."""
    return mean + std * jax.random.normal(key, (n_max,))


def compound_at(jumps, sizes, times):
    """$X_t$ at each of `times`, for one path's jump times and sizes: the sum of
    the sizes of the jumps in $[0, t]$. Right-continuous."""
    running = jnp.concatenate([jnp.zeros(1), jnp.cumsum(sizes)])
    return running[counts_at(jumps, times)]
