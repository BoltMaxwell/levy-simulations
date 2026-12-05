r"""The Lévy jump-diffusion.

Equation (3.1) of Papapantoleon's notes:

$$
L_t = bt + \sigma W_t + \Bigl(\sum_{k=1}^{N_t} J_k - t\lambda\kappa\Bigr),
$$

a drift, a Brownian motion and a compensated compound Poisson process, all
independent. $N$ has rate $\lambda$, the jump sizes $J_k$ have distribution $F$
with mean $\kappa$, and subtracting $t\lambda\kappa$ removes the mean of the
jumps, so that $\mathbb{E}[L_t] = bt$. Here $F$ is
$\mathrm{Normal}(\mu_J, \sigma_J^2)$, so $\kappa = \mu_J$.

Simulation is exact at the grid points: the three parts are simulated
separately and added. A jump that falls between two grid points shows up at
the later one.
"""

from functools import partial

import jax

from levysim.brownian import brownian_path, time_grid
from levysim.compound import compound_at, normal_jump_sizes
from levysim.poisson import counts_at, jump_times


@partial(jax.jit, static_argnames=("n_steps", "n_max"))
def jump_diffusion_path(
    key, b, sigma, rate, jump_mean, jump_std, horizon, n_steps: int, n_max: int
):
    """One path on `time_grid(horizon, n_steps)`.

    Returns `(L, N)`, each of shape `(n_steps + 1,)`: the path and the number of
    jumps so far. `N` shows where the jumps are, and `N[-1] < n_max` confirms
    that enough jump times were drawn.
    """
    k_w, k_t, k_j = jax.random.split(key, 3)
    t = time_grid(horizon, n_steps)
    w = brownian_path(k_w, horizon, n_steps)
    taus = jump_times(k_t, rate, n_max)
    sizes = normal_jump_sizes(k_j, n_max, jump_mean, jump_std)
    jumps = compound_at(taus, sizes, t)
    path = b * t + sigma * w + jumps - t * rate * jump_mean
    return path, counts_at(taus, t)
