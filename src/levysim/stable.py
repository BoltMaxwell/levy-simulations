r"""Symmetric $\alpha$-stable Lévy processes.

For $0 < \alpha \le 2$ the symmetric $\alpha$-stable process $L$ with scale
$\gamma > 0$ has

$$\mathbb E\left[e^{iuL_t}\right] = \exp\left(-t\,\gamma^\alpha \lvert u\rvert^\alpha\right).$$

For $\alpha = 2$ it is Brownian motion with variance $2\gamma^2 t$, and for
$\alpha = 1$ the Cauchy process. For $\alpha < 2$ there is no Brownian part and
the Lévy measure is $\nu(dx) = C\,\lvert x\rvert^{-1-\alpha}\,dx$, which has
infinite mass near $0$: the process moves only by jumps, infinitely many of them
in every interval. Its paths have finite variation exactly when $\alpha < 1$.

Simulation on a time grid is exact at the grid points. The increments over the
grid steps are independent, and by self-similarity an increment over a step
$\Delta t$ is $\gamma\,\Delta t^{1/\alpha}$ times a standard symmetric stable
variable. That variable is drawn with the method of Chambers, Mallows and Stuck
(J. Amer. Statist. Assoc. 71 (1976), 340-344). Between grid points the path is
not simulated, so the jumps inside a step are seen only through their sum.
"""

import jax
import jax.numpy as jnp


def stable_variates(key, shape, alpha):
    r"""Standard symmetric $\alpha$-stable variables: $\mathbb E[e^{iuX}] = e^{-\lvert u\rvert^\alpha}$.

    With $U$ uniform on $(-\pi/2, \pi/2)$ and $W \sim \mathrm{Exp}(1)$ independent,

    $$X = \frac{\sin(\alpha U)}{\cos(U)^{1/\alpha}}
          \left(\frac{\cos((1-\alpha)U)}{W}\right)^{(1-\alpha)/\alpha}.$$
    """
    k_u, k_w = jax.random.split(key)
    eps = 1e-6  # keep cos(U) away from zero in single precision
    u = jax.random.uniform(k_u, shape, minval=-jnp.pi / 2 + eps, maxval=jnp.pi / 2 - eps)
    w = jax.random.exponential(k_w, shape)
    return (
        jnp.sin(alpha * u)
        / jnp.cos(u) ** (1.0 / alpha)
        * (jnp.cos((1.0 - alpha) * u) / w) ** ((1.0 - alpha) / alpha)
    )


def stable_path(key, alpha, horizon, n_steps: int, scale=1.0):
    """$L$ at the times of `time_grid(horizon, n_steps)`. Shape `(n_steps + 1,)`."""
    dt = horizon / n_steps
    steps = scale * dt ** (1.0 / alpha) * stable_variates(key, (n_steps,), alpha)
    return jnp.concatenate([jnp.zeros(1), jnp.cumsum(steps)])
