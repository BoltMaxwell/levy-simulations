r"""Bayesian fits of the diffusion (M0) and jump-diffusion (M1) by NUTS.

The target is the posterior of the unconstrained parameters
$\theta = (b, \log\sigma, \log\lambda, \mu_J, \log\sigma_J)$ (M0: the first two)
given i.i.d. increments, with the jump count marginalised out as in
`levysim.merton`. Every prior is a normal distribution on the unconstrained
scale (so log-normal on $\sigma$, $\lambda$, $\sigma_J$):

$$
\theta_k \sim \mathrm{Normal}(m_k, s_k^2) \quad\text{independently.}
$$

`default_priors` builds the means and standard deviations from the data's robust
daily scale $\hat s$ (1.4826 MAD of the increments) and $\Delta t$; the numbers
are written out in the docstring of that function and printed by the examples.

Sampling is `blackjax.nuts` with window adaptation, several chains in parallel
through `jax.vmap`, started from draws of the prior.

For M1 the sampler works in the coordinates
$\phi = (m, \log\sigma, \log\lambda, \mu_J, \log\sigma_J)$ with
$m = b + \lambda\mu_J$, the mean drift. The data pin down $m$ well but $b$ and
$\mu_J$ separately only along the ridge $b + \lambda\mu_J = m$, which in the
original coordinates forces very long NUTS trajectories. The map
$\phi \mapsto \theta$, $b = m - \lambda\mu_J$, has unit Jacobian (for fixed
other coordinates $b$ is a translate of $m$), so the target is the same
posterior, the priors still being on $b$, and the returned draws are of $\theta$.
"""

from dataclasses import dataclass

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm

from levysim.merton import log_pdf_m0, log_pdf_m1, robust_scale


@dataclass(frozen=True)
class Priors:
    """Means and standard deviations of independent normal priors on theta."""

    mean: tuple
    sd: tuple
    names: tuple

    def log_prior(self, theta):
        return jnp.sum(norm.logpdf(theta, jnp.asarray(self.mean), jnp.asarray(self.sd)))

    def sample(self, key, n):
        return jnp.asarray(self.mean) + jnp.asarray(self.sd) * jax.random.normal(
            key, (n, len(self.mean)))


def default_priors(x, dt, model: str = "m1", lam_median: float = 6.0, lam_sd: float = 0.75,
                   jump_scales: float = 3.0):
    r"""The priors, with $\hat s$ the robust daily scale of `x`.

    | parameter | prior |
    |---|---|
    | $b$ | $\mathrm{Normal}(0,\ (\hat s/\Delta t)^2)$: a daily drift $b\Delta t$ with sd $\hat s$ |
    | $\log\sigma$ | $\mathrm{Normal}(\log(\hat s/\sqrt{\Delta t}),\ 0.5^2)$ |
    | $\log\lambda$ | $\mathrm{Normal}(\log m_\lambda,\ s_\lambda^2)$, default $m_\lambda = 6$ jumps a year, $s_\lambda = 0.75$ |
    | $\mu_J$ | $\mathrm{Normal}(0,\ (3\hat s)^2)$ |
    | $\log\sigma_J$ | $\mathrm{Normal}(\log(3\hat s),\ 0.5^2)$: jumps are about three daily scales |
    """
    s = robust_scale(x)
    mean = [0.0, np.log(s / np.sqrt(dt))]
    sd = [s / dt, 0.5]
    names = ["b", "log_sigma"]
    if model == "m1":
        mean += [np.log(lam_median), 0.0, np.log(jump_scales * s)]
        sd += [lam_sd, 3.0 * s, 0.5]
        names += ["log_lambda", "mu_J", "log_sigma_J"]
    return Priors(tuple(map(float, mean)), tuple(map(float, sd)), tuple(names))


def run_nuts(key, x, dt, priors: Priors, model: str = "m1", n_chains: int = 4,
             n_warmup: int = 1000, n_samples: int = 1000):
    """NUTS on the posterior. Returns `(samples, info)`.

    `samples` has shape `(n_chains, n_samples, d)`; `info` holds the number of
    divergent transitions per chain and the adapted step sizes.
    """
    x = jnp.asarray(x)
    log_pdf = log_pdf_m1 if model == "m1" else log_pdf_m0

    def to_theta(phi):
        if model == "m1":  # b = m - lambda mu_J
            return phi.at[0].set(phi[0] - jnp.exp(phi[2]) * phi[3])
        return phi

    def to_phi(theta):
        if model == "m1":
            return theta.at[0].set(theta[0] + jnp.exp(theta[2]) * theta[3])
        return theta

    def logdensity(phi):
        theta = to_theta(phi)
        return priors.log_prior(theta) + jnp.sum(log_pdf(theta, x, dt))

    k_init, k_warm, k_run = jax.random.split(key, 3)
    inits = jax.vmap(to_phi)(priors.sample(k_init, n_chains))
    warmup = blackjax.window_adaptation(blackjax.nuts, logdensity, target_acceptance_rate=0.9)

    def one_chain(k, init):
        kw, ks = jax.random.split(k)
        (state, params), _ = warmup.run(kw, init, num_steps=n_warmup)
        kernel = blackjax.nuts(logdensity, **params).step

        def step(s, k):
            s, info = kernel(k, s)
            return s, (s.position, info.is_divergent)

        _, (pos, div) = jax.lax.scan(step, state, jax.random.split(ks, n_samples))
        return pos, div.sum(), params["step_size"]

    samples, div, eps = jax.jit(jax.vmap(one_chain))(jax.random.split(k_run, n_chains), inits)
    samples = jax.vmap(jax.vmap(to_theta))(samples)
    return np.asarray(samples), dict(divergences=np.asarray(div), step_size=np.asarray(eps))


def diagnostics(samples, names):
    """Rank-normalised split R-hat and bulk/tail ESS per parameter, via ArviZ."""
    import arviz as az

    data = {n: samples[..., i] for i, n in enumerate(names)}
    r, eb, et = az.rhat(data), az.ess(data, method="bulk"), az.ess(data, method="tail")
    return {n: dict(rhat=float(r[n]), ess_bulk=float(eb[n]), ess_tail=float(et[n])) for n in names}
