import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from levysim import KeyStream, jump_diffusion_path
from levysim.bayes import default_priors, diagnostics, run_nuts
from levysim.merton import (
    cdf_m1,
    fit_mle,
    log_pdf_m0,
    log_pdf_m1,
    mean_rate,
    prob_jump,
    sample_m1,
    std_errors,
    truncated_mass,
)

DT = 1.0 / 252.0
# theta = (b, log sigma, log lambda, mu_J, log sigma_J): sigma = 60/sqrt(yr),
# 40 jumps a year of size Normal(2, 10^2), in the units of the data.
THETA = jnp.array([5.0, np.log(60.0), np.log(40.0), 2.0, np.log(10.0)])


def test_density_integrates_to_one():
    x = jnp.linspace(-400.0, 400.0, 200_001)
    mass = jnp.trapezoid(jnp.exp(log_pdf_m1(THETA, x, DT)), x)
    assert abs(float(mass) - 1.0) < 1e-8
    assert float(truncated_mass(THETA, DT)) < 1e-12


def test_density_mean_and_variance():
    x = jnp.linspace(-400.0, 400.0, 200_001)
    p = jnp.exp(log_pdf_m1(THETA, x, DT))
    b, sigma, rate, mu, sj = 5.0, 60.0, 40.0, 2.0, 10.0
    mean = float(jnp.trapezoid(x * p, x))
    var = float(jnp.trapezoid((x - mean) ** 2 * p, x))
    assert abs(mean - (b + rate * mu) * DT) < 1e-6
    assert abs(float(mean_rate(THETA)) - (b + rate * mu)) < 1e-12
    assert abs(var - (sigma**2 + rate * (sj**2 + mu**2)) * DT) < 1e-5


def test_reduces_to_normal_when_rate_vanishes():
    theta = THETA.at[2].set(np.log(1e-12))
    x = jnp.linspace(-15.0, 15.0, 101)  # far tails are where the rare jumps would show
    m0 = log_pdf_m0(THETA[:2], x, DT)
    assert float(jnp.max(jnp.abs(log_pdf_m1(theta, x, DT) - m0))) < 1e-6


def test_matches_compensated_jump_diffusion_sampler():
    # levysim.jump_diffusion_path uses b_c = b + lambda mu_J with a compensator, so its one-step
    # increments follow the same law as M1 with the uncompensated drift b.
    n = 40_000
    b, sigma, rate, mu, sj = 5.0, 60.0, 40.0, 2.0, 10.0
    keys = jax.random.split(jax.random.key(0), n)
    path = jax.vmap(lambda k: jump_diffusion_path(
        k, b + rate * mu, sigma, rate, mu, sj, DT, 1, 10)[0][-1])(keys)
    ref = sample_m1(jax.random.key(1), THETA, DT, n)
    for stat in (jnp.mean, jnp.std):
        assert abs(float(stat(path) - stat(ref))) < 0.1 * float(jnp.std(ref))
    qs = jnp.array([0.001, 0.01, 0.5, 0.99, 0.999])
    assert float(jnp.max(jnp.abs(jnp.quantile(ref, qs) - jnp.quantile(path, qs)))) < 2.0
    # and the distribution function agrees with the simulated one
    assert abs(float(cdf_m1(THETA, jnp.quantile(ref, 0.99), DT)) - 0.99) < 0.01


def test_prob_jump_is_a_probability():
    p = prob_jump(THETA, jnp.array([0.0, 5.0, 60.0]), DT)
    assert bool(jnp.all((p >= 0) & (p <= 1))) and float(p[2]) > float(p[0])


def test_mle_recovers_simulated_parameters():
    n = 30_000  # about 120 years of days: enough to identify five parameters
    x = sample_m1(KeyStream(3)(), THETA, DT, n)
    fit = fit_mle(x, DT, "m1", n_starts=6)
    se = std_errors(fit.theta, x, DT)
    # sigma, lambda, sigma_J are compared on the log scale; b and mu_J are only identified
    # through the mean b + lambda mu_J (a ridge), so the mean rate is compared instead.
    for k in (1, 2, 4):
        assert abs(fit.theta[k] - float(THETA[k])) < 4 * se[k], (k, fit.theta[k], se[k])
    mean_hat = float(mean_rate(jnp.asarray(fit.theta)))
    assert abs(mean_hat - float(mean_rate(THETA))) < 4 * 60.0 / np.sqrt(n * DT)
    assert fit.loglik > fit_mle(x, DT, "m0").loglik + 10
    assert fit.at_bound == []


def test_m0_closed_form_and_bayes_agree_on_normal_data():
    x = 3.0 * jnp.sqrt(DT) * 50.0 * jax.random.normal(jax.random.key(5), (3000,))
    fit = fit_mle(x, DT, "m0")
    assert abs(float(jnp.exp(fit.theta[1])) - 150.0) < 6.0
    priors = default_priors(x, DT, "m0")
    samples, info = run_nuts(jax.random.key(6), x, DT, priors, "m0", n_warmup=300, n_samples=300)
    d = diagnostics(samples, priors.names)
    assert max(v["rhat"] for v in d.values()) < 1.05
    assert abs(samples[..., 1].mean() - fit.theta[1]) < 0.05
