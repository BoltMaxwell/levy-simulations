r"""Likelihood and maximum-likelihood fits for i.i.d. Lévy increments.

Increments $x_i = L_{t_i} - L_{t_{i-1}}$ over steps of length $\Delta t$ are
i.i.d. for a Lévy process $L$. Two models of their density:

**M0, diffusion.** $x \sim \mathrm{Normal}(b\,\Delta t,\ \sigma^2 \Delta t)$.

**M1, jump-diffusion with normal jumps (Merton).** Conditionally on $n$ jumps in
the step the increment is normal, and the number of jumps is
$\mathrm{Poisson}(\lambda\Delta t)$, so

$$
p(x) = \sum_{n=0}^{n_{\max}} \mathrm{Pois}(n;\lambda\Delta t)\,
\mathrm{Normal}\bigl(x;\ b\,\Delta t + n\mu_J,\ \sigma^2\Delta t + n\sigma_J^2\bigr).
$$

The sum is truncated at $n_{\max}$ and computed in log space with `logsumexp`.
`truncated_mass` gives the Poisson mass beyond $n_{\max}$, which must be
negligible.

**Relation to `levysim.jump_diffusion`.** That module simulates the compensated
form of equation (3.1) of the notes,

$$
L_t = b_c t + \sigma W_t + \Bigl(\sum_{k \le N_t} J_k - t\lambda\kappa\Bigr),
\qquad \kappa = \mu_J,
$$

whose mean is $\mathbb{E}[L_t] = b_c t$. The density above is the
*uncompensated* form $L_t = bt + \sigma W_t + \sum_{k\le N_t} J_k$, whose mean
is $(b + \lambda\mu_J)t$. The two describe the same family of laws with
$b = b_c - \lambda\mu_J$. Here `b` is the uncompensated drift, so it is **not**
the mean of the increment; `mean_rate` returns $b + \lambda\mu_J$.

Parameters are carried on an unconstrained scale,
$\theta = (b,\ \log\sigma,\ \log\lambda,\ \mu_J,\ \log\sigma_J)$ for M1 and
$(b,\ \log\sigma)$ for M0. Units are those of the data per year for $b$ and
$\sigma$ (so $\sigma\sqrt{\Delta t}$ is the diffusive scale of one step) and
those of the data for the jump size $\mu_J$, $\sigma_J$; $\lambda$ is per year.

Mixture likelihoods are unbounded when a component variance collapses onto a
data point. Every component here has variance at least $\sigma^2\Delta t$, so
the likelihood is bounded as long as $\sigma$ stays away from zero; `fit_mle`
enforces a floor on the daily diffusive scale $\sigma\sqrt{\Delta t}$.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp
from jax.scipy.stats import norm
from scipy.optimize import minimize

N_MAX = 30  # truncation of the Poisson sum
M0_NAMES = ("b", "sigma")
M1_NAMES = ("b", "sigma", "lambda", "mu_J", "sigma_J")


def unpack(theta):
    """Constrained parameters `(b, sigma, rate, mu_J, sigma_J)` from M1's theta."""
    b, log_s, log_l, mu_j, log_sj = theta
    return b, jnp.exp(log_s), jnp.exp(log_l), mu_j, jnp.exp(log_sj)


def mean_rate(theta):
    r"""Mean drift $b + \lambda\mu_J$ per year of the uncompensated form (M1)."""
    b, _, rate, mu_j, _ = unpack(theta)
    return b + rate * mu_j


def log_pdf_m0(theta, x, dt):
    """Log density of each increment under M0; `theta = (b, log sigma)`."""
    b, log_s = theta
    return norm.logpdf(x, b * dt, jnp.exp(log_s) * jnp.sqrt(dt))


def log_pdf_m1(theta, x, dt, n_max: int = N_MAX):
    """Log density of each increment under M1; `theta` as in the module docstring."""
    b, sigma, rate, mu_j, sigma_j = unpack(theta)
    n = jnp.arange(n_max + 1, dtype=jnp.result_type(x, float))
    lam_dt = rate * dt
    log_w = n * jnp.log(lam_dt) - lam_dt - gammaln(n + 1.0)  # log Pois(n; lam dt)
    mean = b * dt + n * mu_j
    var = sigma**2 * dt + n * sigma_j**2
    comp = norm.logpdf(jnp.asarray(x)[..., None], mean, jnp.sqrt(var))
    return logsumexp(log_w + comp, axis=-1)


def truncated_mass(theta, dt, n_max: int = N_MAX):
    r"""$\mathbb{P}(N > n_{\max})$ for $N \sim \mathrm{Poisson}(\lambda\Delta t)$."""
    rate = jnp.exp(theta[2])
    return jax.scipy.special.gammainc(n_max + 1.0, rate * dt)


def prob_jump(theta, x, dt, n_max: int = N_MAX):
    r"""$\mathbb{P}(N \ge 1 \mid x)$: the posterior chance that a step contained a jump."""
    b, sigma, rate, mu_j, sigma_j = unpack(theta)
    log0 = -rate * dt + norm.logpdf(x, b * dt, sigma * jnp.sqrt(dt))
    return 1.0 - jnp.exp(log0 - log_pdf_m1(theta, x, dt, n_max))


def cdf_m1(theta, x, dt, n_max: int = N_MAX):
    """Distribution function of an M1 increment (for QQ plots and tail probabilities)."""
    b, sigma, rate, mu_j, sigma_j = unpack(theta)
    n = jnp.arange(n_max + 1, dtype=jnp.result_type(x, float))
    lam_dt = rate * dt
    log_w = n * jnp.log(lam_dt) - lam_dt - gammaln(n + 1.0)
    z = (jnp.asarray(x)[..., None] - (b * dt + n * mu_j)) / jnp.sqrt(sigma**2 * dt + n * sigma_j**2)
    return jnp.sum(jnp.exp(log_w) * norm.cdf(z), axis=-1)


def sample_m1(key, theta, dt, size: int, n_max: int = N_MAX):
    """Simulate `size` i.i.d. M1 increments by drawing the jump count, then a normal."""
    b, sigma, rate, mu_j, sigma_j = unpack(theta)
    k_n, k_z = jax.random.split(key)
    n = jnp.minimum(jax.random.poisson(k_n, rate * dt, (size,)), n_max)
    z = jax.random.normal(k_z, (size,))
    return b * dt + n * mu_j + jnp.sqrt(sigma**2 * dt + n * sigma_j**2) * z


def robust_scale(x):
    """Daily scale $1.4826\\,\\mathrm{MAD}$: unaffected by a few large moves."""
    x = np.asarray(x)
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


class Fit:
    """A maximum-likelihood fit: `theta`, `loglik`, `n_params`, and bookkeeping."""

    def __init__(self, theta, loglik, n_params, converged, at_bound, all_runs, n):
        self.theta, self.loglik, self.n_params = np.asarray(theta), float(loglik), n_params
        self.converged, self.at_bound, self.all_runs, self.n = converged, at_bound, all_runs, n

    @property
    def aic(self):
        return 2 * self.n_params - 2 * self.loglik

    @property
    def bic(self):
        return self.n_params * np.log(self.n) - 2 * self.loglik


def fit_mle(x, dt, model: str = "m1", starts=None, n_starts: int = 12, key=None,
            floor: float = 0.05, max_lam_dt: float = 5.0):
    r"""Maximum likelihood by L-BFGS-B on the unconstrained parameters.

    M0 is solved in closed form: $\hat b = \bar x/\Delta t$ and
    $\hat\sigma^2 = \mathrm{Var}(x)/\Delta t$ (divisor $n$).

    For M1 the search is restarted from `n_starts` points (jump rates from 2 to
    several hundred per year, jump scales from 1 to 15 daily scales) plus any
    given in `starts`. Box constraints guard against degenerate optima:

    - the daily diffusive scale $\sigma\sqrt{\Delta t}$ is at least `floor` times
      the robust scale of `x` (a variance that collapses to zero would make the
      mixture likelihood unbounded),
    - $\lambda\Delta t \le$ `max_lam_dt`, which keeps the truncated Poisson mass
      negligible.

    `at_bound` lists the parameters that end on a constraint. `all_runs` holds
    `(loglik, theta)` of every start, best first, to expose multiple optima.
    """
    x = jnp.asarray(x)
    n = int(x.shape[0])
    scale = robust_scale(x)
    if model == "m0":
        b, var = float(x.mean() / dt), float(x.var() / dt)
        theta = np.array([b, 0.5 * np.log(var)])
        ll = float(jnp.sum(log_pdf_m0(theta, x, dt)))
        return Fit(theta, ll, 2, True, [], [(ll, theta)], n)

    lo_logs = np.log(floor * scale / np.sqrt(dt))
    lo = np.array([-np.inf, lo_logs, -np.inf, -np.inf, np.log(1e-3 * scale)])
    hi = np.array([np.inf, np.inf, np.log(max_lam_dt / dt), np.inf, np.inf])
    bounds = list(zip(lo, hi))

    @jax.jit
    def nll(theta):
        return -jnp.sum(log_pdf_m1(theta, x, dt))

    vg = jax.jit(jax.value_and_grad(nll))

    def fun(theta):
        v, g = vg(jnp.asarray(theta))
        return float(v), np.asarray(g, dtype=float)

    sd0 = float(x.std())
    inits = [] if starts is None else [np.asarray(s, float) for s in starts]
    grid = [(lam, js) for lam in (2.0, 10.0, 50.0, 250.0) for js in (1.0, 4.0, 15.0)]
    rng = np.random.default_rng(0 if key is None else int(jax.random.randint(key, (), 0, 2**31 - 1)))
    for lam, js in grid[: max(0, n_starts - len(inits))]:
        jit = rng.normal(0, 0.2, 2)
        inits.append(np.array([float(x.mean() / dt) * 0.0, np.log(scale / np.sqrt(dt)) + jit[0],
                               np.log(lam), 0.0, np.log(js * scale) + jit[1]]))
    runs = []
    for t0 in inits:
        t0 = np.clip(t0, np.where(np.isfinite(lo), lo + 1e-6, -1e9), np.where(np.isfinite(hi), hi - 1e-6, 1e9))
        r = minimize(fun, t0, jac=True, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=2000, maxfun=5000))
        if np.isfinite(r.fun):
            runs.append((-float(r.fun), r.x, bool(r.success)))
    runs.sort(key=lambda r: -r[0])
    ll, theta, ok = runs[0]
    at_bound = [nm for nm, v, l, h in zip(M1_NAMES, theta, lo, hi)
                if abs(v - l) < 1e-6 or abs(v - h) < 1e-6]
    return Fit(theta, ll, 5, ok, at_bound, [(a, b) for a, b, _ in runs], n)


def std_errors(theta, x, dt, model: str = "m1"):
    """Observed-information standard errors on the unconstrained scale (NaN if not PD)."""
    f = log_pdf_m1 if model == "m1" else log_pdf_m0
    h = np.asarray(jax.hessian(lambda t: -jnp.sum(f(t, jnp.asarray(x), dt)))(jnp.asarray(theta)))
    try:
        cov = np.linalg.inv(h)
        se = np.sqrt(np.diag(cov))
        return se if np.all(np.diag(cov) > 0) else np.full(len(theta), np.nan)
    except np.linalg.LinAlgError:
        return np.full(len(theta), np.nan)
