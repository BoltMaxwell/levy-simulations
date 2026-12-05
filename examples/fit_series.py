r"""Fit a Brownian drift-diffusion (M0) and a Merton jump-diffusion (M1) to a daily series.

    uv run python examples/download_data.py            # once (FRED DGS2)
    uv run python examples/fit_series.py               # 2-year Treasury yield changes, bp
    uv run python examples/download_data.py french     # once
    uv run python examples/fit_series.py french        # French daily Mkt-RF, percent

Maximum likelihood and NUTS for both models, model comparison (AIC, BIC and
10-fold held-out log predictive density), a check of whether the "jumps" are a
change of volatility regime, and the days the jump model attributes to jumps.
Writes figures/tnote_fit.pdf (the slide figure), the other figures to
figures/diagnostics/, and results/<name>.json (and the chains as
results/<name>_chains.npz). Takes a few minutes on a laptop CPU.
"""

import csv
import json
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jax.scipy.stats import norm

from levysim import KeyStream
from levysim.bayes import default_priors, diagnostics, run_nuts
from levysim.data import DATA_DIR, DT, load_dgs2, load_french
from levysim.merton import (
    M1_NAMES,
    cdf_m1,
    fit_mle,
    log_pdf_m0,
    log_pdf_m1,
    mean_rate,
    prob_jump,
    robust_scale,
    std_errors,
    truncated_mass,
)

ROOT = Path(__file__).resolve().parent.parent
SEED = 20241217
INK, MUTED, GRID = "#1a1a1a", "#8a8a8a", "#e6e6e6"
C0, C1 = "#d95f02", "#1b6ca8"  # M0 (diffusion), M1 (jump-diffusion)

# The primary file; the FRED download (data/dgs2_fred.csv) is the same series from 1976 on.
TNOTE = ROOT / "data" / ("twoYearTnote.csv" if (ROOT / "data" / "twoYearTnote.csv").exists() else "dgs2_fred.csv")

CONFIG = {
    "tnote": dict(
        load=lambda: load_dgs2(TNOTE, "2019-01-01", "2024-12-17"),
        unit="bp", what="2-year Treasury yield, daily change", split="2022-01-01",
        levels=True,
    ),
    "french": dict(
        load=lambda: load_french(DATA_DIR / "french_daily.csv", "1985-01-01", "1989-12-31"),
        unit="%", what="US market excess return (Mkt-RF), daily", split="1988-01-01", levels=False,
    ),
}


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK)


def constrained(s):
    """Draws of (b, sigma, sigma/sqrt(252), lambda, mu_J, sigma_J, mean rate) from M1 theta."""
    s = np.asarray(s)
    return {
        "b": s[..., 0], "sigma_per_sqrt_year": np.exp(s[..., 1]),
        "sigma_daily": np.exp(s[..., 1]) * np.sqrt(DT), "lambda_per_year": np.exp(s[..., 2]),
        "mu_J": s[..., 3], "sigma_J": np.exp(s[..., 4]),
        "mean_rate_per_year": s[..., 0] + np.exp(s[..., 2]) * s[..., 3],
    }


def summarise(d):
    out = {}
    for k, v in d.items():
        v = np.asarray(v).ravel()
        out[k] = dict(mean=float(v.mean()), sd=float(v.std()), q05=float(np.quantile(v, 0.05)),
                      q50=float(np.quantile(v, 0.5)), q95=float(np.quantile(v, 0.95)))
    return out


def mle_summary(fit, x, model):
    th = fit.theta
    se = std_errors(th, x, DT, model)
    if model == "m0":
        names = ("b", "log_sigma")
        out = {"b": th[0], "sigma_per_sqrt_year": np.exp(th[1]), "sigma_daily": np.exp(th[1]) * np.sqrt(DT)}
    else:
        names = ("b", "log_sigma", "log_lambda", "mu_J", "log_sigma_J")
        out = {k: float(np.mean(v)) for k, v in constrained(th).items()}
    out = {k: float(v) for k, v in out.items()}
    out["se_unconstrained"] = {n: float(s) for n, s in zip(names, se)}
    out.update(loglik=fit.loglik, aic=fit.aic, bic=fit.bic, converged=bool(fit.converged),
               at_bound=fit.at_bound,
               n_distinct_optima=len({round(l, 1) for l, _ in fit.all_runs}),
               optima=[round(float(l), 3) for l, _ in fit.all_runs[:20]])
    return out


def kfold(x, key, k=10):
    """Held-out log predictive density per observation, plug-in MLE, k folds."""
    n = len(x)
    perm = np.asarray(jax.random.permutation(key, n))
    folds = np.array_split(perm, k)
    lp0, lp1 = np.zeros(n), np.zeros(n)
    for f in folds:
        train = np.delete(x, f)
        f0, f1 = fit_mle(train, DT, "m0"), fit_mle(train, DT, "m1", n_starts=6)
        lp0[f] = np.asarray(log_pdf_m0(f0.theta, x[f], DT))
        lp1[f] = np.asarray(log_pdf_m1(f1.theta, x[f], DT))
    d = lp1 - lp0
    return dict(elpd_m0=float(lp0.sum()), elpd_m1=float(lp1.sum()), diff=float(d.sum()),
                se_diff=float(np.sqrt(n * d.var())), k=k)


def tail_table(x, th0, th1, mult=(2, 3, 4, 5, 6)):
    """Counts of |x| > m * (sample sd): observed, M0 and M1 expected."""
    sd = float(np.std(x))
    rows = []
    for m in mult:
        c = m * sd
        mu0 = float(th0[0]) * DT
        s0 = float(np.exp(th0[1])) * np.sqrt(DT)
        p0 = float(norm.sf(c, mu0, s0) + norm.cdf(-c, mu0, s0))
        p1 = float(1 - cdf_m1(th1, c, DT) + cdf_m1(th1, -c, DT))
        rows.append(dict(multiple=m, threshold=c, observed=int((np.abs(x) > c).sum()),
                         expected_m0=len(x) * p0, expected_m1=len(x) * p1))
    return rows


def model_quantiles(cdf, p, lo, hi):
    grid = np.linspace(lo, hi, 200_001)
    return np.interp(p, np.asarray(cdf(jnp.asarray(grid))), grid)


def ewma_standardise(x, lam=0.94):
    """x_i divided by the EWMA volatility known BEFORE day i (no look-ahead)."""
    var = np.empty(len(x))
    var[0] = np.var(x[:20])
    for i in range(1, len(x)):
        var[i] = lam * var[i - 1] + (1 - lam) * x[i - 1] ** 2
    return x / np.sqrt(var)


def excess_kurtosis(x):
    z = (x - x.mean()) / x.std()
    return float((z**4).mean() - 3)


def main(name="tnote"):
    cfg = CONFIG[name]
    unit = cfg["unit"]
    figdir, resdir = ROOT / "figures", ROOT / "results"
    figdir.mkdir(exist_ok=True), resdir.mkdir(exist_ok=True)
    diagdir = figdir / "diagnostics"  # everything but the slide figure of the main fit
    diagdir.mkdir(exist_ok=True)
    keys = KeyStream(SEED)
    dates, x = cfg["load"]()
    n = len(x)
    scale = robust_scale(x)
    res = dict(dataset=name, what=cfg["what"], unit=unit, n=n, dt=DT, first=str(dates[0]),
               last=str(dates[-1]), robust_daily_scale=scale, sample_sd=float(x.std()),
               excess_kurtosis=excess_kurtosis(x))
    print(f"{name}: n={n}  {dates[0]} .. {dates[-1]}  robust scale {scale:.3f} {unit}  "
          f"sd {x.std():.3f}  excess kurtosis {res['excess_kurtosis']:.2f}")

    # 1. the series ---------------------------------------------------------------------
    fig, axes = plt.subplots(2 if cfg["levels"] else 1, 1, figsize=(9.0, 5.2 if cfg["levels"] else 3.0),
                             sharex=True, dpi=300, squeeze=False)
    axes = axes[:, 0]
    if cfg["levels"]:
        raw = [r for r in csv.DictReader(open(TNOTE)) if r["DGS2"].strip() not in ("", ".")]
        axes[0].plot(np.array([r["observation_date"] for r in raw], dtype="datetime64[D]"),
                     [float(r["DGS2"]) for r in raw], color=INK, lw=1.0)
        axes[0].set_ylabel("2-year yield (%)")
    axes[-1].plot(dates, x, color=INK, lw=0.6)
    axes[-1].set_ylabel(f"daily change ({unit})")
    for a in axes:
        style(a)
    fig.tight_layout()
    fig.savefig(diagdir / f"{name}_series.pdf", dpi=300)
    plt.close(fig)

    # 2. maximum likelihood ------------------------------------------------------------
    f0, f1 = fit_mle(x, DT, "m0"), fit_mle(x, DT, "m1", key=keys())
    res["mle_m0"], res["mle_m1"] = mle_summary(f0, x, "m0"), mle_summary(f1, x, "m1")
    res["mle_m1"]["truncated_mass"] = float(truncated_mass(f1.theta, DT))
    print("M0 MLE", {k: round(v, 3) for k, v in res["mle_m0"].items() if isinstance(v, float)})
    print("M1 MLE", {k: round(v, 3) for k, v in res["mle_m1"].items() if isinstance(v, float)})
    print("M1 optima (loglik of each start):", res["mle_m1"]["optima"])
    res["tails"] = tail_table(x, f0.theta, f1.theta)

    # 3. slide figure ---------------------------------------------------------------------
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=300)
    lo, hi = float(x.min()) - 0.5 * scale, float(x.max()) + 0.5 * scale
    grid = np.linspace(lo, hi, 2001)
    ax.hist(x, bins=np.linspace(lo, hi, 61), density=True, color=GRID, edgecolor=MUTED, lw=0.5)
    ax.plot(grid, np.exp(log_pdf_m0(f0.theta, grid, DT)), color=C0, lw=1.6, ls="--",
            label="diffusion (M0)")
    ax.plot(grid, np.exp(log_pdf_m1(f1.theta, grid, DT)), color=C1, lw=1.6,
            label="jump-diffusion (M1)")
    ax.set_yscale("log")
    floor_d = 0.4 / (n * (hi - lo) / 60)  # one count in a bin has density ~ 1/(n * width)
    ax.set_ylim(floor_d, 3 * float(np.exp(log_pdf_m1(f1.theta, grid, DT)).max()))
    ax.set_xlabel(f"daily change ({unit})")
    ax.set_ylabel("density (log scale)")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("Histogram and fitted densities", loc="left", fontsize=10, color=INK)
    p = (np.arange(1, n + 1) - 0.5) / n
    q0 = np.asarray(norm.ppf(p, f0.theta[0] * DT, np.exp(f0.theta[1]) * np.sqrt(DT)))
    q1 = model_quantiles(lambda g: cdf_m1(f1.theta, g, DT), p, lo - 5 * scale, hi + 5 * scale)
    xs = np.sort(x)
    lim = (xs[0] - scale, xs[-1] + scale)
    bx.plot(lim, lim, color=MUTED, lw=0.8)
    bx.plot(q0, xs, ".", color=C0, ms=3, label="diffusion (M0)")
    bx.plot(q1, xs, ".", color=C1, ms=3, label="jump-diffusion (M1)")
    bx.set_xlabel(f"model quantile ({unit})")
    bx.set_ylabel(f"observed quantile ({unit})")
    bx.legend(frameon=False, loc="upper left", fontsize=9)
    bx.set_title("QQ plot", loc="left", fontsize=10, color=INK)
    for a in (ax, bx):
        style(a)
    fig.tight_layout()
    fig.savefig((figdir if name == "tnote" else diagdir) / f"{name}_fit.pdf", dpi=300)
    plt.close(fig)

    # 4. Bayesian fits ---------------------------------------------------------------------
    pri0, pri1 = default_priors(x, DT, "m0"), default_priors(x, DT, "m1")
    res["priors"] = dict(m1=dict(zip(pri1.names, zip(pri1.mean, pri1.sd))))
    runs = {}
    for label, model, pri in (
        ("m0", "m0", pri0),
        ("m1", "m1", pri1),
        ("m1_lambda_wide", "m1", default_priors(x, DT, "m1", lam_sd=2.0)),
        ("m1_lambda_high", "m1", default_priors(x, DT, "m1", lam_median=150.0, lam_sd=1.0)),
    ):
        t_run = time.time()
        smp, info = run_nuts(keys(), x, DT, pri, model)
        print(f"NUTS {label}: {time.time() - t_run:.0f} s", flush=True)
        diag = diagnostics(smp, pri.names)
        runs[label] = smp
        post = summarise(constrained(smp) if model == "m1" else {
            "b": smp[..., 0], "sigma_per_sqrt_year": np.exp(smp[..., 1]),
            "sigma_daily": np.exp(smp[..., 1]) * np.sqrt(DT)})
        res[f"nuts_{label}"] = dict(
            prior=dict(zip(pri.names, zip(pri.mean, pri.sd))), diagnostics=diag,
            divergences=int(info["divergences"].sum()), step_size=info["step_size"].tolist(),
            posterior=post)
        if model == "m1":
            res[f"nuts_{label}"]["max_truncated_mass"] = float(
                jax.vmap(lambda t: truncated_mass(t, DT))(jnp.asarray(smp.reshape(-1, 5))).max())
        print(f"NUTS {label}: divergences {info['divergences'].tolist()}  max R-hat "
              f"{max(v['rhat'] for v in diag.values()):.4f}  min bulk ESS "
              f"{min(v['ess_bulk'] for v in diag.values()):.0f}")
        for k, v in post.items():
            print(f"   {k:22s} mean {v['mean']:10.3f}  sd {v['sd']:8.3f}  90% [{v['q05']:.3f}, {v['q95']:.3f}]")
    np.savez(resdir / f"{name}_chains.npz", **{f"chains_{k}": v for k, v in runs.items()})

    # posterior of lambda and sigma_J under the three priors
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=300)
    for label, col, nm in (("m1", C1, "prior: 6 jumps a year"), ("m1_lambda_wide", MUTED, "prior: wide"),
                           ("m1_lambda_high", C0, "prior: 150 a year")):
        c = constrained(runs[label].reshape(-1, 5)[::4])
        ax.scatter(c["lambda_per_year"], c["sigma_J"], s=3, alpha=0.35, color=col, label=nm,
                   linewidths=0)
    ax.plot(np.exp(f1.theta[2]), np.exp(f1.theta[4]), "k*", ms=9, label="MLE")
    ax.axhline(scale, color=MUTED, lw=0.8, ls=":")
    ax.text(0.98, scale, "robust daily scale of the data", color=MUTED, fontsize=8, ha="right",
            va="bottom", transform=ax.get_yaxis_transform())
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_ylim(0.8 * scale, None)
    ax.set_xlabel(r"jump rate $\lambda$ (per year)")
    ax.set_ylabel(rf"jump size $\sigma_J$ ({unit})")
    for h in ax.legend(frameon=False, fontsize=8, loc="upper right").legend_handles[:3]:
        h.set_sizes([25]), h.set_alpha(1)
    style(ax)
    fig.tight_layout()
    fig.savefig(diagdir / f"{name}_posterior.pdf", dpi=300)
    plt.close(fig)

    # 5. comparison ---------------------------------------------------------------------------
    res["compare"] = dict(
        loglik_m0=f0.loglik, loglik_m1=f1.loglik, aic_m0=f0.aic, aic_m1=f1.aic,
        bic_m0=f0.bic, bic_m1=f1.bic, kfold=kfold(x, keys()))
    print("compare", json.dumps(res["compare"], indent=1))

    # 6. regime check ------------------------------------------------------------------------
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    res["by_year"] = {int(y): dict(n=int((years == y).sum()), sd=float(x[years == y].std()),
                                   excess_kurtosis=excess_kurtosis(x[years == y])) for y in np.unique(years)}
    print("by year", res["by_year"])
    split = np.datetime64(cfg["split"])
    sub = {}
    for tag, mask in (("before", dates < split), ("after", dates >= split)):
        xs_ = x[mask]
        g0, g1 = fit_mle(xs_, DT, "m0"), fit_mle(xs_, DT, "m1", n_starts=8, key=keys())
        sub[tag] = dict(n=int(mask.sum()), sd=float(xs_.std()), excess_kurtosis=excess_kurtosis(xs_),
                        loglik_m0=g0.loglik, loglik_m1=g1.loglik, delta_aic=g0.aic - g1.aic,
                        delta_bic=g0.bic - g1.bic, at_bound=g1.at_bound,
                        **{k: float(v) for k, v in constrained(g1.theta).items()
                           if k in ("sigma_daily", "lambda_per_year", "mu_J", "sigma_J")})
    z = ewma_standardise(x)
    h0, h1 = fit_mle(z, DT, "m0"), fit_mle(z, DT, "m1", n_starts=8, key=keys())
    sub["ewma_standardised"] = dict(
        sd=float(z.std()), excess_kurtosis=excess_kurtosis(z), loglik_m0=h0.loglik, loglik_m1=h1.loglik,
        delta_aic=h0.aic - h1.aic, delta_bic=h0.bic - h1.bic, at_bound=h1.at_bound,
        **{k: float(v) for k, v in constrained(h1.theta).items()
           if k in ("sigma_daily", "lambda_per_year", "mu_J", "sigma_J")})
    res["regime"] = sub
    print("regime", json.dumps(sub, indent=1))

    roll = np.array([x[max(0, i - 59): i + 1].std() if i >= 59 else np.nan for i in range(n)])
    fig, ax = plt.subplots(figsize=(9.0, 3.2), dpi=300)
    ax.plot(dates, roll, color=INK, lw=1.0, label="60-day rolling sd")
    ax.axhline(float(np.exp(f0.theta[1]) * np.sqrt(DT)), color=C0, ls="--", lw=1.2,
               label="M0 constant sd")
    ax.axhline(float(np.exp(f1.theta[1]) * np.sqrt(DT)), color=C1, lw=1.2, label="M1 diffusive sd")
    ax.set_ylabel(f"daily sd ({unit})")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(diagdir / f"{name}_rolling_sd.pdf", dpi=300)
    plt.close(fig)

    # 7. days attributed to jumps -----------------------------------------------------------
    draws = jnp.asarray(runs["m1"].reshape(-1, 5)[::10])
    pj = np.asarray(jax.vmap(lambda t: prob_jump(t, jnp.asarray(x), DT))(draws).mean(0))
    order = np.argsort(-np.abs(x))[:12]
    res["largest_moves"] = [dict(date=str(dates[i]), change=float(x[i]), prob_jump=float(pj[i]),
                                 z_m0=float((x[i] - f0.theta[0] * DT) / (np.exp(f0.theta[1]) * np.sqrt(DT))))
                            for i in order]
    res["prob_jump_summary"] = dict(mean=float(pj.mean()), median=float(np.median(pj)),
                                    frac_above_0_9=float((pj > 0.9).mean()),
                                    frac_above_0_5=float((pj > 0.5).mean()))
    print("largest moves", *res["largest_moves"], sep="\n  ")
    print("prob_jump summary", res["prob_jump_summary"])

    (resdir / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", resdir / f"{name}.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tnote")
