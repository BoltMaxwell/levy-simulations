r"""Simulate the two fitted models over the dates of the data.

    uv run python examples/fit_series.py       # once: writes results/tnote_chains.npz
    uv run python examples/simulate_fit.py

For every posterior draw of the diffusion (M0) and of the jump-diffusion (M1),
simulate one path of the 2-year yield over the observed dates, started at the
observed yield on the first day and never shown the data again. Writes

- figures/tnote_simulated_paths.pdf: the observed yield with the pointwise
  median and 95% band of the simulated paths, one panel per model;
- figures/tnote_simulated_changes.pdf: the observed daily changes next to the
  daily changes of one simulated path from each model.

The bands include parameter uncertainty (one path per posterior draw). Both
models are arithmetic, so a simulated yield can go below zero.
"""

import csv
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from levysim import KeyStream
from levysim.data import DT, load_dgs2
from levysim.merton import sample_m1

ROOT = Path(__file__).resolve().parent.parent
SEED = 7
START, END = "2019-01-01", "2024-12-17"
INK, MUTED, GRID = "#1a1a1a", "#8a8a8a", "#e6e6e6"
C0, C1 = "#d95f02", "#1b6ca8"  # M0 (diffusion), M1 (jump-diffusion), as in fit_series.py
SHOWN = 3  # sample paths drawn on top of each band


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK)


def sample_m0(key, theta, dt, size: int):
    """`size` i.i.d. increments of the diffusion; `theta = (b, log sigma)`."""
    return theta[0] * dt + jnp.exp(theta[1]) * jnp.sqrt(dt) * jax.random.normal(key, (size,))


def simulate(key, draws, sampler, n):
    """One path of `n` increments (bp) per posterior draw: shape `(n_draws, n)`."""
    keys = jax.random.split(key, draws.shape[0])
    return jax.jit(jax.vmap(lambda k, th: sampler(k, th, DT, n)))(keys, jnp.asarray(draws))


def main():
    data = ROOT / "data"
    path = data / ("twoYearTnote.csv" if (data / "twoYearTnote.csv").exists() else "dgs2_fred.csv")
    dates, x = load_dgs2(path, START, END)
    n = len(x)
    with open(path, newline="") as f:
        level = {r["observation_date"]: float(r["DGS2"]) for r in csv.DictReader(f)
                 if r["DGS2"].strip() not in ("", ".")}
    y = np.array([level[str(d)] for d in dates])  # observed yield, percent
    y0 = y[0] - x[0] / 100.0  # the yield on the day before the first change

    chains = np.load(ROOT / "results" / "tnote_chains.npz")
    keys = KeyStream(SEED)
    inc = {
        "m0": simulate(keys(), chains["chains_m0"].reshape(-1, 2), sample_m0, n),
        "m1": simulate(keys(), chains["chains_m1"].reshape(-1, 5), sample_m1, n),
    }
    paths = {k: y0 + np.cumsum(np.asarray(v), axis=1) / 100.0 for k, v in inc.items()}
    labels = {"m0": "Diffusion", "m1": "Jump-diffusion"}
    colors = {"m0": C0, "m1": C1}

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=300, sharey=True)
    for ax, k in zip(axes, ("m0", "m1")):
        lo, med, hi = np.quantile(paths[k], [0.025, 0.5, 0.975], axis=0)
        inside = float(((y >= lo) & (y <= hi)).mean())
        print(f"{labels[k]:15s} draws {paths[k].shape[0]}  final-day 95% band [{lo[-1]:.2f}, {hi[-1]:.2f}] %"
              f"  width {hi[-1] - lo[-1]:.2f}  observed days inside band {inside:.3f}")
        ax.fill_between(dates, lo, hi, color=colors[k], alpha=0.18, lw=0, label="95% band")
        for j in range(SHOWN):
            ax.plot(dates, paths[k][j], color=colors[k], lw=0.6, alpha=0.7,
                    label="simulated paths" if j == 0 else None)
        ax.plot(dates, med, color=colors[k], lw=1.8, ls="--", label="simulated median")
        ax.plot(dates, y, color=INK, lw=1.3, label="observed")
        ax.set_title(labels[k], loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        style(ax)
    axes[0].set_ylabel("2-year Treasury yield (%)")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "tnote_simulated_paths.pdf", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(9.0, 6.0), dpi=300, sharex=True, sharey=True)
    series = (("Observed", INK, x), ("Diffusion, one simulated path", C0, np.asarray(inc["m0"][0])),
              ("Jump-diffusion, one simulated path", C1, np.asarray(inc["m1"][0])))
    for ax, (title, col, v) in zip(axes, series):
        ax.plot(dates, v, color=col, lw=0.6)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        style(ax)
        print(f"{title:36s} sd {v.std():5.2f} bp  largest move {np.abs(v).max():5.1f} bp")
    axes[1].set_ylabel("daily change (bp)")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "tnote_simulated_changes.pdf", dpi=300)
    plt.close(fig)
    print("wrote figures/tnote_simulated_paths.pdf, figures/tnote_simulated_changes.pdf")


if __name__ == "__main__":
    main()
