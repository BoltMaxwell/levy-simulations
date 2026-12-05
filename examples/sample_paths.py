r"""Sample paths of four Lévy processes on $[0, 1]$.

    uv run python examples/sample_paths.py

Brownian motion, a Poisson process, a compound Poisson process and a Lévy
jump-diffusion. Writes one figure per process and one with all four:
figures/brownian_motion.pdf, figures/compound_poisson.pdf,
figures/jump_diffusion.pdf, figures/four_processes.pdf and, in one row,
figures/four_processes_row.pdf.
"""

from pathlib import Path

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from levysim import (
    KeyStream,
    brownian_path,
    compound_at,
    jump_diffusion_path,
    max_jumps,
    normal_jump_sizes,
    sample_jump_times,
    time_grid,
)

HORIZON = 1.0  # T
N_STEPS = 2000  # grid steps for the paths with a Brownian part
N_PATHS = 1  # one path per panel: the figure is read on a slide in a few seconds
SEED = 1  # with seed 0 the lead Poisson path jumps at t = 0.002 and seems to start at 1

RATE = 10.0  # lambda, jumps per unit time
JUMP_MEAN, JUMP_STD = 0.0, 0.5  # J ~ Normal(mu_J, sigma_J^2)
DRIFT, SIGMA = 0.0, 0.5  # b and sigma of the jump-diffusion

INK, MUTED = "#1a1a1a", "#8a8a8a"
SMOOTH, JUMP = "#1b6ca8", "#d95f02"  # continuous motion, jumps
FONT = 12


def simulate():
    """Each entry: a list of (times, values, kind) per path."""
    keys = KeyStream(SEED)
    t = np.asarray(time_grid(HORIZON, N_STEPS))
    n_max = max_jumps(RATE, HORIZON)

    w = np.asarray(jax.vmap(lambda k: brownian_path(k, HORIZON, N_STEPS))(keys(N_PATHS)))

    def step_paths(taus, sizes):
        out = []
        for tau, size in zip(taus, sizes):
            assert tau[-1] > HORIZON, "a path ran out of jumps; raise n_max"
            keep = tau <= HORIZON
            xs = np.concatenate([[0.0], tau[keep], [HORIZON]])
            ys = np.concatenate([[0.0], np.cumsum(size[keep])])
            out.append((xs, np.concatenate([ys, ys[-1:]])))
        return out

    taus = np.asarray(sample_jump_times(keys(), RATE, N_PATHS, n_max))
    poisson = step_paths(taus, np.ones_like(taus))

    taus = np.asarray(sample_jump_times(keys(), RATE, N_PATHS, n_max))
    sizes = np.asarray(
        jax.vmap(lambda k: normal_jump_sizes(k, n_max, JUMP_MEAN, JUMP_STD))(keys(N_PATHS))
    )
    compound = step_paths(taus, sizes)
    # compound_at gives the same values on a grid; checked here on the first path.
    on_grid = np.asarray(compound_at(taus[0], sizes[0], t))
    assert np.isclose(on_grid[-1], compound[0][1][-1], atol=1e-5)

    path, n = jax.vmap(
        lambda k: jump_diffusion_path(
            k, DRIFT, SIGMA, RATE, JUMP_MEAN, JUMP_STD, HORIZON, N_STEPS, n_max
        )
    )(keys(N_PATHS))
    path, n = np.asarray(path), np.asarray(n)
    assert (n[:, -1] < n_max).all(), "a path ran out of jumps; raise n_max"

    return {
        "brownian_motion": ("Brownian motion", r"$W_t$", "line", [(t, y, None) for y in w]),
        "poisson_process": ("Poisson process", r"$N_t$", "step",
                            [(x, y, None) for x, y in poisson]),
        "compound_poisson": (
            "Compound Poisson", r"$\sum_{k \leq N_t} J_k$", "step",
            [(x, y, None) for x, y in compound]),
        "jump_diffusion": ("Jump-diffusion", r"$L_t$", "line",
                           [(t, y, c) for y, c in zip(path, n)]),
    }


def draw(ax, title, ylabel, kind, paths, xlabel=True):
    """One process per panel. Blue is continuous motion, orange is a jump; the
    jump-diffusion has both. The first path is drawn in full colour, any others
    faintly behind it."""
    for i, (x, y, count) in reversed(list(enumerate(paths))):
        lead = i == 0
        alpha = 1.0 if lead else 0.3
        if kind == "step":
            ax.hlines(y[:-1], x[:-1], x[1:], colors=JUMP, lw=2.2 if lead else 1.0, alpha=alpha,
                      zorder=3 if lead else 2, capstyle="butt")
            # A jump is a thin dotted riser, so that it does not read as a steep
            # piece of continuous path.
            ax.vlines(x[1:-1], y[:-2], y[1:-1], colors=JUMP, lw=0.8, ls=":", alpha=0.7 * alpha)
        else:
            y = y.astype(float)
            if count is not None:
                at = np.flatnonzero(np.diff(count))  # a jump falls in (t[at], t[at + 1]]
                ax.vlines(x[at + 1], y[at], y[at + 1], colors=JUMP, lw=1.6 if lead else 0.8,
                          alpha=alpha, zorder=4)
                x, y = np.insert(x, at + 1, np.nan), np.insert(y, at + 1, np.nan)
            ax.plot(x, y, color=SMOOTH, lw=1.4 if lead else 0.8, alpha=alpha, zorder=3 if lead else 2)
    ax.set_xlim(0.0, HORIZON)
    ax.set_title(title, loc="left", color=INK, fontsize=FONT + 1, fontweight="bold", pad=8)
    ax.set_ylabel(ylabel, fontsize=FONT)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer="Poisson process" == title))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    if xlabel:
        ax.set_xlabel(r"time $t$", fontsize=FONT)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=FONT - 1, length=3)


def main():
    sims = simulate()
    out = Path(__file__).resolve().parent.parent / "figures"
    out.mkdir(exist_ok=True)

    for name in ("brownian_motion", "compound_poisson", "jump_diffusion"):
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
        draw(ax, *sims[name])
        fig.tight_layout()
        fig.savefig(out / f"{name}.pdf", dpi=300)
        plt.close(fig)
        print("wrote", out / f"{name}.pdf")

    order = ("brownian_motion", "poisson_process", "compound_poisson", "jump_diffusion")
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.0), dpi=300, sharex=True)
    for ax, name in zip(axes.flat, order):
        draw(ax, *sims[name], xlabel=ax in axes[1])
    fig.tight_layout(h_pad=1.6, w_pad=2.0)
    fig.savefig(out / "four_processes.pdf", dpi=300)
    print("wrote", out / "four_processes.pdf")
    plt.close(fig)

    # The same four in one row, for a wide strip under an equation on a slide.
    fig, axes = plt.subplots(1, 4, figsize=(12.3, 3.0), dpi=300)
    for ax, name in zip(axes, order):
        draw(ax, *sims[name])
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "four_processes_row.pdf", dpi=300)
    print("wrote", out / "four_processes_row.pdf")


if __name__ == "__main__":
    main()
