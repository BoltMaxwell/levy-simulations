r"""Sample paths of four Lévy processes on $[0, 1]$.

    uv run python examples/sample_paths.py

Brownian motion, a Poisson process, a compound Poisson process and a Lévy
jump-diffusion. Writes one figure per process and one with all four:
figures/brownian_motion.pdf, figures/compound_poisson.pdf,
figures/jump_diffusion.pdf and figures/four_processes.pdf.
"""

from pathlib import Path

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
N_PATHS = 3
SEED = 1  # with seed 0 the lead Poisson path jumps at t = 0.002 and seems to start at 1

RATE = 10.0  # lambda, jumps per unit time
JUMP_MEAN, JUMP_STD = 0.0, 0.5  # J ~ Normal(mu_J, sigma_J^2)
DRIFT, SIGMA = 0.0, 0.5  # b and sigma of the jump-diffusion

INK, MUTED, GRID = "#1a1a1a", "#8a8a8a", "#e6e6e6"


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
        "poisson_process": (rf"Poisson process, $\lambda = {RATE:g}$", r"$N_t$", "step",
                            [(x, y, None) for x, y in poisson]),
        "compound_poisson": (
            rf"Compound Poisson process, $\lambda = {RATE:g}$", r"$\sum_{k \leq N_t} J_k$", "step",
            [(x, y, None) for x, y in compound]),
        "jump_diffusion": ("Lévy jump-diffusion", r"$L_t$", "line",
                           [(t, y, c) for y, c in zip(path, n)]),
    }


def draw(ax, title, ylabel, kind, paths, xlabel=True):
    for i, (x, y, count) in reversed(list(enumerate(paths))):
        lead = i == 0
        style = dict(color=INK if lead else MUTED, lw=1.5 if lead else 0.8,
                     zorder=3 if lead else 2, alpha=1.0 if lead else 0.8)
        # A jump is drawn as a thin dotted riser, so that it reads as a jump and
        # not as a steep piece of continuous path, and each path can be followed.
        riser = dict(colors=style["color"], lw=0.6, ls=":", zorder=style["zorder"], alpha=0.7)
        if kind == "step":
            ax.hlines(y[:-1], x[:-1], x[1:], colors=style["color"], lw=style["lw"],
                      zorder=style["zorder"], alpha=style["alpha"])
            ax.vlines(x[1:-1], y[:-2], y[1:-1], **riser)
        else:
            y = y.astype(float)
            if count is not None:
                at = np.flatnonzero(np.diff(count))  # a jump falls in (t[at], t[at + 1]]
                ax.vlines(x[at + 1], y[at], y[at + 1], **riser)
                x, y = np.insert(x, at + 1, np.nan), np.insert(y, at + 1, np.nan)
            ax.plot(x, y, **style)
    ax.set_xlim(0.0, HORIZON)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.set_ylabel(ylabel)
    if "Poisson process" in title and "Compound" not in title:
        ax.yaxis.get_major_locator().set_params(integer=True)
    if xlabel:
        ax.set_xlabel(r"time $t$")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK)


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
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 5.6), dpi=300, sharex=True)
    for ax, name in zip(axes.flat, order):
        draw(ax, *sims[name], xlabel=ax in axes[1])
    fig.tight_layout()
    fig.savefig(out / "four_processes.pdf", dpi=300)
    print("wrote", out / "four_processes.pdf")


if __name__ == "__main__":
    main()
