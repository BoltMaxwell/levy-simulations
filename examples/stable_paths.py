r"""Sample paths of symmetric $\alpha$-stable processes on $[0, 1]$.

    uv run python examples/stable_paths.py

Three values of $\alpha$, driven by the same random numbers: $\alpha = 2$ is
Brownian motion; for $\alpha < 2$ the process moves only by jumps, infinitely
many in every interval. Colours as in examples/sample_paths.py: blue for
continuous motion, orange for jumps. The paths are exact at the 2000 grid
times and drawn as steps between them. Writes figures/stable_paths.pdf and a narrower
figures/stable_paths_slide.pdf.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from levysim import KeyStream, stable_path, time_grid

HORIZON, N_STEPS, SEED = 1.0, 2000, 7
ALPHAS = (2.0, 1.5, 0.7)
TITLES = ("α = 2: Brownian motion", "α = 1.5", "α = 0.7")
INK, MUTED = "#1a1a1a", "#8a8a8a"
SMOOTH, JUMP = "#1b6ca8", "#d95f02"
FONT = 12


def figure(name, figsize, titles, ticks):
    key = KeyStream(SEED)()  # one key for all three: the same draws, a different alpha
    t = np.asarray(time_grid(HORIZON, N_STEPS))
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=300)
    for ax, alpha, title in zip(axes, ALPHAS, titles):
        path = np.asarray(stable_path(key, alpha, HORIZON, N_STEPS))
        if alpha == 2.0:
            ax.plot(t, path, color=SMOOTH, lw=1.4)
        else:
            ax.step(t, path, where="post", color=JUMP, lw=1.4)
        ax.set_xlim(0.0, HORIZON)
        ax.set_title(title, loc="left", color=INK, fontsize=FONT + 1, fontweight="bold", pad=8)
        ax.set_xlabel(r"time $t$", fontsize=FONT)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=ticks))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=INK, labelsize=FONT - 1, length=3)
    axes[0].set_ylabel(r"$L_t$", fontsize=FONT)
    fig.tight_layout(w_pad=1.6)
    out = Path(__file__).resolve().parent.parent / "figures" / name
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("wrote", out)


def main():
    figure("stable_paths.pdf", (12.3, 3.0), TITLES, 5)
    # Narrower, for half the width of a slide: short titles and fewer ticks.
    figure("stable_paths_slide.pdf", (7.2, 2.7), ("α = 2", "α = 1.5", "α = 0.7"), 2)


if __name__ == "__main__":
    main()
