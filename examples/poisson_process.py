r"""Sample paths of a Poisson process with rate $\lambda = 10$ on $[0, 1]$.

    uv run python examples/poisson_process.py

Writes figures/poisson_process.png and .pdf.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from levysim import KeyStream, max_jumps, sample_jump_times

RATE = 10.0  # lambda
HORIZON = 1.0  # T
N_PATHS = 5
SEED = 0

INK, MUTED, GRID = "#1a1a1a", "#8a8a8a", "#e6e6e6"
GOLD = "#8E6F3E"  # reference line


def main():
    keys = KeyStream(SEED)
    n_max = max_jumps(RATE, HORIZON)
    jumps = np.asarray(sample_jump_times(keys(), RATE, N_PATHS, n_max))
    assert (jumps[:, -1] > HORIZON).all(), "a path ran out of jumps; raise n_max"

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    for i, path in enumerate(jumps):
        t = path[path <= HORIZON]
        # A path is a right-continuous step function: 0 until the first jump,
        # then up by one at each jump time, held until T.
        xs = np.concatenate([[0.0], t, [HORIZON]])
        ys = np.concatenate([[0], np.arange(1, t.size + 1), [t.size]])
        lead = i == 0
        ax.step(
            xs, ys, where="post",
            color=INK if lead else MUTED,
            lw=2.0 if lead else 1.2,
            zorder=3 if lead else 2,
            label="one sample path" if lead else ("four more paths" if i == 1 else None),
        )

    grid = np.linspace(0.0, HORIZON, 2)
    ax.plot(grid, RATE * grid, color=GOLD, lw=1.6, ls=(0, (5, 3)), zorder=1,
            label=r"mean, $\mathbb{E}[N_t] = \lambda t$")

    ax.set_xlim(0.0, HORIZON)
    ax.set_ylim(0.0, (jumps <= HORIZON).sum(axis=1).max() + 1)
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"number of jumps $N_t$")
    ax.set_title(rf"Poisson process, $\lambda = {RATE:g}$", loc="left", color=INK)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()

    out = Path(__file__).resolve().parent.parent / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"poisson_process.{ext}")
    print("N_T per path:", [(p <= HORIZON).sum().item() for p in jumps])
    print("wrote", out / "poisson_process.png")


if __name__ == "__main__":
    main()
