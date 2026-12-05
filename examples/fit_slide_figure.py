r"""The fit in one panel, for a slide.

    uv run python examples/fit_slide_figure.py

Histogram of the daily changes of the 2-year Treasury yield on a log scale,
with the two maximum-likelihood densities of examples/fit_series.py: a
diffusion (Brownian motion with drift) and a jump-diffusion (the same with
normally distributed jumps added). Colours match
examples/sample_paths.py: blue for continuous motion, orange for jumps.
Writes figures/tnote_fit_slide.pdf.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fit_series import CONFIG, DT, ROOT, SEED
from levysim import KeyStream
from levysim.merton import fit_mle, log_pdf_m0, log_pdf_m1, robust_scale

INK, MUTED, BAR = "#1a1a1a", "#8a8a8a", "#dcdcdc"
SMOOTH, JUMP = "#1b6ca8", "#d95f02"
FONT = 13


def main():
    _, x = CONFIG["tnote"]["load"]()
    n, scale = len(x), robust_scale(x)
    f0, f1 = fit_mle(x, DT, "m0"), fit_mle(x, DT, "m1", key=KeyStream(SEED)())

    lo, hi = float(x.min()) - 0.5 * scale, float(x.max()) + 0.5 * scale
    grid = np.linspace(lo, hi, 2001)
    p0, p1 = np.exp(log_pdf_m0(f0.theta, grid, DT)), np.exp(log_pdf_m1(f1.theta, grid, DT))

    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=300)
    ax.hist(x, bins=np.linspace(lo, hi, 61), density=True, color=BAR, edgecolor="white", lw=0.4,
            label="observed")
    ax.plot(grid, p0, color=SMOOTH, lw=2.2, ls="--", label="fitted diffusion (no jumps)")
    ax.plot(grid, p1, color=JUMP, lw=2.2, label="fitted jump-diffusion")
    ax.set_yscale("log")
    floor = 0.4 / (n * (hi - lo) / 60)  # one count in a bin has density about 1 / (n * width)
    ax.set_ylim(floor, 3 * float(p1.max()))
    ax.set_xlabel("daily change in the 2-year Treasury yield (basis points)", fontsize=FONT)
    ax.set_ylabel("density (log scale)", fontsize=FONT)
    ax.legend(frameon=False, loc="upper left", fontsize=FONT - 2, handlelength=1.8,
              bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=FONT - 1, length=3)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    out = ROOT / "figures" / "tnote_fit_slide.pdf"
    fig.savefig(out, dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main()
