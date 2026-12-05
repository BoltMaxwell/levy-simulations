# levysim

Simulating Lévy processes in [JAX](https://docs.jax.dev), written alongside a
talk on Lévy processes. The notation follows A. Papapantoleon, *An introduction
to Lévy processes with applications in finance*,
[arXiv:0804.0482](https://arxiv.org/abs/0804.0482).

## Figures in the talk

Two figures from this repository are on the slides. GitHub shows each PDF when
you click it.

| Slide | Figure | Made by |
|---|---|---|
| Motivation | [**`figures/tnote_fit_slide.pdf`**](figures/tnote_fit_slide.pdf): daily changes of the 2-year Treasury yield, 2019 to 2024, with the fitted densities of a diffusion (Brownian motion with drift) and of a jump-diffusion | `uv run python examples/fit_slide_figure.py` (needs the data, see below) |
| Construction of the jump-diffusion | [**`figures/four_processes_row.pdf`**](figures/four_processes_row.pdf): one sample path each of Brownian motion, a Poisson process, a compound Poisson process and a jump-diffusion; blue is continuous motion, orange is a jump | `uv run python examples/sample_paths.py` |

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python examples/poisson_process.py   # writes figures/poisson_process.pdf
uv run python examples/sample_paths.py      # four processes, one figure each and one of all four
uv run python examples/stable_paths.py      # alpha-stable paths for three values of alpha
uv run python examples/download_data.py     # public daily series into data/ (git-ignored)
uv run python examples/fit_series.py        # fit diffusion and jump-diffusion to 2-year Treasury changes (a few minutes)
uv run python examples/fit_slide_figure.py  # the fit in one panel, for the slide
uv run pytest
```

## What is here

| Process | Module | Example | Method |
|---|---|---|---|
| Poisson process, rate $\lambda$ | `levysim.poisson` | `examples/poisson_process.py` | exact: jump times are running sums of $\mathrm{Exp}(\lambda)$ waiting times |
| Brownian motion | `levysim.brownian` | `examples/sample_paths.py` | exact on a time grid: running sum of independent normal increments |
| Compound Poisson process, $\nu = \lambda F$ | `levysim.compound` | `examples/sample_paths.py` | exact: Poisson jump times, one normal jump size each |
| Lévy jump-diffusion, equation (3.1) of the notes | `levysim.jump_diffusion` | `examples/sample_paths.py` | exact on a time grid: drift, Brownian motion and compensated compound Poisson process simulated separately and added |
| Symmetric $\alpha$-stable process, $0<\alpha\le2$ | `levysim.stable` | `examples/stable_paths.py` | exact on a time grid: independent stable increments (Chambers, Mallows and Stuck), scaled by $\Delta t^{1/\alpha}$ |

Figures are written as PDF:
[all four processes](figures/four_processes.pdf)
([in one row](figures/four_processes_row.pdf)),
[Poisson process](figures/poisson_process.pdf),
[Brownian motion](figures/brownian_motion.pdf),
[compound Poisson process](figures/compound_poisson.pdf),
[jump-diffusion](figures/jump_diffusion.pdf),
[$\alpha$-stable paths](figures/stable_paths.pdf).

## Random numbers

JAX has no hidden global random state. Every sampler takes an explicit key, and
a key must not be used twice. The samplers here keep that contract, so they work
under `jit` and `vmap`. To avoid threading keys by hand in the code that calls
them, seed a `KeyStream` once and ask it for a fresh key whenever one is needed:

```python
from levysim import KeyStream, max_jumps, sample_jump_times

keys = KeyStream(0)                        # the only seed in the program
jumps = sample_jump_times(keys(), 10.0, n_paths=5, n_max=max_jumps(10.0, 1.0))
more = sample_jump_times(keys(), 10.0, n_paths=5, n_max=max_jumps(10.0, 1.0))  # independent
```

## Fitting to data

`examples/fit_series.py` fits a Brownian drift-diffusion (M0) and a Merton
jump-diffusion (M1) to the same daily series, by maximum likelihood and by NUTS
([blackjax](https://github.com/blackjax-devs/blackjax)), and compares them.
Increments are i.i.d. under both, so the density of one day's change is a normal
(M0) or a Poisson-weighted mixture of normals (M1), computed in log space in
`levysim.merton`; `levysim.bayes` holds the priors and the sampler; `levysim.data`
loads and downloads the series. Nothing is shipped: `data/` is git-ignored and
`examples/download_data.py` fetches

- FRED series [DGS2](https://fred.stlouisfed.org/series/DGS2), the 2-year US
  Treasury yield (daily changes in basis points; no API key needed), and
- optionally the Kenneth French library's daily `Mkt-RF` (the whole US market in
  excess of the bill rate, in percent; not the S&P 500):
  `uv run python examples/download_data.py french`, then
  `uv run python examples/fit_series.py french`.

The default run uses DGS2 for 2019-01-02 to 2024-12-17. It reads
`data/twoYearTnote.csv` if present and otherwise the file from the downloader
(the whole series from 1976, cut to those dates; this gives one more change, the
first of 2019, than the local copy). The slide figure is
[`figures/tnote_fit.pdf`](figures/tnote_fit.pdf); the other figures of the fit go to
`figures/diagnostics/`; numbers are in `results/tnote.json`.
The Poisson sum is truncated at 30 terms, and `b` in M1 is the uncompensated
drift (the compensated drift of `jump_diffusion_path` is $b + \lambda\mu_J$);
see the docstring of `levysim.merton`. The jump model is a fat-tailed
description of daily changes; whether the heavy tails are jumps, or changing
volatility, is not something i.i.d. data can settle.

`examples/simulate_fit.py` then simulates both fitted models over the dates of
the data: one path of the yield per posterior draw, started at the first
observed yield and never shown the data again. It writes
[`figures/tnote_simulated_paths.pdf`](figures/tnote_simulated_paths.pdf) (the
observed yield with the simulated median and 95% band, per model) and
[`figures/tnote_simulated_changes.pdf`](figures/tnote_simulated_changes.pdf)
(observed daily changes next to one simulated path from each model). The two
bands are nearly the same, because the models are fitted to the same mean and
nearly the same variance of the daily changes; they differ in the size of
individual daily moves, which the second figure shows.
