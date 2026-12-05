# levysim

Simulating Lévy processes in [JAX](https://docs.jax.dev), written alongside a
talk on Lévy processes. The notation follows A. Papapantoleon, *An introduction
to Lévy processes with applications in finance*,
[arXiv:0804.0482](https://arxiv.org/abs/0804.0482).

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python examples/poisson_process.py   # writes figures/poisson_process.pdf
uv run python examples/sample_paths.py      # four processes, one figure each and one of all four
uv run pytest
```

## What is here

| Process | Module | Example | Method |
|---|---|---|---|
| Poisson process, rate $\lambda$ | `levysim.poisson` | `examples/poisson_process.py` | exact: jump times are running sums of $\mathrm{Exp}(\lambda)$ waiting times |
| Brownian motion | `levysim.brownian` | `examples/sample_paths.py` | exact on a time grid: running sum of independent normal increments |
| Compound Poisson process, $\nu = \lambda F$ | `levysim.compound` | `examples/sample_paths.py` | exact: Poisson jump times, one normal jump size each |
| Lévy jump-diffusion, equation (3.1) of the notes | `levysim.jump_diffusion` | `examples/sample_paths.py` | exact on a time grid: drift, Brownian motion and compensated compound Poisson process simulated separately and added |

Figures are written as PDF:
[all four processes](figures/four_processes.pdf),
[Poisson process](figures/poisson_process.pdf),
[Brownian motion](figures/brownian_motion.pdf),
[compound Poisson process](figures/compound_poisson.pdf),
[jump-diffusion](figures/jump_diffusion.pdf).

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
