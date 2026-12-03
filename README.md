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
uv run pytest
```

## What is here

| Process | Module | Example | Method |
|---|---|---|---|
| Poisson process, rate $\lambda$ | `levysim.poisson` | `examples/poisson_process.py` | exact: jump times are running sums of $\mathrm{Exp}(\lambda)$ waiting times |

Figures are written as PDF: [sample paths of a Poisson process with rate 10](figures/poisson_process.pdf).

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
