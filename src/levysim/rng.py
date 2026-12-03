"""Random keys without the bookkeeping.

JAX has no hidden global random state: every sampler takes an explicit key, and
a key must never be used twice. The samplers in this package keep that contract
(they are pure functions of their key), so they work under `jit` and `vmap`.

`KeyStream` is for the code that calls them. Seed it once, then ask it for a
fresh key each time one is needed:

    keys = KeyStream(0)
    a = jax.random.normal(keys(), (3,))
    b = jax.random.normal(keys(), (3,))   # independent of a
    batch = keys(5)                       # five keys, e.g. for vmap

It is an ordinary Python object, so use it outside `jit`-compiled functions and
pass the keys it returns in.
"""

import jax


class KeyStream:
    """An endless supply of independent PRNG keys from one seed."""

    def __init__(self, seed: int = 0):
        self._key = jax.random.key(seed)

    def __call__(self, n: int | None = None):
        """Return one fresh key, or an array of `n` fresh keys."""
        self._key, sub = jax.random.split(self._key)
        return sub if n is None else jax.random.split(sub, n)
