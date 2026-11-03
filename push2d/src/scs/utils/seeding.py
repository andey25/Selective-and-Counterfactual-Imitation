"""Named random streams derived from the run seed.

Every consumer of randomness asks for its own stream, e.g. ``np_rng(seed, "bc_batches")``.
Streams with different keys are statistically independent, so adding or removing one consumer
(say, pair batches) never shifts the draws of another. Never use global RNG state.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

Key = str | int


def _key_to_int(key: Key) -> int:
    if isinstance(key, bool):
        raise TypeError("seed keys must be str or int, not bool")
    if isinstance(key, int):
        if key < 0:
            raise ValueError(f"integer seed keys must be non-negative, got {key}")
        return key
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def seed_sequence(seed: int, *keys: Key) -> np.random.SeedSequence:
    return np.random.SeedSequence(entropy=seed, spawn_key=tuple(_key_to_int(k) for k in keys))


def np_rng(seed: int, *keys: Key) -> np.random.Generator:
    """Independent numpy Generator for the stream ``(seed, *keys)``."""
    return np.random.default_rng(seed_sequence(seed, *keys))


def derive_seed(seed: int, *keys: Key) -> int:
    """Non-negative 63-bit integer seed for the stream ``(seed, *keys)``."""
    return int(seed_sequence(seed, *keys).generate_state(1, dtype=np.uint64)[0]) >> 1


def torch_generator(seed: int, *keys: Key, device: str = "cpu") -> torch.Generator:
    """Independent torch Generator for the stream ``(seed, *keys)``."""
    import torch  # lazy: env and data code should not pay for importing torch

    gen = torch.Generator(device=device)
    gen.manual_seed(derive_seed(seed, *keys))
    return gen
