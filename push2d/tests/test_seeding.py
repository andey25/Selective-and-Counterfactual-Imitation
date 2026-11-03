import numpy as np
import torch

from scs.utils.seeding import derive_seed, np_rng, torch_generator


def test_same_stream_is_reproducible():
    assert np.array_equal(np_rng(0, "bc_batches").random(5), np_rng(0, "bc_batches").random(5))
    a = torch.rand(5, generator=torch_generator(0, "init"))
    b = torch.rand(5, generator=torch_generator(0, "init"))
    assert torch.equal(a, b)


def test_streams_differ_by_seed_and_key():
    draws = {
        (seed, key): tuple(np_rng(seed, key).random(3))
        for seed in (0, 1)
        for key in ("bc_batches", "pair_batches", 7)
    }
    assert len(set(draws.values())) == len(draws)


def test_derive_seed_is_nonnegative_int():
    s = derive_seed(123, "anchors", 4)
    assert isinstance(s, int) and 0 <= s < 2**63
    assert s == derive_seed(123, "anchors", 4)
