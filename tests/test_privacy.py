import math

import pytest
import torch

from mldp_fl.privacy import ServerDP, clip_update, noise_for_target, update_norm


def make_update(scale=1.0):
    g = torch.Generator().manual_seed(0)
    return {"w": torch.randn(50, 20, generator=g) * scale, "b": torch.randn(20, generator=g) * scale}


def test_clip_bounds_the_norm_and_keeps_small_updates():
    big = make_update(10.0)
    clipped, norm = clip_update(big, 2.0)
    assert norm > 2.0
    assert update_norm(clipped) == pytest.approx(2.0, rel=1e-5)
    small = make_update(1e-4)
    same, _ = clip_update(small, 2.0)
    assert all(torch.equal(same[k], small[k]) for k in small)


def test_server_noise_has_the_calibrated_scale():
    dp = ServerDP(clip=1.0, noise_multiplier=2.0, delta=1e-5, seed=0)
    zeros = [{"w": torch.zeros(20000)} for _ in range(4)]
    out, _ = dp.aggregate(zeros, sample_rate=1.0)
    assert out["w"].std().item() == pytest.approx(2.0 * 1.0 / 4, rel=0.05)


def test_server_average_without_noise_is_the_mean_of_clipped_updates():
    dp = ServerDP(clip=100.0, noise_multiplier=0.0, delta=1e-5)
    ups = [{"w": torch.full((3,), float(i))} for i in range(4)]
    out, _ = dp.aggregate(ups, sample_rate=1.0)
    assert torch.allclose(out["w"], torch.full((3,), 1.5))
    assert math.isinf(dp.epsilon())


def test_epsilon_grows_with_rounds_and_shrinks_with_noise():
    def eps(noise, rounds):
        dp = ServerDP(clip=1.0, noise_multiplier=noise, delta=1e-5)
        for _ in range(rounds):
            dp.aggregate([{"w": torch.zeros(5)}] * 10, sample_rate=0.1)
        return dp.epsilon()

    assert eps(1.0, 20) > eps(1.0, 5)
    assert eps(2.0, 20) < eps(1.0, 20)


def test_noise_for_target_meets_the_target():
    z = noise_for_target(target_epsilon=3.0, delta=1e-5, sample_rate=0.1, steps=50)
    dp = ServerDP(clip=1.0, noise_multiplier=z, delta=1e-5)
    for _ in range(50):
        dp.aggregate([{"w": torch.zeros(3)}], sample_rate=0.1)
    assert dp.epsilon() <= 3.0 + 0.05
