"""The two privacy levels and their accounting.

Level 1, inside each hospital: DP-SGD (per-example clipping plus Gaussian noise),
handled by Opacus. It protects individual patients' images within a hospital.

Level 2, at the server: each hospital's model update is clipped to a fixed norm
and Gaussian noise is added to the average (DP-FedAvg). It protects whether a
given hospital took part, and limits what any single update reveals.

Both levels are tracked with an RDP accountant and reported as (epsilon, delta).
"""
from __future__ import annotations

import math

import torch
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

Update = dict[str, torch.Tensor]


def update_norm(update: Update) -> float:
    return math.sqrt(sum(float(t.float().pow(2).sum()) for t in update.values()))


def clip_update(update: Update, max_norm: float) -> tuple[Update, float]:
    """Scale an update so its global L2 norm is at most ``max_norm``."""
    norm = update_norm(update)
    scale = min(1.0, max_norm / (norm + 1e-12))
    return {k: v * scale for k, v in update.items()}, norm


def noise_for_target(target_epsilon: float, delta: float, sample_rate: float,
                     steps: int) -> float:
    """Smallest noise multiplier that keeps epsilon at or below the target."""
    return get_noise_multiplier(target_epsilon=target_epsilon, target_delta=delta,
                                sample_rate=sample_rate, steps=steps, accountant="rdp")


class ServerDP:
    """Clip-and-noise aggregation with its own privacy accountant."""

    def __init__(self, clip: float, noise_multiplier: float, delta: float, seed: int = 0):
        if clip <= 0:
            raise ValueError("clip must be positive")
        self.clip = clip
        self.noise_multiplier = noise_multiplier
        self.delta = delta
        self.accountant = RDPAccountant()
        self.generator = torch.Generator().manual_seed(seed)

    def aggregate(self, updates: list[Update], sample_rate: float) -> tuple[Update, list[float]]:
        """Clip each update, average them uniformly and add Gaussian noise.

        Uniform weights keep each hospital's influence bounded by ``clip / m``,
        which is what the noise is calibrated to.
        """
        m = len(updates)
        clipped, norms = zip(*(clip_update(u, self.clip) for u in updates))
        std = self.noise_multiplier * self.clip / m
        out: Update = {}
        for k in clipped[0]:
            mean = torch.stack([u[k] for u in clipped]).mean(0)
            noise = torch.normal(0.0, std, size=mean.shape, generator=self.generator) if std > 0 else 0.0
            out[k] = mean + noise
        if self.noise_multiplier > 0:
            self.accountant.step(noise_multiplier=self.noise_multiplier, sample_rate=sample_rate)
        return out, list(norms)

    def epsilon(self) -> float:
        if self.noise_multiplier <= 0:
            return math.inf
        if not self.accountant.history:
            return 0.0
        return float(self.accountant.get_epsilon(self.delta))
