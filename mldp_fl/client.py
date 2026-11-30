"""A hospital that trains the shared model on its own data."""
from __future__ import annotations

import math
import warnings

# Opacus hooks trigger this harmless PyTorch notice on every backward pass.
warnings.filterwarnings("ignore", message="Full backward hook is firing")

import torch
import torch.nn.functional as F
from opacus import PrivacyEngine
from torch.utils.data import DataLoader, Dataset

from .privacy import noise_for_target


class Hospital:
    def __init__(self, cid: int, dataset: Dataset, model: torch.nn.Module, *, batch_size: int,
                 lr: float, momentum: float, local_dp: bool, local_noise: float,
                 local_clip: float, local_target_epsilon: float | None, delta: float,
                 max_epochs: int, device: torch.device, seed: int):
        self.cid = cid
        self.n = len(dataset)
        self.device = device
        self.model = model.to(device)
        g = torch.Generator().manual_seed(seed + cid)
        loader = DataLoader(dataset, batch_size=min(batch_size, self.n), shuffle=True, generator=g)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum)
        self.privacy_engine = None
        self.noise_multiplier = 0.0
        if local_dp:
            sample_rate = loader.batch_size / self.n
            if local_target_epsilon is not None:
                local_noise = noise_for_target(local_target_epsilon, delta, sample_rate,
                                               steps=max_epochs * math.ceil(1 / sample_rate))
            self.noise_multiplier = local_noise
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # Opacus notes that secure RNG is off (fine for research)
                self.privacy_engine = PrivacyEngine(accountant="rdp")
                self.model, optimizer, loader = self.privacy_engine.make_private(
                    module=self.model, optimizer=optimizer, data_loader=loader,
                    noise_multiplier=local_noise, max_grad_norm=local_clip, poisson_sampling=True)
        self.loader, self.optimizer, self.delta = loader, optimizer, delta

    def module(self) -> torch.nn.Module:
        """The plain model, without the Opacus wrapper."""
        return getattr(self.model, "_module", self.model)

    def train_round(self, global_state: dict[str, torch.Tensor], epochs: int):
        """Start from the global weights, train locally, return the weight change."""
        self.module().load_state_dict(global_state)
        self.model.train()
        total, seen = 0.0, 0
        for _ in range(epochs):
            for x, y in self.loader:
                if len(x) == 0:  # Poisson sampling can, very rarely, draw an empty batch
                    continue
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.model(x), y)
                loss.backward()
                self.optimizer.step()
                total += loss.item() * len(y)
                seen += len(y)
        new = self.module().state_dict()
        update = {k: (new[k].detach().cpu().float() - global_state[k].float())
                  for k in global_state if global_state[k].is_floating_point()}
        return update, total / max(seen, 1)

    def epsilon(self) -> float:
        if self.privacy_engine is None:
            return math.inf
        steps = len(self.privacy_engine.accountant.history)
        return float(self.privacy_engine.get_epsilon(self.delta)) if steps else 0.0
