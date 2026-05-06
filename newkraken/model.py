from __future__ import annotations

from typing import Dict, Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], latent_dim: int, dropout: float):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.mu = nn.Linear(prev, latent_dim)
        self.logvar = nn.Linear(prev, latent_dim)

    def forward(self, x: torch.Tensor):
        h = self.backbone(x)
        return self.mu(h), self.logvar(h).clamp(-8.0, 8.0)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dims: List[int], output_dim: int, dropout: float):
        super().__init__()
        layers = []
        prev = latent_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def supervised_contrastive_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    if z.shape[0] < 2:
        return z.new_tensor(0.0)
    z = F.normalize(z, p=2, dim=1)
    sim = z @ z.T / temperature
    labels = labels.reshape(-1, 1)
    pos = (labels == labels.T).float()
    eye = torch.eye(pos.shape[0], device=z.device)
    pos = pos - eye
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    exp_sim = torch.exp(sim) * (1.0 - eye)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    npos = pos.sum(dim=1)
    valid = npos > 0
    if not valid.any():
        return z.new_tensor(0.0)
    return -(pos * log_prob).sum(dim=1)[valid].div(npos[valid]).mean()


class NewKrakencoder(nn.Module):
    def __init__(
        self,
        input_dims: Dict[str, int],
        latent_dim: int = 128,
        hidden_dims: Iterable[int] = (),
        dropout: float = 0.2,
        latent_normalize: bool = True,
    ):
        super().__init__()
        self.input_dims = dict(input_dims)
        self.flavors = list(input_dims.keys())
        self.latent_dim = latent_dim
        self.latent_normalize = latent_normalize
        hidden = list(hidden_dims)
        self.encoders = nn.ModuleDict({
            name: Encoder(dim, hidden, latent_dim, dropout) for name, dim in input_dims.items()
        })
        self.decoders = nn.ModuleDict({
            name: Decoder(latent_dim, list(reversed(hidden)), dim, dropout) for name, dim in input_dims.items()
        })

    def encode(self, x: Dict[str, torch.Tensor], sample: bool = True):
        mu, logvar, z = {}, {}, {}
        for name, value in x.items():
            mu[name], logvar[name] = self.encoders[name](value)
            if sample and self.training:
                eps = torch.randn_like(mu[name])
                zi = mu[name] + eps * torch.exp(0.5 * logvar[name])
            else:
                zi = mu[name]
            if self.latent_normalize:
                zi = F.normalize(zi, p=2, dim=1)
            z[name] = zi
        return z, mu, logvar

    def fuse(self, z: Dict[str, torch.Tensor], include: Iterable[str], normalize: bool = True) -> torch.Tensor:
        selected = [z[name] for name in include if name in z]
        if not selected:
            raise ValueError("No available flavors selected for fusion")
        fused = torch.stack(selected, dim=0).mean(dim=0)
        if normalize:
            fused = F.normalize(fused, p=2, dim=1)
        return fused

    def decode(self, z: torch.Tensor, target: str) -> torch.Tensor:
        return self.decoders[target](z)

    def compute_loss(
        self,
        x: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        kl_weight: float = 1e-3,
        contrastive_weight: float = 1.0,
        temperature: float = 0.1,
        sample_latent: bool = True,
    ):
        z, mu, logvar = self.encode(x, sample=sample_latent)
        flavors = list(x.keys())

        recon_loss = x[next(iter(x))].new_tensor(0.0)
        recon_by_target = {name: x[next(iter(x))].new_tensor(0.0) for name in flavors}
        npairs = 0
        for src in flavors:
            for tgt in flavors:
                pair_loss = F.mse_loss(self.decode(z[src], tgt), x[tgt])
                recon_loss = recon_loss + pair_loss
                recon_by_target[tgt] = recon_by_target[tgt] + pair_loss
                npairs += 1
        recon_loss = recon_loss / max(1, npairs)
        recon_by_target = {
            name: value / max(1, len(flavors)) for name, value in recon_by_target.items()
        }

        kl = x[next(iter(x))].new_tensor(0.0)
        for name in flavors:
            kl = kl + (-0.5 * (1 + logvar[name] - mu[name].pow(2) - logvar[name].exp()).sum(dim=1).mean())
        kl = kl / max(1, len(flavors))

        z_flat = torch.cat([z[name] for name in flavors], dim=0)
        label_flat = labels.repeat(len(flavors))
        contrastive = supervised_contrastive_loss(z_flat, label_flat, temperature)

        loss = recon_loss + kl_weight * kl + contrastive_weight * contrastive
        return {
            "loss": loss,
            "recon_loss": recon_loss.detach(),
            "kl_loss": kl.detach(),
            "contrastive_loss": contrastive.detach(),
            "recon_loss_by_target": {
                name: value.detach() for name, value in recon_by_target.items()
            },
        }
