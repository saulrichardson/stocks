"""Training helpers for the surface adversarial autoencoder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader

from stocks.datasets.surfaces import SurfaceDataset
from stocks.models.surface_aae import SurfaceDecoder, SurfaceDiscriminator, SurfaceEncoder


@dataclass
class AAEConfig:
    data_files: Iterable[Path]
    latent_dim: int = 128
    batch_size: int = 8
    epochs: int = 50
    lr: float = 1e-3
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class SurfaceAAE:
    def __init__(self, input_dim: int, latent_dim: int) -> None:
        self.encoder = SurfaceEncoder(input_dim, latent_dim)
        self.decoder = SurfaceDecoder(latent_dim, input_dim)
        self.discriminator = SurfaceDiscriminator(latent_dim)

    def to(self, device: str) -> "SurfaceAAE":
        self.encoder.to(device)
        self.decoder.to(device)
        self.discriminator.to(device)
        return self

    def parameters(self):  # pragma: no cover - helper
        yield from self.encoder.parameters()
        yield from self.decoder.parameters()


def score_surface_aae(model: SurfaceAAE, files: Iterable[Path], device: str) -> dict[Path, float]:
    dataset = SurfaceDataset(files)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)
    model.to(device)
    model.encoder.eval()
    model.decoder.eval()
    scores: dict[Path, float] = {}
    with torch.no_grad():
        idx = 0
        for batch in loader:
            batch = batch.to(device)
            latent = model.encoder(batch)
            recon = model.decoder(latent)
            loss = ((batch - recon) ** 2).mean(dim=1).cpu().numpy()
            for value in loss:
                scores[dataset.files[idx]] = float(value)
                idx += 1
    return scores


def train_surface_aae(config: AAEConfig) -> SurfaceAAE:
    dataset = SurfaceDataset(config.data_files)
    input_dim = dataset.shape[0] * dataset.shape[1] * dataset.shape[2] * dataset.shape[3] * dataset.shape[4]
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    model = SurfaceAAE(input_dim, config.latent_dim).to(config.device)
    recon_optimizer = torch.optim.Adam(list(model.encoder.parameters()) + list(model.decoder.parameters()), lr=config.lr)
    disc_optimizer = torch.optim.Adam(model.discriminator.parameters(), lr=config.lr)
    recon_loss_fn = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    prior = torch.distributions.Normal(0, 1)

    for epoch in range(config.epochs):
        for batch in dataloader:
            batch = batch.to(config.device)

            # Reconstruction step
            latent = model.encoder(batch)
            recon = model.decoder(latent)
            recon_loss = recon_loss_fn(recon, batch)

            recon_optimizer.zero_grad()
            recon_loss.backward(retain_graph=True)

            # Adversarial step (encoder tries to fool discriminator)
            valid = torch.ones(latent.size(0), 1, device=config.device)
            fake = torch.zeros(latent.size(0), 1, device=config.device)

            z_real = prior.sample(latent.shape).to(config.device)
            disc_real = model.discriminator(z_real)
            disc_fake = model.discriminator(latent.detach())
            disc_loss = bce(disc_real, valid) + bce(disc_fake, fake)

            disc_optimizer.zero_grad()
            disc_loss.backward()
            disc_optimizer.step()

            # Encoder adversarial loss
            adv_loss = bce(model.discriminator(latent), valid)
            recon_optimizer.zero_grad()
            (adv_loss).backward()
            recon_optimizer.step()

        print(f"Epoch {epoch+1}/{config.epochs} - recon: {recon_loss.item():.4f} adv: {adv_loss.item():.4f} disc: {disc_loss.item():.4f}")

    return model
