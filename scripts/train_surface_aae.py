#!/usr/bin/env python3
"""Train the surface adversarial autoencoder."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from stocks.pipelines.surface_aae import AAEConfig, train_surface_aae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=str, help="Directory containing surface .npz files")
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default="surface_aae.pt")
    return parser.parse_args()


def gather_files(data_dir: Path) -> list[Path]:
    return sorted([p for p in data_dir.rglob("*.npz")])


def main() -> None:
    args = parse_args()
    files = gather_files(Path(args.data_dir))
    config = AAEConfig(
        data_files=files,
        latent_dim=args.latent_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
    )
    model = train_surface_aae(config)
    checkpoint = {
        "encoder": model.encoder.state_dict(),
        "decoder": model.decoder.state_dict(),
        "discriminator": model.discriminator.state_dict(),
        "config": vars(config),
        "input_dim": model.encoder.net[0].in_features,
    }
    torch.save(checkpoint, args.output)
    print(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()
