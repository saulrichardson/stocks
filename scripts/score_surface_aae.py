#!/usr/bin/env python3
"""Score option surfaces with a trained AAE to produce anomaly metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from stocks.pipelines.surface_aae import SurfaceAAE, score_surface_aae
from stocks.datasets.surfaces import SurfaceDataset
from stocks.data.surfaces import SurfaceTensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=str, help="Path to trained model .pt file")
    parser.add_argument("data_dir", type=str, help="Directory of surface .npz files")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default="surface_scores.json")
    return parser.parse_args()


def load_model(path: Path, device: str) -> SurfaceAAE:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    sample = SurfaceTensor.load(next(Path(checkpoint["config"]["data_files"][0]).glob("*.npz")))
    input_dim = sample.data.size
    model = SurfaceAAE(input_dim, checkpoint["config"]["latent_dim"]).to(device)
    model.encoder.load_state_dict(checkpoint["encoder"])
    model.decoder.load_state_dict(checkpoint["decoder"])
    model.discriminator.load_state_dict(checkpoint["discriminator"])
    return model


def main() -> None:
    args = parse_args()
    files = sorted(Path(args.data_dir).rglob("*.npz"))
    if not files:
        raise SystemExit("No surface files found")
    checkpoint = torch.load(args.model, map_location=args.device, weights_only=False)
    input_dim = checkpoint.get("input_dim")
    if input_dim is None:
        sample = SurfaceTensor.load(files[0])
        input_dim = sample.data.size
    model = SurfaceAAE(input_dim, checkpoint["config"]["latent_dim"])
    model.encoder.load_state_dict(checkpoint["encoder"])
    model.decoder.load_state_dict(checkpoint["decoder"])
    model.discriminator.load_state_dict(checkpoint["discriminator"])
    scores = score_surface_aae(model, files, args.device)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump({str(k): v for k, v in scores.items()}, fh, indent=2)
    print(f"Wrote scores to {args.output}")


if __name__ == "__main__":
    main()
