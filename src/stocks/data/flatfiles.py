"""Helpers for downloading and reading Massive options flat files."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Optional

import boto3
import pandas as pd

from stocks.config import settings

DEFAULT_CACHE_ROOT = Path(os.getenv("STOCKS_CACHE_DIR", "data_cache"))
FLATFILE_SUBDIR = DEFAULT_CACHE_ROOT / "flatfiles" / "us_options_opra" / "minute_aggs_v1"


def ensure_flatfile(day: date) -> Path:
    """Download the flat file for `day` if it isn't cached yet."""

    local_path = FLATFILE_SUBDIR / f"{day.year}" / f"{day.month:02d}" / f"{day.isoformat()}.csv.gz"
    if local_path.exists():
        return local_path

    if not (settings.s3_access_key and settings.s3_secret_key):
        raise RuntimeError(
            "S3 credentials not configured; set MASSIVE_S3_ACCESS_KEY/SECRET_KEY to use flat files."
        )

    local_path.parent.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
    )
    key = f"us_options_opra/minute_aggs_v1/{day.year}/{day.month:02d}/{day.isoformat()}.csv.gz"
    try:
        s3.download_file(settings.s3_bucket or "flatfiles", key, str(local_path))
    except Exception as exc:  # pragma: no cover - depends on network
        raise RuntimeError(f"Failed downloading flat file {key}: {exc}") from exc
    return local_path


def read_option_minutes_from_flatfile(ticker: str, day: date) -> Optional[pd.DataFrame]:
    """Read minute aggregates for `ticker` from the daily flat file, if present."""

    path = ensure_flatfile(day)
    chunks = pd.read_csv(
        path,
        compression="gzip",
        chunksize=100_000,
        dtype={"ticker": str},
    )
    frames = []
    for chunk in chunks:
        subset = chunk[chunk["ticker"] == ticker]
        if not subset.empty:
            frames.append(subset)
    if not frames:
        return None

    frame = pd.concat(frames, ignore_index=True)
    if "window_start" not in frame.columns:
        raise RuntimeError("Unexpected flat file schema: missing window_start column")
    frame["timestamp"] = pd.to_datetime(frame["window_start"], unit="ns", utc=True)
    if "vwap" not in frame.columns:
        frame["vwap"] = frame["close"]
    if "transactions" not in frame.columns and "trades" in frame.columns:
        frame["transactions"] = frame["trades"]
    return frame
