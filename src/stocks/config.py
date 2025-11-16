"""Configuration helpers for the stocks workspace."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from a local .env if it exists.
load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env")


@dataclass(frozen=True)
class Settings:
    """Container for configuration derived from environment variables."""

    api_key: str
    s3_access_key: Optional[str]
    s3_secret_key: Optional[str]
    s3_endpoint: Optional[str]
    s3_bucket: Optional[str]

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings, supporting both Massive and legacy Polygon env vars."""

        key = os.getenv("MASSIVE_API_KEY") or os.getenv("POLYGON_API_KEY")
        if not key:
            raise RuntimeError(
                "Missing MASSIVE_API_KEY (preferred) or POLYGON_API_KEY in the environment."
            )

        return cls(
            api_key=key,
            s3_access_key=os.getenv("MASSIVE_S3_ACCESS_KEY"),
            s3_secret_key=os.getenv("MASSIVE_S3_SECRET_KEY"),
            s3_endpoint=os.getenv("MASSIVE_S3_ENDPOINT", "https://files.massive.com"),
            s3_bucket=os.getenv("MASSIVE_S3_BUCKET", "flatfiles"),
        )


settings = Settings.from_env()
