"""Utilities for fetching and preparing intraday market data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import os
from pathlib import Path
import time as time_module
from typing import Iterable, List, Optional

import pandas as pd
from zoneinfo import ZoneInfo

from stocks.clients import MassiveClient
from stocks.data.flatfiles import read_option_minutes_from_flatfile

NY_TZ = ZoneInfo("America/New_York")
REGULAR_SESSION_OPEN = time(9, 30)
REGULAR_SESSION_CLOSE = time(16, 0)


@dataclass
class IntradayBars:
    """Container for a set of minute bars for a single trading session."""

    ticker: str
    trading_date: date
    frame: pd.DataFrame

    @property
    def session_start(self) -> datetime:
        return datetime.combine(self.trading_date, REGULAR_SESSION_OPEN, NY_TZ)

    @property
    def session_end(self) -> datetime:
        return datetime.combine(self.trading_date, REGULAR_SESSION_CLOSE, NY_TZ)


def _default_client() -> MassiveClient:
    return MassiveClient()


DEFAULT_CACHE_ROOT = Path(os.getenv("STOCKS_CACHE_DIR", "data_cache"))


def fetch_intraday_minutes(
    ticker: str,
    trading_date: date,
    client: Optional[MassiveClient] = None,
    limit: int = 5_000,
    *,
    use_cache: bool = True,
    cache_root: Path | str = DEFAULT_CACHE_ROOT,
    rate_limit_seconds: float = 0.3,
    max_retries: int = 5,
    backoff_seconds: float = 2.0,
    min_minutes_ratio: float = 0.8,
) -> IntradayBars:
    """Pull minute aggregates for a single day and return a cleaned DataFrame."""

    cache_root = Path(cache_root)
    cache_path = None
    if use_cache:
        cache_path = _cache_path(cache_root, ticker, trading_date)
        if cache_path.exists():
            frame = pd.read_pickle(cache_path)
            return IntradayBars(ticker=ticker, trading_date=trading_date, frame=frame)

    client = client or _default_client()

    from_ = trading_date.isoformat()
    if ticker.startswith("O:"):
        flatfile_frame = read_option_minutes_from_flatfile(ticker, trading_date)
        if flatfile_frame is not None:
            frame = _normalize_flatfile_frame(flatfile_frame, trading_date)
            intraday = IntradayBars(ticker=ticker, trading_date=trading_date, frame=frame)
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                frame.to_pickle(cache_path)
            return intraday

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            rows = client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="minute",
                from_=from_,
                to=from_,
                limit=limit,
            )
            break
        except Exception as exc:  # pragma: no cover - network errors
            last_exc = exc
            sleep_for = backoff_seconds * (attempt + 1)
            time_module.sleep(sleep_for)
    else:
        raise RuntimeError(f"Failed to download {ticker} {from_}: {last_exc}") from last_exc

    if not rows:
        raise RuntimeError(f"No aggregate data returned for {ticker} on {from_}")

    frame = pd.DataFrame(_row_to_dict(row) for row in rows)
    frame["timestamp"] = (
        pd.to_datetime(frame["timestamp"], unit="ms", utc=True).dt.tz_convert(NY_TZ)
    )
    frame = frame.sort_values("timestamp").reset_index(drop=True)

    start = datetime.combine(trading_date, REGULAR_SESSION_OPEN, NY_TZ)
    end = datetime.combine(trading_date, REGULAR_SESSION_CLOSE, NY_TZ)
    frame = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)]

    expected_minutes = int((end - start) / timedelta(minutes=1)) + 1
    if len(frame) < expected_minutes * min_minutes_ratio:  # sanity check for sparse days
        raise RuntimeError(
            f"Only fetched {len(frame)} minutes for {ticker} on {from_}; expected ~{expected_minutes}."
        )

    frame = frame.rename(
        columns={
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
            "vwap": "vwap",
            "transactions": "transactions",
        }
    )

    intraday = IntradayBars(ticker=ticker, trading_date=trading_date, frame=frame)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_pickle(cache_path)

    if rate_limit_seconds > 0:
        time_module.sleep(rate_limit_seconds)

    return intraday


def _normalize_flatfile_frame(frame: pd.DataFrame, trading_date: date) -> pd.DataFrame:
    frame = frame.copy()
    if "timestamp" not in frame.columns:
        raise RuntimeError("Flat file missing timestamp column")
    frame["timestamp"] = frame["timestamp"].dt.tz_convert(NY_TZ)
    frame = frame.rename(
        columns={
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
            "vwap": "vwap",
            "trades": "transactions",
        }
    )
    start = datetime.combine(trading_date, REGULAR_SESSION_OPEN, NY_TZ)
    end = datetime.combine(trading_date, REGULAR_SESSION_CLOSE, NY_TZ)
    frame = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)]
    frame = frame.sort_values("timestamp").set_index("timestamp")
    full_index = pd.date_range(start=start, end=end, freq="1min", tz=NY_TZ)
    frame = frame.reindex(full_index)
    price_cols = ["open", "high", "low", "close", "vwap"]
    frame[price_cols] = frame[price_cols].ffill().bfill()
    for col in ["volume", "transactions"]:
        if col in frame.columns:
            frame[col] = frame[col].fillna(0)
        else:
            frame[col] = 0
    frame.reset_index(inplace=True)
    frame = frame.rename(columns={"index": "timestamp"})
    return frame


def batch_fetch_intraday(
    tickers: Iterable[str],
    trading_date: date,
    client: Optional[MassiveClient] = None,
    **fetch_kwargs,
) -> List[IntradayBars]:
    """Collect bars for multiple tickers in a single call loop."""

    results: List[IntradayBars] = []
    for ticker in tickers:
        try:
            results.append(
                fetch_intraday_minutes(ticker, trading_date, client=client, **fetch_kwargs)
            )
        except Exception as exc:  # pragma: no cover - network errors
            raise RuntimeError(f"Failed fetching {ticker} on {trading_date}: {exc}") from exc
    return results


def prefetch_intraday_range(
    tickers: Iterable[str],
    start_date: date,
    end_date: date,
    *,
    use_cache: bool = True,
    cache_root: Path | str = DEFAULT_CACHE_ROOT,
    rate_limit_seconds: float = 0.5,
) -> None:
    """Download and cache intraday data for each day in [start_date, end_date]."""

    if not use_cache:
        raise ValueError("prefetch_intraday_range requires caching enabled.")

    cache_root = Path(cache_root)
    current = start_date
    client = _default_client()
    while current <= end_date:
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue
        for ticker in tickers:
            cache_path = _cache_path(cache_root, ticker, current)
            if cache_path.exists():
                continue
            fetch_intraday_minutes(
                ticker,
                current,
                client=client,
                use_cache=use_cache,
                cache_root=cache_root,
                rate_limit_seconds=rate_limit_seconds,
            )
        current += timedelta(days=1)


def _row_to_dict(row) -> dict:
    if hasattr(row, "model_dump"):
        return row.model_dump()
    if hasattr(row, "dict"):
        return row.dict()
    if hasattr(row, "__dict__"):
        return {k: v for k, v in vars(row).items() if not k.startswith("_")}
    raise TypeError(f"Unsupported aggregate row type: {type(row)}")


def _cache_path(cache_root: Path, ticker: str, trading_date: date) -> Path:
    return cache_root / "intraday" / ticker / f"{trading_date.isoformat()}.pkl"
