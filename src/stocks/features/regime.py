"""Feature engineering and labeling for intraday regime detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from stocks.data.options_chain import OptionContract

@dataclass
class RegimeSample:
    """Represents a single training example."""

    ticker: str
    trading_date: str
    features: np.ndarray  # shape (seq_len, feature_dim)
    label: int
    diagnostics: Dict[str, float]
    contract_symbols: Optional[List[str]] = None


def build_feature_matrix(
    frame: pd.DataFrame,
    seq_len: int = 60,
    feature_columns: Optional[list[str]] = None,
) -> np.ndarray:
    """Turn the first `seq_len` minutes into a normalized feature matrix."""

    if len(frame) < seq_len:
        raise ValueError(f"Need at least {seq_len} rows to build features; got {len(frame)}")

    df = frame.copy().reset_index(drop=True)
    df = df.iloc[:seq_len].copy()
    df["close_return"] = df["close"].pct_change().fillna(0.0)
    df["log_return"] = np.log(df["close"]).diff().fillna(0.0)
    df["volume_z"] = _zscore(df["volume"].astype(float), window=10)
    df["range"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
    df["vwap_ratio"] = df["vwap"] / df["close"].replace(0, np.nan)

    default_cols = [
        "close",
        "vwap",
        "close_return",
        "log_return",
        "volume_z",
        "range",
        "vwap_ratio",
    ]
    cols = feature_columns or default_cols
    df = df[cols].fillna(0.0)

    # Standardize per feature to help transformer training.
    values = df.to_numpy(dtype=np.float32)
    means = values.mean(axis=0, keepdims=True)
    stds = values.std(axis=0, keepdims=True) + 1e-6
    normalized = (values - means) / stds
    return normalized


def build_option_feature_matrix(
    frames: Sequence[Optional[pd.DataFrame]],
    contracts: Sequence[Optional[OptionContract]],
    seq_len: int = 60,
    feature_columns: Optional[list[str]] = None,
) -> np.ndarray:
    """Combine multiple contract sequences into a single feature matrix."""

    if len(frames) != len(contracts):
        raise ValueError("frames and contracts must have the same length")
    matrices: List[np.ndarray] = []
    for frame, contract in zip(frames, contracts):
        if frame is None or contract is None:
            mat = np.zeros((seq_len, 7), dtype=np.float32)
            context = np.zeros((seq_len, 3), dtype=np.float32)
        else:
            mat = build_feature_matrix(frame, seq_len=seq_len, feature_columns=feature_columns)
            context = np.tile(
                np.array(
                    [
                        [
                            float(contract.strike_offset),
                            1.0 if contract.option_type == "call" else -1.0,
                            float(contract.moneyness),
                        ]
                    ],
                    dtype=np.float32,
                ),
                (seq_len, 1),
            )
        matrices.append(np.concatenate([mat, context], axis=1))

    if not matrices:
        raise ValueError("No contract matrices were built")
    return np.concatenate(matrices, axis=1)


def compute_regime_label(
    frame: pd.DataFrame,
    split_minute: int = 60,
    baseline_window: int = 30,
    lookahead_window: int = 30,
    threshold: float = 0.25,
) -> tuple[int, Dict[str, float]]:
    """Label equals 1 when future volatility jumps vs the recent baseline."""

    if len(frame) < split_minute + lookahead_window:
        raise ValueError("Insufficient length to compute future volatility window")

    returns = frame["close"].pct_change().fillna(0.0)
    baseline = returns.iloc[max(0, split_minute - baseline_window) : split_minute].std()
    future = returns.iloc[split_minute : split_minute + lookahead_window].std()

    baseline = float(baseline or 1e-6)
    future = float(future or 0.0)
    ratio = future / baseline
    label = int(ratio >= (1 + threshold))
    diagnostics = {
        "baseline_vol": baseline,
        "future_vol": future,
        "vol_ratio": ratio,
    }
    return label, diagnostics


def build_regime_sample(
    ticker: str,
    trading_date: str,
    frame: pd.DataFrame,
    seq_len: int = 60,
    **label_kwargs,
) -> RegimeSample:
    """Construct a `RegimeSample` from raw minute bars."""

    features = build_feature_matrix(frame, seq_len=seq_len)
    label, diagnostics = compute_regime_label(frame, **label_kwargs)
    return RegimeSample(
        ticker=ticker,
        trading_date=trading_date,
        features=features,
        label=label,
        diagnostics=diagnostics,
    )


def build_option_regime_sample(
    underlying: str,
    trading_date: str,
    frames: Sequence[Optional[pd.DataFrame]],
    contracts: Sequence[Optional[OptionContract]],
    seq_len: int = 60,
    **label_kwargs,
) -> RegimeSample:
    """Construct a regime sample from multiple option contracts."""

    features = build_option_feature_matrix(frames, contracts, seq_len=seq_len)
    label_frame = _select_label_frame(frames, contracts)
    label, diagnostics = compute_regime_label(label_frame, split_minute=seq_len, **label_kwargs)
    diagnostics.update(
        {
            "num_contracts": float(len(contracts)),
            "label_contract": _label_contract_symbol(contracts),
        }
    )
    return RegimeSample(
        ticker=underlying,
        trading_date=trading_date,
        features=features,
        label=label,
        diagnostics=diagnostics,
        contract_symbols=[contract.symbol for contract in contracts],
    )


def _zscore(series: pd.Series, window: int = 15) -> pd.Series:
    rolling = series.rolling(window=window, min_periods=3)
    mean = rolling.mean()
    std = rolling.std().replace(0, np.nan)
    return (series - mean) / std


def _select_label_frame(
    frames: Sequence[Optional[pd.DataFrame]],
    contracts: Sequence[Optional[OptionContract]],
) -> pd.DataFrame:
    """Pick the frame used to compute labels (ATM call preferred)."""

    for prefer in (
        lambda c: c.option_type == "call" and c.strike_offset == 0,
        lambda c: c.option_type == "call",
    ):
        for frame, contract in zip(frames, contracts):
            if contract is not None and frame is not None and prefer(contract):
                return frame
    for frame in frames:
        if frame is not None:
            return frame
    raise ValueError("No label frame available")


def _label_contract_symbol(contracts: Sequence[Optional[OptionContract]]) -> str:
    for contract in contracts:
        if contract and contract.option_type == "call" and contract.strike_offset == 0:
            return contract.symbol
    for contract in contracts:
        if contract:
            return contract.symbol
    return ""
