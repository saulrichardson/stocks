"""Build option surface tensors from flat-file minute aggregates."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from stocks.clients import MassiveClient
from stocks.data.intraday import fetch_intraday_minutes
from stocks.data.options_chain import OptionContract


@dataclass(frozen=True)
class SurfaceSpec:
    strike_offsets: Sequence[int]
    expiry_days: Sequence[int]
    option_types: Sequence[str] = ("call", "put")
    features: Sequence[str] = ("close", "vwap", "volume", "transactions")


@dataclass
class SurfaceTensor:
    underlying: str
    trading_date: date
    data: np.ndarray  # shape (T, O, E, S, F)
    timestamps: np.ndarray  # shape (T,)
    metadata: Dict[str, object]

    def save(self, root: Path) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        path = root / self.underlying / f"{self.trading_date.isoformat()}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            data=self.data,
            timestamps=self.timestamps.astype("datetime64[ns]"),
            metadata=np.array([self.metadata], dtype=object),
        )
        return path

    @staticmethod
    def load(path: Path) -> "SurfaceTensor":
        with np.load(path, allow_pickle=True) as npz:
            data = npz["data"]
            timestamps = npz["timestamps"].astype("datetime64[ns]")
            metadata = dict(npz["metadata"][0])
        parts = path.stem.split("-")
        trading_date = date.fromisoformat(path.stem)
        underlying = path.parent.name
        return SurfaceTensor(
            underlying=underlying,
            trading_date=trading_date,
            data=data,
            timestamps=timestamps,
            metadata=metadata,
        )


def build_surface_for_day(
    underlying: str,
    trading_date: date,
    spec: SurfaceSpec,
    client: Optional[MassiveClient] = None,
) -> Optional[SurfaceTensor]:
    client = client or MassiveClient()

    ordered_contracts, frames = _collect_contract_frames(
        underlying,
        trading_date,
        spec,
        client,
    )

    if not any(frame is not None for frame in frames):
        return None

    timestamps = frames[0].index.to_numpy() if frames[0] is not None else _default_index(trading_date)

    T = len(timestamps)
    O = len(spec.option_types)
    E = len(spec.expiry_days)
    S = len(spec.strike_offsets)
    F = len(spec.features)
    tensor = np.zeros((T, O, E, S, F), dtype=np.float32)

    metadata: Dict[str, object] = {
        "option_types": list(spec.option_types),
        "expiry_days": list(spec.expiry_days),
        "strike_offsets": list(spec.strike_offsets),
        "features": list(spec.features),
        "contracts": {},
    }

    idx = 0
    for o_idx, option_type in enumerate(spec.option_types):
        for e_idx, expiry in enumerate(spec.expiry_days):
            for s_idx, strike_offset in enumerate(spec.strike_offsets):
                contract = ordered_contracts[idx]
                frame = frames[idx]
                metadata["contracts"][f"{option_type}:{expiry}:{strike_offset}"] = (
                    contract.symbol if contract else None
                )
                if frame is not None:
                    for feat in spec.features:
                        if feat not in frame.columns:
                            frame[feat] = 0.0
                    tensor[:, o_idx, e_idx, s_idx, :] = frame[list(spec.features)].to_numpy(dtype=np.float32)
                idx += 1

    return SurfaceTensor(
        underlying=underlying,
        trading_date=trading_date,
        data=tensor,
        timestamps=timestamps,
        metadata=metadata,
    )


def _collect_contract_frames(
    underlying: str,
    trading_date: date,
    spec: SurfaceSpec,
    client: MassiveClient,
) -> Tuple[List[Optional[OptionContract]], List[Optional[pd.DataFrame]]]:
    groups = _load_contract_groups(underlying, trading_date, spec, client)

    ordered_contracts: List[Optional[OptionContract]] = []
    frames: List[Optional[pd.DataFrame]] = []

    for option_type in spec.option_types:
        for expiry_target in spec.expiry_days:
            for strike_offset in spec.strike_offsets:
                contract = groups.get((option_type, expiry_target, strike_offset))
                ordered_contracts.append(contract)
                if contract is None:
                    frames.append(None)
                    continue
                try:
                    intraday = fetch_intraday_minutes(
                        contract.symbol,
                        trading_date,
                        client=client,
                        rate_limit_seconds=0.0,
                        min_minutes_ratio=0.0,
                    )
                    frame = intraday.frame.set_index("timestamp")
                    frames.append(frame)
                except Exception:
                    frames.append(None)

    return ordered_contracts, frames


def _load_contract_groups(
    underlying: str,
    trading_date: date,
    spec: SurfaceSpec,
    client: MassiveClient,
) -> Dict[Tuple[str, int, int], Optional[OptionContract]]:
    max_expiry = max(spec.expiry_days) + 14
    end_date = (pd.Timestamp(trading_date) + pd.Timedelta(days=max_expiry)).date()
    raw_contracts = client.list_options_contracts(
        underlying_ticker=underlying,
        as_of=trading_date.isoformat(),
        expiration_date_gte=trading_date.isoformat(),
        expiration_date_lte=end_date.isoformat(),
        limit=1000,
    )
    raw_contracts = list(raw_contracts)
    if not raw_contracts:
        return {}

    reference_price = _infer_reference_price(raw_contracts)

    by_type_expiry: Dict[Tuple[str, str], List] = {}
    for contract in raw_contracts:
        if contract.contract_type not in spec.option_types:
            continue
        key = (contract.contract_type, contract.expiration_date)
        by_type_expiry.setdefault(key, []).append(contract)

    typed = {}
    for (option_type, expiration_date), contracts in by_type_expiry.items():
        contracts.sort(key=lambda c: c.strike_price)
        atm_idx = min(range(len(contracts)), key=lambda idx: abs(contracts[idx].strike_price - reference_price))
        for idx, contract in enumerate(contracts):
            strike_offset = idx - atm_idx
            moneyness = (contract.strike_price - reference_price) / reference_price
            typed.setdefault(option_type, []).append(
                OptionContract(
                    symbol=contract.ticker,
                    option_type=option_type,
                    strike_price=float(contract.strike_price),
                    expiration_date=contract.expiration_date,
                    strike_offset=strike_offset,
                    moneyness=float(moneyness),
                )
            )

    groups: Dict[Tuple[str, int, int], Optional[OptionContract]] = {}
    for option_type in spec.option_types:
        type_contracts = [c for c in typed.get(option_type, [])]
        by_offset: Dict[int, List[OptionContract]] = {}
        for contract in type_contracts:
            by_offset.setdefault(contract.strike_offset, []).append(contract)
        for expiry_target in spec.expiry_days:
            for strike_offset in spec.strike_offsets:
                contract = _closest_contract(by_offset.get(strike_offset, []), expiry_target, trading_date)
                groups[(option_type, expiry_target, strike_offset)] = contract
    return groups


def _closest_contract(contracts: List[OptionContract], target_days: int, trading_date: date) -> Optional[OptionContract]:
    if not contracts:
        return None
    return min(
        contracts,
        key=lambda c: (
            abs(_days_to_expiry(c.expiration_date, trading_date) - target_days),
            _days_to_expiry(c.expiration_date, trading_date),
        ),
    )


def _days_to_expiry(expiration_date: str, trading_date: date) -> int:
    expiry = datetime.fromisoformat(expiration_date).date()
    return (expiry - trading_date).days


def _default_index(trading_date: date) -> np.ndarray:
    day = pd.Timestamp(trading_date)
    start = (day + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York")
    end = (day + pd.Timedelta(hours=16)).tz_localize("America/New_York")
    return pd.date_range(start=start, end=end, freq="1min").to_numpy()


def _infer_reference_price(contracts) -> float:
    for contract in contracts:
        price = getattr(contract, "underlying_price", None)
        if price:
            return float(price)
    strikes = [float(contract.strike_price) for contract in contracts]
    return sum(strikes) / len(strikes) if strikes else 1.0
SURFACE_CACHE_ROOT = Path(os.getenv("STOCKS_SURFACE_DIR", "data_cache/surfaces"))
