"""Helpers for selecting option contracts (ATM ± strike band) per underlying/day."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import List, Literal, Optional

from stocks.clients import MassiveClient

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class OptionContract:
    symbol: str
    option_type: OptionType
    strike_price: float
    expiration_date: str
    strike_offset: int  # relative to ATM index within this option type
    moneyness: float


def select_option_contracts(
    underlying: str,
    trading_date: date,
    *,
    strike_window: int = 1,
    include_calls: bool = True,
    include_puts: bool = True,
    max_expiration_days: int = 14,
    client: Optional[MassiveClient] = None,
) -> List[OptionContract]:
    """Return a band of option contracts around ATM for the given day."""

    if not include_calls and not include_puts:
        raise ValueError("At least one of include_calls/include_puts must be True.")

    client = client or MassiveClient()
    params = {
        "underlying_ticker": underlying,
        "expiration_date_gte": trading_date.isoformat(),
        "expiration_date_lte": (trading_date + timedelta(days=max_expiration_days)).isoformat(),
        "as_of": trading_date.isoformat(),
        "limit": 1000,
    }
    contracts_meta = client.list_options_contracts(**params)
    if not contracts_meta:
        raise RuntimeError(f"No option contracts found for {underlying} on {trading_date}")
    reference_price = _infer_reference_price(contracts_meta)
    contracts: List[OptionContract] = []
    if include_calls:
        contracts.extend(
            _select_for_type(contracts_meta, "call", reference_price, strike_window)
        )
    if include_puts:
        contracts.extend(
            _select_for_type(contracts_meta, "put", reference_price, strike_window)
        )
    if not contracts:
        raise RuntimeError(
            f"No contracts matched the selection rules for {underlying} on {trading_date}"
        )
    contracts.sort(key=lambda c: (c.option_type, c.strike_offset))
    return contracts


def _infer_reference_price(contracts_meta) -> float:
    for contract in contracts_meta:
        price = getattr(contract, "underlying_price", None)
        if price is not None:
            return float(price)
    strikes = [contract.strike_price for contract in contracts_meta]
    if not strikes:
        raise RuntimeError("Unable to derive reference price from contracts metadata.")
    return float(sum(strikes) / len(strikes))


def _select_for_type(
    contracts_meta,
    option_type: OptionType,
    reference_price: float,
    strike_window: int,
) -> List[OptionContract]:
    typed = [
        contract for contract in contracts_meta if contract.contract_type == option_type
    ]
    if not typed:
        return []
    expirations = sorted({contract.expiration_date for contract in typed})
    for expiration in expirations:
        same_exp = [contract for contract in typed if contract.expiration_date == expiration]
        same_exp.sort(key=lambda contract: contract.strike_price)
        if not same_exp:
            continue
        atm_index = min(
            range(len(same_exp)),
            key=lambda idx: abs(same_exp[idx].strike_price - reference_price),
        )
        selected: List[OptionContract] = []
        for offset in range(-strike_window, strike_window + 1):
            idx = atm_index + offset
            if idx < 0 or idx >= len(same_exp):
                continue
            contract = same_exp[idx]
            moneyness = (contract.strike_price - reference_price) / reference_price
            selected.append(
                OptionContract(
                    symbol=contract.ticker,
                    option_type=option_type,
                    strike_price=float(contract.strike_price),
                    expiration_date=contract.expiration_date,
                    strike_offset=offset,
                    moneyness=float(moneyness),
                )
            )
        if selected:
            return selected
    return []
