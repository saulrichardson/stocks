"""End-to-end pipeline for short-horizon regime shift detection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, Iterable, List, Sequence

import pandas as pd
import torch
from torch import nn

from stocks.clients import MassiveClient
from stocks.data.intraday import fetch_intraday_minutes
from stocks.data.options_chain import OptionContract, select_option_contracts
from stocks.datasets.regime import RegimeDataset
from stocks.features.regime import RegimeSample, build_option_regime_sample
from stocks.models.regime_transformer import RegimeTransformer


@dataclass
class TrainingConfig:
    tickers: Sequence[str]
    train_date: date
    eval_date: date
    seq_len: int = 60
    baseline_window: int = 30
    lookahead_window: int = 30
    threshold: float = 0.25
    epochs: int = 30
    batch_size: int = 8
    lr: float = 1e-3
    device: str = "cpu"
    strike_window: int = 1
    include_calls: bool = True
    include_puts: bool = True
    max_expiration_days: int = 14


def build_samples_for_day(
    tickers: Iterable[str],
    trading_date: date,
    seq_len: int = 60,
    baseline_window: int = 30,
    lookahead_window: int = 30,
    threshold: float = 0.25,
    strike_window: int = 1,
    include_calls: bool = True,
    include_puts: bool = True,
    max_expiration_days: int = 14,
) -> List[RegimeSample]:
    samples: List[RegimeSample] = []
    client = MassiveClient()
    for underlying in tickers:
        ordered_contracts, frames = _collect_option_frames(
            underlying,
            trading_date,
            client,
            strike_window,
            include_calls,
            include_puts,
            max_expiration_days,
        )

        if any(frame is not None for frame in frames):
            try:
                sample = build_option_regime_sample(
                    underlying=underlying,
                    trading_date=trading_date.isoformat(),
                    frames=frames,
                    contracts=ordered_contracts,
                    seq_len=seq_len,
                    baseline_window=baseline_window,
                    lookahead_window=lookahead_window,
                    threshold=threshold,
                )
            except ValueError:
                sample = None
            if sample is not None:
                samples.append(sample)
    return samples


def _collect_option_frames(
    underlying: str,
    trading_date: date,
    client: MassiveClient,
    strike_window: int,
    include_calls: bool,
    include_puts: bool,
    max_expiration_days: int,
) -> tuple[List[Optional[OptionContract]], List[Optional[pd.DataFrame]]]:
    try:
        contracts = select_option_contracts(
            underlying,
            trading_date,
            strike_window=strike_window,
            include_calls=include_calls,
            include_puts=include_puts,
            max_expiration_days=max_expiration_days,
            client=client,
        )
    except Exception as exc:
        raise RuntimeError(f"Contract selection failed for {underlying} on {trading_date}: {exc}") from exc

    contract_map = {(c.option_type, c.strike_offset): c for c in contracts}
    frames: List[Optional[pd.DataFrame]] = []
    ordered_contracts: List[Optional[OptionContract]] = []

    slot_specs: List[tuple[str, int]] = []
    if include_calls:
        slot_specs.extend(("call", offset) for offset in range(-strike_window, strike_window + 1))
    if include_puts:
        slot_specs.extend(("put", offset) for offset in range(-strike_window, strike_window + 1))

    for option_type, offset in slot_specs:
        contract = contract_map.get((option_type, offset))
        frame: Optional[pd.DataFrame] = None
        if contract:
            try:
                intraday = fetch_intraday_minutes(
                    contract.symbol,
                    trading_date,
                    client=client,
                    rate_limit_seconds=0.0,
                    min_minutes_ratio=0.02,
                )
                frame = intraday.frame
            except Exception as exc:
                message = str(exc)
                lower_msg = message.lower()
                if not (
                    lower_msg.startswith("only fetched")
                    or "no aggregate data" in lower_msg
                    or "flat file" in lower_msg
                ):
                    raise RuntimeError(
                        f"Failed to fetch option bars for {contract.symbol} on {trading_date}: {exc}"
                    ) from exc
        ordered_contracts.append(contract)
        frames.append(frame)

    return ordered_contracts, frames


def train_one_day_predict_next(config: TrainingConfig) -> Dict[str, float]:
    """Train on config.train_date and evaluate on config.eval_date."""

    train_samples = build_samples_for_day(
        config.tickers,
        config.train_date,
        seq_len=config.seq_len,
        baseline_window=config.baseline_window,
        lookahead_window=config.lookahead_window,
        threshold=config.threshold,
        strike_window=config.strike_window,
        include_calls=config.include_calls,
        include_puts=config.include_puts,
        max_expiration_days=config.max_expiration_days,
    )
    eval_samples = build_samples_for_day(
        config.tickers,
        config.eval_date,
        seq_len=config.seq_len,
        baseline_window=config.baseline_window,
        lookahead_window=config.lookahead_window,
        threshold=config.threshold,
        strike_window=config.strike_window,
        include_calls=config.include_calls,
        include_puts=config.include_puts,
        max_expiration_days=config.max_expiration_days,
    )

    train_dataset = RegimeDataset(train_samples)
    eval_dataset = RegimeDataset(eval_samples)
    feature_dim = train_dataset.feature_shape[1]

    model = RegimeTransformer(input_dim=feature_dim).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.BCEWithLogitsLoss()

    train_batch = train_dataset.to_tensors()
    train_features = train_batch.features.to(config.device)
    train_labels = train_batch.labels.to(config.device)

    for epoch in range(config.epochs):
        model.train()
        logits = model(train_features)
        loss = criterion(logits, train_labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch+1}/{config.epochs} - loss: {loss.item():.4f}")

    metrics = evaluate(model, eval_dataset, device=config.device)
    return metrics


def evaluate(model: RegimeTransformer, dataset: RegimeDataset, device: str = "cpu") -> Dict[str, float]:
    model.eval()
    batch = dataset.to_tensors()
    features = batch.features.to(device)
    labels = batch.labels.to(device)
    with torch.no_grad():
        logits = model(features)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()

    accuracy = (preds == labels).float().mean().item()
    true_positives = ((preds == 1) & (labels == 1)).sum().item()
    predicted_positives = (preds == 1).sum().item() or 1.0
    actual_positives = (labels == 1).sum().item() or 1.0

    precision = true_positives / predicted_positives
    recall = true_positives / actual_positives

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "predicted_positives": float(predicted_positives),
        "actual_positives": float(actual_positives),
    }


def rolling_day_backtest(
    tickers: Sequence[str],
    start_date: date,
    end_date: date,
    *,
    seq_len: int = 60,
    baseline_window: int = 30,
    lookahead_window: int = 30,
    threshold: float = 0.25,
    epochs: int = 30,
    lr: float = 1e-3,
    device: str = "cpu",
    strike_window: int = 1,
    include_calls: bool = True,
    include_puts: bool = True,
    max_expiration_days: int = 14,
) -> Dict[str, object]:
    """Train on day D and evaluate on D+1 across the requested window."""

    days = _trading_days(start_date, end_date)
    if len(days) < 2:
        raise ValueError("Need at least two trading days to run a rolling backtest.")

    daily_results: List[Dict[str, object]] = []
    for idx in range(1, len(days)):
        train_date = days[idx - 1]
        eval_date = days[idx]
        config = TrainingConfig(
            tickers=tickers,
            train_date=train_date,
            eval_date=eval_date,
            seq_len=seq_len,
            baseline_window=baseline_window,
            lookahead_window=lookahead_window,
            threshold=threshold,
            epochs=epochs,
            lr=lr,
            device=device,
            strike_window=strike_window,
            include_calls=include_calls,
            include_puts=include_puts,
            max_expiration_days=max_expiration_days,
        )
        try:
            metrics = train_one_day_predict_next(config)
        except ValueError as exc:
            print(f"[WARN] Skipping {train_date}->{eval_date}: {exc}")
            continue
        daily_results.append(
            {
                "train_date": train_date.isoformat(),
                "eval_date": eval_date.isoformat(),
                **metrics,
            }
        )

    summary = _summarize_metrics(daily_results)
    return {"summary": summary, "daily": daily_results}


def _trading_days(start_date: date, end_date: date) -> List[date]:
    days: List[date] = []
    current = start_date
    while current <= end_date:
        if current.weekday() < 5:  # Monday-Friday
            days.append(current)
        current += timedelta(days=1)
    return days


def _summarize_metrics(daily_results: List[Dict[str, object]]) -> Dict[str, float]:
    metrics = ["accuracy", "precision", "recall"]
    summary: Dict[str, float] = {}
    if not daily_results:
        for metric in metrics:
            summary[metric] = 0.0
        summary["num_days"] = 0.0
        return summary
    for metric in metrics:
        values = [float(day.get(metric, 0.0)) for day in daily_results]
        summary[metric] = sum(values) / len(values)
    summary["num_days"] = float(len(daily_results))
    return summary
