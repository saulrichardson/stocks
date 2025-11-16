#!/usr/bin/env python3
"""CLI entry point for intraday regime detection training."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from typing import List

from stocks.pipelines.regime_detection import TrainingConfig, train_one_day_predict_next


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticker", nargs="*", default=["AAPL", "MSFT", "SPY"], help="Tickers to include")
    parser.add_argument("--train-date", type=str, required=False, help="ISO date for training (default: yesterday)")
    parser.add_argument("--eval-date", type=str, required=False, help="ISO date for evaluation (default: today)")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--device", type=str, default="cpu", help="Computation device (cpu/cuda)")
    parser.add_argument("--strike-window", type=int, default=1, help="Number of strikes above/below ATM to include per type")
    parser.add_argument("--no-calls", action="store_true", help="Exclude call contracts")
    parser.add_argument("--no-puts", action="store_true", help="Exclude put contracts")
    parser.add_argument("--max-expiration-days", type=int, default=14, help="Max days ahead for expiration filter")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.no_calls and args.no_puts:
        raise SystemExit("Cannot disable both calls and puts.")
    today = datetime.now().date()
    default_train = today - timedelta(days=1)
    default_eval = today

    train_date = (
        datetime.fromisoformat(args.train_date).date()
        if args.train_date
        else default_train
    )
    eval_date = (
        datetime.fromisoformat(args.eval_date).date()
        if args.eval_date
        else default_eval
    )

    config = TrainingConfig(
        tickers=args.ticker,
        train_date=train_date,
        eval_date=eval_date,
        epochs=args.epochs,
        device=args.device,
        strike_window=args.strike_window,
        include_calls=not args.no_calls,
        include_puts=not args.no_puts,
        max_expiration_days=args.max_expiration_days,
    )

    metrics = train_one_day_predict_next(config)
    print("Evaluation metrics:", metrics)


if __name__ == "__main__":
    main()
