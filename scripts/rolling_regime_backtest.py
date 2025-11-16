#!/usr/bin/env python3
"""Rolling backtest: train on day D, evaluate on day D+1 over a date span."""

from __future__ import annotations

import argparse
from datetime import datetime

from stocks.pipelines.regime_detection import rolling_day_backtest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", required=True, help="Inclusive start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", required=True, help="Inclusive end date (YYYY-MM-DD)")
    parser.add_argument("ticker", nargs="*", default=["AAPL", "MSFT", "SPY"], help="Tickers to include")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs per daily fit")
    parser.add_argument("--device", type=str, default="cpu", help="Computation device (cpu/cuda)")
    parser.add_argument("--seq-len", type=int, default=60, help="Number of minutes before prediction horizon")
    parser.add_argument("--threshold", type=float, default=0.25, help="Volatility jump ratio threshold")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--strike-window", type=int, default=1, help="Number of strikes above/below ATM per type")
    parser.add_argument("--no-calls", action="store_true", help="Exclude call contracts")
    parser.add_argument("--no-puts", action="store_true", help="Exclude put contracts")
    parser.add_argument("--max-expiration-days", type=int, default=14, help="Max days ahead for expiration filter")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.no_calls and args.no_puts:
        raise SystemExit("Cannot disable both calls and puts.")
    start_date = datetime.fromisoformat(args.start_date).date()
    end_date = datetime.fromisoformat(args.end_date).date()

    report = rolling_day_backtest(
        tickers=args.ticker,
        start_date=start_date,
        end_date=end_date,
        seq_len=args.seq_len,
        threshold=args.threshold,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        strike_window=args.strike_window,
        include_calls=not args.no_calls,
        include_puts=not args.no_puts,
        max_expiration_days=args.max_expiration_days,
    )

    print("Summary metrics:", report["summary"])
    print("Daily breakdown:")
    for day in report["daily"]:
        print(day)


if __name__ == "__main__":
    main()
