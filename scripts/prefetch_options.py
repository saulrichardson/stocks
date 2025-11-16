#!/usr/bin/env python3
"""Prefetch option contract minute bars for a date range."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from typing import Iterable

from stocks.clients import MassiveClient
from stocks.data.intraday import fetch_intraday_minutes
from stocks.data.options_chain import select_option_contracts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", required=True, help="Inclusive start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", required=True, help="Inclusive end date (YYYY-MM-DD)")
    parser.add_argument(
        "ticker",
        nargs="*",
        default=["AAPL"],
        help="Underlying tickers to fetch",
    )
    parser.add_argument("--strike-window", type=int, default=1, help="Strike offsets above/below ATM per option type")
    parser.add_argument("--max-expiration-days", type=int, default=14, help="Maximum days ahead for expiration filter")
    parser.add_argument("--no-calls", action="store_true", help="Exclude call contracts")
    parser.add_argument("--no-puts", action="store_true", help="Exclude put contracts")
    parser.add_argument("--rate-limit", type=float, default=0.0, help="Sleep seconds between option downloads")
    parser.add_argument(
        "--min-minutes-ratio",
        type=float,
        default=0.02,
        help="Minimum fraction of expected minutes required to keep a contract",
    )
    return parser.parse_args()


def trading_days(start, end):
    current = start
    while current <= end:
        if current.weekday() < 5:
            yield current
        current += timedelta(days=1)


def main() -> None:
    args = parse_args()
    if args.no_calls and args.no_puts:
        raise SystemExit("Cannot disable both calls and puts.")

    start_date = datetime.fromisoformat(args.start_date).date()
    end_date = datetime.fromisoformat(args.end_date).date()

    client = MassiveClient()
    total_downloads = 0
    for day in trading_days(start_date, end_date):
        for underlying in args.ticker:
            try:
                contracts = select_option_contracts(
                    underlying,
                    day,
                    strike_window=args.strike_window,
                    include_calls=not args.no_calls,
                    include_puts=not args.no_puts,
                    max_expiration_days=args.max_expiration_days,
                    client=client,
                )
            except Exception as exc:
                print(f"[WARN] Skipping {underlying} {day}: contract selection failed: {exc}")
                continue

            for contract in contracts:
                try:
                    fetch_intraday_minutes(
                        ticker=contract.symbol,
                        trading_date=day,
                        client=client,
                        rate_limit_seconds=args.rate_limit,
                        min_minutes_ratio=args.min_minutes_ratio,
                    )
                    total_downloads += 1
                except Exception as exc:
                    print(
                        f"[WARN] Failed to fetch {contract.symbol} on {day}: {exc}"
                    )
    print(
        f"Finished prefetch: {total_downloads} option contract-days cached for {args.ticker}"
    )


if __name__ == "__main__":
    main()
