#!/usr/bin/env python3
"""Slowly download & cache intraday minute bars for reuse."""

from __future__ import annotations

import argparse
from datetime import datetime

from stocks.data.intraday import DEFAULT_CACHE_ROOT, prefetch_intraday_range


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", required=True, help="Inclusive start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", required=True, help="Inclusive end date (YYYY-MM-DD)")
    parser.add_argument("ticker", nargs="*", default=["AAPL"], help="Tickers to fetch")
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=0.5,
        help="Seconds to sleep between API pulls (helps avoid 429s)",
    )
    parser.add_argument(
        "--cache-root",
        type=str,
        default=str(DEFAULT_CACHE_ROOT),
        help="Directory for cached pickles",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_date = datetime.fromisoformat(args.start_date).date()
    end_date = datetime.fromisoformat(args.end_date).date()

    prefetch_intraday_range(
        tickers=args.ticker,
        start_date=start_date,
        end_date=end_date,
        rate_limit_seconds=args.rate_limit,
        cache_root=args.cache_root,
    )

    print(
        "Finished caching data for",
        args.ticker,
        f"from {args.start_date} to {args.end_date} under {args.cache_root}",
    )


if __name__ == "__main__":
    main()
