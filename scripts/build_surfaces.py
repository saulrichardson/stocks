#!/usr/bin/env python3
"""Build option surface tensors and cache them locally."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from typing import List

from stocks.data.surfaces import SURFACE_CACHE_ROOT, SurfaceSpec, build_surface_for_day


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", required=True, help="Inclusive start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", required=True, help="Inclusive end date (YYYY-MM-DD)")
    parser.add_argument("ticker", nargs="*", default=["AAPL"], help="Underlying tickers")
    parser.add_argument("--strike-window", type=int, default=1, help="ATM ± strike offsets")
    parser.add_argument(
        "--expiries",
        type=int,
        nargs="+",
        default=[1, 3],
        help="Days-to-expiry buckets (calendar days)",
    )
    parser.add_argument(
        "--option-types",
        nargs="+",
        default=["call", "put"],
        choices=["call", "put"],
        help="Option types to include",
    )
    return parser.parse_args()


def trading_days(start: date, end: date) -> List[date]:
    days = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def main() -> None:
    args = parse_args()
    start = datetime.fromisoformat(args.start_date).date()
    end = datetime.fromisoformat(args.end_date).date()

    spec = SurfaceSpec(
        strike_offsets=list(range(-args.strike_window, args.strike_window + 1)),
        expiry_days=args.expiries,
        option_types=args.option_types,
    )

    total = 0
    saved = 0
    for day in trading_days(start, end):
        for ticker in args.ticker:
            total += 1
            try:
                tensor = build_surface_for_day(ticker, day, spec)
            except Exception as exc:  # pragma: no cover - network failures
                print(f"[WARN] failed building surface {ticker} {day}: {exc}")
                continue
            if tensor is None:
                print(f"[WARN] no surface for {ticker} on {day}")
                continue
            path = tensor.save(SURFACE_CACHE_ROOT)
            saved += 1
            print(f"Saved {path}")
    print(f"Completed surfaces: {saved}/{total}")


if __name__ == "__main__":
    main()
