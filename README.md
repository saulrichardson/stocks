# Stocks Workspace

Lightweight Poetry project for experimenting with Massive (formerly Polygon.io) market data and building research models.

## Environment & deps

1. Copy `.env.example` to `.env` and paste your API token under `MASSIVE_API_KEY` (the legacy `POLYGON_API_KEY` is still read as a fallback).
2. Install Poetry if it is not already available: `pipx install poetry` or follow https://python-poetry.org/docs/.
3. Install the dependencies (Python 3.11, `python-dotenv`, and the official Massive/Polygon SDK):

   ```bash
   poetry install
   ```

## Massive SDK quickstart

```python
from stocks.clients import MassiveClient

client = MassiveClient(trace=True, verbose=True)  # trace/verbose help during development
```

- The wrapper preloads `MASSIVE_API_KEY` from your `.env` and relies on the SDK's default base URL (Massive is shifting to `api.massive.com`, while `api.polygon.io` still works during the rebrand).
- The underlying `RESTClient` auto-paginates list_* calls. If you only need one page, pass `pagination=False` when instantiating `MassiveClient`.
- Server-side filters accept comparison operators (e.g., `timestamp.gte`, `expiration_date.lte`) inside the `params` dict arguments.

### Common recipes

```python
from stocks.clients import MassiveClient

client = MassiveClient()

# Aggregates (split-adjusted OHLCV bars)
aggs = [
    a for a in client.list_aggs(
        ticker="AAPL",
        multiplier=1,
        timespan="minute",
        from_="2025-10-27",
        to="2025-10-31",
        limit=50_000,
    )
]

# Tick-level points
last_trade = client.get_last_trade(ticker="AAPL")
last_quote = client.get_last_quote(ticker="AAPL")
trades = [t for t in client.list_trades(ticker="AAPL", timestamp="2025-10-31", limit=1_000)]
quotes = [q for q in client.list_quotes(ticker="AAPL", timestamp="2025-10-31", limit=1_000)]

# Options snapshot chain with strike/expiration filters
chain = client.list_options_chain(
    "AAPL",
    params={
        "expiration_date.gte": "2025-11-21",
        "strike_price.gte": 190,
        "strike_price.lte": 210,
    },
)

# News
stories = client.list_ticker_news(ticker="AAPL", limit=50)
```

### Streaming

```python
from typing import List
from stocks.clients import websocket_factory

ws = websocket_factory(subscriptions=["T.AAPL", "Q.AAPL"])

def handle(messages: List[object]) -> None:
    for msg in messages:
        print(msg)

ws.run(handle_msg=handle)
```

If your installed SDK version does not yet include the WebSocket client, the helper raises a descriptive runtime error.

### Minimal pandas helpers

```python
import pandas as pd
from stocks.clients import MassiveClient

client = MassiveClient()

def aggs_df(**kwargs):
    return pd.DataFrame([a.model_dump() for a in client.list_aggs(**kwargs)])

df = aggs_df(ticker="AAPL", multiplier=1, timespan="minute", from_="2025-10-27", to="2025-10-31")
```

## Development

- Place app code under `src/stocks`.
- Add experiments or notebooks under a `notebooks/` directory (not created yet) and keep large data out of the repo.
- Run tests with `poetry run pytest`.

## Intraday regime detection (options-only, short horizon)

The regime detector now works entirely off option contracts. For each underlying and day, it:

1. Pulls historical option contract metadata (`list_options_contracts`) as of that day.
2. Uses the underlying’s first few stock prints **only** to estimate the ATM strike, then selects a strike band (ATM ± *n* strikes) for both calls and puts.
3. Downloads 1-minute aggregates for each contract in the band, engineers short-horizon features, and labels a regime shift based on the ATM call’s future realized volatility.

Train on day D and validate on day D+1:

```bash
poetry run python scripts/train_regime.py \
  --train-date 2024-11-21 \
  --eval-date 2024-11-22 \
  --strike-window 1 \
  AAPL MSFT SPY
```

Key pieces:

- `stocks.data.options_chain` selects calls/puts around ATM for the requested expiration window.
- `stocks.data.intraday` caches both the underlying reference bars (for strike selection) and the option minute bars.
- `stocks.features.regime` assembles multi-contract feature matrices (with strike/moneyness context) and labels regime shifts from option volatility.
- `stocks.pipelines.regime_detection` stitches everything together for “train on day D, predict on D+1,” and exposes both single-day training and rolling backtests.

### Prefetching & caching

All minute downloads for option contracts are cached under `data_cache/intraday/...` (set `STOCKS_CACHE_DIR=/path/to/cache` to relocate). Prefetch a date range like so:

```bash
poetry run python scripts/prefetch_options.py \
  --start-date 2024-10-28 \
  --end-date 2024-11-29 \
  --strike-window 1 \
  AAPL MSFT SPY
```

The script resolves ATM ± strike bands for each underlying/day, downloads the corresponding option minute bars, and stores them locally so training/backtests no longer hit the API. (The older `prefetch_intraday.py` still exists if you need to cache specific tickers manually.)

### Rolling four-week backtest

```bash
poetry run python scripts/rolling_regime_backtest.py \
  --start-date 2024-11-01 \
  --end-date 2024-11-29 \
  --strike-window 1 \
  AAPL MSFT SPY
```

Flags such as `--no-calls`, `--no-puts`, and `--max-expiration-days` let you tailor the strike band. The script prints aggregate accuracy/precision/recall plus the per-day breakdown, so you can gauge how the option-only model behaves over multi-week spans.
