"""Convenience helpers around the Massive (Polygon) Python SDK."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

try:  # Prefer the rebranded package when available.
    from massive import RESTClient, WebSocketClient
except ImportError:  # Fallback to the current Polygon package name.
    from polygon import RESTClient  # type: ignore

    try:
        from polygon import WebSocketClient  # type: ignore
    except Exception:  # pragma: no cover - optional dependency.
        WebSocketClient = None  # type: ignore

from stocks.config import settings


class MassiveClient:
    """Thin wrapper that preconfigures the official SDK with our settings."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        **rest_kwargs: Any,
    ) -> None:
        self.api_key = api_key or settings.api_key
        self._client = RESTClient(api_key=self.api_key, **rest_kwargs)

    @property
    def raw(self) -> RESTClient:
        """Expose the underlying SDK client for advanced use."""

        return self._client

    # --- Stocks data families -------------------------------------------------
    def list_aggs(self, **kwargs: Any) -> List[Any]:
        """Fetch aggregate bars (auto-paginated by the SDK)."""

        return list(self._client.list_aggs(**kwargs))

    def get_last_trade(self, **kwargs: Any) -> Any:
        return self._client.get_last_trade(**kwargs)

    def get_last_quote(self, **kwargs: Any) -> Any:
        return self._client.get_last_quote(**kwargs)

    def list_trades(self, **kwargs: Any) -> List[Any]:
        return list(self._client.list_trades(**kwargs))

    def list_quotes(self, **kwargs: Any) -> List[Any]:
        return list(self._client.list_quotes(**kwargs))

    # --- Options helpers ------------------------------------------------------
    def list_options_chain(
        self,
        underlying: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        """Return a filtered snapshot options chain."""

        return list(
            self._client.list_snapshot_options_chain(
                underlying, params=params or {}
            )
        )

    def list_options_contracts(self, **kwargs: Any) -> List[Any]:
        """List historical option contracts via the reference endpoint."""

        return list(self._client.list_options_contracts(**kwargs))

    # --- News -----------------------------------------------------------------
    def list_ticker_news(self, **kwargs: Any) -> List[Any]:
        return list(self._client.list_ticker_news(**kwargs))


def websocket_factory(
    subscriptions: Iterable[str],
    api_key: Optional[str] = None,
    **kwargs: Any,
) -> WebSocketClient:
    """Create a WebSocket client that subscribes to the provided channels."""

    if WebSocketClient is None:  # pragma: no cover - depends on installed package.
        raise RuntimeError(
            "WebSocketClient is not available in the installed SDK version."
        )
    return WebSocketClient(
        api_key=api_key or settings.api_key,
        subscriptions=list(subscriptions),
        **kwargs,
    )
