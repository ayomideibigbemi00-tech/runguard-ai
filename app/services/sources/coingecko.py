"""CoinGecko DataSource adapter wrapping legacy crypto market data services."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from app.services.data import fetch_current_prices, load_candles, normalize_coin_id
from app.services.sources.base import LiveAnchor, TimeSeriesFrame
from config import COINS

OHLCV_COVARIATES = ('open', 'high', 'low', 'volume')


def candles_to_frame(
    candles: pd.DataFrame,
    *,
    coin_id: str = 'custom',
    interval: str = 'hourly',
    is_synthetic: bool = False,
    source_name: str | None = None,
) -> TimeSeriesFrame:
    """Wrap an OHLCV candle DataFrame in a normalized TimeSeriesFrame."""
    required = {'open', 'high', 'low', 'close', 'volume'}
    if not required.issubset(candles.columns):
        raise ValueError(f"Historical candles are missing columns: {sorted(required - set(candles.columns))}")

    df = candles.copy()
    if 'timestamp' not in df.columns:
        freq = '1h' if interval == 'hourly' else '1D'
        df['timestamp'] = pd.date_range(end=pd.Timestamp.now(tz='UTC').floor('h'), periods=len(df), freq=freq)

    freq = '1h' if interval == 'hourly' else '1D'
    return TimeSeriesFrame.from_dataframe(
        df,
        series_id=f'{coin_id}_{interval}',
        source_name=source_name or ('synthetic test data' if is_synthetic else 'CoinGecko historical candles'),
        timestamp_col='timestamp',
        target_col='close',
        covariate_cols=OHLCV_COVARIATES,
        frequency=freq,
        target_mode='pct_return',
        value_bounds=(0.0, None),
        gap_policy='ignore',
        is_synthetic=is_synthetic,
        metadata={'coin_id': coin_id, 'interval': interval},
    )


class CoinGeckoDataSource:
    """Legacy CoinGecko adapter implementing the pluggable DataSource protocol."""

    name = 'coingecko'

    def __init__(
        self,
        *,
        candle_loader: Callable[..., tuple[pd.DataFrame, bool]] | None = None,
        live_price_fetcher: Callable[[], dict[str, dict[str, Any]]] | None = None,
    ) -> None:
        self._candle_loader = candle_loader or load_candles
        self._live_price_fetcher = live_price_fetcher or fetch_current_prices

    def load_series(
        self,
        series_key: str,
        *,
        interval: str = 'hourly',
        force_refresh: bool = False,
        allow_fallback: bool = False,
        **_: Any,
    ) -> TimeSeriesFrame:
        coin_id = normalize_coin_id(series_key)
        df, is_synthetic = self._candle_loader(
            coin_id,
            interval,
            force_refresh=force_refresh,
            allow_fallback=allow_fallback,
        )
        if df is None or df.empty:
            raise ValueError('No real historical data is available for this coin and interval.')
        return candles_to_frame(df, coin_id=coin_id, interval=interval, is_synthetic=bool(is_synthetic))

    def get_live_anchor(self, series_key: str, **_: Any) -> LiveAnchor | None:
        coin_id = normalize_coin_id(series_key)
        live_prices = self._live_price_fetcher()
        if coin_id not in live_prices:
            raise ValueError(
                'Live price unavailable for this coin. CoinGecko may be rate-limiting requests; try again shortly.'
            )
        entry = live_prices[coin_id]
        current_price = float(entry['price'])
        if not np.isfinite(current_price) or current_price <= 0:
            raise ValueError('CoinGecko returned an invalid live price.')
        return LiveAnchor(
            value=current_price,
            observed_at_utc=str(entry.get('observed_at_utc', '')),
            source='CoinGecko live price',
        )

    def list_series(self) -> list[dict[str, Any]]:
        return [
            {
                'series_key': coin['id'],
                'symbol': coin['symbol'],
                'name': coin['name'],
                'source': self.name,
            }
            for coin in COINS
        ]
