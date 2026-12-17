# RunGuard AI evaluation notes

RunGuard compares a NumPy MLP against a simple recent-return baseline using real CoinGecko candles only. The endpoint and batch script use a chronological holdout design with horizon-sized purge gaps between train, validation, and test periods.

## Metrics

- **MAE**: mean absolute error of predicted returns, shown in percentage points.
- **RMSE**: square-root mean squared return error, shown in percentage points.
- **MAPE**: mean absolute percentage error of returns. This can be unstable when actual returns are close to zero, so do not interpret it alone.
- **Directional accuracy**: fraction of samples where the predicted return and realized return have the same sign.
- **Price MAE percentage**: percentage error after converting return forecasts into prices using each test sample's anchor price.

## Data separation

- The first 70% of supervised rows are the training region.
- The next region is used for early stopping and model-vs-baseline strategy selection.
- The final region is held out for final testing.
- Samples are removed at split boundaries by the forecast horizon so training labels do not extend into later windows.
- Each supervised sample uses a 30-candle window with 12 features per candle. Feature and target scaling parameters are fitted only on the training region.
- The final test window does not choose which strategy the app deploys.

## Run the evaluation

```bash
python scripts/run_full_backtest.py --coins bitcoin ethereum --intervals hourly daily
```

The API accepts a request such as:

```json
{"coin_id":"bitcoin","interval":"hourly","horizon":1}
```

The response includes the selected strategy, MLP metrics, baseline metrics, and a short interpretation. The batch script writes CSV results and a JSON manifest. A run with missing real data or unresolved ingestion jobs is incomplete, not a successful audit.

## Limitations

This is a chronological holdout evaluation, not a rolling-refit trading simulation. CoinGecko's returned price/volume series are resampled into OHLC-like candles, so open/high/low/close may be very similar. That limits the information in several candle features. The app does not promise profitable trades, and performance can change sharply across coins, market regimes, horizons, and data availability.
