# Microsoft Stock Forecast Benchmark

**Portfolio case study by Khalid**

Can a trained model beat yesterday's closing-price rule? This case study revisits a DS4510 team study that estimated Microsoft's next trading session adjusted close using daily prices and volume.

![Held-out mean absolute errors for the three MSFT forecasts, lower is better](results/test_mae.svg)

## Held-out results

| Model | MAE (USD) | RMSE (USD) |
| --- | ---: | ---: |
| Previous close (baseline) | **6.7709** | **9.4572** |
| Linear regression | 6.8397 | 9.5708 |
| Random forest | 7.3135 | 10.1052 |

The persistence baseline uses the last adjusted close available when the forecast is made. It had the lowest error under both metrics in the course study and in this rerun. The course report recorded 7.3123 MAE and 10.1050 RMSE for the random forest, slightly different from the rerun shown here. These errors describe one stock, one holdout period, and one next-session price-level task.

## Evaluation design

- **Data:** 1,255 daily MSFT observations, from December 1, 2021 through December 1, 2026, sourced via Yahoo Finance. Feature and target construction leave 1,245 modeling observations.
- **Features:** Four adjusted closing-price levels including the current session, current volume, current return, five- and ten-session rolling averages, and five-session volatility.
- **Split:** 70% training, 15% validation, and 15% testing in chronological order. Each prediction is made after the current session's close.
- **Selection:** Choose the random forest depth by validation MAE, refit the two trained models on training plus validation observations, and compare on the same held-out sessions.

## Reproduce with local data

Use a CSV with `Date`, `Adj Close`, and `Volume` columns. For the course dataset, use MSFT daily data with adjustment disabled during retrieval so both Close and Adj Close are available. The recorded yfinance request used start `2021-12-01` and end `2026-12-02` (exclusive).

```bash
python -m pip install -r requirements.txt
python benchmark.py path/to/MSFT_Historical_Data.csv
```

The script writes aggregate errors to [results/test_metrics.csv](results/test_metrics.csv). The raw market CSV stays local. The original study was a four-person course project. Khalid contributed to coding, analysis, and presentation preparation.

[Yahoo Finance MSFT historical data](https://finance.yahoo.com/quote/MSFT/history/) · [yfinance documentation](https://ranaroussi.github.io/yfinance/)
