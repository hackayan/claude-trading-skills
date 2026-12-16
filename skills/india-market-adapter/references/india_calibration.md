# Reading the analyzers' fixed thresholds on NSE data

The market-breadth-analyzer and uptrend-analyzer score against fixed levels chosen on
TraderMonty's US series. NSE distributions differ, so the same level means a different
point in Indian history. `scripts/calibrate_thresholds.py` measures this by quantile
matching; rerun it after each data refresh (`--us-dir` holds the two US CSVs).

## Result on 16 Dec 2026 data (overlapping dates only)

**Breadth 8-session EMA** (US S&P 500 vs NSE liquidity top 500, 23 Oct 2018 - 14 Dec 2026,
daily correlation 0.63):

| US level | US percentile | NSE value at that percentile | NSE percentile of the US level |
|---:|---:|---:|---:|
| 0.20 | 2.2 | 0.17 | 4.0 |
| 0.40 | 11.1 | 0.29 | 21.5 |
| 0.60 | 36.4 | 0.50 | 56.2 |
| 0.70 | 61.0 | 0.62 | 69.2 |

NSE breadth swings wider (5th-95th percentile 0.22-0.93 vs 0.28-0.90) and has a lower
median (0.57 vs 0.66). Read with US levels, NSE breadth falls in the "below 0.40" band
about twice as often as US breadth does.

**Uptrend ratio** (US ~2,800 stocks vs NSE liquid universe, 11 Aug 2023 - 14 Dec 2026,
daily correlation 0.09):

| US level | US percentile | NSE value at that percentile | NSE percentile of the US level |
|---:|---:|---:|---:|
| 0.097 (oversold) | 7.7 | 0.046 | 19.7 |
| 0.25 | 56.9 | 0.22 | 62.4 |
| 0.37 (overbought) | 93.1 | 0.48 | 80.3 |
| 0.50 | 100.0 | 0.58 | 95.0 |

The NSE uptrend ratio is far more dispersed: it sits below the US "oversold" level on about 20%
of days (US 7.7%) and above the US "overbought" level on about 20% of days (US 6.9%).

## How to use this

- Treat zone labels from the unchanged analyzers as US-calibrated. Report the NSE
  percentile next to each reading (both build scripts print the quantiles; the breadth
  analyzer's own historical-percentile component already uses NSE history).
- The NSE breadth universe is liquidity-ranked. Over the last 250 sessions its breadth
  averaged 3.5 percentage points above breadth on the current official NIFTY 500 list
  (correlation 0.955; 79-82% membership overlap), a level shift that percentiles absorb.
- Percentile-matched NSE thresholds are an option, not a default: they need enough
  history (the US uptrend series covers only Aug 2023 onward) and should be frozen before
  use so they are not refitted to the period being judged.
