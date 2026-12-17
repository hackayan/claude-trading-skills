---
name: india-market-adapter
description: Run the repository's market-regime, swing-screening and portfolio routines on Indian NSE stocks using free public NSE archives (no paid data API). Use when the user asks for an Indian market check, NSE/Nifty breadth or uptrend ratio, VCP or relative-strength screens on Indian stocks, rupee position sizing with Dhan/NSE charges, or a review of Dhan or NSE holdings. Builds point-in-time, corporate-action-adjusted NSE data, writes it in the input formats of market-breadth-analyzer, uptrend-analyzer, vcp-screener and relative-strength-ranker, and never places orders.
---

# India Market Adapter

Bring the Core + Satellite routines to NSE equities. Data comes from NSE's public
end-of-day archives; the existing US skills score it unchanged. Outputs are reports
and paper decisions for human review. There is no order code anywhere in this skill.

## When to use

- Daily Indian market regime check (breadth, uptrend participation, exposure ceiling).
- Swing candidates on NSE (VCP setups, relative-strength leaders) before any trade.
- Rupee position sizing that includes Dhan brokerage, STT, stamp duty, exchange, SEBI, IPFT, GST and DP charges.
- Offline review of holdings from a CSV or a read-only Dhan holdings snapshot.

## Rules that always apply

1. Download NSE archives sequentially (default 1.2 s apart); query Yahoo one symbol at a time (1.5 s apart). On HTTP 403/429 the downloader stops; wait before rerunning. Never parallelize NSE requests: a block also stops the user's other NSE tools on the same connection.
2. Never ask for, accept, print or store a Dhan token in chat or files. `dhan_holdings.py` reads `DHAN_ACCESS_TOKEN` from the local environment only and calls only `GET /v2/holdings`.
3. Treat every output as a review aid. Do not turn a screen, score or size into an order instruction.
4. Report data dates. A missing or late NSE file is a waiting state, not a zero.

## Workflow

Run from the repository root with the project environment (`uv sync --extra dev`).

```bash
S=skills/india-market-adapter/scripts
# 1. Update the cache (first run: --start 2018-01-01; later: --days 10)
python3 $S/nse_archive.py --days 10
python3 $S/nse_archive.py --corporate-actions --days 10
# 2. Rebuild the adjusted panel and the analyzer inputs
python3 $S/india_panel.py --start 2018-01-01
python3 $S/yahoo_splits.py                    # cross-check new unexplained breaks (paced)
python3 $S/india_panel.py --start 2018-01-01  # rebuild only if Yahoo answered something new
python3 $S/build_breadth_csv.py --output-dir reports/india
python3 $S/build_uptrend_csv.py --output-dir reports/india
# 3. Score them with the unchanged analyzers
python3 skills/market-breadth-analyzer/scripts/market_breadth_analyzer.py \
  --detail-url reports/india/market_breadth_data.csv \
  --summary-url reports/india/market_breadth_summary.csv \
  --market-timezone Asia/Kolkata --output-dir reports/india
python3 skills/uptrend-analyzer/scripts/uptrend_analyzer.py \
  --timeseries-url reports/india/uptrend_ratio_timeseries.csv \
  --sector-summary-url reports/india/sector_summary.csv \
  --market-timezone Asia/Kolkata --output-dir reports/india
# 4. Swing screens and sizing
python3 $S/india_vcp.py --output-dir reports/india
python3 $S/build_rs_snapshot.py --output reports/india/rs_snapshot.json
python3 skills/relative-strength-ranker/scripts/rank_rs.py --input reports/india/rs_snapshot.json --output-dir reports/india/rs
python3 $S/india_costs.py size --account 500000 --risk-pct 1 --entry 1520 --stop 1450
# 5. Portfolio (optional, read-only)
python3 $S/dhan_holdings.py           # needs DHAN_ACCESS_TOKEN in the local environment
python3 $S/india_portfolio_review.py --dhan-json state/india/dhan_holdings_<date>.json
```

```bash
# 6. Monthly self-review ("brain"), forward paper trading, and the RS history test
python3 $S/swing_brain.py --output-dir reports/india --capital 500000
python3 $S/india_paper.py --capital 500000
python3 $S/india_paper_review.py --report-dir reports/india   # weekly
python3 $S/rs_leaders_test.py --output-dir reports/india --top 10
```

```bash
# 7. Monte Carlo risk checks (weekly) and option practice (on demand; no orders)
python3 $S/monte_carlo.py --report-dir reports/india --sims 10000
python3 $S/strategy_scorecard.py --report-dir reports/india --risk-free 6.5
python3 $S/option_mc.py --symbol BANKNIFTY --expiry 2026-12-29 --short-delta 0.15 --width 500
```

`india_daily.py` runs steps 1-4 and 6 (brain and paper) in order, adds the NIFTY trend and India VIX inputs to
exposure-coach (`build_india_regime.py`), reports FII/DII positioning (`fii_dii.py`; passed
to exposure-coach only with `--institutional-in-exposure`), writes the one-page summary with India
percentiles (`india_context.py`, `reports/india/india_market_summary_<date>.md`), and
stops at the first failure. Read the summary first: it shows each analyzer zone next to
the reading's percentile in India's own history.

## Method summary

- **Universe:** point-in-time. Each month, the top 500 NSE company equities (ISIN `INE`, series EQ/BE/BZ) by median traded value over the previous 126 sessions, using data through the previous month end. Delisted names stay in history, so there is no survivorship bias.
- **Corporate actions:** bonuses, splits and consolidations parsed from NSE's own corporate-action file (PR archive) are applied on the ex-date, and the exchange-adjusted previous close is used where NSE publishes one. An event is accepted only if the residual move fits an ordinary trading day. A close-to-close move beyond -30%/+43% that no accepted event explains is cross-checked against Yahoo split records (accepted only within 3 days and a tighter fit band); anything still unexplained breaks the series instead of guessing. Rights entitlements (ISIN type 20) are excluded; only equity shares (type 01) count. Dividends are not adjusted (price-return basis).
- **Breadth:** a line-for-line port of TraderMonty's public generator (200-session SMA share, 8/200 EMAs, hysteresis trend, find_peaks markers). The `S&P500_Price` column holds the official NIFTY 500 close.
- **Uptrend ratio:** the dashboard's Finviz definition (close > SMA20 and SMA200, SMA50 > SMA200, >= 1.3x 52-week low, positive 4-week return) on stocks with close >= Rs 20 and 20-session mean traded value >= Rs 1 crore. NSE industries map to the 11 dashboard sectors.
- **Thresholds:** the analyzers' fixed levels were set on US data and are kept unchanged; NSE readings are more dispersed. Report the India percentile beside every zone (`references/india_calibration.md`).
- **Exposure inputs:** the US-only macro-regime and market-top inputs are replaced by a NIFTY 50 trend state (close vs SMA50 +/-1.5% band and SMA50 10-session change: uptrend 80, sideways 50, downtrend 20; fixed before testing), India VIX stress (100 minus the latest VIX's percentile among the prior 252 sessions) and FII/DII positioning (`fii_dii.py`: percentile of the FII index-futures long share among the prior 252 sessions, from NSE's participant-wise open-interest archive). VIX measures volatility, not topping risk. The FII/DII input is derivatives positioning, not cash-market flows (those are not in NSE's public archives). In 2020-2026 it did not anticipate NIFTY's next 20 sessions (`reports/india/india_institutional.json`, `history_check`), so the daily run shows it but leaves it out of the exposure score unless `--institutional-in-exposure` is given.

## Swing brain and paper trading

- `swing_brain.py` reviews a fixed family of 108 breakout-rule variants every month on trades that closed before the month began, trades the best one out of sample, or holds cash when none has a positive 80% lower bound. Read `references/self_evolving_brain.md` for the idea it follows, what was deliberately not copied, and the results.
- `india_paper.py` applies the current month's rules forward on paper after each session and journals every trade in trader-memory-core. Use at least 30 closed paper trades before judging the rules.
- `india_paper_review.py` (weekly, read-only) summarizes the paper ledger: closed-trade win rate and mean R with a bootstrap 95% range next to the walk-forward history, marked equity and largest drop against NIFTY 50, and whether the 30-trade mark is reached (`reports/india/india_paper_weekly_<date>.md`).
- `rs_leaders_test.py` checks the relative-strength watchlist historically (monthly top 10 vs the equal-weight universe and NIFTY 50).

## Monte Carlo checks

- `monte_carlo.py` resamples the walk-forward output (stationary block bootstrap): path risk of the equal-size brain, the static rules and NIFTY 50 drawn jointly; losing streaks; risk per trade (the portfolio re-run on history at 0.25-2%); the paper expectation band; and a random-entry test (same day, stop distance, exit rule and costs, random stock). It checks itself: the 1% re-run must reproduce the walk-forward equal-size result, otherwise it exits 1. The weekly review places the paper ledger in the band (`mc_band`); a result below the 5th percentile after 30 trades counts as below history.
- `option_mc.py` prices an index-option position from the NSE F&O bhavcopy (Black-76 implied volatility and delta), builds a delta-based iron condor or takes `--legs`, and simulates expiry P&L after all charges (`references/india_fo_charges.json`) under historical, volatility-scaled historical and implied-volatility scenarios. Practice only: it never places orders.
- `strategy_scorecard.py` asks whether a strategy is worth its risk: Sharpe and Sortino ratios on returns above a 6.5% fixed-deposit rate (with 90% bootstrap ranges), Calmar ratio, longest time under water, and the trade figures (trades per month, win rate, average win and loss, payoff ratio, expectancy). A strategy is called better than NIFTY 50 only if its Sortino ratio is higher in at least 90% of jointly resampled histories. The weekly task runs it after the Monte Carlo checks.
- Read `references/monte_carlo.md` for the methods, the results and how to read them.

## Resources

- `references/methodology.md` - data sources, adjustment rules, universe and known limitations.
- `references/india_calibration.md` - how Indian breadth/uptrend distributions compare with the US thresholds.
- `references/self_evolving_brain.md` - monthly self-review design, results and limits.
- `references/india_equity_charges.json` - dated charge schedule with sources (verify before relying on it).
- `references/monte_carlo.md` - Monte Carlo methods, results and limits.
- `references/india_fo_charges.json` - dated F&O charge schedule with sources (verify before relying on it).
- `scripts/` - downloader, panel builder, CSV builders, VCP/RS adapters, cost model, Dhan holdings, portfolio review.
