---
layout: default
title: "India Market Adapter"
grand_parent: English
parent: Skill Guides
nav_order: 38
lang_peer: /ja/skills/india-market-adapter/
permalink: /en/skills/india-market-adapter/
generated: true
---

# India Market Adapter
{: .no_toc }

Run the repository's market-regime, swing-screening and portfolio routines on Indian NSE stocks using free public NSE archives (no paid data API). Use when the user asks for an Indian market check, NSE/Nifty breadth or uptrend ratio, VCP or relative-strength screens on Indian stocks, rupee position sizing with Dhan/NSE charges, or a review of Dhan or NSE holdings. Builds point-in-time, corporate-action-adjusted NSE data, writes it in the input formats of market-breadth-analyzer, uptrend-analyzer, vcp-screener and relative-strength-ranker, and never places orders.
{: .fs-6 .fw-300 }

<span class="badge badge-free">No API</span>

[View Source on GitHub](https://github.com/tradermonty/claude-trading-skills/tree/main/skills/india-market-adapter){: .btn .fs-5 .mb-4 .mb-md-0 }

<details open markdown="block">
  <summary>Table of Contents</summary>
  {: .text-delta }
- TOC
{:toc}
</details>

---

## 1. Overview

# India Market Adapter

---

## 2. When to Use

- Daily Indian market regime check (breadth, uptrend participation, exposure ceiling).
- Swing candidates on NSE (VCP setups, relative-strength leaders) before any trade.
- Rupee position sizing that includes Dhan brokerage, STT, stamp duty, exchange, SEBI, IPFT, GST and DP charges.
- Offline review of holdings from a CSV or a read-only Dhan holdings snapshot.

---

## 3. Prerequisites

- NSE cash-market bhavcopy, index closes, corporate-action (PR), participant-wise open-interest and F&O bhavcopy archives; no API key; sequential, rate-limited downloads; Read-only GET /v2/holdings on Dhan's free Trading API (DHAN_ACCESS_TOKEN from the local environment); no order code; Paced Yahoo Finance split lookups (yfinance) to cross-check unexplained NSE price breaks; cached locally; Panel adjustment, breadth/uptrend CSVs, charges and sizing run offline on the cache
- Python 3.9+ recommended

---

## 4. Quick Start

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

---

## 5. Workflow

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

---

## 6. Resources

**References:**

- `skills/india-market-adapter/references/india_calibration.md`
- `skills/india-market-adapter/references/india_equity_charges.json`
- `skills/india-market-adapter/references/india_fo_charges.json`
- `skills/india-market-adapter/references/methodology.md`
- `skills/india-market-adapter/references/monte_carlo.md`
- `skills/india-market-adapter/references/self_evolving_brain.md`

**Scripts:**

- `skills/india-market-adapter/scripts/build_breadth_csv.py`
- `skills/india-market-adapter/scripts/build_india_regime.py`
- `skills/india-market-adapter/scripts/build_rs_snapshot.py`
- `skills/india-market-adapter/scripts/build_uptrend_csv.py`
- `skills/india-market-adapter/scripts/calibrate_thresholds.py`
- `skills/india-market-adapter/scripts/corporate_actions.py`
- `skills/india-market-adapter/scripts/dhan_holdings.py`
- `skills/india-market-adapter/scripts/fii_dii.py`
- `skills/india-market-adapter/scripts/india_context.py`
- `skills/india-market-adapter/scripts/india_costs.py`
- `skills/india-market-adapter/scripts/india_daily.py`
- `skills/india-market-adapter/scripts/india_panel.py`
- `skills/india-market-adapter/scripts/india_paper.py`
- `skills/india-market-adapter/scripts/india_paper_review.py`
- `skills/india-market-adapter/scripts/india_portfolio_review.py`
- `skills/india-market-adapter/scripts/india_universe.py`
- `skills/india-market-adapter/scripts/india_vcp.py`
- `skills/india-market-adapter/scripts/monte_carlo.py`
- `skills/india-market-adapter/scripts/nse_archive.py`
- `skills/india-market-adapter/scripts/option_mc.py`
- `skills/india-market-adapter/scripts/rs_leaders_test.py`
- `skills/india-market-adapter/scripts/strategy_scorecard.py`
- `skills/india-market-adapter/scripts/swing_brain.py`
- `skills/india-market-adapter/scripts/swing_signals.py`
- `skills/india-market-adapter/scripts/swing_trades.py`
- `skills/india-market-adapter/scripts/yahoo_splits.py`
