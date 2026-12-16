#!/usr/bin/env python3
"""Write NSE uptrend-ratio CSVs in the schema the uptrend-analyzer skill reads.

Per stock and session (adjusted prices, NSE company equities), following the
dashboard's Finviz-based definition:

* base filter (denominator): close >= ``--min-price`` rupees and the 20-session
  mean traded value >= ``--min-traded-value`` rupees. Finviz's market-cap filter has
  no free point-in-time NSE source and is not applied;
* uptrend (numerator): base filter and close > SMA20, close > SMA200, SMA50 > SMA200,
  close >= 1.3 x the 252-session low, and a positive 20-session return. Missing
  inputs (for example a young listing without SMA200) count as "not in uptrend".

Then, exactly as the dashboard: ratio = count/total, ma_10 = 10-session SMA of
ratio, slope = ma_10.diff(), trend = "up" if slope > 0 else "down".

Sector worksheets use NSE's industry labels from the Nifty constituent lists
(mapped in india_universe.INDUSTRY_TO_WORKSHEET); stocks without a label count
in "all" only. The labels are today's, applied to the whole history.

Usage:
    python3 build_uptrend_csv.py --industry-lists ind_niftytotalmarket_list.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    print(
        f"ERROR: missing dependency ({exc.name}); "
        "install with: pip install -r skills/india-market-adapter/requirements.txt",
        file=sys.stderr,
    )
    sys.exit(2)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import india_panel  # noqa: E402
import india_universe  # noqa: E402
import nse_archive  # noqa: E402

WORKSHEET_TO_DISPLAY = {
    "sec_basicmaterials": "Basic Materials",
    "sec_communicationservices": "Communication Services",
    "sec_consumercyclical": "Consumer Cyclical",
    "sec_consumerdefensive": "Consumer Defensive",
    "sec_energy": "Energy",
    "sec_financial": "Financial",
    "sec_healthcare": "Healthcare",
    "sec_industrials": "Industrials",
    "sec_realestate": "Real Estate",
    "sec_technology": "Technology",
    "sec_utilities": "Utilities",
}
DEFAULT_MIN_PRICE = 20.0
DEFAULT_MIN_TRADED_VALUE = 1e7  # Rs 1 crore per session (20-session mean)
OVERBOUGHT, OVERSOLD = 0.37, 0.097  # dashboard constants, used only for the Status column


def _rolling(panel: pd.DataFrame, column: str, window: int, how: str, min_periods=None):
    grouped = panel.groupby("symbol", sort=False)[column]
    rolled = grouped.rolling(window, min_periods=min_periods or window)
    return getattr(rolled, how)().reset_index(level=0, drop=True)


def uptrend_flags(panel: pd.DataFrame, min_price: float, min_traded_value: float):
    """Return (base, uptrend) boolean sessions x symbols matrices.

    Indicators run over each stock's own traded sessions (as a charting screener
    does), so a non-trading day does not blank a moving average for 200 sessions.
    Rows exist only for sessions the stock traded; elsewhere both flags are False.
    """
    p = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
    sma20 = _rolling(p, "close", 20, "mean")
    sma50 = _rolling(p, "close", 50, "mean")
    sma200 = _rolling(p, "close", 200, "mean")
    low252 = _rolling(p, "low", 252, "min", min_periods=20)
    adv20 = _rolling(p, "value", 20, "mean", min_periods=15)
    ret20 = p["close"] / p.groupby("symbol", sort=False)["close"].shift(20) - 1
    # The price floor applies to the price actually quoted that day (raw close): an adjusted
    # close would push pre-split history below the floor using a split not yet known.
    base = (p["raw_close"] >= min_price) & (adv20 >= min_traded_value)
    trend = (
        (p["close"] > sma20)
        & (p["close"] > sma200)
        & (sma50 > sma200)
        & (p["close"] >= 1.3 * low252)
        & (ret20 > 0)
    )
    p = p.assign(base=base.fillna(False), up=(base & trend).fillna(False))
    base_w = p.pivot(index="date", columns="symbol", values="base").fillna(False).astype(bool)
    up_w = p.pivot(index="date", columns="symbol", values="up").fillna(False).astype(bool)
    return base_w.sort_index(), up_w.sort_index()


def ratio_rows(worksheet: str, base: pd.DataFrame, up: pd.DataFrame) -> pd.DataFrame:
    total = base.sum(axis=1)
    count = up.sum(axis=1)
    ratio = (count / total).where(total > 0)
    ma10 = ratio.rolling(10).mean()
    slope = ma10.diff()
    return pd.DataFrame(
        {
            "worksheet": worksheet,
            "date": base.index.strftime("%Y-%m-%d"),
            "count": count.astype(int).to_numpy(),
            "total": total.astype(int).to_numpy(),
            # "+ 0.0" turns a rounded -0.0 into 0.0 so a flat slope is not printed as negative.
            "ratio": (ratio.round(6) + 0.0).to_numpy(),
            "ma_10": (ma10.round(6) + 0.0).to_numpy(),
            "slope": (slope.round(6) + 0.0).to_numpy(),
            "trend": np.where(slope > 0, "up", "down"),
        }
    )


def build(panel, industry: pd.Series, min_price, min_traded_value, start=None):
    base, up = uptrend_flags(panel, min_price, min_traded_value)
    if start is not None:
        base, up = base.loc[start:], up.loc[start:]
    frames = [ratio_rows("all", base, up)]
    worksheet_of = industry.map(india_universe.INDUSTRY_TO_WORKSHEET)
    unmapped = sorted(set(industry[worksheet_of.isna()].unique()))
    # Pre-break segments are named SYMBOL~YYYYMMDD; they keep the stock's industry.
    column_sheet = {c: worksheet_of.get(c.split("~")[0]) for c in base.columns}
    sector_sizes = {}
    for worksheet in WORKSHEET_TO_DISPLAY:
        symbols = [c for c, sheet in column_sheet.items() if sheet == worksheet]
        frames.append(ratio_rows(worksheet, base[symbols], up[symbols]))
        sector_sizes[worksheet] = int(base[symbols].iloc[-1].sum())
    timeseries = pd.concat(frames, ignore_index=True)
    # Drop warm-up rows where ma_10 or its slope is not yet defined (the published CSV
    # starts later too), so no row carries a trend label computed from a missing slope.
    timeseries = timeseries[timeseries["slope"].notna()].reset_index(drop=True)
    if timeseries.empty:
        raise ValueError("history too short: no session has a defined 10-session MA slope")

    latest = timeseries[timeseries["worksheet"] != "all"].groupby("worksheet").tail(1)
    summary = pd.DataFrame(
        {
            "Sector": latest["worksheet"].map(WORKSHEET_TO_DISPLAY).to_numpy(),
            "Ratio": latest["ratio"].to_numpy(),
            "10MA": latest["ma_10"].to_numpy(),
            "Trend": latest["trend"].str.capitalize().to_numpy(),
            "Slope": latest["slope"].to_numpy(),
            "Status": np.select(
                [latest["ratio"] > OVERBOUGHT, latest["ratio"] < OVERSOLD],
                ["Overbought", "Oversold"],
                "Normal",
            ),
        }
    )
    all_rows = timeseries[timeseries["worksheet"] == "all"]
    diagnostics = {
        "first_row": all_rows["date"].iloc[0],
        "last_row": all_rows["date"].iloc[-1],
        "latest_all": all_rows.iloc[-1][["count", "total", "ratio", "ma_10", "trend"]].to_dict(),
        "latest_sector_totals": sector_sizes,
        "unmapped_industries": unmapped,
        "all_ratio_quantiles": {
            str(q): round(float(all_rows["ratio"].quantile(q)), 4)
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        },
    }
    return timeseries, summary, diagnostics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build NSE uptrend-ratio CSVs (analyzer schema)")
    parser.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=Path("reports") / "india")
    parser.add_argument("--industry-lists", nargs="*", type=Path, help="Nifty constituent CSVs")
    parser.add_argument("--min-price", type=float, default=DEFAULT_MIN_PRICE)
    parser.add_argument("--min-traded-value", type=float, default=DEFAULT_MIN_TRADED_VALUE)
    args = parser.parse_args(argv)

    panel = india_panel.load_panel(args.cache_dir)
    lists = args.industry_lists or india_universe.ensure_industry_lists(args.cache_dir)
    industry = india_universe.load_industry_map(lists)
    # Start once SMA200 and the 252-session low can exist for stocks listed at the start.
    sessions = np.sort(panel["date"].unique())
    start = pd.Timestamp(sessions[min(len(sessions) - 1, 260)])
    if len(sessions) < 275:
        print(f"ERROR: {len(sessions)} sessions in the panel; need at least 275", file=sys.stderr)
        return 1
    timeseries, summary, diagnostics = build(
        panel, industry, args.min_price, args.min_traded_value, start=start
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timeseries.to_csv(args.output_dir / "uptrend_ratio_timeseries.csv", index=False)
    summary.to_csv(args.output_dir / "sector_summary.csv", index=False)
    diagnostics.update(
        {
            "base_filter": f"close >= Rs {args.min_price:g} and 20-session mean traded value >= "
            f"Rs {args.min_traded_value:,.0f}",
            "industry_lists": [str(p) for p in lists],
            "labelled_symbols": int(len(industry)),
        }
    )
    (args.output_dir / "uptrend_build.json").write_text(
        json.dumps(diagnostics, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(diagnostics, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
