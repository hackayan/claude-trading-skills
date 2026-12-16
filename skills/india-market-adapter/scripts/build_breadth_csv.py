#!/usr/bin/env python3
"""Write NSE breadth CSVs in the schema the market-breadth-analyzer skill reads.

The computation is a line-for-line port of TraderMonty's public generator
(github.com/tradermonty/market-breadth-analysis, ``market_breadth.py``, MIT):

* Breadth_Index_Raw: share of MA-eligible universe members whose close is above
  their 200-session simple moving average (a member is eligible when the price
  and a full 200-session MA are both observed that day);
* Breadth_Index_200MA / Breadth_Index_8MA: EMAs (span 200 / 8, adjust=False);
* Breadth_200MA_Trend: +1/-1 with a 0.001 hysteresis on the 200-EMA's daily change;
* Bearish_Signal: trend == -1 and 8-EMA < 200-EMA;
* Is_Peak / Is_Trough: scipy find_peaks on the 200-EMA (distance 50, prominence 0.015);
* Is_Trough_8MA_Below_04: find_peaks on the 8-EMA values below 0.4 (prominence 0.02).

India differences, all deliberate:

* The universe is the point-in-time liquidity universe (top 500 by traded value,
  monthly) instead of the current S&P 500 list, so it carries no survivorship bias.
* The ``S&P500_Price`` column keeps its name because the analyzer requires it, but it
  holds the official NIFTY 500 close from NSE's index archive.
* Peak/trough flags are found over the whole series, exactly as upstream. The most
  recent flags can change as later data arrives (find_peaks needs both sides), so they
  describe history, not a real-time signal.

Usage:
    python3 build_breadth_csv.py --output-dir reports/india
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from scipy.signal import find_peaks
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

SHORT_SPAN = 8
PRICE_INDEX = "NIFTY 500"
MIN_COVERAGE = 0.90  # eligible members / universe size required for an output row


def above_ma(close: pd.DataFrame, window: int) -> pd.DataFrame:
    """1.0 above MA, 0.0 at/below, NaN when the price or a full-window MA is missing."""
    ma = close.rolling(window=window).mean()
    eligible = ma.notna() & close.notna()
    return (close > ma).astype(float).where(eligible)


def trend_with_hysteresis(series: pd.Series, threshold: float = 0.001) -> pd.Series:
    trend = [0] * len(series)
    current = 0
    values = series.to_numpy()
    for i in range(1, len(values)):
        diff = values[i] - values[i - 1]
        if current <= 0 and diff > threshold:
            current = 1
        elif current >= 0 and diff < -threshold:
            current = -1
        trend[i] = current
    return pd.Series(trend, index=series.index)


def breadth_block(
    flags: pd.DataFrame, long_span: int, distance: int, prominence: float, threshold: float
) -> dict:
    index = flags.mean(axis=1)
    long_ma = index.ewm(span=long_span, adjust=False).mean()
    short_ma = index.ewm(span=SHORT_SPAN, adjust=False).mean()
    trend = trend_with_hysteresis(long_ma)
    peaks, _ = find_peaks(long_ma, distance=distance, prominence=prominence)
    troughs, _ = find_peaks(-long_ma, distance=distance, prominence=prominence)
    below = short_ma[short_ma < threshold]
    troughs_below = (
        find_peaks(-below, prominence=0.02)[0] if len(below) >= 2 else np.array([], dtype=int)
    )
    return {
        "index": index,
        "long": long_ma,
        "short": short_ma,
        "trend": trend,
        "peaks": peaks,
        "troughs": troughs,
        "below": below,
        "troughs_below": troughs_below,
        "peaks_avg": float(long_ma.iloc[peaks].mean()) if len(peaks) else 0.0,
        "troughs_avg": float(below.iloc[troughs_below].mean()) if len(troughs_below) else 0.0,
    }


def coverage_frame(flags: pd.DataFrame, size: int) -> pd.DataFrame:
    eligible = flags.notna().sum(axis=1)
    return pd.DataFrame(
        {
            "eligible": eligible,
            "missing": size - eligible,
            "above": flags.gt(0).sum(axis=1),
            "coverage": eligible / size,
        }
    )


def build(close: pd.DataFrame, member: pd.DataFrame, price: pd.Series, size: int) -> tuple:
    """Return (detail DataFrame, summary DataFrame, diagnostics dict)."""
    flags200 = above_ma(close, 200).where(member)
    flags50 = above_ma(close, 50).where(member)
    cov200 = coverage_frame(flags200, size)
    start_candidates = cov200.index[cov200["coverage"] >= MIN_COVERAGE]
    if len(start_candidates) == 0:
        raise ValueError("no session reaches the minimum eligible coverage")
    start = start_candidates[0]
    dates = close.index[(close.index >= start)].intersection(price.dropna().index)
    flags200, flags50 = flags200.loc[dates], flags50.loc[dates]
    cov200, cov50 = cov200.loc[dates], coverage_frame(flags50, size)
    low_cov = cov200.index[cov200["coverage"] < MIN_COVERAGE]

    b200 = breadth_block(flags200, 200, 50, 0.015, 0.4)
    b50 = breadth_block(flags50, 50, 30, 0.02, 0.3)

    df = pd.DataFrame(index=dates)
    df["Date"] = dates.strftime("%Y-%m-%d")
    df["S&P500_Price"] = price.loc[dates].round(2)
    df["Breadth_Index_Raw"] = b200["index"]
    df["Breadth_Index_200MA"] = b200["long"]
    df[f"Breadth_Index_{SHORT_SPAN}MA"] = b200["short"]
    df["Breadth_200MA_Trend"] = b200["trend"]
    df["Bearish_Signal"] = (b200["trend"] == -1) & (b200["short"] < b200["long"])
    df["Is_Peak"] = False
    df["Is_Trough"] = False
    df[f"Is_Trough_{SHORT_SPAN}MA_Below_04"] = False
    df.iloc[b200["peaks"], df.columns.get_loc("Is_Peak")] = True
    df.iloc[b200["troughs"], df.columns.get_loc("Is_Trough")] = True
    for i in b200["troughs_below"]:
        df.loc[b200["below"].index[i], f"Is_Trough_{SHORT_SPAN}MA_Below_04"] = True
    df["Breadth_50_Index_Raw"] = b50["index"]
    df["Breadth_50_Index_50MA"] = b50["long"]
    df[f"Breadth_50_Index_{SHORT_SPAN}MA"] = b50["short"]
    df["Breadth_50_MA_Trend"] = b50["trend"]
    df["Bearish_Signal_50"] = (b50["trend"] == -1) & (b50["short"] < b50["long"])
    df["Is_Peak_50"] = False
    df["Is_Trough_50"] = False
    df.iloc[b50["peaks"], df.columns.get_loc("Is_Peak_50")] = True
    df.iloc[b50["troughs"], df.columns.get_loc("Is_Trough_50")] = True
    for tag, cov in (("200", cov200), ("50", cov50)):
        df[f"Eligible_Count_{tag}"] = cov["eligible"].astype(int)
        df[f"Missing_Count_{tag}"] = cov["missing"].astype(int)
        df[f"Above_Count_{tag}"] = cov["above"].astype(int)
        df[f"Coverage_{tag}"] = cov["coverage"].round(4)

    summary = pd.DataFrame(
        {
            "Metric": [
                "Average Peaks (200MA)",
                f"Average Troughs ({SHORT_SPAN}MA < 0.4)",
                "Total Peaks Count",
                "Total Troughs Count",
                f"Total Troughs ({SHORT_SPAN}MA < 0.4) Count",
                "Analysis Period Start",
                "Analysis Period End",
                "Total Trading Days",
                "Average Peaks (50MA)",
                "Average Troughs 50 (< 0.3)",
                "Total Peaks 50 Count",
                "Total Troughs 50 Count",
            ],
            "Value": [
                f"{b200['peaks_avg']:.3f}",
                f"{b200['troughs_avg']:.3f}",
                len(b200["peaks"]),
                len(b200["troughs"]),
                len(b200["troughs_below"]),
                dates.min().strftime("%Y-%m-%d"),
                dates.max().strftime("%Y-%m-%d"),
                len(dates),
                f"{b50['peaks_avg']:.3f}" if b50["peaks_avg"] > 0 else "N/A",
                f"{b50['troughs_avg']:.3f}" if b50["troughs_avg"] > 0 else "N/A",
                len(b50["peaks"]),
                len(b50["troughs"]),
            ],
        }
    )
    diagnostics = {
        "first_row": dates.min().strftime("%Y-%m-%d"),
        "last_row": dates.max().strftime("%Y-%m-%d"),
        "rows": len(dates),
        "rows_below_min_coverage": [d.strftime("%Y-%m-%d") for d in low_cov],
        "latest_eligible": int(cov200["eligible"].iloc[-1]),
        "latest_coverage": float(cov200["coverage"].iloc[-1]),
        "raw_breadth_quantiles": {
            str(q): round(float(b200["index"].quantile(q)), 4)
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        },
        "short_ema_quantiles": {
            str(q): round(float(b200["short"].quantile(q)), 4)
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        },
    }
    return df.reset_index(drop=True), summary, diagnostics


def official_check(cache: Path, close: pd.DataFrame, member: pd.DataFrame) -> dict:
    """Compare the latest liquidity universe and breadth with the current official list."""
    path = cache / "ind_nifty500list.csv"
    if not path.exists():
        return {"available": False, "reason": f"{path.name} not cached"}
    official = set(india_universe.load_industry_map([path]).index)
    latest = member.index.max()
    ours = set(member.columns[member.loc[latest]])
    flags = above_ma(close, 200).iloc[-1]
    in_panel = [s for s in official if s in flags.index]
    return {
        "available": True,
        "as_of": latest.strftime("%Y-%m-%d"),
        "official_count": len(official),
        "universe_count": len(ours),
        "overlap": len(ours & official),
        "overlap_pct_of_official": round(100 * len(ours & official) / max(len(official), 1), 1),
        "latest_breadth_universe": round(float(flags[list(ours)].mean()), 4),
        "latest_breadth_official_list": round(float(flags[in_panel].mean()), 4),
        "official_symbols_without_eligible_ma": int(flags[in_panel].isna().sum()),
    }


def index_close(cache: Path, name: str, sessions: list) -> pd.Series:
    frame = nse_archive.load_index(cache, sessions)
    frame = frame[frame["index"].str.upper() == name.upper()]
    if frame["date"].duplicated().any():
        raise ValueError(f"duplicate {name} rows in index archive")
    return frame.set_index("date")["close"].sort_index()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build NSE breadth CSVs (analyzer schema)")
    parser.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=Path("reports") / "india")
    parser.add_argument("--universe-size", type=int, default=india_universe.DEFAULT_SIZE)
    args = parser.parse_args(argv)

    india_universe.ensure_industry_lists(args.cache_dir)
    panel = india_panel.load_panel(args.cache_dir)
    close = india_universe.wide(panel, "close")
    value = india_universe.wide(panel, "value")
    # Breadth members must trade on 95% of the ranking window: like S&P 500 members they
    # should trade nearly every session, so the 200-session MA is rarely blanked by gaps.
    member = india_universe.liquidity_universe(value, size=args.universe_size, min_coverage=0.95)
    sessions = [d.date() for d in close.index]
    price = index_close(args.cache_dir, PRICE_INDEX, sessions)
    missing_price = close.index.difference(price.index)
    if len(missing_price):
        print(
            f"WARN: {len(missing_price)} session(s) without a {PRICE_INDEX} close", file=sys.stderr
        )

    detail, summary, diagnostics = build(close, member, price, args.universe_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.output_dir / "market_breadth_data.csv", index=False)
    summary.to_csv(args.output_dir / "market_breadth_summary.csv", index=False)
    diagnostics["universe"] = (
        f"top {args.universe_size} NSE company equities by median traded value over "
        f"{india_universe.DEFAULT_WINDOW} sessions, reconstituted monthly from prior data"
    )
    diagnostics["price_column"] = f"S&P500_Price holds the official {PRICE_INDEX} close"
    diagnostics["sessions_without_price"] = [d.strftime("%Y-%m-%d") for d in missing_price]
    diagnostics["official_nifty500_check"] = official_check(args.cache_dir, close, member)
    (args.output_dir / "market_breadth_build.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    print(json.dumps(diagnostics, indent=2))
    if diagnostics["latest_coverage"] < MIN_COVERAGE:
        print(
            f"ERROR: latest eligible coverage {diagnostics['latest_coverage']:.3f} "
            f"is below {MIN_COVERAGE}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
