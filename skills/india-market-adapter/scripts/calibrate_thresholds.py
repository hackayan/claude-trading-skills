#!/usr/bin/env python3
"""Compare NSE breadth/uptrend distributions with the US series behind the fixed thresholds.

The analyzers' fixed levels (breadth 8-EMA 0.20/0.40/0.60/0.70; uptrend ratio
0.097/0.25/0.37/0.50) were chosen on TraderMonty's US data. For each level this
script reports its percentile in the US series and the NSE value at that same
percentile (quantile matching), over the overlapping date range by default.
It changes nothing; it informs how to read the analyzers' zones on NSE data.

Usage:
    python3 calibrate_thresholds.py --india-dir reports/india --us-dir <dir with US CSVs>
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

BREADTH_LEVELS = (0.20, 0.40, 0.60, 0.70)
UPTREND_LEVELS = (0.097, 0.25, 0.37, 0.50)


def matched_levels(us: pd.Series, india: pd.Series, levels) -> list:
    rows = []
    for level in levels:
        pct = float((us < level).mean())
        rows.append(
            {
                "us_level": level,
                "us_percentile": round(100 * pct, 1),
                "india_level_at_same_percentile": round(float(india.quantile(pct)), 4),
                "india_percentile_of_us_level": round(100 * float((india < level).mean()), 1),
            }
        )
    return rows


def summary(series: pd.Series) -> dict:
    return {
        "start": series.index.min().strftime("%Y-%m-%d"),
        "end": series.index.max().strftime("%Y-%m-%d"),
        "n": int(series.size),
        **{
            f"q{int(q * 100):02d}": round(float(series.quantile(q)), 4)
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        },
        "latest": round(float(series.iloc[-1]), 4),
        "latest_percentile": round(100 * float((series < series.iloc[-1]).mean()), 1),
    }


def load_breadth(path: Path) -> pd.Series:
    frame = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
    return frame["Breadth_Index_8MA"].dropna()


def load_uptrend(path: Path) -> pd.Series:
    frame = pd.read_csv(path, parse_dates=["date"])
    frame = frame[frame["worksheet"] == "all"].set_index("date")
    return frame["ratio"].dropna()


def compare(us: pd.Series, india: pd.Series, levels, overlap: bool) -> dict:
    if overlap:
        start, end = max(us.index.min(), india.index.min()), min(us.index.max(), india.index.max())
        us, india = us.loc[start:end], india.loc[start:end]
    common = us.index.intersection(india.index)
    corr = float(np.corrcoef(us.loc[common], india.loc[common])[0, 1]) if len(common) > 30 else None
    return {
        "us": summary(us),
        "india": summary(india),
        "daily_correlation_us_vs_india": None if corr is None else round(corr, 3),
        "levels": matched_levels(us, india, levels),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--india-dir", type=Path, default=Path("reports") / "india")
    parser.add_argument("--us-dir", type=Path, required=True)
    parser.add_argument("--full-history", action="store_true", help="Do not restrict to overlap")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = {
        "breadth_8ema": compare(
            load_breadth(args.us_dir / "market_breadth_data.csv"),
            load_breadth(args.india_dir / "market_breadth_data.csv"),
            BREADTH_LEVELS,
            not args.full_history,
        ),
        "uptrend_ratio": compare(
            load_uptrend(args.us_dir / "uptrend_ratio_timeseries.csv"),
            load_uptrend(args.india_dir / "uptrend_ratio_timeseries.csv"),
            UPTREND_LEVELS,
            not args.full_history,
        ),
    }
    text = json.dumps(result, indent=2)
    print(text)
    out = args.output or args.india_dir / "threshold_calibration.json"
    out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
