#!/usr/bin/env python3
"""Write a relative-strength-ranker snapshot for the NSE liquidity universe.

Universe: the point-in-time liquidity universe for the latest month (top N NSE
company equities by median traded value, ranked on data through the previous
month end). Benchmark: the official NIFTY 500 price index from NSE's index
archive. Prices: split/bonus-adjusted closes (basis ``split_adjusted``) from the
panel. The ranker itself (skills/relative-strength-ranker/scripts/rank_rs.py) is
then run unchanged on this file.

Usage:
    python3 build_rs_snapshot.py --output reports/india/rs_snapshot.json
    python3 skills/relative-strength-ranker/scripts/rank_rs.py \
        --input reports/india/rs_snapshot.json --output-dir reports/india/rs
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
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

BENCHMARK_SYMBOL = "NIFTY500"
BENCHMARK_INDEX = "NIFTY 500"
SESSIONS = 300


def build_snapshot(
    panel, benchmark: pd.Series, member: pd.DataFrame, industry: pd.Series, size: int
):
    as_of = member.index.max()
    if as_of not in benchmark.index:
        raise ValueError(f"benchmark has no close for {as_of.date()}")
    # Names ending "~YYYYMMDD" are pre-break history segments, not tradable instruments.
    ranked = member.columns[member.loc[as_of]]
    segments = sorted(s for s in ranked if "~" in s)
    symbols = sorted(s for s in ranked if "~" not in s)
    grid = benchmark.loc[:as_of].tail(SESSIONS)
    start = grid.index.min()
    sub = panel[
        (panel["symbol"].isin(symbols)) & (panel["date"] >= start) & (panel["date"] <= as_of)
    ]
    prices = {
        BENCHMARK_SYMBOL: [
            {"date": d.strftime("%Y-%m-%d"), "close": round(float(c), 4)} for d, c in grid.items()
        ]
    }
    for symbol, g in sub.sort_values("date").groupby("symbol"):
        prices[symbol] = [
            {
                "date": r.date.strftime("%Y-%m-%d"),
                "close": round(float(r.close), 4),
                "volume": float(r.volume),
            }
            for r in g.itertuples(index=False)
        ]
    missing = [s for s in symbols if s not in prices]
    stale = [
        s for s in symbols if s in prices and prices[s][-1]["date"] != as_of.strftime("%Y-%m-%d")
    ]
    return {
        "schema_version": 1,
        "as_of": as_of.strftime("%Y-%m-%d"),
        "benchmark": BENCHMARK_SYMBOL,
        "price_basis": "split_adjusted",
        "data_source": "NSE cash-market bhavcopy archive (split/bonus-adjusted from NSE corporate-action records) and NSE index close archive",
        "universe": {
            "name": f"NSE liquidity top {size}",
            "symbols": symbols,
            "membership_as_of": as_of.strftime("%Y-%m-%d"),
            "point_in_time": True,
            "complete": True,
            "selection_notes": [
                f"Top {size} NSE company equities (ISIN INE, series EQ/BE/BZ) by median traded value "
                f"over {india_universe.DEFAULT_WINDOW} sessions ending the previous month end; "
                "members traded on at least 95% of those sessions.",
                f"Benchmark {BENCHMARK_SYMBOL} is the official NIFTY 500 price index (not total return).",
                f"{len(segments)} member(s) excluded as pre-break history segments: {segments[:20]}",
            ],
        },
        "prices": prices,
        "metadata": {s: {"name": s, "sector": industry.get(s, "Unclassified")} for s in symbols},
        "fetch_errors": [{"symbol": s, "reason": "no_rows_in_window"} for s in missing]
        + [{"symbol": s, "reason": "not_traded_on_as_of"} for s in stale],
        "provenance": {
            "generator": "india-market-adapter/build_rs_snapshot.py",
            "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sessions": int(len(grid)),
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build an NSE relative-strength snapshot")
    parser.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    parser.add_argument(
        "--output", type=Path, default=Path("reports") / "india" / "rs_snapshot.json"
    )
    parser.add_argument("--universe-size", type=int, default=india_universe.DEFAULT_SIZE)
    parser.add_argument("--industry-lists", nargs="*", type=Path)
    args = parser.parse_args(argv)
    panel = india_panel.load_panel(args.cache_dir)
    value = india_universe.wide(panel, "value")
    member = india_universe.liquidity_universe(value, size=args.universe_size, min_coverage=0.95)
    sessions = sorted({d.date() for d in panel["date"].unique()})[-SESSIONS - 5 :]
    idx = nse_archive.load_index(args.cache_dir, sessions)
    bench = idx[idx["index"].str.upper() == BENCHMARK_INDEX].set_index("date")["close"].sort_index()
    lists = args.industry_lists or [
        p
        for p in (
            args.cache_dir / "ind_niftytotalmarket_list.csv",
            args.cache_dir / "ind_nifty500list.csv",
        )
        if p.exists()
    ]
    industry = india_universe.load_industry_map(lists)
    try:
        snap = build_snapshot(panel, bench, member, industry, args.universe_size)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(snap, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"Snapshot {snap['as_of']}: {len(snap['universe']['symbols'])} symbols, "
        f"{len(snap['fetch_errors'])} without rows -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
