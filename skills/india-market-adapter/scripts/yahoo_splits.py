#!/usr/bin/env python3
"""Cross-check unexplained NSE price breaks against Yahoo Finance split records.

NSE's corporate-action file occasionally omits a split or bonus (for example a 1:5
split on 10 Jan 2025). Such a day shows up in ``adjustment_log.csv`` as an
``unexplained_break`` or ``rejected_break``. This script looks up Yahoo's split history
(``SYMBOL.NS``; Yahoo records bonuses as splits) for the stocks behind those breaks,
restricted to reasonably liquid names, and caches the answers. ``india_panel.py``
then accepts a Yahoo ratio only where it explains the break: dated within 3 calendar
days of it and leaving a residual move inside [0.80, 1.25] (tighter than for NSE's own
records, because Yahoo is a secondary source and sometimes holds a partial ratio).

Requests are sequential and paced (default 1.5 s). A rate-limit or block error stops
the run; the cache keeps what finished, and a rerun continues.

Usage:
    python3 yahoo_splits.py                    # after india_panel.py has written its log
    python3 india_panel.py --start 2018-01-01  # rebuild using the cached Yahoo answers
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import pandas as pd
    import yfinance as yf
except ImportError as exc:  # pragma: no cover
    print(
        f"ERROR: missing dependency ({exc.name}); "
        "install with: pip install -r skills/india-market-adapter/requirements.txt",
        file=sys.stderr,
    )
    sys.exit(2)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import india_panel  # noqa: E402
import nse_archive  # noqa: E402

DEFAULT_MIN_MEDIAN_VALUE = 2e6  # Rs 20 lakh median daily traded value over the stock's history
BREAK_STATUSES = ("unexplained_break", "rejected_break")


def cache_path(cache: Path) -> Path:
    return cache.parent / "yahoo_splits.json"


def load_cache(cache: Path) -> dict:
    path = cache_path(cache)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_cache(cache: Path, data: dict) -> None:
    path = cache_path(cache)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def candidate_symbols(log: pd.DataFrame, panel: pd.DataFrame, min_median_value: float) -> list:
    """Base symbols with at least one break and a median traded value above the floor."""
    breaks = log[log["status"].isin(BREAK_STATUSES)]
    bases = breaks["symbol"].str.split("~").str[0]
    base_of_panel = panel["symbol"].str.split("~").str[0]
    median_value = panel["value"].groupby(base_of_panel).median()
    keep = [s for s in sorted(set(bases)) if median_value.get(s, 0) >= min_median_value]
    return keep


class RateLimited(RuntimeError):
    pass


def fetch_splits(symbol: str) -> dict:
    """Yahoo split history for one NSE symbol: {'splits': [[date, ratio], ...]} or {'error': ...}."""
    try:
        splits = yf.Ticker(f"{symbol}.NS").splits
    except Exception as exc:  # yfinance raises many types; classify by name
        name = type(exc).__name__
        if "RateLimit" in name or "429" in str(exc):
            raise RateLimited(f"{name}: {exc}") from None
        return {"error": f"{name}: {str(exc)[:120]}"}
    if splits is None:
        return {"error": "no data (possibly delisted or renamed on Yahoo)"}
    rows = [
        [pd.Timestamp(d).tz_localize(None).strftime("%Y-%m-%d"), float(v)]
        for d, v in splits.items()
        if float(v) > 0
    ]
    return {"splits": rows}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Yahoo split cross-check for unexplained breaks")
    parser.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    parser.add_argument("--min-median-value", type=float, default=DEFAULT_MIN_MEDIAN_VALUE)
    parser.add_argument("--interval", type=float, default=1.5)
    parser.add_argument("--refresh", action="store_true", help="Re-query symbols already cached")
    args = parser.parse_args(argv)
    if args.interval < 1.0:
        parser.error("--interval below 1 s risks a Yahoo rate limit")
    log_path = india_panel.panel_path(args.cache_dir).with_name("adjustment_log.csv")
    if not log_path.exists():
        print(f"ERROR: {log_path} not found; run india_panel.py first", file=sys.stderr)
        return 1
    log = pd.read_csv(log_path)
    panel = india_panel.load_panel(args.cache_dir)[["symbol", "value"]]
    symbols = candidate_symbols(log, panel, args.min_median_value)
    data = load_cache(args.cache_dir)
    todo = [s for s in symbols if args.refresh or s not in data]
    print(f"{len(symbols)} candidate symbol(s); {len(todo)} to query", flush=True)
    for n, symbol in enumerate(todo, start=1):
        try:
            entry = fetch_splits(symbol)
        except RateLimited as exc:
            save_cache(args.cache_dir, data)
            print(f"STOPPED: Yahoo rate limit ({exc}); rerun later", file=sys.stderr)
            return 1
        entry["retrieved_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        data[symbol] = entry
        if n % 20 == 0 or n == len(todo):
            save_cache(args.cache_dir, data)
            print(f"  queried {n}/{len(todo)}", flush=True)
        time.sleep(args.interval)
    if todo:  # leave the cache file untouched when nothing new was asked
        save_cache(args.cache_dir, data)
    errors = sum(1 for s in symbols if "error" in data.get(s, {}))
    with_splits = sum(1 for s in symbols if data.get(s, {}).get("splits"))
    print(f"Done: {with_splits} with split records, {errors} without Yahoo data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
