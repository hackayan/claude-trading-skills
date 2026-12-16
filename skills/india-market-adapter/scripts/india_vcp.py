#!/usr/bin/env python3
"""Run the vcp-screener skill on NSE stocks from the adjusted public panel.

The upstream screener's scoring code is used unchanged. Two things are replaced:

* the data client: ``IndiaPanelClient`` serves the screener's three calls
  (constituents, quotes, daily histories) from the local panel. The universe is the
  point-in-time liquidity universe for the latest month (Nifty 500 stand-in), and the
  benchmark the screener asks for as "SPY" is the official NIFTY 500 index;
* the liquidity pre-filter: the US rule (price > $10, average volume > 200,000
  shares) is replaced by price >= ``--min-price`` rupees and 50-session median
  traded value >= ``--min-traded-value-cr`` crore rupees. The 52-week rules
  (>= 20% above the low, <= 30% below the high) are unchanged.

Quotes are derived from the last completed session (end-of-day, not live).
Reports keep the upstream wording ("S&P 500", "SPY"); a banner at the top of the
Markdown report states the NSE substitutions.

Usage:
    python3 india_vcp.py --output-dir reports/india [any screen_vcp.py option]
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import re
import sys
import time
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import india_panel  # noqa: E402
import india_universe  # noqa: E402
import nse_archive  # noqa: E402

VCP_SCRIPTS = HERE.parents[1] / "vcp-screener" / "scripts"
BENCHMARK_INDEX = "NIFTY 500"
HISTORY_SESSIONS = 300


def _load_screener():
    """Load the sibling vcp-screener skill's screen_vcp.py (requires a repository checkout)."""
    path = VCP_SCRIPTS / "screen_vcp.py"
    if not path.exists():
        raise SystemExit(f"ERROR: {path} not found; india_vcp.py needs the full repository")
    sys.path.insert(0, str(VCP_SCRIPTS))  # screen_vcp imports its own sibling modules
    spec = importlib.util.spec_from_file_location("screen_vcp", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["screen_vcp"] = module
    spec.loader.exec_module(module)
    return module


class IndiaPanelClient:
    """Duck-typed stand-in for the screener's FMP client, backed by the NSE panel."""

    def __init__(self, panel, benchmark, members, industry, min_price, min_traded_value):
        self.panel = panel.sort_values(["symbol", "date"])
        self.groups = dict(tuple(self.panel.groupby("symbol", sort=False)))
        self.benchmark = benchmark.sort_index()
        self.members = list(members)
        self.industry = industry
        self.min_price = min_price
        self.min_traded_value = min_traded_value
        self.coverage_failures: dict = {}
        self.calls = 0

    # --- methods the screener calls -------------------------------------------------
    def get_sp500_constituents(self):
        self.calls += 1
        return [
            {"symbol": s, "name": s, "sector": self.industry.get(s, "Unknown")}
            for s in self.members
        ]

    def get_batch_quotes(self, symbols):
        self.calls += 1
        out = {}
        for s in symbols:
            g = self.groups.get(s)
            if g is None or g.empty:
                continue
            tail = g.tail(252)
            last = g.iloc[-1]
            out[s] = {
                "symbol": s,
                "name": s,
                "price": float(last["close"]),
                "yearHigh": float(tail["high"].max()),
                "yearLow": float(tail["low"].min()),
                "volume": float(last["volume"]),
                "avgVolume": float(g["volume"].tail(50).mean()),
                "medianTradedValue50": float(g["value"].tail(50).median()),
                "sector": self.industry.get(s, "Unknown"),
                "date": last["date"].strftime("%Y-%m-%d"),
            }
        return out

    def get_historical_prices(self, symbol, days=HISTORY_SESSIONS):
        self.calls += 1
        if symbol == "SPY":
            frame = self.benchmark.tail(days)
            rows = [
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "open": float(r["open"]) if pd.notna(r["open"]) else float(r["close"]),
                    "high": float(r["high"]) if pd.notna(r["high"]) else float(r["close"]),
                    "low": float(r["low"]) if pd.notna(r["low"]) else float(r["close"]),
                    "close": float(r["close"]),
                    "adjClose": float(r["close"]),
                    "volume": 0.0,
                }
                for d, r in frame.iterrows()
            ]
        else:
            g = self.groups.get(symbol)
            if g is None:
                return {}
            rows = [
                {
                    "date": r.date.strftime("%Y-%m-%d"),
                    "open": float(r.open),
                    "high": float(r.high),
                    "low": float(r.low),
                    "close": float(r.close),
                    "adjClose": float(r.close),
                    "volume": float(r.volume),
                }
                for r in g.tail(days).itertuples(index=False)
            ]
        return {"symbol": symbol, "historical": list(reversed(rows))}  # newest first

    def get_api_stats(self):
        return {"api_calls_made": 0, "cache_entries": self.calls, "source": "local NSE panel"}


def make_prefilter(min_price: float, min_traded_value: float):
    """India liquidity pre-filter with the upstream 52-week rules and scoring."""

    def pre_filter_stock(quote: dict, skip_low_check: bool = False) -> tuple:
        price = quote.get("price", 0)
        year_high = quote.get("yearHigh", 0)
        year_low = quote.get("yearLow", 0)
        if price < min_price or quote.get("medianTradedValue50", 0) < min_traded_value:
            return False, 0
        if year_low <= 0 or year_high <= 0:
            return False, 0
        pct_above_low = (price - year_low) / year_low
        if pct_above_low < 0.20 and not skip_low_check:
            return False, 0
        pct_below_high = (year_high - price) / year_high
        if pct_below_high > 0.30:
            return False, 0
        return True, min(pct_above_low, 1.0) * 50 + (1 - pct_below_high) * 50

    return pre_filter_stock


BANNER = (
    "> **NSE run.** Universe: point-in-time top-{size} NSE equities by traded value "
    '(month of {month}). "S&P 500" below means this NSE universe and "SPY" means the '
    "NIFTY 500 index. Prices are end-of-day NSE bhavcopy closes as of {as_of}, adjusted for "
    "splits/bonuses. Liquidity filter: price >= Rs {min_price:g}, 50-session median traded "
    "value >= Rs {min_cr:g} crore. Screening output is a watchlist, not a trade instruction.\n\n"
)


def localize_markdown(text: str) -> str:
    """Relabel the upstream US wording in the Markdown copy for an NSE run.

    Rupee prices replace "$", the universe and benchmark get their NSE names, and the
    Finviz chart links (US tickers only) are replaced by a note. The JSON report keeps
    the upstream schema and field names unchanged.
    """
    text = re.sub(r"\$(?=[0-9])", "Rs ", text)
    text = text.replace("S&P 500", "NSE top-500 universe").replace("SPY", "NIFTY 500")
    lines = []
    for line in text.splitlines():
        if "finviz.com" in line:
            continue
        lines.append(line)
        if line.strip().startswith("## Finviz Charts"):
            lines.append("")
            lines.append(
                "Finviz charts cover US tickers only; use an NSE chart (e.g. Dhan) instead."
            )
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], add_help=True)
    parser.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    parser.add_argument("--universe-size", type=int, default=india_universe.DEFAULT_SIZE)
    parser.add_argument("--min-price", type=float, default=50.0)
    parser.add_argument("--min-traded-value-cr", type=float, default=10.0)
    parser.add_argument("--industry-lists", nargs="*", type=Path)
    args, passthrough = parser.parse_known_args(argv)

    panel = india_panel.load_panel(args.cache_dir)
    value = india_universe.wide(panel, "value")
    member = india_universe.liquidity_universe(value, size=args.universe_size, min_coverage=0.95)
    latest = member.index.max()
    members = member.columns[member.loc[latest]].tolist()
    # Membership is ranked on last month's data; drop members that did not trade on the
    # latest session (suspended/delisted mid-month) so no stale quote enters the screen.
    last_traded = panel.groupby("symbol")["date"].max()
    stale = [s for s in members if last_traded.get(s) != latest]
    members = [s for s in members if s not in stale]
    if stale:
        shown = ", ".join(stale[:20])
        print(f"Excluded {len(stale)} member(s) without a {latest:%Y-%m-%d} bar: {shown}")
    if not members:
        print("ERROR: no universe members for the latest session", file=sys.stderr)
        return 1
    sessions = sorted({d.date() for d in panel["date"].unique()})[-HISTORY_SESSIONS - 5 :]
    bench = nse_archive.load_index(args.cache_dir, sessions)
    bench = bench[bench["index"].str.upper() == BENCHMARK_INDEX].set_index("date")
    lists = args.industry_lists or [
        p
        for p in (
            args.cache_dir / "ind_niftytotalmarket_list.csv",
            args.cache_dir / "ind_nifty500list.csv",
        )
        if p.exists()
    ]
    industry = india_universe.load_industry_map(lists)
    min_value = args.min_traded_value_cr * 1e7
    client = IndiaPanelClient(panel, bench, members, industry, args.min_price, min_value)

    screen_vcp = _load_screener()

    screen_vcp.FMPClient = lambda api_key=None: client
    screen_vcp.pre_filter_stock = make_prefilter(args.min_price, min_value)
    if "--output-dir" not in passthrough:
        passthrough += ["--output-dir", str(Path("reports") / "india")]
    if "--universe" not in passthrough and "--full-sp500" not in passthrough:
        passthrough.append("--full-sp500")  # local data: evaluate every pre-filter pass
    out_dir = Path(passthrough[passthrough.index("--output-dir") + 1])
    started = time.time() - 1.0
    sys.argv = ["screen_vcp.py", *passthrough]
    screen_vcp.main()
    banner = BANNER.format(
        size=args.universe_size,
        month=latest.strftime("%Y-%m"),
        as_of=latest.strftime("%Y-%m-%d"),
        min_price=args.min_price,
        min_cr=args.min_traded_value_cr,
    )
    # Reports written by this run (by modification time, so a same-second overwrite counts).
    for path in sorted(
        p for p in glob.glob(str(out_dir / "vcp_screener_*")) if os.path.getmtime(p) >= started
    ):
        if path.endswith(".md"):
            text = Path(path).read_text(encoding="utf-8")
            Path(path).write_text(banner + localize_markdown(text), encoding="utf-8")
        name = Path(path).name.replace("vcp_screener_", "india_vcp_screener_", 1)
        os.replace(path, str(Path(path).with_name(name)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
