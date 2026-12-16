#!/usr/bin/env python3
"""Offline review of an NSE equity portfolio in rupees (no orders, no recommendations).

Input is either a Dhan holdings snapshot (``dhan_holdings.py``) or a CSV with
columns ``symbol,quantity,avg_cost`` (optional ``price``). Each holding is marked
at the latest NSE close in the adjusted panel when available (the as-of session
is reported), otherwise at the supplied price. Note: avg_cost is the broker's
unadjusted purchase price; P&L uses the unadjusted (raw) NSE close for that reason.

The review reports weights, unrealized P&L, NSE-industry concentration, and per
holding: distance from the 52-week high, position versus the 200-session average,
and 20-session median traded value as a liquidity check. Flags use explicit,
configurable limits; they are review prompts, not trade instructions.

Usage:
    python3 india_portfolio_review.py --dhan-json state/india/dhan_holdings_2026-12-15.json
    python3 india_portfolio_review.py --csv my_holdings.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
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

DEFAULT_MAX_POSITION_PCT = 10.0
DEFAULT_MAX_INDUSTRY_PCT = 30.0
DEFAULT_MIN_TRADED_VALUE = 1e7  # Rs 1 crore median per session


def read_csv_holdings(path: Path) -> list:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        need = {"symbol", "quantity", "avg_cost"}
        if not need <= set(reader.fieldnames or []):
            raise ValueError(f"CSV needs columns {sorted(need)} (optional: price)")
        for i, raw in enumerate(reader, start=2):
            symbol = (raw.get("symbol") or "").strip().upper()
            try:
                qty = float(raw["quantity"])
                cost = float(raw["avg_cost"])
                price = float(raw["price"]) if (raw.get("price") or "").strip() else None
            except ValueError as exc:
                raise ValueError(f"row {i}: non-numeric quantity/avg_cost/price") from exc
            if not symbol or qty <= 0 or int(qty) != qty or cost <= 0:
                raise ValueError(
                    f"row {i}: need a symbol, whole positive quantity, positive avg_cost"
                )
            rows.append({"symbol": symbol, "quantity": int(qty), "avg_cost": cost, "price": price})
    return rows


def read_dhan_holdings(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for h in data.get("holdings", []):
        if h.get("totalQty", 0) <= 0:
            continue
        rows.append(
            {
                "symbol": h["symbol"].upper(),
                "quantity": int(h["totalQty"]),
                "avg_cost": h.get("avgCostPrice"),
                "price": h.get("lastTradedPrice"),
            }
        )
    return rows


def market_context(panel: pd.DataFrame | None, symbols: list) -> tuple:
    """Per-symbol latest raw close, 52w-high distance, 200-SMA position, liquidity."""
    if panel is None or panel.empty:
        return {}, None
    sub = panel[panel["symbol"].isin(symbols)].sort_values(["symbol", "date"])
    last_session = panel["date"].max()
    # Symbols whose history was split at an unexplained price break (SYMBOL~YYYYMMDD).
    broken = {s.split("~")[0] for s in panel["symbol"].unique() if "~" in s}
    out = {}
    for symbol, g in sub.groupby("symbol"):
        latest = g.iloc[-1]
        tail = g.tail(252)
        sma200 = g["close"].tail(200).mean() if len(g) >= 200 else math.nan
        out[symbol] = {
            "as_of": latest["date"].strftime("%Y-%m-%d"),
            "stale": bool(latest["date"] < last_session),
            "raw_close": float(latest["raw_close"]),
            "pct_below_52w_high": round((1 - latest["close"] / tail["high"].max()) * 100, 2),
            "above_sma200": None if math.isnan(sma200) else bool(latest["close"] > sma200),
            "median_traded_value_20": float(g["value"].tail(20).median()),
            "history_sessions": int(len(g)),
            "history_truncated_by_break": symbol in broken,
        }
    return out, last_session


def review(
    holdings: list,
    context: dict,
    industry: pd.Series,
    max_position_pct: float = DEFAULT_MAX_POSITION_PCT,
    max_industry_pct: float = DEFAULT_MAX_INDUSTRY_PCT,
    min_traded_value: float = DEFAULT_MIN_TRADED_VALUE,
) -> dict:
    rows, flags = [], []
    for h in holdings:
        ctx = context.get(h["symbol"])
        if ctx and not ctx["stale"]:
            price, price_source = ctx["raw_close"], f"NSE close {ctx['as_of']}"
        elif h.get("price"):
            price, price_source = float(h["price"]), "supplied price"
        else:
            price, price_source = None, "unavailable"
        value = price * h["quantity"] if price else None
        cost = h["avg_cost"] * h["quantity"] if h.get("avg_cost") else None
        rows.append(
            {
                "symbol": h["symbol"],
                "quantity": h["quantity"],
                "avg_cost": h.get("avg_cost"),
                "price": price,
                "price_source": price_source,
                "value": round(value, 2) if value is not None else None,
                "unrealized_pnl": round(value - cost, 2) if value is not None and cost else None,
                "unrealized_pnl_pct": round((value / cost - 1) * 100, 2)
                if value is not None and cost
                else None,
                "industry": industry.get(h["symbol"], "Unclassified"),
                **(
                    {
                        k: ctx[k]
                        for k in (
                            "pct_below_52w_high",
                            "above_sma200",
                            "median_traded_value_20",
                            "history_truncated_by_break",
                        )
                    }
                    if ctx
                    else {}
                ),
            }
        )
    valued = [r for r in rows if r["value"] is not None]
    total = sum(r["value"] for r in valued)
    for r in rows:
        r["weight_pct"] = (
            round(r["value"] / total * 100, 2) if r["value"] is not None and total else None
        )
        if r["weight_pct"] is not None and r["weight_pct"] > max_position_pct:
            flags.append(f"{r['symbol']}: weight {r['weight_pct']}% exceeds {max_position_pct}%")
        if (
            r.get("median_traded_value_20") is not None
            and r["median_traded_value_20"] < min_traded_value
        ):
            flags.append(
                f"{r['symbol']}: 20-session median traded value Rs "
                f"{r['median_traded_value_20']:,.0f} is below Rs {min_traded_value:,.0f}"
            )
        if r["price"] is None:
            flags.append(f"{r['symbol']}: no price; excluded from weights")
        if r.get("history_truncated_by_break"):
            flags.append(
                f"{r['symbol']}: price history restarts after an unexplained break; "
                "52-week and SMA200 figures use the shorter segment"
            )
    by_industry: dict = {}
    for r in valued:
        by_industry[r["industry"]] = by_industry.get(r["industry"], 0.0) + r["value"]
    industry_pct = (
        {
            k: round(v / total * 100, 2)
            for k, v in sorted(by_industry.items(), key=lambda kv: -kv[1])
        }
        if total
        else {}
    )
    for name, pct in industry_pct.items():
        if pct > max_industry_pct:
            flags.append(f"industry {name}: {pct}% exceeds {max_industry_pct}%")
    weights = sorted((r["weight_pct"] for r in rows if r["weight_pct"] is not None), reverse=True)
    pnl = [r["unrealized_pnl"] for r in rows if r["unrealized_pnl"] is not None]
    return {
        "currency": "INR",
        "holdings_count": len(rows),
        "gross_value": round(total, 2),
        "unrealized_pnl": round(sum(pnl), 2) if pnl else None,
        "top5_weight_pct": round(sum(weights[:5]), 2),
        "herfindahl": round(sum((w / 100) ** 2 for w in weights), 4),
        "industry_weights_pct": industry_pct,
        "positions": sorted(rows, key=lambda r: -(r["value"] or 0)),
        "flags": flags,
        "limits": {
            "max_position_pct": max_position_pct,
            "max_industry_pct": max_industry_pct,
            "min_median_traded_value": min_traded_value,
        },
    }


def render_markdown(result: dict, as_of: str | None) -> str:
    lines = [
        "# NSE portfolio review (offline, INR)",
        "",
        f"Market data as of: {as_of or 'unavailable'}; generated {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"- Holdings: {result['holdings_count']}; gross value Rs {result['gross_value']:,.2f}",
        f"- Unrealized P&L: {'Rs {:,.2f}'.format(result['unrealized_pnl']) if result['unrealized_pnl'] is not None else 'unavailable'}",
        f"- Top-5 weight {result['top5_weight_pct']}%; Herfindahl {result['herfindahl']}",
        "",
        "| Symbol | Qty | Avg cost | Price | Value | Weight % | P&L % | Below 52w high % | Above SMA200 | Industry |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["positions"]:
        lines.append(
            f"| {r['symbol']} | {r['quantity']} | {r['avg_cost']} | {r['price']} | {r['value']} | "
            f"{r['weight_pct']} | {r['unrealized_pnl_pct']} | {r.get('pct_below_52w_high', '')} | "
            f"{r.get('above_sma200', '')} | {r['industry']} |"
        )
    lines += ["", "## Industry weights", ""]
    lines += [f"- {k}: {v}%" for k, v in result["industry_weights_pct"].items()]
    lines += ["", "## Review flags", ""]
    lines += [f"- {f}" for f in result["flags"]] or ["- none"]
    lines += [
        "",
        "## Limitations",
        "",
        "- Review prompts only; no orders and no buy/sell recommendations.",
        "- Prices are end-of-day NSE closes (or the supplied/broker price when the close is missing).",
        "- Industry labels are NSE's current classification from the Nifty constituent lists.",
        "- Cash, F&O positions, taxes and dividends are not included.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Offline NSE portfolio review (INR)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dhan-json", type=Path)
    src.add_argument("--csv", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    parser.add_argument("--industry-lists", nargs="*", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("reports") / "india")
    parser.add_argument("--max-position-pct", type=float, default=DEFAULT_MAX_POSITION_PCT)
    parser.add_argument("--max-industry-pct", type=float, default=DEFAULT_MAX_INDUSTRY_PCT)
    args = parser.parse_args(argv)
    try:
        holdings = (
            read_dhan_holdings(args.dhan_json) if args.dhan_json else read_csv_holdings(args.csv)
        )
    except (ValueError, KeyError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    try:
        panel = india_panel.load_panel(args.cache_dir)
    except FileNotFoundError as exc:
        print(f"WARN: {exc}; using supplied prices only", file=sys.stderr)
        panel = None
    lists = args.industry_lists or [
        p
        for p in (
            args.cache_dir / "ind_niftytotalmarket_list.csv",
            args.cache_dir / "ind_nifty500list.csv",
        )
        if p.exists()
    ]
    industry = india_universe.load_industry_map(lists)
    context, last = market_context(panel, [h["symbol"] for h in holdings])
    result = review(holdings, context, industry, args.max_position_pct, args.max_industry_pct)
    as_of = last.strftime("%Y-%m-%d") if last is not None else None
    result["market_data_as_of"] = as_of
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / f"india_portfolio_review_{datetime.now():%Y-%m-%d}"
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    stem.with_suffix(".md").write_text(render_markdown(result, as_of), encoding="utf-8")
    print(f"Review written to {stem}.md and .json ({len(result['flags'])} flag(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
