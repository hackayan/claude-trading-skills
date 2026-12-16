#!/usr/bin/env python3
"""NSE cash-equity charges (Dhan) and cost-aware long position sizing in rupees.

Charges come from ``references/india_equity_charges.json`` (dated, with sources).
Sizing is fixed-fractional: the planned loss if the stop fills, including
slippage on both legs and every charge on both legs, must not exceed
``account * risk_pct``. Shares are whole numbers (NSE cash equity has no
fractional shares). A stop is a plan, not a guarantee: a gap or an upper/lower
circuit can fill far beyond it, so the report also shows the loss for a gap of
``--gap-pct`` through the stop.

Usage:
    python3 india_costs.py charges --side buy --price 1520.5 --qty 40
    python3 india_costs.py size --account 500000 --risk-pct 1 --entry 1520 --stop 1450
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

RATES_PATH = Path(__file__).resolve().parents[1] / "references" / "india_equity_charges.json"
PRODUCTS = ("delivery", "intraday")


def load_rates(path: Path = RATES_PATH) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for product in PRODUCTS:
        if product not in data["products"]:
            raise ValueError(f"rates file lacks product {product!r}")
    return data


def _r(value: float, places: str) -> float:
    return float(Decimal(str(value)).quantize(Decimal(places), rounding=ROUND_HALF_UP))


def order_charges(side: str, product: str, price: float, qty: int, rates: dict) -> dict:
    """Charges for one executed order. ``side`` is 'buy' or 'sell'."""
    if side not in ("buy", "sell"):
        raise ValueError("side must be 'buy' or 'sell'")
    if product not in PRODUCTS:
        raise ValueError(f"product must be one of {PRODUCTS}")
    if not (math.isfinite(price) and price > 0) or qty < 0 or int(qty) != qty:
        raise ValueError("price must be positive and qty a non-negative whole number")
    p = rates["products"][product]
    value = price * qty
    if qty == 0:
        return {
            k: 0.0
            for k in (
                "turnover",
                "brokerage",
                "stt",
                "exchange",
                "sebi",
                "ipft",
                "stamp",
                "gst",
                "dp",
                "total",
            )
        }
    brokerage = value * p["brokerage"]["pct"] / 100
    if p["brokerage"]["cap_rupees"] > 0:
        brokerage = min(brokerage, p["brokerage"]["cap_rupees"])
    brokerage = _r(brokerage, "0.01")
    stt = _r(value * p["stt_pct"][side] / 100, "1")
    stamp = _r(value * p["stamp_pct"][side] / 100, "1")
    exchange = _r(value * p["exchange_txn_pct"] / 100, "0.01")
    sebi = _r(value * p["sebi_fee_pct"] / 100, "0.01")
    ipft = _r(value * p["ipft_pct"] / 100, "0.01")
    gst_rate = rates["gst_pct"] / 100
    gst = _r((brokerage + exchange + sebi + ipft) * gst_rate, "0.01")
    dp = 0.0
    if side == "sell" and p["dp_charge_rupees_per_sell"] > 0:
        dp = _r(p["dp_charge_rupees_per_sell"] * (1 + gst_rate), "0.01")
    total = _r(brokerage + stt + stamp + exchange + sebi + ipft + gst + dp, "0.01")
    return {
        "turnover": _r(value, "0.01"),
        "brokerage": brokerage,
        "stt": stt,
        "exchange": exchange,
        "sebi": sebi,
        "ipft": ipft,
        "stamp": stamp,
        "gst": gst,
        "dp": dp,
        "total": total,
    }


def round_trip_loss(
    entry: float, exit_price: float, qty: int, product: str, slippage_bps: float, rates: dict
) -> dict:
    """Loss (positive number) of buying at ``entry`` and selling at ``exit_price``."""
    fill_in = entry * (1 + slippage_bps / 10_000)
    fill_out = exit_price * (1 - slippage_bps / 10_000)
    buy = order_charges("buy", product, fill_in, qty, rates)
    sell = order_charges("sell", product, fill_out, qty, rates)
    price_loss = (fill_in - fill_out) * qty
    return {
        "fill_entry": round(fill_in, 4),
        "fill_exit": round(fill_out, 4),
        "price_loss": round(price_loss, 2),
        "charges": round(buy["total"] + sell["total"], 2),
        "loss": round(price_loss + buy["total"] + sell["total"], 2),
        "buy_charges": buy,
        "sell_charges": sell,
    }


def size_position(
    account: float,
    risk_pct: float,
    entry: float,
    stop: float,
    product: str = "delivery",
    slippage_bps: float = 10.0,
    max_position_pct: float | None = None,
    cash: float | None = None,
    gap_pct: float = 5.0,
    rates: dict | None = None,
) -> dict:
    """Largest whole-share long position whose all-in loss at the stop fits the budget."""
    rates = rates or load_rates()
    for name, val in (
        ("account", account),
        ("risk_pct", risk_pct),
        ("entry", entry),
        ("stop", stop),
    ):
        if not (math.isfinite(val) and val > 0):
            raise ValueError(f"{name} must be a positive finite number")
    if stop >= entry:
        raise ValueError("stop must be below entry for a long position")
    if not (math.isfinite(slippage_bps) and 0 <= slippage_bps < 1000):
        raise ValueError("slippage_bps must be between 0 and 1000")
    if risk_pct > 100:
        raise ValueError("risk_pct cannot exceed 100")
    if max_position_pct is not None and not (
        math.isfinite(max_position_pct) and 0 < max_position_pct <= 100
    ):
        raise ValueError("max_position_pct must be in (0, 100]")
    if cash is not None and not (math.isfinite(cash) and cash >= 0):
        raise ValueError("cash must be a non-negative finite number")
    if not (math.isfinite(gap_pct) and 0 <= gap_pct < 100):
        raise ValueError("gap_pct must be in [0, 100)")
    budget = account * risk_pct / 100
    per_share = entry * (1 + slippage_bps / 1e4) - stop * (1 - slippage_bps / 1e4)
    qty = int(budget // per_share)
    binding = "risk_budget"
    caps = []
    if max_position_pct is not None:
        caps.append(("max_position_pct", int(account * max_position_pct / 100 // entry)))
    available = account if cash is None else cash
    caps.append(("cash", int(available // (entry * (1 + slippage_bps / 1e4)))))
    for name, cap in caps:
        if cap < qty:
            qty, binding = cap, name

    # Charges are not linear (rounding, brokerage cap, DP flat fee), but both the all-in
    # loss and the cash needed grow with quantity, so binary-search the largest fit.
    def fits(n: int) -> tuple:
        loss = round_trip_loss(entry, stop, n, product, slippage_bps, rates)
        cash_needed = loss["buy_charges"]["total"] + loss["fill_entry"] * n
        return loss["loss"] <= budget, cash_needed <= available

    if qty > 0 and not all(fits(qty)):
        risk_ok, cash_ok = fits(qty)
        lo, hi = 0, qty
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if all(fits(mid)):
                lo = mid
            else:
                hi = mid - 1
        qty = lo
        binding = "risk_budget_after_costs" if not risk_ok else "cash_after_costs"
    result = {
        "product": product,
        "account": account,
        "risk_pct": risk_pct,
        "risk_budget": round(budget, 2),
        "entry": entry,
        "stop": stop,
        "slippage_bps_per_side": slippage_bps,
        "shares": qty,
        "binding_constraint": binding
        if qty > 0
        else (
            binding
            if binding in ("cash", "max_position_pct", "cash_after_costs")
            else "budget_too_small_for_one_share"
        ),
        "position_value": round(qty * entry, 2),
        "rates_verified_on": rates["verified_on"],
    }
    if qty > 0:
        at_stop = round_trip_loss(entry, stop, qty, product, slippage_bps, rates)
        stressed = round_trip_loss(entry, stop, qty, product, 2 * slippage_bps, rates)
        gap_exit = stop * (1 - gap_pct / 100)
        gapped = round_trip_loss(entry, gap_exit, qty, product, slippage_bps, rates)
        result.update(
            {
                "loss_at_stop": at_stop["loss"],
                "loss_at_stop_pct_of_account": round(at_stop["loss"] / account * 100, 3),
                "charges_round_trip": at_stop["charges"],
                "loss_at_stop_double_slippage": stressed["loss"],
                "gap_scenario": {
                    "gap_pct_through_stop": gap_pct,
                    "exit_price": round(gap_exit, 2),
                    "loss": gapped["loss"],
                    "loss_pct_of_account": round(gapped["loss"] / account * 100, 3),
                },
                "breakeven_exit": round(_breakeven(entry, qty, product, slippage_bps, rates), 2),
            }
        )
    return result


def _breakeven(entry, qty, product, slippage_bps, rates) -> float:
    """Exit price at which the round trip nets zero (bisection on the charge schedule)."""
    lo, hi = entry, entry * 1.5
    for _ in range(60):
        mid = (lo + hi) / 2
        if round_trip_loss(entry, mid, qty, product, slippage_bps, rates)["loss"] > 0:
            lo = mid
        else:
            hi = mid
    return hi


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NSE equity charges and cost-aware sizing (INR)")
    parser.add_argument("--rates", type=Path, default=RATES_PATH)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("charges", help="Charges for one order")
    c.add_argument("--side", choices=("buy", "sell"), required=True)
    c.add_argument("--product", choices=PRODUCTS, default="delivery")
    c.add_argument("--price", type=float, required=True)
    c.add_argument("--qty", type=int, required=True)
    s = sub.add_parser("size", help="Cost-aware position size for a long trade")
    s.add_argument("--account", type=float, required=True, help="Account equity in rupees")
    s.add_argument("--risk-pct", type=float, required=True)
    s.add_argument("--entry", type=float, required=True)
    s.add_argument("--stop", type=float, required=True)
    s.add_argument("--product", choices=PRODUCTS, default="delivery")
    s.add_argument("--slippage-bps", type=float, default=10.0)
    s.add_argument("--max-position-pct", type=float)
    s.add_argument("--cash", type=float, help="Cash available (default: account)")
    s.add_argument("--gap-pct", type=float, default=5.0)
    s.add_argument("--output", type=Path, help="Also write the JSON result here")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        rates = load_rates(args.rates)
        if args.command == "charges":
            result = order_charges(args.side, args.product, args.price, args.qty, rates)
        else:
            result = size_position(
                args.account,
                args.risk_pct,
                args.entry,
                args.stop,
                args.product,
                args.slippage_bps,
                args.max_position_pct,
                args.cash,
                args.gap_pct,
                rates,
            )
    except (ValueError, KeyError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2)
    print(text)
    if getattr(args, "output", None):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
