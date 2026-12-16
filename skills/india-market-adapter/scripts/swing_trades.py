"""Simulate each breakout candidate as a trade, under several fixed exit rules.

Entry: the next traded session's open after the signal close (end-of-day decision).
Skipped when that open is more than ``MAX_CHASE`` above the base high (no chasing).
Initial stop: the base low, but never more than ``MAX_STOP`` below the entry.
Stops fill at the stop price, or at the open when the session opens through it.
When a stop and a target are both touched in one session the stop is assumed
(conservative). Every trade is capped at ``MAX_HOLD`` sessions (counting the entry
session); a trail signal on that last session exits at its close, not the next open.

Exit rules (variants the brain can choose between):
* ``trail50``: sell at the next open after a close below the 50-session SMA;
* ``trail20``: sell at the next open after a close below the 20-session SMA;
* ``time20``:  sell at the close of the 20th session counting the entry session;
* ``target2R``: sell at entry + 2R (the open if it gaps above), else the stop.

Costs: Dhan delivery charges from india_costs.py for a Rs 1 lakh reference trade
(proportional STT, stamp, exchange, SEBI, IPFT, GST plus the flat DP charge), and
``SLIPPAGE_BPS`` on each side. Results are per trade, before position sizing.
"""

from __future__ import annotations

import india_costs
import numpy as np
import pandas as pd

MAX_CHASE = 0.05
MAX_STOP = 0.08
MAX_HOLD = 60
SLIPPAGE_BPS = 10.0
EXITS = ("trail50", "trail20", "time20", "target2R")
REFERENCE_TRADE = 100_000.0


def cost_fraction(rates: dict | None = None) -> float:
    """Round-trip charges as a fraction of a Rs 1 lakh delivery trade (no slippage)."""
    rates = rates or india_costs.load_rates()
    qty = 1000
    price = REFERENCE_TRADE / qty
    buy = india_costs.order_charges("buy", "delivery", price, qty, rates)["total"]
    sell = india_costs.order_charges("sell", "delivery", price, qty, rates)["total"]
    return (buy + sell) / REFERENCE_TRADE


def _simulate_one(o, h, lo, c, sma20, sma50, i, exit_rule, entry, stop):
    """Return (exit_index, exit_price, reason) walking forward from entry bar i."""
    risk = entry - stop
    target = entry + 2 * risk
    n = len(c)
    last = min(i + MAX_HOLD - 1, n - 1)
    pending_exit = False
    for j in range(i, last + 1):
        if pending_exit:
            return j, o[j], "trail_exit"
        if j > i and o[j] <= stop:
            return j, o[j], "stop_gap"
        if lo[j] <= stop:
            return j, stop, "stop"
        if exit_rule == "target2R":
            if j > i and o[j] >= target:
                return j, o[j], "target_gap"
            if h[j] >= target:
                return j, target, "target"
        if exit_rule == "time20" and j - i + 1 >= 20:
            return j, c[j], "time"
        if exit_rule == "trail50" and not np.isnan(sma50[j]) and c[j] < sma50[j]:
            pending_exit = True
        if exit_rule == "trail20" and not np.isnan(sma20[j]) and c[j] < sma20[j]:
            pending_exit = True
    if last < n - 1 or j - i + 1 >= MAX_HOLD:
        return last, c[last], "max_hold"
    return last, c[last], "open"  # still running at the end of the data


def simulate(feat: pd.DataFrame, cand: pd.DataFrame, exits=EXITS) -> pd.DataFrame:
    """One row per (candidate, exit rule) with entry/exit, R and net return."""
    frac = cost_fraction()
    slip = SLIPPAGE_BPS / 10_000
    rows = []
    feat = feat.sort_values(["symbol", "date"]).reset_index(drop=True)
    pos = {
        (s, d): k
        for k, (s, d) in enumerate(zip(feat["symbol"].to_numpy(), feat["date"].to_numpy()))
    }
    arrays = {}
    for sym, g in feat.groupby("symbol", sort=False):
        arrays[sym] = (
            g.index[0],
            g["open"].to_numpy(),
            g["high"].to_numpy(),
            g["low"].to_numpy(),
            g["close"].to_numpy(),
            g["sma20"].to_numpy(),
            g["sma50"].to_numpy(),
            g["date"].to_numpy(),
        )
    for r in cand.itertuples(index=False):
        start, o, h, lo, c, s20, s50, dates = arrays[r.symbol]
        k = pos[(r.symbol, np.datetime64(r.date))] - start
        i = k + 1
        if i >= len(c):
            continue  # signal on the last available session: no entry bar yet
        entry = o[i]
        if entry > r.base_high * (1 + MAX_CHASE):
            rows.append({"symbol": r.symbol, "signal_date": r.date, "status": "skipped_chase"})
            continue
        stop = max(r.base_low, entry * (1 - MAX_STOP))
        if stop >= entry:
            rows.append({"symbol": r.symbol, "signal_date": r.date, "status": "skipped_no_risk"})
            continue
        fill_in = entry * (1 + slip)
        for rule in exits:
            j, px, reason = _simulate_one(o, h, lo, c, s20, s50, i, rule, entry, stop)
            fill_out = px * (1 - slip)
            ret = fill_out / fill_in - 1 - frac
            r_mult = (fill_out - fill_in - frac * fill_in) / (entry - stop)
            rows.append(
                {
                    "symbol": r.symbol,
                    "signal_date": r.date,
                    "entry_date": pd.Timestamp(dates[i]),
                    "exit_date": pd.Timestamp(dates[j]),
                    "exit_rule": rule,
                    "entry": entry,
                    "stop": stop,
                    "exit": px,
                    "reason": reason,
                    "hold": int(j - i + 1),
                    "ret_net": ret,
                    "r_net": r_mult,
                    "status": "open" if reason == "open" else "closed",
                }
            )
    return pd.DataFrame(rows)
