"""Point-in-time daily features and breakout candidates for the NSE swing study.

Every value on row (symbol, t) uses only data up to and including session t; trades
built from a candidate on day t enter at the next session's open. Indicators run over
each stock's own traded sessions (adjusted prices from the panel).

Candidate = a stock that is
* in the point-in-time liquidity universe that month (top 500 by traded value),
* passing a Minervini-style trend template: close > SMA50 > SMA150 > SMA200, SMA200
  higher than 20 sessions earlier, close >= 1.3 x 52-week low and >= 0.75 x 52-week
  high, and a weighted relative-strength percentile >= 70 within the universe that day,
* closing above the highest high of the previous 20 sessions (the base), where the
  base depth (20-session high-low range / high) is <= 20%.

This is a transparent proxy for the vcp-screener's volatility-contraction setup, not
the screener itself; the screener's full scoring is evaluated forward by paper trading.
Looser/tighter variants (base depth, volume ratio, regime filter) are chosen later
by swing_brain.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RS_WEIGHTS = {63: 0.4, 126: 0.2, 189: 0.2, 252: 0.2}  # same as relative-strength-ranker
BASE_LEN = 20
MAX_BASE_DEPTH = 0.20
MIN_RS_PCT = 70.0


def _roll(g, col, n, how, min_periods=None):
    r = g[col].rolling(n, min_periods=min_periods or n)
    return getattr(r, how)().reset_index(level=0, drop=True)


def stock_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-stock rolling features on own traded sessions (sorted by symbol, date)."""
    p = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = p.groupby("symbol", sort=False)
    cols = ["date", "symbol", "open", "high", "low", "close", "volume", "value", "raw_close"]
    if "adj_mult" in p.columns:
        cols.append("adj_mult")  # lets forward paper trading rescale stored prices after a split
    out = p[cols].copy()
    out["sma20"] = _roll(g, "close", 20, "mean")
    out["sma50"] = _roll(g, "close", 50, "mean")
    out["sma150"] = _roll(g, "close", 150, "mean")
    out["sma200"] = _roll(g, "close", 200, "mean")
    out["sma200_prev20"] = out.groupby("symbol", sort=False)["sma200"].shift(20)
    out["high252"] = _roll(g, "high", 252, "max", min_periods=200)
    out["low252"] = _roll(g, "low", 252, "min", min_periods=200)
    # Base = the 20 sessions BEFORE today (shift 1), so today's close can break above it.
    prev_high = g["high"].shift(1)
    prev_low = g["low"].shift(1)
    tmp = pd.DataFrame({"symbol": p["symbol"], "ph": prev_high, "pl": prev_low})
    gt = tmp.groupby("symbol", sort=False)
    out["base_high"] = (
        gt["ph"].rolling(BASE_LEN, min_periods=BASE_LEN).max().reset_index(level=0, drop=True)
    )
    out["base_low"] = (
        gt["pl"].rolling(BASE_LEN, min_periods=BASE_LEN).min().reset_index(level=0, drop=True)
    )
    vol_prev = g["volume"].shift(1)
    tmpv = pd.DataFrame({"symbol": p["symbol"], "v": vol_prev})
    out["vol50"] = (
        tmpv.groupby("symbol", sort=False)["v"]
        .rolling(50, min_periods=40)
        .mean()
        .reset_index(level=0, drop=True)
    )
    tr = pd.concat(
        [
            p["high"] - p["low"],
            (p["high"] - g["close"].shift(1)).abs(),
            (p["low"] - g["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr20"] = (
        pd.DataFrame({"symbol": p["symbol"], "tr": tr})
        .groupby("symbol", sort=False)["tr"]
        .rolling(20)
        .mean()
        .reset_index(level=0, drop=True)
    )
    score = 0.0
    for n, w in RS_WEIGHTS.items():
        score = score + w * (p["close"] / g["close"].shift(n) - 1)
    out["rs_score"] = score
    out["gap_pct"] = p["open"] / g["close"].shift(1) - 1
    return out


def add_cross_section(feat: pd.DataFrame, member: pd.DataFrame) -> pd.DataFrame:
    """Universe membership and daily RS percentile among members (0-100)."""
    m = member.stack()
    m = m[m].reset_index()
    m.columns = ["date", "symbol", "member"]
    feat = feat.merge(m, on=["date", "symbol"], how="left")
    feat["member"] = feat["member"].fillna(False).astype(bool)
    in_u = feat["member"] & feat["rs_score"].notna()
    feat["rs_pct"] = np.nan
    feat.loc[in_u, "rs_pct"] = feat[in_u].groupby("date")["rs_score"].rank(pct=True) * 100
    return feat


def candidates(feat: pd.DataFrame) -> pd.DataFrame:
    f = feat
    trend = (
        (f["close"] > f["sma50"])
        & (f["sma50"] > f["sma150"])
        & (f["sma150"] > f["sma200"])
        & (f["sma200"] > f["sma200_prev20"])
        & (f["close"] >= 1.3 * f["low252"])
        & (f["close"] >= 0.75 * f["high252"])
        & (f["rs_pct"] >= MIN_RS_PCT)
    )
    depth = (f["base_high"] - f["base_low"]) / f["base_high"]
    breakout = f["close"] > f["base_high"]
    cand = f[f["member"] & trend & breakout & (depth <= MAX_BASE_DEPTH)].copy()
    cand["base_depth"] = depth[cand.index]
    cand["vol_ratio"] = cand["volume"] / cand["vol50"]
    return cand.reset_index(drop=True)


def regime_frame(breadth_csv: str, index_close: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """Daily market context known at each close (all causal)."""
    b = pd.read_csv(breadth_csv, parse_dates=["Date"]).set_index("Date")
    reg = pd.DataFrame(index=b.index)
    reg["breadth_ok"] = b["Breadth_Index_8MA"] > b["Breadth_Index_200MA"]
    reg["breadth_8ema"] = b["Breadth_Index_8MA"]
    nifty = index_close.sort_index()
    sma = nifty.rolling(50).mean()
    up = (nifty > sma * 1.015) & (sma > sma.shift(10))
    reg["nifty_up"] = up.reindex(reg.index).fillna(False)
    vix = vix.sort_index()
    pct = vix.rolling(253).apply(lambda w: (w[:-1] < w[-1]).mean() * 100, raw=True)
    reg["vix_pct"] = pct.reindex(reg.index)
    return reg
