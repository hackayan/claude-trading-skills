#!/usr/bin/env python3
"""NIFTY trend and India VIX inputs for exposure-coach (NSE stand-ins for US-only skills).

exposure-coach weights a macro "regime" input (25%) and a "top_risk" input (20%) and
cuts its score when either is missing. Their US sources (macro-regime-detector,
market-top-detector) need US data, so this script writes two flat JSON inputs from
NSE's official index closes. Both rules are fixed in advance, use only data up to the
evaluation session, and are not fitted to this sample.

* Regime (NIFTY trend), the frozen market-state rule of the user's existing India
  paper lab, applied to the NIFTY 50 close: uptrend when close > 1.015 x SMA50 and
  SMA50 is higher than 10 sessions earlier; downtrend when close < 0.985 x SMA50 and
  SMA50 is lower than 10 sessions earlier; otherwise sideways. Scores follow the
  coach's own regime scale: uptrend 80, sideways 50, downtrend 20.
* Market stress (India VIX), in the top-risk slot: the percentile of the latest India
  VIX close among the previous 252 sessions (strictly earlier). top_risk_score =
  100 - percentile, so high volatility means a low (cautious) score, in the coach's
  convention (high = safe to be exposed). VIX measures expected volatility, not topping
  risk; it often peaks near lows. The label says what it is.

Usage:
    python3 build_india_regime.py --output-dir reports/india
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
import nse_archive  # noqa: E402

TREND_INDEX = "NIFTY 50"
VIX_INDEX = "INDIA VIX"
SMA_WINDOW, SLOPE_LAG, BAND = 50, 10, 0.015
VIX_WINDOW = 252
REGIME_SCORES = {"uptrend": 80, "sideways": 50, "downtrend": 20}


def nifty_trend(close: pd.Series) -> dict:
    """Classify the latest session with the frozen SMA50 band/slope rule."""
    close = close.dropna().sort_index()
    if len(close) < SMA_WINDOW + SLOPE_LAG:
        raise ValueError(f"need at least {SMA_WINDOW + SLOPE_LAG} closes, have {len(close)}")
    sma = close.rolling(SMA_WINDOW).mean()
    last, ma, ma_then = close.iloc[-1], sma.iloc[-1], sma.iloc[-1 - SLOPE_LAG]
    rising, falling = ma > ma_then, ma < ma_then
    if last > ma * (1 + BAND) and rising:
        state = "uptrend"
    elif last < ma * (1 - BAND) and falling:
        state = "downtrend"
    else:
        state = "sideways"
    return {
        "state": state,
        "close": round(float(last), 2),
        "sma50": round(float(ma), 2),
        "sma50_10_sessions_ago": round(float(ma_then), 2),
        "pct_vs_sma50": round(float(last / ma - 1) * 100, 2),
        "upper_band": round(float(ma * (1 + BAND)), 2),
        "lower_band": round(float(ma * (1 - BAND)), 2),
    }


def vix_stress(vix: pd.Series) -> dict:
    """Percentile of the latest India VIX among the previous 252 sessions."""
    vix = vix.dropna().sort_index()
    if len(vix) < VIX_WINDOW + 1:
        raise ValueError(f"need at least {VIX_WINDOW + 1} India VIX closes, have {len(vix)}")
    latest = float(vix.iloc[-1])
    history = vix.iloc[-1 - VIX_WINDOW : -1]
    pct = float((history < latest).mean() * 100)
    return {
        "latest": round(latest, 2),
        "percentile_vs_prior_252": round(pct, 1),
        "prior_252_median": round(float(history.median()), 2),
        "prior_252_p80": round(float(history.quantile(0.8)), 2),
        "above_prior_252_p80": bool(latest > history.quantile(0.8)),
    }


def build(index_frame: pd.DataFrame) -> tuple:
    names = index_frame["index"].str.upper()
    close = index_frame[names == TREND_INDEX].set_index("date")["close"]
    vix = index_frame[names == VIX_INDEX].set_index("date")["close"]
    if close.empty or vix.empty:
        raise ValueError("NIFTY 50 or India VIX closes missing from the index archive")
    as_of = min(close.dropna().index.max(), vix.dropna().index.max())
    close, vix = close.loc[:as_of], vix.loc[:as_of]
    trend = nifty_trend(close)
    stress = vix_stress(vix)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    regime = {
        "schema_version": "1.0",
        "source": "india-market-adapter/build_india_regime.py",
        "as_of": as_of.strftime("%Y-%m-%d"),
        "generated_at": stamp,
        "regime": f"nifty_{trend['state']}",
        "regime_score": REGIME_SCORES[trend["state"]],
        "method": (
            "NIFTY 50 close vs SMA50 +/-1.5% band and SMA50 change over 10 sessions "
            "(frozen India-lab market-state rule); uptrend 80, sideways 50, downtrend 20"
        ),
        "details": trend,
    }
    risk = {
        "schema_version": "1.0",
        "source": "india-market-adapter/build_india_regime.py",
        "as_of": as_of.strftime("%Y-%m-%d"),
        "generated_at": stamp,
        "signal": "india_vix_market_stress",
        "top_risk_score": int(round(100 - stress["percentile_vs_prior_252"])),
        "method": (
            "100 - percentile of the latest India VIX close among the previous 252 sessions; "
            "high volatility gives a low (cautious) score. Volatility stress, not a top detector."
        ),
        "details": stress,
    }
    return regime, risk


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="NIFTY trend and India VIX exposure inputs")
    parser.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=Path("reports") / "india")
    args = parser.parse_args(argv)
    sessions = nse_archive.sessions(args.cache_dir)[-(VIX_WINDOW + 80) :]
    if not sessions:
        print("ERROR: no cached sessions; run nse_archive.py first", file=sys.stderr)
        return 1
    frame = nse_archive.load_index(args.cache_dir, sessions)
    try:
        regime, risk = build(frame)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "india_regime.json").write_text(
        json.dumps(regime, indent=2), encoding="utf-8"
    )
    (args.output_dir / "india_vix_risk.json").write_text(
        json.dumps(risk, indent=2), encoding="utf-8"
    )
    print(
        f"{regime['as_of']}: {regime['regime']} (score {regime['regime_score']}); India VIX "
        f"{risk['details']['latest']} at percentile {risk['details']['percentile_vs_prior_252']} "
        f"of the prior 252 sessions (score {risk['top_risk_score']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
