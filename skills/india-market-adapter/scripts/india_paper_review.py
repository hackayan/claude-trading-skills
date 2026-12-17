#!/usr/bin/env python3
"""Weekly review of the forward paper ledger (read-only; no downloads, no orders).

Reads ``state/india/paper/ledger.json`` written by ``india_paper.py`` and the NSE index
cache, and writes ``reports/india/india_paper_weekly_<date>.md`` with:

* closed trades: count, win rate, mean R with a bootstrap 95% range (same method as
  ``swing_brain.trade_stats``), next to the walk-forward history's figures for the
  brain portfolio at base risk (the rules paper trading follows);
* the paper total R placed in a Monte Carlo band: the percentile among 10,000 block-
  bootstrapped histories of the same number of trades (monte_carlo.band_position);
* marked equity, return and largest drop since the start, against NIFTY 50 over the
  same sessions (closes; paper fills happen at the next open, so this is approximate);
* open positions and pending orders;
* whether the 30-closed-trade mark for judging the rules has been reached.

Usage:
    python3 india_paper_review.py --report-dir reports/india
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import monte_carlo  # noqa: E402
import nse_archive  # noqa: E402
from swing_brain import trade_stats  # noqa: E402

JUDGE_AT = 30
STATE = Path("state") / "india" / "paper"


def equity_series(ledger: dict) -> pd.Series:
    """Daily marked equity; the start day is the opening capital if not recorded."""
    rows = list(ledger.get("equity_history", []))
    start = ledger.get("started")
    if start and (not rows or rows[0]["date"] > start):
        rows.insert(0, {"date": start, "equity": ledger["capital"]})
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series({pd.Timestamp(r["date"]): float(r["equity"]) for r in rows}).sort_index()
    return s[~s.index.duplicated(keep="last")]


def nifty_closes(cache: Path, days: list) -> pd.Series:
    idx = nse_archive.load_index(cache, [d.date() for d in days])
    if idx.empty:
        return pd.Series(dtype=float)
    n = idx[idx["index"].str.upper() == "NIFTY 50"]
    return n.set_index(pd.to_datetime(n["date"]))["close"].sort_index()


def summarize(
    ledger: dict, nifty: pd.Series, history: dict | None, hist_r: np.ndarray | None = None
) -> dict:
    """``hist_r``: R of the walk-forward trades taken at base risk, in exit order, for the
    Monte Carlo band (monte_carlo.band_position)."""
    eq = equity_series(ledger)
    closed = pd.Series([p.get("r") for p in ledger.get("closed", [])], dtype=float)
    out = {
        "started": ledger.get("started"),
        "last_session": ledger.get("last_session"),
        "capital": ledger["capital"],
        "closed": trade_stats(closed),
        "open_positions": len(ledger.get("positions", [])),
        "pending_orders": len(ledger.get("pending", [])),
        "halted": bool(ledger.get("halted")),
        "realized_pnl": round(sum(p.get("pnl", 0.0) for p in ledger.get("closed", [])), 2),
        "judge_ready": int(closed.notna().sum()) >= JUDGE_AT,
    }
    if len(eq):
        out["equity"] = round(float(eq.iloc[-1]), 2)
        out["return_pct"] = round((eq.iloc[-1] / ledger["capital"] - 1) * 100, 2)
        out["max_drawdown_pct"] = round(float((eq / eq.cummax() - 1).min() * 100), 2)
        n = nifty.reindex(eq.index).dropna()
        if len(n) >= 2:
            out["nifty_return_pct"] = round((n.iloc[-1] / n.iloc[0] - 1) * 100, 2)
            out["nifty_from"] = n.index[0].strftime("%Y-%m-%d")
    if history:
        # Paper trading takes the brain's rules at base risk, so compare with that portfolio.
        out["history_portfolio_fills"] = history.get(
            "brain_equal_size_portfolio_fills"
        ) or history.get("brain_portfolio_fills")
    if hist_r is not None and len(hist_r) and closed.notna().any():
        out["mc_band"] = monte_carlo.band_position(hist_r, closed.dropna().to_numpy())
    return out


def render(s: dict, as_of: str) -> str:
    c = s["closed"]
    lines = [
        f"# NSE paper trading - weekly review ({as_of})",
        "",
        "Paper only; no orders. Rules: the swing brain's monthly selection (india_paper.py).",
        "",
        f"- Running since {s['started']}; last session {s['last_session']}.",
    ]
    if "equity" in s:
        nifty = (
            f"; NIFTY 50 {s['nifty_return_pct']:+.2f}% over the same sessions (closes)"
            if "nifty_return_pct" in s
            else ""
        )
        lines.append(
            f"- Equity Rs {s['equity']:,.0f} ({s['return_pct']:+.2f}% on Rs {s['capital']:,.0f}){nifty}; "
            f"largest drop {s['max_drawdown_pct']:.2f}%."
        )
    lines.append(
        f"- Open positions {s['open_positions']}, pending orders {s['pending_orders']}, realized "
        f"P&L Rs {s['realized_pnl']:,.0f}{'; NEW ENTRIES HALTED (20% yearly loss)' if s['halted'] else ''}."
    )
    lines += ["", "## Closed trades", ""]
    if c["trades"] == 0:
        lines.append("- None yet.")
    else:
        lines.append(
            f"- {c['trades']} closed; {c['win_rate_pct']}% winners; mean {c['mean_r']:+.3f}R "
            f"(95% range {c['mean_r_95ci'][0]:+.3f} to {c['mean_r_95ci'][1]:+.3f}R)."
        )
    h = s.get("history_portfolio_fills")
    if h:
        lines.append(
            f"- Walk-forward history for comparison (2021-2026, trades the portfolio took at base risk): "
            f"{h['trades']} trades, {h['win_rate_pct']}% winners, mean {h['mean_r']:+.3f}R "
            f"(95% range {h['mean_r_95ci'][0]:+.3f} to {h['mean_r_95ci'][1]:+.3f}R)."
        )
    band = s.get("mc_band")
    if s.get("mc_band_note"):
        lines.append(f"- {s['mc_band_note']}")
    if band:
        lines.append(
            f"- Monte Carlo band: after {band['trades']} trades the paper total is {band['cum_r']:+.2f}R, "
            f"at the {band['percentile']:.0f}th percentile of 10,000 resampled histories "
            f"(5-95%: {band['band_p5']:+.2f} to {band['band_p95']:+.2f}R; median {band['band_p50']:+.2f}R)."
        )
    b30 = s.get("mc_band_30")
    if b30 and not band:
        lines.append(
            f"- Monte Carlo expectation after 30 closed trades: median {b30['p50']:+.2f}R, "
            f"5-95% {b30['p5']:+.2f} to {b30['p95']:+.2f}R; {b30['p_negative']:.0%} of resampled "
            "histories are below zero, so a negative start alone is not evidence against the rules."
        )
    lines += ["", "## Verdict", ""]
    if s["judge_ready"]:
        verdict = "The 30-closed-trade mark is reached: compare the paper mean R and its range with the history above."
        below_band = band is not None and band["percentile"] < 5
        if h and c["trades"]:
            lo, hi = c["mean_r_95ci"]
            if hi < h["mean_r_95ci"][0] or below_band:
                verdict += " Paper results are BELOW the historical range: the rules may have stopped working."
            elif lo > 0:
                verdict += " The paper range is above zero: the edge has held so far."
            else:
                verdict += " The paper range still includes zero: no conclusion yet."
        lines.append(f"- {verdict}")
    else:
        lines.append(
            f"- {c['trades']} of {JUDGE_AT} closed trades: too few to judge the rules; keep paper trading."
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Weekly review of the NSE paper ledger")
    ap.add_argument("--state-dir", type=Path, default=STATE)
    ap.add_argument("--report-dir", type=Path, default=Path("reports") / "india")
    ap.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    args = ap.parse_args(argv)
    path = args.state_dir / "ledger.json"
    if not path.exists():
        print(f"ERROR: no paper ledger at {path}; run india_paper.py first", file=sys.stderr)
        return 1
    ledger = json.loads(path.read_text(encoding="utf-8"))
    eq = equity_series(ledger)
    nifty = nifty_closes(args.cache_dir, list(eq.index)) if len(eq) else pd.Series(dtype=float)
    hist_path = args.report_dir / "swing_brain_result.json"
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else None
    fills_path = args.report_dir / "swing_brain_equal_fills.csv"
    hist_r = monte_carlo._r_in_exit_order(fills_path) if fills_path.exists() else None
    s = summarize(ledger, nifty, history, hist_r)
    mc_path = args.report_dir / "monte_carlo.json"
    if mc_path.exists():
        mc = json.loads(mc_path.read_text(encoding="utf-8"))
        s["mc_band_30"] = mc.get("paper_band", {}).get("30")
    if hist_r is None:
        s["mc_band_note"] = (
            f"Monte Carlo band unavailable: {fills_path} is missing (run swing_brain.py)."
        )
    as_of = date.today().isoformat()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    out = args.report_dir / f"india_paper_weekly_{as_of}.md"
    out.write_text(render(s, as_of), encoding="utf-8")
    (args.report_dir / "india_paper_weekly.json").write_text(
        json.dumps(s, indent=2, default=str), encoding="utf-8"
    )
    print(f"Weekly paper review -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
