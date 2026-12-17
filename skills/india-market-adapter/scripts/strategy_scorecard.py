#!/usr/bin/env python3
"""Risk-adjusted scorecard for the NSE swing strategies (analysis only; no orders).

Answers "is the strategy actually profitable once its risk is counted?" for the
out-of-sample walk-forward curves written by ``swing_brain.py``, next to NIFTY 50:

* Sharpe ratio on returns in excess of a risk-free rate (default 6.5% a year, a bank
  fixed deposit): mean excess daily return / standard deviation, x sqrt(252).
* Sortino ratio: the same excess return over the downside deviation only (days below
  the risk-free rate), so fast gains are not penalised. Reading often quoted by brokers:
  below 1 weak, 1-2 good, above 2 excellent; treat it as a rule of thumb.
* Calmar ratio (CAGR / maximum drawdown), the longest time under water (peak to new
  peak) and the current drawdown.
* Trade figures from the trades the portfolio actually took: trades per month, win
  rate, average win and loss (% of position and R), payoff ratio, expectancy.

A single ratio from six years of data is uncertain, so the Sharpe and Sortino ratios
carry 90% intervals from a stationary block bootstrap of the daily returns (mean block
20 sessions; monte_carlo.stationary_bootstrap). A strategy is only called better than
NIFTY when the bootstrap shows it ahead in at least 90% of resamples drawn jointly.

Usage:
    python3 strategy_scorecard.py --report-dir reports/india
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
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

TRADING_DAYS = 252
BANDS = ((1.0, "weak"), (2.0, "good"), (math.inf, "excellent"))


def daily_rf(annual_pct: float) -> float:
    return (1 + annual_pct / 100) ** (1 / TRADING_DAYS) - 1


def sharpe(r: np.ndarray, rf_d: float) -> float:
    ex = r - rf_d
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def sortino(r: np.ndarray, rf_d: float) -> float:
    ex = r - rf_d
    dd = math.sqrt(float(np.mean(np.minimum(ex, 0.0) ** 2)))
    return float(ex.mean() / dd * math.sqrt(TRADING_DAYS)) if dd > 0 else float("nan")


def band(x: float) -> str:
    if x != x:
        return "n/a"
    for limit, name in BANDS:
        if x < limit:
            return name
    return "excellent"


def drawdown_stats(equity: pd.Series) -> dict:
    """Max drawdown, longest stretch under water (calendar days) and current drawdown."""
    peak = equity.cummax()
    dd = equity / peak - 1
    longest, start, last_peak = 0, None, equity.index[0]
    for day, value in dd.items():
        if value >= 0:
            if start is not None:  # recovered: count from the peak before the fall
                longest = max(longest, (day - start).days)
                start = None
            last_peak = day
        elif start is None:
            start = last_peak
    open_days = (equity.index[-1] - start).days if start is not None else 0
    return {
        "max_drawdown_pct": round(float(dd.min()) * 100, 2),
        "longest_underwater_days": int(max(longest, open_days)),
        "current_drawdown_pct": round(float(dd.iloc[-1]) * 100, 2),
        "still_underwater_days": int(open_days),
    }


def curve_stats(equity: pd.Series, rf_pct: float) -> dict:
    r = equity.pct_change().dropna().to_numpy()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1
    rf_d = daily_rf(rf_pct)
    out = {
        "start": equity.index[0].strftime("%Y-%m-%d"),
        "end": equity.index[-1].strftime("%Y-%m-%d"),
        "cagr_pct": round(cagr * 100, 2),
        "volatility_pct": round(float(r.std(ddof=1) * math.sqrt(TRADING_DAYS)) * 100, 2),
        "sharpe": round(sharpe(r, rf_d), 2),
        "sortino": round(sortino(r, rf_d), 2),
        **drawdown_stats(equity),
    }
    out["sortino_band"] = band(out["sortino"])
    out["calmar"] = (
        round(cagr * 100 / abs(out["max_drawdown_pct"]), 2) if out["max_drawdown_pct"] else None
    )
    return out


def trade_stats(fills: pd.DataFrame, months: float) -> dict:
    if fills.empty:
        return {"trades": 0}
    ret = fills["exit"] / fills["entry"] - 1  # gross price move of each position
    r = fills["r_net"]
    wins, losses = r[r > 0], r[r <= 0]
    avg_w = float(ret[r > 0].mean()) if len(wins) else float("nan")
    avg_l = float(ret[r <= 0].mean()) if len(losses) else float("nan")
    return {
        "trades": int(len(r)),
        "trades_per_month": round(len(r) / months, 1) if months > 0 else None,
        "win_rate_pct": round(float((r > 0).mean()) * 100, 1),
        "avg_win_pct": round(avg_w * 100, 2),
        "avg_loss_pct": round(avg_l * 100, 2),
        "avg_win_r": round(float(wins.mean()), 2) if len(wins) else None,
        "avg_loss_r": round(float(losses.mean()), 2) if len(losses) else None,
        "payoff_ratio": round(float(wins.mean() / -losses.mean()), 2)
        if len(wins) and len(losses)
        else None,
        "expectancy_r": round(float(r.mean()), 3),
    }


def bootstrap(
    rets: pd.DataFrame, rf_pct: float, sims: int, mean_block: float, seed: int, benchmark: str
) -> dict:
    """90% intervals of Sharpe and Sortino, and how often each beats the benchmark."""
    rng = np.random.default_rng(seed)
    x = rets.to_numpy()
    rf_d = daily_rf(rf_pct)
    shp = np.empty((sims, x.shape[1]))
    srt = np.empty((sims, x.shape[1]))
    done = 0
    while done < sims:
        b = min(500, sims - done)
        idx = monte_carlo.stationary_bootstrap(len(x), len(x), b, mean_block, rng)
        for k in range(x.shape[1]):
            paths = x[:, k][idx] - rf_d
            sd = paths.std(axis=1, ddof=1)
            dd = np.sqrt(np.mean(np.minimum(paths, 0.0) ** 2, axis=1))
            m = paths.mean(axis=1)
            shp[done : done + b, k] = m / sd * math.sqrt(TRADING_DAYS)
            srt[done : done + b, k] = m / dd * math.sqrt(TRADING_DAYS)
        done += b
    out = {}
    j = list(rets.columns).index(benchmark)
    for k, name in enumerate(rets.columns):
        row = {
            "sharpe_90pct": [round(float(np.percentile(shp[:, k], q)), 2) for q in (5, 95)],
            "sortino_90pct": [round(float(np.percentile(srt[:, k], q)), 2) for q in (5, 95)],
        }
        if k != j:
            row["p_sortino_above_benchmark"] = round(float((srt[:, k] > srt[:, j]).mean()), 3)
        out[name] = row
    return out


def _curve(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return df["equity"].astype(float)


def render(res: dict) -> str:
    rf = res["settings"]["risk_free_pct"]
    lines = [
        f"# Strategy scorecard - risk-adjusted ({res['data_to']})",
        "",
        f"Out-of-sample walk-forward results; risk-free rate {rf}% a year (bank fixed deposit). "
        "Analysis only.",
        "",
        "| Strategy | CAGR | Volatility | Sharpe (90% range) | Sortino (90% range) | Reading | Calmar | Max DD | Longest under water | Now |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in res["curves"].items():
        b = res["bootstrap"][name]
        lines.append(
            f"| {name} | {c['cagr_pct']}% | {c['volatility_pct']}% | {c['sharpe']} ({b['sharpe_90pct'][0]} to {b['sharpe_90pct'][1]}) | "
            f"{c['sortino']} ({b['sortino_90pct'][0]} to {b['sortino_90pct'][1]}) | {c['sortino_band']} | {c['calmar']} | "
            f"{c['max_drawdown_pct']}% | {c['longest_underwater_days']} days | {c['current_drawdown_pct']}% |"
        )
    lines += ["", "## Versus NIFTY 50 (bootstrap, same resampled days)", ""]
    for name, b in res["bootstrap"].items():
        if "p_sortino_above_benchmark" in b:
            p = b["p_sortino_above_benchmark"]
            verdict = "better than NIFTY 50" if p >= 0.9 else "not shown to be better than NIFTY 50"
            lines.append(f"- {name}: Sortino above NIFTY 50 in {p:.0%} of resamples: {verdict}.")
    lines += [
        "",
        "## Trades the portfolio took",
        "",
        "| Strategy | Trades | Per month | Win rate | Avg win | Avg loss | Payoff (R) | Expectancy |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, t in res["trades"].items():
        if t.get("trades"):
            lines.append(
                f"| {name} | {t['trades']} | {t['trades_per_month']} | {t['win_rate_pct']}% | {t['avg_win_pct']}% ({t['avg_win_r']}R) | "
                f"{t['avg_loss_pct']}% ({t['avg_loss_r']}R) | {t['payoff_ratio']} | {t['expectancy_r']:+}R |"
            )
    lines += [
        "",
        "## How to read it",
        "",
        "- Sharpe counts all volatility; Sortino counts only falls below the risk-free rate, so it does not penalise fast gains.",
        "- Sortino bands (below 1 weak, 1-2 good, above 2 excellent) are a rule of thumb; the 90% range shows how uncertain six years of data leave the number.",
        "- A low win rate is fine when the payoff ratio is high: what matters is a positive expectancy per trade and a drawdown you could sit through.",
        "- Past results do not predict future ones; the paper ledger is the forward check.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Risk-adjusted scorecard for the NSE swing strategies")
    ap.add_argument("--report-dir", type=Path, default=Path("reports") / "india")
    ap.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    ap.add_argument("--risk-free", type=float, default=6.5, help="annual risk-free rate, percent")
    ap.add_argument("--sims", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--block-days", type=float, default=20.0)
    args = ap.parse_args(argv)
    rd = args.report_dir
    need = ["swing_brain_equal_equity.csv", "swing_static_equity.csv", "swing_brain_result.json"]
    missing = [n for n in need if not (rd / n).exists()]
    if missing:
        print(f"ERROR: missing {missing} in {rd}; run swing_brain.py first", file=sys.stderr)
        return 1
    if args.sims < 200:
        print("ERROR: --sims must be at least 200", file=sys.stderr)
        return 1
    wf = json.loads((rd / "swing_brain_result.json").read_text(encoding="utf-8"))
    brain, static = (
        _curve(rd / "swing_brain_equal_equity.csv"),
        _curve(rd / "swing_static_equity.csv"),
    )
    nifty = monte_carlo._nifty(args.cache_dir, brain.index)
    names = {"Brain, equal size (paper rules)": brain, "Static default": static, "NIFTY 50": nifty}
    frame = pd.concat(names, axis=1).dropna()
    if len(frame) < 60:
        print("ERROR: fewer than 60 common sessions", file=sys.stderr)
        return 1
    # ratios on each full curve (same span as swing_brain.perf); bootstrap on common sessions
    curves = {n: curve_stats(s.dropna(), args.risk_free) for n, s in names.items()}
    rets = frame.pct_change().dropna()
    months = (frame.index[-1] - frame.index[0]).days / 30.44
    trades = {}
    for name, f in (
        ("Brain, equal size (paper rules)", "swing_brain_equal_fills.csv"),
        ("Static default", "swing_static_fills.csv"),
    ):
        p = rd / f
        trades[name] = trade_stats(pd.read_csv(p), months) if p.exists() else {"trades": 0}
    res = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_to": wf.get("data_to"),
        "settings": {
            "risk_free_pct": args.risk_free,
            "sims": args.sims,
            "seed": args.seed,
            "block_days": args.block_days,
        },
        "curves": curves,
        "bootstrap": bootstrap(
            rets, args.risk_free, args.sims, args.block_days, args.seed, "NIFTY 50"
        ),
        "trades": trades,
    }
    (rd / "strategy_scorecard.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (rd / "strategy_scorecard.md").write_text(render(res), encoding="utf-8")
    print(f"Strategy scorecard -> {rd / 'strategy_scorecard.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
