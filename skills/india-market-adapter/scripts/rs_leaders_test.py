#!/usr/bin/env python3
"""Historical test of the relative-strength watchlist on NSE data (fixed rules, no fitting).

At each month's last session, rank the point-in-time liquidity universe for the next
month by the relative-strength-ranker's weighted score (0.4 x 3m + 0.2 x 6m + 0.2 x 9m
+ 0.2 x 12m), keep stocks above their 200-session SMA, and hold the top N equally
weighted from the next session's open to the next rebalance open. A stock that stops
trading mid-month is valued at its last close and held as cash. Costs: Dhan delivery
charges (Rs 1 lakh reference trade) and 10 bp slippage per side, charged on turnover.

Compared with an equal-weight holding of the whole universe (same schedule and costs)
and the NIFTY 50 price index.

Usage:
    python3 rs_leaders_test.py --output-dir reports/india --top 10
"""

from __future__ import annotations

import argparse
import json
import sys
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
import india_panel  # noqa: E402
import india_universe  # noqa: E402
import nse_archive  # noqa: E402
import swing_signals  # noqa: E402
import swing_trades  # noqa: E402
from swing_brain import perf  # noqa: E402


def run(feat: pd.DataFrame, member: pd.DataFrame, top: int, nifty_open: pd.Series) -> dict:
    opens = india_universe.wide(feat, "open")
    closes = india_universe.wide(feat, "close")
    score = india_universe.wide(feat, "rs_score")
    sma200 = india_universe.wide(feat, "sma200")
    sessions = closes.index
    month_end = pd.Series(sessions, index=sessions).groupby(sessions.to_period("M")).max()
    side_cost = swing_trades.cost_fraction() / 2 + swing_trades.SLIPPAGE_BPS / 10_000
    books = {"rs_top": [], "universe_ew": []}
    prev = {"rs_top": {}, "universe_ew": {}}
    for k in range(len(month_end) - 1):
        t = month_end.iloc[k]
        nxt_month = month_end.index[k + 1]
        members = member.columns[member.loc[sessions[sessions.to_period("M") == nxt_month][0]]]
        elig = score.loc[t, members].dropna()
        elig = elig[(closes.loc[t, elig.index] > sma200.loc[t, elig.index])]
        if len(elig) < top * 2:
            continue
        picks = {
            "rs_top": list(elig.sort_values(ascending=False).index[:top]),
            "universe_ew": list(score.loc[t, members].dropna().index),
        }
        start_pos = sessions.get_loc(t) + 1
        if start_pos >= len(sessions):
            break
        end_pos = (
            sessions.get_loc(month_end.iloc[k + 1]) + 1
            if k + 2 < len(month_end)
            else len(sessions) - 1
        )
        start, end = sessions[start_pos], sessions[min(end_pos, len(sessions) - 1)]
        for book, names in picks.items():
            # A pick that does not trade at the rebalance open cannot be bought: drop it and
            # spread its weight over the others.
            names = [s for s in names if not np.isnan(opens.at[start, s])]
            w_new = {s: 1 / len(names) for s in names}
            turnover = sum(
                abs(w_new.get(s, 0) - prev[book].get(s, 0)) for s in set(w_new) | set(prev[book])
            )
            rets = []
            for s in names:
                p0 = opens.at[start, s]
                path = closes.loc[start:end, s].dropna()
                p1 = opens.at[end, s] if end != start and not np.isnan(opens.at[end, s]) else np.nan
                if np.isnan(p1):
                    p1 = (
                        path.iloc[-1] if len(path) else p0
                    )  # stopped trading: last close, then cash
                rets.append(p1 / p0 - 1)
            gross = float(np.mean(rets))
            books[book].append(
                {
                    "start": start,
                    "end": end,
                    "ret": gross - turnover * side_cost,
                    "turnover": turnover,
                    "picks": ",".join(names) if book == "rs_top" else len(names),
                }
            )
            prev[book] = w_new
    for book in books:  # sell everything at the end: one-way cost on the final holdings
        if books[book]:
            books[book][-1]["ret"] -= side_cost
    out = {}
    for book, rows in books.items():
        df = pd.DataFrame(rows)
        eq = (1 + df.set_index("end")["ret"]).cumprod()
        eq = pd.concat([pd.Series([1.0], index=[df["start"].iloc[0]]), eq])
        out[book] = {"equity": eq, "rows": df}
    # Benchmark on the same open-to-open schedule as the books.
    rows0 = out["rs_top"]["rows"]
    n_open = nifty_open.sort_index()
    bench = [1.0]
    for r in rows0.itertuples(index=False):
        a, b = n_open.asof(r.start), n_open.asof(r.end)
        bench.append(bench[-1] * (b / a))
    out["nifty50"] = {"equity": pd.Series(bench, index=out["rs_top"]["equity"].index)}
    return out


def monthly_perf(eq: pd.Series) -> dict:
    d = perf(eq)
    r = eq.pct_change().dropna()
    d["sharpe"] = (
        round(float(r.mean() / r.std() * np.sqrt(12)), 2) if r.std() > 0 else None
    )  # monthly series
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Historical test of NSE relative-strength leaders")
    ap.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    ap.add_argument("--output-dir", type=Path, default=Path("reports") / "india")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args(argv)
    panel = india_panel.load_panel(args.cache_dir)
    value = india_universe.wide(panel, "value")
    member = india_universe.liquidity_universe(value, 500, min_coverage=0.95)
    feat = swing_signals.stock_features(panel)
    idx = nse_archive.load_index(args.cache_dir, nse_archive.sessions(args.cache_dir))
    n50 = idx[idx["index"].str.upper() == "NIFTY 50"].set_index("date")
    nifty_open = n50["open"].fillna(n50["close"]).sort_index()
    res = run(feat, member, args.top, nifty_open)
    summary = {}
    for book in ("rs_top", "universe_ew", "nifty50"):
        eq = res[book]["equity"]
        summary[book] = {
            "full": monthly_perf(eq),
            "from_2021": monthly_perf(
                eq[eq.index >= "2021-01-01"] / eq[eq.index >= "2021-01-01"].iloc[0]
            ),
        }
    rows = res["rs_top"]["rows"]
    excess = rows["ret"].to_numpy() - res["universe_ew"]["rows"]["ret"].to_numpy()
    rng = np.random.default_rng(11)
    boots = rng.choice(excess, size=(5000, len(excess)), replace=True).mean(axis=1)
    summary["rs_minus_universe_monthly_pct"] = {
        "mean": round(float(excess.mean() * 100), 3),
        "ci95": [
            round(float(np.percentile(boots, 2.5) * 100), 3),
            round(float(np.percentile(boots, 97.5) * 100), 3),
        ],
        "months": int(len(excess)),
        "share_positive": round(float((excess > 0).mean()), 3),
    }
    summary["avg_monthly_turnover"] = round(float(rows["turnover"].mean()), 3)
    summary["latest_picks"] = rows["picks"].iloc[-1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "rs_leaders_test.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    rows.to_csv(args.output_dir / "rs_leaders_months.csv", index=False)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
