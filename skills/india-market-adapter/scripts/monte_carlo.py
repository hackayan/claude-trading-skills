#!/usr/bin/env python3
"""Monte Carlo risk checks for the NSE swing rules (analysis only; no orders).

Every study resamples out-of-sample walk-forward output written by ``swing_brain.py``;
nothing here selects or tunes rules, so the results carry no extra look-ahead.

1. Path risk in calendar time: a stationary block bootstrap (Politis and Romano, 1994)
   of the daily returns of three equity curves on the same sessions: the swing brain at
   equal size (the paper-trading rules), the static default rules and NIFTY 50. All
   three are drawn with the same blocks, which keeps their correlation. Gives the range
   of 1-year and full-period returns, maximum drawdowns, the chance of a 20% or 30% fall,
   and the chance of trailing NIFTY 50 over a year.
2. Losing streaks in trade order: a stationary block bootstrap of the R multiples of the
   trades the equal-size brain portfolio took, in exit order: longest losing streak and
   deepest drawdown in R over a year's worth of trades.
3. Risk per trade: the brain portfolio re-run on history at 0.25-2% risk per trade (the
   8-position, 25%-per-position, cash and 20% yearly-loss limits kept), then path risk
   as in 1. Includes the chance that a year's path falls 20% below its start, an
   approximation of the yearly loss limit (which uses the calendar-year start).
4. Paper expectation band: cumulative R after n trades under the trade bootstrap of 2;
   ``india_paper_review.py`` places the forward paper ledger in this band.
5. Random-entry test: each closed out-of-sample signal is paired with random stocks
   from the same day's liquid top-500 universe, entered at the next open with the same
   stop distance, exit rule, charges and slippage. Only the choice of stock differs, so
   the test asks whether the signals pick better stocks than chance. One-sided p-value:
   the share of random signal sets whose mean R reaches the signals' mean R.

Limits: resampled paths do not re-apply the 20% yearly loss limit (the history does),
so their drawdowns are, if anything, too deep; block bootstraps keep short-range
clustering but cannot create market regimes that are not in the 2021-2026 sample.

Usage:
    python3 monte_carlo.py --report-dir reports/india --sims 10000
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
import nse_archive  # noqa: E402

TRADING_DAYS = 252
RISK_LEVELS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
BAND_N = (5, 10, 20, 30, 40, 60)
PCTS = (5, 25, 50, 75, 95)


# ---------------------------------------------------------------- resampling core


def stationary_bootstrap(
    n_obs: int, length: int, sims: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    """Index paths (sims x length) of the stationary bootstrap.

    Each step continues the current block (next observation, wrapping around) with
    probability 1 - 1/mean_block, or jumps to a uniformly drawn start. mean_block <= 1
    gives the ordinary i.i.d. bootstrap.
    """
    if n_obs < 1 or length < 1 or sims < 1:
        raise ValueError("need at least one observation, step and simulation")
    p_new = 1.0 if mean_block <= 1 else 1.0 / mean_block
    idx = np.empty((sims, length), dtype=np.int64)
    idx[:, 0] = rng.integers(n_obs, size=sims)
    for t in range(1, length):
        jump = rng.random(sims) < p_new
        idx[:, t] = np.where(jump, rng.integers(n_obs, size=sims), (idx[:, t - 1] + 1) % n_obs)
    return idx


def path_metrics(returns: np.ndarray) -> dict:
    """Total return, max drawdown and lowest point (vs the start) of each return path."""
    wealth = np.cumprod(1.0 + returns, axis=1)
    peak = np.maximum(np.maximum.accumulate(wealth, axis=1), 1.0)  # the start counts as a peak
    return {
        "total": wealth[:, -1] - 1.0,
        "max_dd": (wealth / peak - 1.0).min(axis=1),
        "low_vs_start": np.minimum(wealth.min(axis=1), 1.0) - 1.0,
    }


def pct(values: np.ndarray, scale: float = 100.0, places: int = 1) -> dict:
    v = np.asarray(values, dtype=float)
    return {f"p{p}": round(float(np.percentile(v, p)) * scale, places) for p in PCTS}


def longest_streak(losses: np.ndarray) -> np.ndarray:
    """Longest run of True per row."""
    cur = np.zeros(losses.shape[0], dtype=np.int64)
    best = np.zeros(losses.shape[0], dtype=np.int64)
    for t in range(losses.shape[1]):
        cur = np.where(losses[:, t], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def r_drawdown(r: np.ndarray) -> np.ndarray:
    """Deepest fall of cumulative R from its running peak (start = 0), per row; <= 0."""
    cum = np.cumsum(r, axis=1)
    peak = np.maximum(np.maximum.accumulate(cum, axis=1), 0.0)
    return (cum - peak).min(axis=1)


# ---------------------------------------------------------------- 1 + 3: path risk


def daily_returns(curves: dict) -> tuple[pd.DataFrame, float]:
    """Aligned daily simple returns (common sessions only) and the calendar years spanned."""
    frame = pd.concat(curves, axis=1).dropna()
    if len(frame) < 3:
        raise ValueError("fewer than three common sessions")
    years = (frame.index[-1] - frame.index[0]).days / 365.25
    return frame.pct_change().dropna(), years


def _resampled_metrics(x: np.ndarray, length: int, sims: int, mean_block: float, rng) -> list:
    """path_metrics per column of x for jointly drawn paths, in chunks to bound memory."""
    parts = [[] for _ in range(x.shape[1])]
    done = 0
    while done < sims:
        b = min(1000, sims - done)
        idx = stationary_bootstrap(len(x), length, b, mean_block, rng)
        for k in range(x.shape[1]):
            parts[k].append(path_metrics(x[:, k][idx]))
        done += b
    return [{key: np.concatenate([p[key] for p in col]) for key in col[0]} for col in parts]


def path_risk(
    rets: pd.DataFrame,
    years: float,
    sims: int,
    mean_block: float,
    seed: int,
    benchmark: str | None = None,
) -> dict:
    """1-year and full-period resampled risk for each column, drawn jointly.

    ``years`` is the calendar span of the original curves; resampled full-period paths
    have as many sessions, so their CAGR uses the same span (as swing_brain.perf does).
    """
    rng = np.random.default_rng(seed)
    x = rets.to_numpy()
    n = len(x)
    one = _resampled_metrics(x, min(TRADING_DAYS, n), sims, mean_block, rng)
    full = _resampled_metrics(x, n, sims, mean_block, rng)
    out = {}
    bench_1y = None
    if benchmark is not None:
        bench_1y = one[rets.columns.get_loc(benchmark)]["total"]
    for k, name in enumerate(rets.columns):
        hist = path_metrics(x[None, :, k])
        m1, mf = one[k], full[k]
        cagr = (1.0 + mf["total"]) ** (1.0 / years) - 1.0
        row = {
            "history": {
                "sessions": int(n),
                "cagr_pct": round(float(((1 + hist["total"][0]) ** (1 / years) - 1) * 100), 2),
                "max_drawdown_pct": round(float(hist["max_dd"][0] * 100), 2),
            },
            "one_year_return_pct": pct(m1["total"]),
            "one_year_max_drawdown_pct": pct(m1["max_dd"]),
            "p_one_year_loss": round(float((m1["total"] < 0).mean()), 3),
            "p_one_year_fall_20_below_start": round(float((m1["low_vs_start"] <= -0.20).mean()), 3),
            "full_period_cagr_pct": pct(cagr),
            "full_period_max_drawdown_pct": pct(mf["max_dd"]),
            "p_drawdown_20": round(float((mf["max_dd"] <= -0.20).mean()), 3),
            "p_drawdown_30": round(float((mf["max_dd"] <= -0.30).mean()), 3),
        }
        if bench_1y is not None and name != benchmark:
            row["p_one_year_behind_benchmark"] = round(float((m1["total"] < bench_1y).mean()), 3)
        out[name] = row
    return out


# ---------------------------------------------------------------- 2 + 4: trade order


def trade_risk(r: np.ndarray, per_year: int, sims: int, mean_block: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap(len(r), per_year, sims, mean_block, rng)
    paths = r[idx]
    streak = longest_streak(paths <= 0)
    hist_streak = int(longest_streak((r <= 0)[None, :])[0])
    return {
        "trades_per_year": int(per_year),
        "one_year_longest_losing_streak": pct(streak, scale=1.0, places=0),
        "p_streak_10_or_more": round(float((streak >= 10).mean()), 3),
        "one_year_r_drawdown": pct(r_drawdown(paths), scale=1.0, places=2),
        "one_year_total_r": pct(paths.sum(axis=1), scale=1.0, places=2),
        "history": {
            "trades": int(len(r)),
            "longest_losing_streak": hist_streak,
            "r_drawdown": round(float(r_drawdown(r[None, :])[0]), 2),
        },
    }


def band_paths(r: np.ndarray, n: int, sims: int, mean_block: float, seed: int) -> np.ndarray:
    """Cumulative R after 1..n trades (sims x n) from the trade bootstrap."""
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap(len(r), n, sims, mean_block, rng)
    return np.cumsum(r[idx], axis=1)


def paper_band(r: np.ndarray, n_max: int, sims: int, mean_block: float, seed: int) -> dict:
    cum = band_paths(r, n_max, sims, mean_block, seed)
    rows = {}
    for n in range(1, n_max + 1):
        col = cum[:, n - 1]
        rows[str(n)] = {
            **{f"p{p}": round(float(np.percentile(col, p)), 2) for p in PCTS},
            "p_negative": round(float((col < 0).mean()), 3),
        }
    return rows


def band_position(
    hist_r: np.ndarray,
    paper_r: np.ndarray,
    sims: int = 10_000,
    mean_block: float = 5,
    seed: int = 7,
) -> dict | None:
    """Where the paper ledger's cumulative R sits among simulated histories of equal length."""
    paper_r = np.asarray([x for x in paper_r if x is not None and not math.isnan(x)], dtype=float)
    hist_r = np.asarray(hist_r, dtype=float)
    if len(paper_r) == 0 or len(hist_r) == 0:
        return None
    col = band_paths(hist_r, len(paper_r), sims, mean_block, seed)[:, -1]
    actual = float(paper_r.sum())
    return {
        "trades": int(len(paper_r)),
        "cum_r": round(actual, 2),
        "percentile": round(float((col <= actual).mean() * 100), 1),
        "band_p5": round(float(np.percentile(col, 5)), 2),
        "band_p50": round(float(np.percentile(col, 50)), 2),
        "band_p95": round(float(np.percentile(col, 95)), 2),
    }


# ---------------------------------------------------------------- 5: random entries


def _ns(values) -> np.ndarray:
    return pd.to_datetime(pd.Series(values)).to_numpy().astype("datetime64[ns]").astype(np.int64)


def _arrays(feat: pd.DataFrame) -> tuple:
    """Per-symbol price arrays with sorted session keys, and each day's universe."""
    feat = feat.sort_values(["symbol", "date"]).reset_index(drop=True)
    arrays = {}
    for sym, g in feat.groupby("symbol", sort=False):
        arrays[sym] = (
            _ns(g["date"]),
            *(
                g[c].to_numpy(dtype=float)
                for c in ("open", "high", "low", "close", "sma20", "sma50")
            ),
        )
    pools = {
        pd.Timestamp(d): g["symbol"].to_numpy()
        for d, g in feat.loc[feat["member"], ["date", "symbol"]].groupby("date")
    }
    return arrays, pools


def random_entry_matrix(
    trades: pd.DataFrame, feat: pd.DataFrame, per_trade: int, seed: int
) -> np.ndarray:
    """R of random same-day entries (len(trades) x per_trade); NaN where none possible."""
    import swing_trades

    rng = np.random.default_rng(seed)
    frac = swing_trades.cost_fraction()
    slip = swing_trades.SLIPPAGE_BPS / 10_000
    arrays, pools = _arrays(feat)
    out = np.full((len(trades), per_trade), np.nan)
    for row, t in enumerate(trades.itertuples(index=False)):
        day = pd.Timestamp(t.signal_date)
        pool = pools.get(day)
        if pool is None:
            continue
        pool = pool[pool != t.symbol]
        if len(pool) == 0:
            continue
        stop_frac = (t.entry - t.stop) / t.entry
        key = day.as_unit("ns").value
        for col, sym in enumerate(rng.choice(pool, size=per_trade, replace=True)):
            dates, o, h, lo, c, s20, s50 = arrays[sym]
            k = int(np.searchsorted(dates, key))
            if k >= len(dates) or dates[k] != key:
                continue  # pool members always trade that day; kept as a guard
            i = k + 1  # entry at the next traded session's open, as for the signals
            if i >= len(c):
                continue
            entry = o[i]
            stop = entry * (1 - stop_frac)
            j, px, reason = swing_trades._simulate_one(
                o, h, lo, c, s20, s50, i, t.exit_rule, entry, stop
            )
            if reason == "open":
                continue  # still running at the end of the data, like an open signal
            fill_in, fill_out = entry * (1 + slip), px * (1 - slip)
            out[row, col] = (fill_out - fill_in - frac * fill_in) / (entry - stop)
    return out


def random_entry_test(real_r: np.ndarray, random_r: np.ndarray, sets: int, seed: int) -> dict:
    """Mean R of the signals vs the means of random signal sets of the same size."""
    keep = ~np.isnan(random_r).all(axis=1)
    real_r, random_r = np.asarray(real_r, dtype=float)[keep], random_r[keep]
    n = len(real_r)
    if n == 0:
        raise ValueError("no trades with random counterparts")
    rng = np.random.default_rng(seed)
    valid = [row[~np.isnan(row)] for row in random_r]  # each trade's usable counterparts
    means = np.empty(sets)
    done = 0
    while done < sets:
        b = min(500, sets - done)
        picks = np.empty((b, n))
        for k, v in enumerate(valid):
            picks[:, k] = v[rng.integers(len(v), size=b)]
        means[done : done + b] = picks.mean(axis=1)
        done += b
    real_mean = float(real_r.mean())
    hits = int((means >= real_mean).sum())
    return {
        "trades": int(n),
        "dropped_no_counterpart": int((~keep).sum()),
        "signals_mean_r": round(real_mean, 3),
        "random_mean_r": round(float(means.mean()), 3),
        "random_mean_r_p5_p95": [
            round(float(np.percentile(means, 5)), 3),
            round(float(np.percentile(means, 95)), 3),
        ],
        "selection_edge_r": round(real_mean - float(means.mean()), 3),
        "p_value": round((1 + hits) / (sets + 1), 6),
        "p_value_at_floor": hits == 0,  # no random set reached the signals: p <= 1/(sets+1)
    }


# ---------------------------------------------------------------- inputs


def _curve(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return df["equity"].astype(float)


def _r_in_exit_order(path: Path) -> np.ndarray:
    f = pd.read_csv(path, parse_dates=["entry_date", "exit_date"])
    return f.sort_values(["exit_date", "entry_date"])["r_net"].to_numpy(dtype=float)


def _nifty(cache: Path, dates: pd.DatetimeIndex) -> pd.Series:
    idx = nse_archive.load_index(cache, [d.date() for d in dates], names=["Nifty 50"])
    if idx.empty:
        raise SystemExit("ERROR: no NIFTY 50 closes in the index cache for these sessions")
    s = idx.set_index(pd.to_datetime(idx["date"]))["close"].astype(float)
    return s[~s.index.duplicated()].sort_index()


def _read_trades(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["signal_date", "entry_date", "exit_date"])


def load_feat(cache: Path) -> pd.DataFrame:
    import india_panel
    import india_universe
    import swing_signals

    panel = india_panel.load_panel(cache)
    member = india_universe.liquidity_universe(
        india_universe.wide(panel, "value"), 500, min_coverage=0.95
    )
    return swing_signals.add_cross_section(swing_signals.stock_features(panel), member)


def sizing_curves(report_dir: Path, feat: pd.DataFrame, capital: float, start) -> tuple:
    """Brain portfolio re-run at each risk level; also the 1%-risk check value."""
    import india_universe
    import swing_brain

    oos = _read_trades(report_dir / "swing_brain_oos_trades.csv")
    closes = india_universe.wide(feat, "close")
    sessions = closes.index[closes.index >= start]
    curves, hist = {}, {}
    for risk in RISK_LEVELS:
        pf = swing_brain.portfolio(
            oos, closes, sessions, capital, risk_pct=risk, use_size_mult=False
        )
        curves[f"risk_{risk:g}pct"] = pf["equity"]["equity"]
        hist[f"risk_{risk:g}pct"] = {
            **swing_brain.perf(pf["equity"]["equity"]),
            "years_halted": sorted({d.year for d, h in pf["equity"]["halted"].items() if bool(h)}),
        }
    return curves, hist


# ---------------------------------------------------------------- report


def _pval(r: dict) -> str:
    return f"<= {r['p_value']:.4f}" if r.get("p_value_at_floor") else f"{r['p_value']:.4f}"


def _p(d: dict, unit: str = "%") -> str:
    return f"{d['p50']}{unit} (5-95%: {d['p5']} to {d['p95']}{unit})"


def render(res: dict) -> str:
    s = res["settings"]
    lines = [
        f"# Monte Carlo risk checks - NSE swing rules ({res['data_to']})",
        "",
        f"{s['sims']:,} simulations, seed {s['seed']}; stationary block bootstrap, mean block "
        f"{s['block_days']} sessions (daily paths) and {s['block_trades']} trades (trade order). "
        "Input: out-of-sample walk-forward results 2021 onward (swing_brain.py). Analysis only.",
        "",
        "## 1. Path risk (daily equity, resampled jointly)",
        "",
        "| Strategy | History CAGR / max DD | 1-year return | 1-year max DD | P(1-year loss) | "
        "P(fall 20% below start in a year) | P(DD <= -20%) full period | P(DD <= -30%) | P(1 year behind NIFTY) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in res["path_risk"].items():
        behind = r.get("p_one_year_behind_benchmark")
        lines.append(
            f"| {name} | {r['history']['cagr_pct']}% / {r['history']['max_drawdown_pct']}% | "
            f"{_p(r['one_year_return_pct'])} | {_p(r['one_year_max_drawdown_pct'])} | "
            f"{r['p_one_year_loss']:.0%} | {r['p_one_year_fall_20_below_start']:.0%} | "
            f"{r['p_drawdown_20']:.0%} | {r['p_drawdown_30']:.0%} | "
            f"{'-' if behind is None else format(behind, '.0%')} |"
        )
    t = res["trade_risk"]
    lines += [
        "",
        "## 2. Losing streaks (trades the equal-size brain portfolio took)",
        "",
        f"- About {t['trades_per_year']} trades a year. Longest losing streak in a year: "
        f"{_p(t['one_year_longest_losing_streak'], '')}; chance of 10 or more losses in a row: "
        f"{t['p_streak_10_or_more']:.0%}.",
        f"- Deepest fall in cumulative R within a year: {_p(t['one_year_r_drawdown'], 'R')}; "
        f"total R over a year: {_p(t['one_year_total_r'], 'R')}.",
        f"- History ({t['history']['trades']} trades): longest streak {t['history']['longest_losing_streak']}, "
        f"deepest R fall {t['history']['r_drawdown']}R.",
    ]
    if res.get("sizing"):
        lines += [
            "",
            "## 3. Risk per trade (brain portfolio re-run on history at each risk level)",
            "",
            "| Risk per trade | History CAGR | History max DD | 1-year return (median, 5%) | "
            "P(DD <= -20%) full period | P(DD <= -30%) | P(fall 20% below start within a year) |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, r in res["sizing"]["path_risk"].items():
            h = res["sizing"]["history"][name]
            lines.append(
                f"| {name.replace('risk_', '').replace('pct', '%')} | {h['cagr_pct']}% | {h['max_drawdown_pct']}% | "
                f"{r['one_year_return_pct']['p50']}%, {r['one_year_return_pct']['p5']}% | "
                f"{r['p_drawdown_20']:.0%} | {r['p_drawdown_30']:.0%} | {r['p_one_year_fall_20_below_start']:.0%} |"
            )
        chk = res["sizing"]["check"]
        lines += [
            "",
            "The last column is an approximation of the 20% yearly loss limit: the limit itself "
            "compares equity with its value at the start of the calendar year, not of any 252-session window.",
            "",
            f"Check: the re-run at 1% reproduces the walk-forward equal-size result "
            f"(CAGR {chk['rerun_cagr_pct']}% vs {chk['walk_forward_cagr_pct']}%): {'yes' if chk['match'] else 'NO - investigate'}.",
        ]
    lines += [
        "",
        "## 4. Paper-trading expectation band (cumulative R)",
        "",
        "| Closed paper trades | 5% | 25% | median | 75% | 95% | P(below 0) |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in BAND_N:
        b = res["paper_band"].get(str(n))
        if b:
            lines.append(
                f"| {n} | {b['p5']} | {b['p25']} | {b['p50']} | {b['p75']} | {b['p95']} | {b['p_negative']:.0%} |"
            )
    lines.append(
        "\nA paper result below the 5% column after 30 trades is worse than 95% of simulated histories."
    )
    if res.get("random_entry"):
        lines += [
            "",
            "## 5. Random-entry test (same day, stop distance, exit rule and costs; random stock)",
            "",
            "| Signal set | Trades | Signals mean R | Random mean R (5-95%) | Selection edge | p-value |",
            "|---|---|---|---|---|---|",
        ]
        dropped = 0
        for name, r in res["random_entry"].items():
            dropped += r.get("dropped_no_counterpart", 0)
            lines.append(
                f"| {name} | {r['trades']} | {r['signals_mean_r']} | {r['random_mean_r']} "
                f"({r['random_mean_r_p5_p95'][0]} to {r['random_mean_r_p5_p95'][1]}) | "
                f"{r['selection_edge_r']:+} | {_pval(r)} |"
            )
        lines += [
            "",
            "A p-value below 0.05 means random stocks with the same risk management rarely did as well. "
            "'<=' marks the smallest value the number of random sets can show. Signals cluster on the same "
            "days and stocks, so p-values are approximate.",
            "",
            "The random stocks are not required to be in an uptrend or breaking out, so the edge measures "
            "the whole signal (trend template, relative strength and breakout) against a random liquid "
            "stock: a random stock below its moving average leaves early under the trail exits.",
            f"Signals without any random counterpart (excluded): {dropped}.",
        ]
    lines += [
        "",
        "## Limits",
        "",
        "- Resampled paths do not re-apply the 20% yearly loss limit, so their drawdowns are if anything too deep.",
        "- Block bootstraps keep short-range clustering but cannot create market conditions absent from 2021-2026.",
        "- The trade-order studies treat trades as a sequence; the daily-path studies include overlapping positions.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Monte Carlo risk checks for the NSE swing rules")
    ap.add_argument("--report-dir", type=Path, default=Path("reports") / "india")
    ap.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    ap.add_argument("--capital", type=float, default=500_000.0)
    ap.add_argument("--sims", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--block-days", type=float, default=20.0)
    ap.add_argument("--block-trades", type=float, default=5.0)
    ap.add_argument("--random-per-trade", type=int, default=200)
    ap.add_argument("--skip-sizing", action="store_true")
    ap.add_argument("--skip-random-entry", action="store_true")
    args = ap.parse_args(argv)
    if args.sims < 100:
        print("ERROR: --sims must be at least 100", file=sys.stderr)
        return 1
    rd = args.report_dir
    need = [
        "swing_brain_equal_equity.csv",
        "swing_brain_equal_fills.csv",
        "swing_static_equity.csv",
        "swing_brain_result.json",
    ]
    missing = [n for n in need if not (rd / n).exists()]
    if missing:
        print(f"ERROR: missing {missing} in {rd}; run swing_brain.py first", file=sys.stderr)
        return 1
    wf = json.loads((rd / "swing_brain_result.json").read_text(encoding="utf-8"))
    brain = _curve(rd / "swing_brain_equal_equity.csv")
    static = _curve(rd / "swing_static_equity.csv")
    nifty = _nifty(args.cache_dir, brain.index)
    rets, years = daily_returns(
        {"Brain, equal size (paper rules)": brain, "Static default": static, "NIFTY 50": nifty}
    )
    res = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_to": wf.get("data_to"),
        "settings": {
            "sims": args.sims,
            "seed": args.seed,
            "block_days": args.block_days,
            "block_trades": args.block_trades,
            "random_per_trade": args.random_per_trade,
        },
        "path_risk": path_risk(
            rets, years, args.sims, args.block_days, args.seed, benchmark="NIFTY 50"
        ),
    }
    fills = pd.read_csv(rd / "swing_brain_equal_fills.csv", parse_dates=["entry_date", "exit_date"])
    r = _r_in_exit_order(rd / "swing_brain_equal_fills.csv")
    years = (fills["exit_date"].max() - fills["entry_date"].min()).days / 365.25
    per_year = max(1, int(round(len(r) / years)))
    res["trade_risk"] = trade_risk(r, per_year, args.sims, args.block_trades, args.seed)
    res["paper_band"] = paper_band(r, max(BAND_N), args.sims, args.block_trades, args.seed)
    feat = None
    if not (args.skip_sizing and args.skip_random_entry):
        feat = load_feat(args.cache_dir)
    if not args.skip_sizing:
        curves, hist = sizing_curves(rd, feat, args.capital, brain.index[0])
        sz, sz_years = daily_returns(curves)
        rerun = hist["risk_1pct"]["cagr_pct"]
        target = (wf.get("brain_equal_size") or {}).get("cagr_pct")
        res["sizing"] = {
            "history": hist,
            "path_risk": path_risk(sz, sz_years, args.sims, args.block_days, args.seed),
            "check": {
                "rerun_cagr_pct": rerun,
                "walk_forward_cagr_pct": target,
                "match": bool(target is not None and abs(rerun - target) < 0.05),
            },
        }
    if not args.skip_random_entry:
        res["random_entry"] = {}
        sets = {"Brain out-of-sample signals": rd / "swing_brain_oos_trades.csv"}
        if (rd / "swing_static_trades.csv").exists():
            sets["Static default signals"] = rd / "swing_static_trades.csv"
        for name, path in sets.items():
            t = _read_trades(path)
            t = t[t["status"] == "closed"].reset_index(drop=True)
            mat = random_entry_matrix(t, feat, args.random_per_trade, args.seed)
            res["random_entry"][name] = random_entry_test(
                t["r_net"].to_numpy(dtype=float), mat, args.sims, args.seed
            )
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "monte_carlo.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (rd / "monte_carlo_report.md").write_text(render(res), encoding="utf-8")
    print(f"Monte Carlo report -> {rd / 'monte_carlo_report.md'}")
    if res.get("sizing") and not res["sizing"]["check"]["match"]:
        print("WARNING: the 1% re-run does not reproduce the walk-forward result", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
