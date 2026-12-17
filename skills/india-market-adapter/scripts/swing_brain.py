#!/usr/bin/env python3
"""Self-reviewing swing "brain": monthly walk-forward rule selection on NSE data.

The idea (after a Dhan "AI trading brain" video): trade a month, review what worked,
revise the rules, trade the next month, under a human trader's constraints (fixed
capital, a 20% loss limit, real costs). Implemented here so that it can be audited
and cannot see the future:

1. A fixed family of rule variants (factor toggles), defined in advance:
   base depth <= 10/15/20%, breakout volume >= 1.0/1.5/2.0 x the 50-session average,
   regime filter none / breadth (8-EMA above 200-EMA) / NIFTY 50 uptrend, and four
   exit rules (swing_trades.EXITS): 108 variants.
2. Review at each month start: score every variant on trades from the previous 24
   months that had CLOSED before the month began, by the 80% lower confidence bound of
   the mean net R per trade (needs >= 30 trades). The best variant trades the month; if
   no variant has a positive bound, the brain stays in cash for that month.
3. Probability-weighted size: a logistic model fitted on the same closed trades of the
   chosen variant estimates each new signal's chance of a positive R; risk per trade is
   scaled by p / (average p in training), clipped to 0.5-1.5 x the base risk.
4. Portfolio, out of sample only: starting capital, base risk 1% of equity, at most 8
   positions and 25% of equity per position, cash checked; a calendar-year loss of 20%
   of the year's opening equity stops new entries for the rest of that year.

A language model is deliberately not used to revise rules: a model trained on later
market history would leak hindsight into a historical test. Results are compared with
the static default variant and with the NIFTY 500 index.

Usage:
    python3 swing_brain.py --output-dir reports/india --capital 500000
"""

from __future__ import annotations

import argparse
import itertools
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
import india_panel  # noqa: E402
import india_universe  # noqa: E402
import nse_archive  # noqa: E402
import swing_signals  # noqa: E402
import swing_trades  # noqa: E402

DEPTHS = (0.10, 0.15, 0.20)
VOLS = (1.0, 1.5, 2.0)
REGIMES = ("none", "breadth", "nifty")
TRAIN_MONTHS = 24
MIN_TRADES = 30
Z80 = 1.2816
STATIC_VARIANT = (0.15, 1.5, "none", "trail50")
FEATURES = ("rs_pct", "log_vol_ratio", "base_depth", "vix_pct", "breadth_8ema")


def variants() -> list:
    return list(itertools.product(DEPTHS, VOLS, REGIMES, swing_trades.EXITS))


def variant_mask(trades: pd.DataFrame, v) -> pd.Series:
    depth, vol, regime, exit_rule = v
    m = (
        (trades["exit_rule"] == exit_rule)
        & (trades["base_depth"] <= depth)
        & (trades["vol_ratio"] >= vol)
    )
    if regime == "breadth":
        m &= trades["breadth_ok"]
    elif regime == "nifty":
        m &= trades["nifty_up"]
    return m


def lcb(r: pd.Series) -> float:
    if len(r) < MIN_TRADES:
        return -math.inf
    return float(r.mean() - Z80 * r.std(ddof=1) / math.sqrt(len(r)))


def select(trades: pd.DataFrame, month_start: pd.Timestamp) -> dict:
    """Best variant on trades closed before ``month_start`` within the training window."""
    lo = month_start - pd.DateOffset(months=TRAIN_MONTHS)
    train = trades[
        (trades["status"] == "closed")
        & (trades["exit_date"] < month_start)
        & (trades["signal_date"] >= lo)
    ]
    best = {"variant": None, "lcb": -math.inf, "n": 0, "mean_r": None}
    for v in variants():
        r = train.loc[variant_mask(train, v), "r_net"]
        score = lcb(r)
        if score > best["lcb"]:
            best = {"variant": v, "lcb": score, "n": int(len(r)), "mean_r": float(r.mean())}
    if best["variant"] is None or best["lcb"] <= 0:
        return {
            "variant": None,
            "lcb": best["lcb"],
            "n": best["n"],
            "mean_r": best["mean_r"],
            "train": train,
        }
    best["train"] = train
    return best


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1.0, iters: int = 50) -> np.ndarray:
    """L2-penalised logistic regression by Newton-Raphson (intercept unpenalised)."""
    X = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], ridge)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + pen * w
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def _design(df: pd.DataFrame, mu=None, sd=None):
    x = df[list(FEATURES)].astype(float).to_numpy()
    if mu is None:
        mu = np.nanmean(x, axis=0)
        sd = np.nanstd(x, axis=0)
        sd[sd == 0] = 1.0
    x = np.where(np.isnan(x), mu, x)
    return (x - mu) / sd, mu, sd


def probability_scaler(train: pd.DataFrame):
    """Return f(rows) -> (p, multiplier) fitted on training trades, or None if too few."""
    if len(train) < MIN_TRADES or train["win"].nunique() < 2:
        return None
    x, mu, sd = _design(train)
    w = fit_logistic(x, train["win"].to_numpy(dtype=float))
    base = float(np.mean(1 / (1 + np.exp(-np.column_stack([np.ones(len(x)), x]) @ w))))

    def score(rows: pd.DataFrame):
        xx, _, _ = _design(rows, mu, sd)
        p = 1 / (1 + np.exp(-np.column_stack([np.ones(len(xx)), xx]) @ w))
        return p, np.clip(p / base, 0.5, 1.5)

    return score


def walk_forward(trades: pd.DataFrame, first_month: pd.Timestamp, last_month: pd.Timestamp):
    """Monthly selections and the OOS trades the brain would have taken."""
    log, chosen = [], []
    for m in pd.date_range(first_month, last_month, freq="MS"):
        sel = select(trades, m)
        v = sel["variant"]
        row = {
            "month": m.strftime("%Y-%m"),
            "variant": None if v is None else "|".join(map(str, v)),
            "train_trades": sel["n"],
            "train_mean_r": sel["mean_r"],
            "train_lcb80": None if not math.isfinite(sel["lcb"]) else sel["lcb"],
        }
        log.append(row)
        if v is None:
            continue
        nxt = m + pd.offsets.MonthBegin(1)
        month_trades = trades[(trades["signal_date"] >= m) & (trades["signal_date"] < nxt)]
        pick = month_trades[variant_mask(month_trades, v)].copy()
        if pick.empty:
            continue
        train = sel["train"]
        train_v = train[variant_mask(train, v)]
        scorer = probability_scaler(train_v)
        if scorer is None:
            pick["p_win"], pick["size_mult"] = np.nan, 1.0
        else:
            pick["p_win"], pick["size_mult"] = scorer(pick)
        pick["variant"] = row["variant"]
        chosen.append(pick)
    oos = pd.concat(chosen, ignore_index=True) if chosen else pd.DataFrame()
    return pd.DataFrame(log), oos


def portfolio(
    trades: pd.DataFrame,
    closes: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    capital: float,
    risk_pct: float = 1.0,
    max_positions: int = 8,
    max_position_pct: float = 25.0,
    year_loss_limit: float = 0.20,
    use_size_mult: bool = True,
) -> dict:
    """Daily mark-to-market simulation of the selected trades (long only, delivery)."""
    slip = swing_trades.SLIPPAGE_BPS / 10_000
    frac = swing_trades.cost_fraction()
    t = trades[trades["status"].isin(["closed", "open"])].sort_values(
        ["entry_date", "rs_pct"], ascending=[True, False]
    )
    by_entry = {d: g for d, g in t.groupby("entry_date")}
    cash, open_pos, equity_curve, fills = capital, {}, [], []
    year_start_equity, year, halted, prev_equity = capital, None, False, capital

    def close_due(day, cash):
        # Exit prices come from the trade simulation; a stop hit on the entry day exits the
        # same day, so exits run after that day's entries.
        for key in [k for k, p in open_pos.items() if p["exit_date"] <= day]:
            p = open_pos.pop(key)
            proceeds = p["shares"] * p["exit"] * (1 - slip)
            cost = frac / 2 * proceeds  # sell-side charges on the exit value
            cash += proceeds - cost
            fills.append(
                {
                    **{
                        k: p[k]
                        for k in (
                            "symbol",
                            "entry_date",
                            "exit_date",
                            "entry",
                            "exit",
                            "shares",
                            "variant",
                        )
                    },
                    "pnl": proceeds - cost - p["cost_in"],
                    "r_net": p["r_net"],
                }
            )
        return cash

    for day in sessions:
        if day.year != year:
            year, year_start_equity, halted = day.year, prev_equity, False
        # Orders fill at today's open, so sizing and the loss-limit test use equity as of
        # the previous close (no use of today's closing prices).
        equity = prev_equity
        if equity < year_start_equity * (1 - year_loss_limit):
            halted = True
        held = {p["symbol"] for p in open_pos.values()}
        if not halted and day in by_entry:
            for r in by_entry[day].itertuples(index=False):
                if len(open_pos) >= max_positions:
                    break
                if r.symbol in held:
                    continue  # one position per stock, as in paper trading
                mult = r.size_mult if use_size_mult and not np.isnan(r.size_mult) else 1.0
                risk_rs = equity * risk_pct / 100 * mult
                per_share = r.entry * (1 + slip) - r.stop * (1 - slip) + frac * r.entry
                shares = int(risk_rs // per_share)
                shares = min(shares, int(equity * max_position_pct / 100 // r.entry))
                # shrink to the cash available (as india_costs.size_position does for paper)
                unit = r.entry * (1 + slip) * (1 + frac / 2)
                shares = min(shares, int(cash // unit))
                if shares <= 0:
                    continue
                cost_in = frac / 2 * shares * r.entry * (1 + slip)
                need = shares * r.entry * (1 + slip) + cost_in
                held.add(r.symbol)
                cash -= need
                open_pos[(r.symbol, r.entry_date)] = {
                    "symbol": r.symbol,
                    "entry_date": r.entry_date,
                    "exit_date": r.exit_date,
                    "entry": r.entry,
                    "exit": r.exit,
                    "shares": shares,
                    "last": r.entry,
                    "cost_in": need,
                    "r_net": r.r_net,
                    "variant": getattr(r, "variant", None),
                }
        # mark to market at today's close (new positions included), then book exits
        for p in open_pos.values():
            px = closes.at[day, p["symbol"]] if p["symbol"] in closes.columns else np.nan
            if not np.isnan(px):
                p["last"] = px
        cash = close_due(day, cash)
        prev_equity = cash + sum(p["shares"] * p["last"] for p in open_pos.values())
        equity_curve.append(
            {"date": day, "equity": prev_equity, "positions": len(open_pos), "halted": halted}
        )
    return {"equity": pd.DataFrame(equity_curve).set_index("date"), "fills": pd.DataFrame(fills)}


def perf(equity: pd.Series) -> dict:
    r = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    dd = equity / equity.cummax() - 1
    return {
        "start": equity.index[0].strftime("%Y-%m-%d"),
        "end": equity.index[-1].strftime("%Y-%m-%d"),
        "total_return_pct": round((equity.iloc[-1] / equity.iloc[0] - 1) * 100, 2),
        "cagr_pct": round(((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) * 100, 2)
        if years > 0
        else None,
        "sharpe": round(float(r.mean() / r.std() * math.sqrt(252)), 2) if r.std() > 0 else None,
        "max_drawdown_pct": round(float(dd.min()) * 100, 2),
    }


def trade_stats(r: pd.Series, seed: int = 7) -> dict:
    r = r.dropna()
    if r.empty:
        return {"trades": 0}
    rng = np.random.default_rng(seed)
    boots = rng.choice(r.to_numpy(), size=(5000, len(r)), replace=True).mean(axis=1)
    wins, losses = r[r > 0], r[r <= 0]
    return {
        "trades": int(len(r)),
        "win_rate_pct": round(float((r > 0).mean() * 100), 1),
        "avg_win_r": round(float(wins.mean()), 3) if len(wins) else None,
        "avg_loss_r": round(float(losses.mean()), 3) if len(losses) else None,
        "mean_r": round(float(r.mean()), 3),
        "mean_r_95ci": [
            round(float(np.percentile(boots, 2.5)), 3),
            round(float(np.percentile(boots, 97.5)), 3),
        ],
    }


def build_trade_table(cache: Path, breadth_csv: Path) -> pd.DataFrame:
    panel = india_panel.load_panel(cache)
    value = india_universe.wide(panel, "value")
    member = india_universe.liquidity_universe(value, 500, min_coverage=0.95)
    feat = swing_signals.add_cross_section(swing_signals.stock_features(panel), member)
    cand = swing_signals.candidates(feat)
    idx = nse_archive.load_index(cache, nse_archive.sessions(cache))
    names = idx["index"].str.upper()
    nifty = idx[names == "NIFTY 50"].set_index("date")["close"]
    vix = idx[names == "INDIA VIX"].set_index("date")["close"]
    reg = swing_signals.regime_frame(str(breadth_csv), nifty, vix)
    latest = panel["date"].max()
    if latest not in reg.index:
        raise SystemExit(
            f"ERROR: breadth CSV ends before {latest:%Y-%m-%d}; rebuild it first (regime filters would silently switch off)"
        )
    cand = cand.merge(reg, left_on="date", right_index=True, how="left")
    cand["breadth_ok"] = cand["breadth_ok"].fillna(False).astype(bool)
    cand["nifty_up"] = cand["nifty_up"].fillna(False).astype(bool)
    trades = swing_trades.simulate(feat, cand)
    keep = [
        "symbol",
        "date",
        "base_depth",
        "vol_ratio",
        "rs_pct",
        "breadth_ok",
        "nifty_up",
        "vix_pct",
        "breadth_8ema",
        "base_high",
        "base_low",
    ]
    trades = trades.merge(
        cand[keep].rename(columns={"date": "signal_date"}), on=["symbol", "signal_date"], how="left"
    )
    trades["log_vol_ratio"] = np.log(trades["vol_ratio"].clip(lower=0.01))
    trades["win"] = (trades["r_net"] > 0).astype(int)
    closes = india_universe.wide(feat, "close")
    return trades, closes, nifty


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Walk-forward self-reviewing swing brain (NSE)")
    ap.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    ap.add_argument("--output-dir", type=Path, default=Path("reports") / "india")
    ap.add_argument("--capital", type=float, default=500_000.0)
    ap.add_argument("--first-oos-month", default="2021-01")
    args = ap.parse_args(argv)
    breadth_csv = args.output_dir / "market_breadth_data.csv"
    if not breadth_csv.exists():
        print(f"ERROR: {breadth_csv} missing; run build_breadth_csv.py first", file=sys.stderr)
        return 1
    trades, closes, nifty = build_trade_table(args.cache_dir, breadth_csv)
    tradable = trades[trades["status"].isin(["closed", "open"])]
    last_session = closes.index.max()
    first = pd.Timestamp(args.first_oos_month + "-01")
    last_month = last_session.to_period("M").to_timestamp()
    sel_log, oos = walk_forward(tradable, first, last_month)
    static = tradable[
        variant_mask(tradable, STATIC_VARIANT) & (tradable["signal_date"] >= first)
    ].copy()
    static["size_mult"], static["p_win"], static["variant"] = 1.0, np.nan, "static"
    sessions = closes.index[closes.index >= first]
    brain = portfolio(oos, closes, sessions, args.capital) if not oos.empty else None
    brain_flat = (
        portfolio(oos, closes, sessions, args.capital, use_size_mult=False)
        if not oos.empty
        else None
    )
    stat_pf = portfolio(static, closes, sessions, args.capital)
    bench = nifty.reindex(sessions).ffill() / nifty.reindex(sessions).ffill().iloc[0] * args.capital
    closed_oos = oos[oos["status"] == "closed"] if not oos.empty else oos
    calib = None
    if not closed_oos.empty and closed_oos["p_win"].notna().any():
        c = closed_oos.dropna(subset=["p_win"])
        brier = float(((c["p_win"] - c["win"]) ** 2).mean())
        base = float(((c["win"].mean() - c["win"]) ** 2).mean())
        calib = {
            "oos_trades": int(len(c)),
            "brier": round(brier, 4),
            "brier_base_rate": round(base, 4),
            "mean_p": round(float(c["p_win"].mean()), 3),
            "actual_win_rate": round(float(c["win"].mean()), 3),
        }
    next_month = last_month + pd.offsets.MonthBegin(1)
    live = select(tradable, last_month)
    result = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_to": last_session.strftime("%Y-%m-%d"),
        "capital": args.capital,
        "variants": len(variants()),
        "candidates": int(trades[["symbol", "signal_date"]].drop_duplicates().shape[0]),
        "skipped_chase": int((trades["status"] == "skipped_chase").sum()),
        "months_in_cash": int(sel_log["variant"].isna().sum()),
        "months_total": int(len(sel_log)),
        "variant_frequency": sel_log["variant"].value_counts().to_dict(),
        "brain": {
            **(perf(brain["equity"]["equity"]) if brain else {}),
            **(trade_stats(closed_oos["r_net"]) if not closed_oos.empty else {}),
        },
        "brain_portfolio_fills": trade_stats(brain["fills"]["r_net"])
        if brain and not brain["fills"].empty
        else None,
        # Paper trading uses the brain's rules at base risk, so these are its comparison set.
        "brain_equal_size_portfolio_fills": trade_stats(brain_flat["fills"]["r_net"])
        if brain_flat and not brain_flat["fills"].empty
        else None,
        "static_portfolio_fills": trade_stats(stat_pf["fills"]["r_net"])
        if not stat_pf["fills"].empty
        else None,
        "brain_equal_size": perf(brain_flat["equity"]["equity"]) if brain_flat else None,
        "static_default": {
            **perf(stat_pf["equity"]["equity"]),
            **trade_stats(static.loc[static["status"] == "closed", "r_net"]),
        },
        "nifty50_buy_and_hold": perf(bench),
        "probability_calibration": calib,
        "current_month_selection": {
            "month": last_month.strftime("%Y-%m"),
            "variant": None
            if live["variant"] is None
            else dict(
                zip(
                    ("max_base_depth", "min_volume_ratio", "regime_filter", "exit_rule"),
                    live["variant"],
                )
            ),
            "train_trades": live["n"],
            "train_mean_r": live["mean_r"],
            "train_lcb80": None if not math.isfinite(live["lcb"]) else live["lcb"],
            "next_review": next_month.strftime("%Y-%m-%d"),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "swing_brain"
    (args.output_dir / "swing_brain_result.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    sel_log.to_csv(args.output_dir / "swing_brain_selection_log.csv", index=False)
    if not oos.empty:
        oos.to_csv(args.output_dir / "swing_brain_oos_trades.csv", index=False)
    if brain:
        brain["equity"].to_csv(args.output_dir / "swing_brain_equity.csv")
    # Inputs for monte_carlo.py: the equal-size brain (the paper-trading rules) and the
    # static default, as daily equity, the trades the portfolio took, and all signals.
    if brain_flat:
        brain_flat["equity"].to_csv(args.output_dir / "swing_brain_equal_equity.csv")
        brain_flat["fills"].to_csv(args.output_dir / "swing_brain_equal_fills.csv", index=False)
    stat_pf["equity"].to_csv(args.output_dir / "swing_static_equity.csv")
    stat_pf["fills"].to_csv(args.output_dir / "swing_static_fills.csv", index=False)
    static.to_csv(args.output_dir / "swing_static_trades.csv", index=False)
    (args.output_dir / "swing_brain_report.md").write_text(render(result), encoding="utf-8")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "brain",
                    "static_default",
                    "nifty50_buy_and_hold",
                    "months_in_cash",
                    "current_month_selection",
                )
            },
            indent=2,
            default=str,
        )
    )
    print(f"Report: {stem}_report.md")
    return 0


def _row(name, d):
    if not d:
        return f"| {name} | - | - | - | - | - | - | - |"
    return (
        f"| {name} | {d.get('total_return_pct')}% | {d.get('cagr_pct')}% | {d.get('sharpe')} | {d.get('max_drawdown_pct')}% | "
        f"{d.get('trades', '-')} | {d.get('win_rate_pct', '-')} | {d.get('mean_r', '-')} {d.get('mean_r_95ci', '')} |"
    )


def render(r: dict) -> str:
    cs = r["current_month_selection"]
    lines = [
        f"# NSE swing brain - walk-forward review ({r['data_to']})",
        "",
        "Out-of-sample only: each month's rules were chosen from trades that had closed before that month began. "
        f"Capital Rs {r['capital']:,.0f}; base risk 1% of equity, <= 8 positions, <= 25% per position, "
        "20% calendar-year loss limit; Dhan delivery charges and 10 bp slippage per side.",
        "",
        "| Strategy | Total return | CAGR | Sharpe | Max drawdown | Closed trades | Win % | Mean R [95% CI] |",
        "|---|---|---|---|---|---|---|---|",
        _row("Brain (monthly review, probability sizing)", r["brain"]),
        _row("Brain, equal size", r["brain_equal_size"]),
        _row("Static default rules", r["static_default"]),
        _row("NIFTY 50 buy and hold", r["nifty50_buy_and_hold"]),
        "",
        f"Months in cash (no variant with a positive 80% lower bound): {r['months_in_cash']} of {r['months_total']}.",
        "",
        "Trade columns above count every signal the rules selected; the portfolio could take only some of them "
        "(8-position and cash limits). Trades actually taken by the portfolio:",
        "",
        f"- Brain: {r['brain_portfolio_fills']}",
        f"- Brain, equal size (the paper-trading rules): {r.get('brain_equal_size_portfolio_fills')}",
        f"- Static default: {r['static_portfolio_fills']}",
        f"Signals: {r['candidates']} candidate breakouts; {r['skipped_chase']} skipped for opening > 5% above the base.",
        "",
        "## Variant choices",
        "",
    ]
    lines += [f"- {k}: {v} month(s)" for k, v in r["variant_frequency"].items()] or ["- none"]
    lines += ["", "## Probability model (out of sample)", ""]
    c = r["probability_calibration"]
    lines.append(
        f"- Brier {c['brier']} vs {c['brier_base_rate']} for the base rate; mean p {c['mean_p']} vs actual {c['actual_win_rate']} "
        f"({c['oos_trades']} trades). "
        + (
            "The model beats a constant win rate."
            if c["brier"] < c["brier_base_rate"]
            else "The model does NOT beat a constant win rate, so its probabilities carry no "
            "usable information; paper trading uses base risk."
        )
        if c
        else "- not enough trades"
    )
    lines += [
        "",
        "## Rules for the current month",
        "",
        f"- Month {cs['month']}: {cs['variant'] if cs['variant'] else 'CASH (no variant cleared the bar)'}; "
        f"trained on {cs['train_trades']} closed trades (mean R {cs['train_mean_r']}, 80% lower bound {cs['train_lcb80']}). "
        f"Next review {cs['next_review']}.",
        "",
        "## Caveats",
        "",
        "- The breakout rule is a transparent proxy for the VCP screener, not the screener itself.",
        "- Charges use a Rs 1 lakh reference trade; slippage is a fixed assumption. Past results do not predict future ones.",
        "- 108 variants were searched each month; the out-of-sample record already includes that selection effect.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
