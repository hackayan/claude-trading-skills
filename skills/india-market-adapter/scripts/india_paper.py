#!/usr/bin/env python3
"""Forward paper trading of the swing brain's current rules (no broker, no orders).

Run once per completed NSE session, after the panel and swing_brain.py have been
refreshed. Uses exactly the backtest's rules so paper and history are comparable:

1. Pending orders from the previous session's signals fill at today's open, unless the
   open is more than 5% above the base high (skipped, as in the backtest). The initial
   stop is the base low, at most 8% below the fill. Shares come from india_costs.py:
   risk = 1% of paper equity x the brain's probability multiplier, all Dhan charges and
   slippage included, at most 25% of equity per position, cash checked.
2. Open positions are re-simulated from their entry bar with swing_trades' exit rule;
   an exit dated on or before today is booked at that price.
3. Today's candidates that match the brain's variant for this month become pending
   orders for the next session (at most 8 positions; highest relative strength first).
   If the brain holds cash this month, no orders are created.
4. A calendar-year loss of 20% of the year's opening equity stops new orders.

Every entry and exit is also written to the trader-memory-core journal
(``state/india/paper/theses``) so the repository's review skills can read it.
State: ``state/india/paper/ledger.json``; report: ``reports/india/india_paper_<date>.md``.

Usage:
    python3 india_paper.py --capital 500000
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import india_costs  # noqa: E402
import india_panel  # noqa: E402
import india_universe  # noqa: E402
import nse_archive  # noqa: E402
import swing_brain  # noqa: E402
import swing_signals  # noqa: E402
import swing_trades  # noqa: E402

TMC = HERE.parents[1] / "trader-memory-core" / "scripts" / "trader_memory_cli.py"
STATE = Path("state") / "india" / "paper"
MAX_POSITIONS = 8
RISK_PCT = 1.0
MAX_POSITION_PCT = 25.0
YEAR_LOSS_LIMIT = 0.20


def load_ledger(path: Path, capital: float) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema_version": 1,
        "capital": capital,
        "cash": capital,
        "positions": [],
        "pending": [],
        "closed": [],
        "events": [],
        "year": None,
        "year_start_equity": capital,
        "halted": False,
        "last_session": None,
        "started": None,
    }


def save_ledger(path: Path, ledger: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def journal(args: list, cwd: Path) -> str:
    """Run trader-memory-core's CLI; return stdout and stderr together (raises on failure).

    The CLI reports the new thesis id on stdout ("Registered 1 thesis(es): th_...") and
    logs it on stderr ("INFO: Registered thesis th_..."); both are searched.
    """
    out = subprocess.run(
        [sys.executable, str(TMC), *args], cwd=cwd, capture_output=True, text=True, check=False
    )
    if out.returncode != 0:
        raise RuntimeError(f"trader-memory-core failed: {out.stderr.strip()[:300]}")
    return f"{out.stdout}\n{out.stderr}"


THESIS_ID = re.compile(r"Registered (?:thesis|\d+ thesis\(es\):) (th_[A-Za-z0-9_]+)")


def thesis_status(state_dir: Path, tid: str) -> str | None:
    path = state_dir / f"{tid}.yaml"
    if not path.exists():
        return None
    m = re.search(r"^status: (\S+)", path.read_text(encoding="utf-8"), re.MULTILINE)
    return m.group(1) if m else None


def journal_open(state_dir: Path, pos: dict, cwd: Path, save=lambda: None) -> str | None:
    """Register the paper fill as a thesis and walk it to ACTIVE.

    Resumable: the thesis id is saved in the ledger right after registration, and each
    later step runs only if the thesis has not reached it yet, so a crash between steps
    never creates a duplicate thesis.
    """
    tid = pos.get("thesis_id")
    if not tid:
        spec = {
            "ticker": pos["symbol"],
            "thesis_type": "pivot_breakout",
            "thesis_statement": f"Paper: NSE base breakout ({pos['variant']}), signal {pos['signal_date']}",
            "entry_price": pos["entry"],
            "entry_date": pos["entry_date"],
            "stop_loss": pos["stop"],  # the manual adapter reads flat keys
            "shares": pos["shares"],
        }
        spec_path = state_dir.parent / f"spec_{pos['symbol']}_{pos['entry_date']}.json".replace(
            "&", "_"
        )
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        try:
            text = journal(
                [
                    "ingest",
                    "--source",
                    "manual",
                    "--input",
                    str(spec_path),
                    "--state-dir",
                    str(state_dir),
                ],
                cwd,
            )
        finally:
            spec_path.unlink(missing_ok=True)
        m = THESIS_ID.search(text)
        if not m:
            return None
        tid = pos["thesis_id"] = m.group(1)
        save()
    store = ["store", "--state-dir", str(state_dir)]
    if thesis_status(state_dir, tid) == "IDEA":
        journal([*store, "transition", tid, "ENTRY_READY", "--reason", "paper fill"], cwd)
    if thesis_status(state_dir, tid) == "ENTRY_READY":
        journal(
            [
                *store,
                "open-position",
                tid,
                "--actual-price",
                f"{pos['fill']:.2f}",
                "--actual-date",
                pos["entry_date"],
                "--shares",
                str(pos["shares"]),
            ],
            cwd,
        )
    if thesis_status(state_dir, tid) != "ACTIVE":
        raise RuntimeError(f"thesis {tid} for {pos['symbol']} did not reach ACTIVE")
    return tid


def journal_close(state_dir: Path, pos: dict, cwd: Path) -> None:
    reason = (
        "stop_hit"
        if pos["exit_reason"].startswith("stop")
        else "target_hit"
        if pos["exit_reason"].startswith("target")
        else "time_stop"
        if pos["exit_reason"] in ("time", "max_hold")
        else "manual"
    )
    journal(
        [
            "store",
            "--state-dir",
            str(state_dir),
            "close",
            pos["thesis_id"],
            "--exit-reason",
            reason,
            "--actual-price",
            f"{pos['exit_fill']:.2f}",
            "--actual-date",
            pos["exit_date"],
        ],
        cwd,
    )


def sync_journal(ledger: dict, state_dir: Path, cwd: Path, save) -> None:
    """Write pending journal entries, saving the ledger after each one (idempotent on rerun)."""
    for pos in ledger["positions"] + ledger["closed"]:
        if pos.get("journal_open_pending"):
            tid = journal_open(state_dir, pos, cwd, save)
            if not tid:
                raise RuntimeError(f"trader-memory-core returned no thesis id for {pos['symbol']}")
            pos["thesis_id"], pos["journal_open_pending"] = tid, False
            save()
    for pos in ledger["closed"]:
        if pos.get("journal_close_pending") and not pos.get("journal_open_pending"):
            journal_close(state_dir, pos, cwd)
            pos["journal_close_pending"] = False
            save()


def symbol_arrays(feat: pd.DataFrame, symbol: str):
    g = feat[feat["symbol"] == symbol].sort_values("date").reset_index(drop=True)
    return g


def _adj_at(g: pd.DataFrame, day: str) -> float:
    """Panel adjustment multiplier on ``day`` (1.0 when the panel carries none)."""
    if "adj_mult" not in g.columns:
        return 1.0
    row = g.loc[g["date"] == pd.Timestamp(day), "adj_mult"]
    return float(row.iloc[0]) if len(row) else 1.0


def _rescale(item: dict, g: pd.DataFrame, ref_day: str, price_keys, ledger: dict, day: str) -> None:
    """Re-express stored prices on today's adjusted scale after a later split or bonus.

    The panel back-adjusts history when a new corporate action appears, so prices stored
    on an earlier scale must be multiplied by (new multiplier / stored multiplier) on the
    reference date; share counts are divided by the same ratio.
    """
    now = _adj_at(g, ref_day)
    ratio = now / item.get("adj_ref", now)
    if abs(ratio - 1) > 1e-9:
        for k in price_keys:
            if k in item and item[k] is not None:
                item[k] = item[k] * ratio
        if "shares" in item:
            item["shares"] = item["shares"] / ratio
        ledger["events"].append(
            {"date": day, "symbol": item["symbol"], "event": "rescaled", "ratio": round(ratio, 6)}
        )
    item["adj_ref"] = now


def step(
    ledger: dict,
    feat: pd.DataFrame,
    cand_today: pd.DataFrame,
    variant: dict | None,
    session: pd.Timestamp,
    rates: dict,
) -> dict:
    """Advance the ledger by one completed session. Journal writes are only flagged here."""
    day = session.strftime("%Y-%m-%d")
    slip = swing_trades.SLIPPAGE_BPS
    if ledger["year"] != session.year:
        ledger["year"], ledger["halted"] = session.year, False
        ledger["year_start_equity"] = ledger.get("last_equity", ledger["capital"])
    equity = ledger.get("last_equity", ledger["capital"])  # previous close: orders fill at the open
    # 1. fill pending orders at today's open
    still_pending = []
    for o in ledger["pending"]:
        g = symbol_arrays(feat, o["symbol"])
        row = g[g["date"] == session]
        if row.empty:
            # Not traded today: the order waits for the stock's next session (as in the
            # backtest), but expires after 10 calendar days.
            if pd.Timestamp(o["signal_date"]) >= session - pd.Timedelta(days=10):
                still_pending.append(o)
            else:
                ledger["events"].append(
                    {"date": day, "symbol": o["symbol"], "event": "order_expired"}
                )
            continue
        _rescale(o, g, o["signal_date"], ("base_high", "base_low"), ledger, day)
        opn = float(row["open"].iloc[0])
        if opn > o["base_high"] * (1 + swing_trades.MAX_CHASE):
            ledger["events"].append(
                {"date": day, "symbol": o["symbol"], "event": "skipped_chase", "open": opn}
            )
            continue
        stop = max(o["base_low"], opn * (1 - swing_trades.MAX_STOP))
        if stop >= opn:  # opened at or below the base low: no defined risk (backtest skips too)
            ledger["events"].append(
                {"date": day, "symbol": o["symbol"], "event": "skipped_no_risk", "open": opn}
            )
            continue
        try:
            size = india_costs.size_position(
                equity,
                RISK_PCT * o["size_mult"],
                opn,
                stop,
                "delivery",
                slip,
                MAX_POSITION_PCT,
                ledger["cash"],
                5.0,
                rates,
            )
        except ValueError as exc:
            ledger["events"].append(
                {"date": day, "symbol": o["symbol"], "event": "not_sized", "why": str(exc)}
            )
            continue
        if size["shares"] <= 0:
            ledger["events"].append(
                {
                    "date": day,
                    "symbol": o["symbol"],
                    "event": "not_sized",
                    "why": size["binding_constraint"],
                }
            )
            continue
        buy = india_costs.order_charges(
            "buy", "delivery", opn * (1 + slip / 1e4), size["shares"], rates
        )
        cost = size["shares"] * opn * (1 + slip / 1e4) + buy["total"]
        ledger["cash"] -= cost
        pos = {
            **o,
            "entry_date": day,
            "entry": opn,
            "fill": opn * (1 + slip / 1e4),
            "stop": stop,
            "shares": size["shares"],
            "cost_in": cost,
            "adj_ref": _adj_at(g, day),
            "thesis_id": None,
            "journal_open_pending": True,
        }
        ledger["positions"].append(pos)
        ledger["events"].append(
            {
                "date": day,
                "symbol": o["symbol"],
                "event": "entry",
                "shares": size["shares"],
                "price": opn,
                "stop": stop,
            }
        )
    ledger["pending"] = still_pending
    # 2. exits by re-simulating each open position from its entry bar
    keep = []
    for p in ledger["positions"]:
        g = symbol_arrays(feat, p["symbol"])
        g = g[g["date"] <= session].reset_index(drop=True)
        _rescale(p, g, p["entry_date"], ("entry", "fill", "stop", "last_close"), ledger, day)
        hit = g.index[g["date"] == pd.Timestamp(p["entry_date"])]
        if len(hit) == 0:  # symbol renamed at a series break: keep and flag for review
            ledger["events"].append(
                {"date": day, "symbol": p["symbol"], "event": "entry_bar_missing"}
            )
            keep.append(p)
            continue
        i = int(hit[0])
        j, px, reason = swing_trades._simulate_one(
            g["open"].to_numpy(),
            g["high"].to_numpy(),
            g["low"].to_numpy(),
            g["close"].to_numpy(),
            g["sma20"].to_numpy(),
            g["sma50"].to_numpy(),
            i,
            p["exit_rule"],
            p["entry"],
            p["stop"],
        )
        p["last_close"] = float(g["close"].iloc[-1])
        if reason == "open":
            keep.append(p)
            continue
        fill = px * (1 - slip / 1e4)
        sell = india_costs.order_charges("sell", "delivery", fill, int(round(p["shares"])), rates)
        proceeds = p["shares"] * fill - sell["total"]
        ledger["cash"] += proceeds
        p.update(
            {
                "exit_date": g["date"].iloc[j].strftime("%Y-%m-%d"),
                "exit": px,
                "exit_fill": fill,
                "exit_reason": reason,
                "pnl": proceeds - p["cost_in"],
                "r": (proceeds - p["cost_in"]) / (p["shares"] * (p["entry"] - p["stop"])),
                "journal_close_pending": True,
            }
        )
        ledger["closed"].append(p)
        ledger["events"].append(
            {
                "date": day,
                "symbol": p["symbol"],
                "event": "exit",
                "reason": reason,
                "price": px,
                "pnl": round(p["pnl"], 2),
            }
        )
    ledger["positions"] = keep
    equity = ledger["cash"] + sum(p["shares"] * p.get("last_close", p["entry"]) for p in keep)
    ledger["last_equity"] = equity
    # Daily marked equity for the weekly review (older ledgers start without it).
    ledger.setdefault("equity_history", []).append({"date": day, "equity": round(equity, 2)})
    if equity < ledger["year_start_equity"] * (1 - YEAR_LOSS_LIMIT):
        ledger["halted"] = True
    # 3. new pending orders from today's signals, with the rules chosen for this month
    if variant and not ledger["halted"]:
        v = (
            variant["max_base_depth"],
            variant["min_volume_ratio"],
            variant["regime_filter"],
            variant["exit_rule"],
        )
        c = cand_today.assign(exit_rule=v[3])
        c = c[swing_brain.variant_mask(c, v)].sort_values("rs_pct", ascending=False)
        held = {p["symbol"] for p in keep} | {o["symbol"] for o in ledger["pending"]}
        slots = MAX_POSITIONS - len(keep) - len(ledger["pending"])
        for r in c.itertuples(index=False):
            if slots <= 0:
                break
            if r.symbol in held or "~" in r.symbol:
                continue
            g = symbol_arrays(feat, r.symbol)
            ledger["pending"].append(
                {
                    "symbol": r.symbol,
                    "signal_date": day,
                    "base_high": float(r.base_high),
                    "base_low": float(r.base_low),
                    "rs_pct": float(r.rs_pct),
                    "exit_rule": v[3],
                    "variant": "|".join(map(str, v)),
                    "size_mult": float(getattr(r, "size_mult", 1.0) or 1.0),
                    "adj_ref": _adj_at(g, day),
                }
            )
            slots -= 1
    ledger["last_session"] = day
    return ledger


def month_variants(log_path: Path) -> dict:
    """Month (YYYY-MM) -> variant dict, from swing_brain's walk-forward selection log."""
    out = {}
    log = pd.read_csv(log_path)
    for r in log.itertuples(index=False):
        if isinstance(r.variant, str) and r.variant:
            d, vol, reg, ex = r.variant.split("|")
            out[r.month] = {
                "max_base_depth": float(d),
                "min_volume_ratio": float(vol),
                "regime_filter": reg,
                "exit_rule": ex,
            }
        else:
            out[r.month] = None
    return out


def render(ledger: dict, day: str, selection: dict) -> str:
    closed = ledger["closed"]
    pnl = sum(p["pnl"] for p in closed)
    wins = [p for p in closed if p["pnl"] > 0]
    lines = [
        f"# NSE paper trading - {day}",
        "",
        f"Paper equity Rs {ledger['last_equity']:,.0f} (start Rs {ledger['capital']:,.0f}, cash Rs {ledger['cash']:,.0f}); "
        f"realised P&L Rs {pnl:,.0f} on {len(closed)} closed trade(s), {len(wins)} winner(s). "
        f"{'NEW ENTRIES HALTED (20% yearly loss limit)' if ledger['halted'] else ''}",
        "",
        f"Rules this month: {selection.get('variant') or 'CASH (brain found no variant with a positive lower bound)'}",
        "",
        "## Open positions",
        "",
        "| Symbol | Entry date | Entry | Stop | Shares | Last close | Exit rule |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {p['symbol']} | {p['entry_date']} | {p['entry']:.2f} | {p['stop']:.2f} | {p['shares']} | {p.get('last_close', p['entry']):.2f} | {p['exit_rule']} |"
        for p in ledger["positions"]
    ] or ["| - | | | | | | |"]
    lines += [
        "",
        "## Orders for the next session (paper, buy at open)",
        "",
        "| Symbol | Signal date | Base high | Base low | RS pct |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {o['symbol']} | {o['signal_date']} | {o['base_high']:.2f} | {o['base_low']:.2f} | {o['rs_pct']:.1f} |"
        for o in ledger["pending"]
    ] or ["| - | | | | |"]
    lines += ["", "## Today's events", ""]
    lines += [f"- {e}" for e in ledger["events"] if e["date"] == day] or ["- none"]
    lines += ["", "Paper simulation only; no orders are sent to any broker."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Forward paper trading of the NSE swing brain")
    ap.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    ap.add_argument("--report-dir", type=Path, default=Path("reports") / "india")
    ap.add_argument("--state-dir", type=Path, default=STATE)
    ap.add_argument("--capital", type=float, default=500_000.0)
    args = ap.parse_args(argv)
    log_path = args.report_dir / "swing_brain_selection_log.csv"
    if not log_path.exists():
        print(f"ERROR: {log_path} missing; run swing_brain.py first", file=sys.stderr)
        return 1
    rules = month_variants(log_path)
    panel = india_panel.load_panel(args.cache_dir)
    session = panel["date"].max()
    if session.strftime("%Y-%m") not in rules:
        print(
            f"ERROR: no brain selection for {session:%Y-%m}; rerun swing_brain.py", file=sys.stderr
        )
        return 1
    ledger_path = args.state_dir / "ledger.json"
    ledger = load_ledger(ledger_path, args.capital)
    theses = args.state_dir / "theses"
    theses.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()

    def save():
        save_ledger(ledger_path, ledger)

    sync_journal(ledger, theses, cwd, save)  # finish journal writes a failed run left behind
    if ledger["last_session"] and pd.Timestamp(ledger["last_session"]) >= session:
        print(f"Paper ledger already at {ledger['last_session']}; nothing to do")
        return 0
    value = india_universe.wide(panel, "value")
    member = india_universe.liquidity_universe(value, 500, min_coverage=0.95)
    feat = swing_signals.add_cross_section(swing_signals.stock_features(panel), member)
    idx = nse_archive.load_index(args.cache_dir, nse_archive.sessions(args.cache_dir))
    names = idx["index"].str.upper()
    reg = swing_signals.regime_frame(
        str(args.report_dir / "market_breadth_data.csv"),
        idx[names == "NIFTY 50"].set_index("date")["close"],
        idx[names == "INDIA VIX"].set_index("date")["close"],
    )
    rates = india_costs.load_rates()
    if ledger["started"] is None:
        ledger["started"] = session.strftime("%Y-%m-%d")
    # catch up every session since the last run (normally just one); forward-only start
    if ledger["last_session"] is None:
        days = [session]
    else:
        days = sorted(
            pd.Timestamp(d)
            for d in feat["date"].unique()
            if d > pd.Timestamp(ledger["last_session"])
        )
    for d in days:
        if d not in reg.index:
            print(
                f"ERROR: breadth CSV has no row for {d:%Y-%m-%d}; rebuild it before paper trading "
                "(regime filters would silently switch off)",
                file=sys.stderr,
            )
            return 1
        month = d.strftime("%Y-%m")
        if month not in rules:
            print(f"ERROR: no brain selection for {month}; rerun swing_brain.py", file=sys.stderr)
            return 1
        today = swing_signals.candidates(feat[feat["date"] == d]).merge(
            reg, left_on="date", right_index=True, how="left"
        )
        for col in ("breadth_ok", "nifty_up"):
            today[col] = today[col].fillna(False).astype(bool)
        today["size_mult"] = (
            1.0  # base risk: the probability model did not beat a constant out of sample
        )
        ledger = step(ledger, feat, today, rules[month], d, rates)
        save()
        sync_journal(ledger, theses, cwd, save)
    report = args.report_dir / f"india_paper_{ledger['last_session']}.md"
    report.write_text(
        render(ledger, ledger["last_session"], {"variant": rules[session.strftime("%Y-%m")]}),
        encoding="utf-8",
    )
    print(
        f"Paper ledger advanced to {ledger['last_session']}: {len(ledger['positions'])} open, "
        f"{len(ledger['pending'])} pending, equity Rs {ledger['last_equity']:,.0f} -> {report}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
