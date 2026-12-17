"""Known-answer tests for the swing trade simulator, brain selection and paper ledger."""

import numpy as np
import pandas as pd
import pytest
import swing_brain
import swing_trades
from india_costs import load_rates
from india_paper import load_ledger, month_variants, step, sync_journal

RATES = load_rates()


def _bars(opens, highs, lows, closes, sma20=None, sma50=None):
    n = len(closes)
    nan = np.full(n, np.nan)
    return (
        np.array(opens, float),
        np.array(highs, float),
        np.array(lows, float),
        np.array(closes, float),
        nan if sma20 is None else np.array(sma20, float),
        nan if sma50 is None else np.array(sma50, float),
    )


def test_stop_gap_fills_at_open_and_intraday_stop_at_stop():
    o, h, lo, c, s20, s50 = _bars([100, 99, 90], [101, 100, 91], [99, 96, 89], [100, 97, 90])
    j, px, why = swing_trades._simulate_one(o, h, lo, c, s20, s50, 0, "time20", 100, 95)
    assert (j, px, why) == (2, 90, "stop_gap")  # opened below the stop on bar 2
    o, h, lo, c, s20, s50 = _bars([100, 99], [101, 100], [99, 94], [100, 96])
    j, px, why = swing_trades._simulate_one(o, h, lo, c, s20, s50, 0, "time20", 100, 95)
    assert (j, px, why) == (1, 95, "stop")


def test_target_and_stop_same_bar_assumes_stop():
    o, h, lo, c, s20, s50 = _bars([100, 100], [101, 111], [99, 94], [100, 105])
    j, px, why = swing_trades._simulate_one(o, h, lo, c, s20, s50, 0, "target2R", 100, 95)
    assert why == "stop" and px == 95


def test_trail_exit_happens_at_next_open():
    o, h, lo, c, s20, s50 = _bars(
        [100, 102, 98, 97],
        [101, 103, 99, 98],
        [99.5, 101, 97, 96],
        [100, 102, 97.5, 97],
        sma50=[90, 99, 99, 99],
    )
    j, px, why = swing_trades._simulate_one(o, h, lo, c, s20, s50, 0, "trail50", 100, 90)
    assert (j, px, why) == (3, 97, "trail_exit")  # close 97.5 < 99 on bar 2 -> sell bar 3 open


def test_open_trade_reported_when_data_ends():
    o, h, lo, c, s20, s50 = _bars([100, 101], [101, 102], [99.5, 100], [100, 101])
    j, px, why = swing_trades._simulate_one(o, h, lo, c, s20, s50, 0, "time20", 100, 95)
    assert why == "open" and j == 1


def test_selection_uses_only_trades_closed_before_the_month():
    rows = []
    for k in range(40):  # 40 good trades that closed in 2024
        rows.append(
            {
                "signal_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=k),
                "exit_date": pd.Timestamp("2024-06-01"),
                "status": "closed",
                "r_net": 1.0 + 0.01 * k,
                "exit_rule": "trail50",
                "base_depth": 0.05,
                "vol_ratio": 3.0,
                "breadth_ok": True,
                "nifty_up": True,
            }
        )
    future = [{**r, "exit_date": pd.Timestamp("2025-03-15"), "r_net": -5.0} for r in rows]
    trades = pd.DataFrame(rows + future)
    sel = swing_brain.select(trades, pd.Timestamp("2025-01-01"))
    assert (
        sel["variant"] is not None and sel["n"] == 40 and sel["mean_r"] > 1
    )  # future losses unseen


def test_selection_goes_to_cash_without_a_positive_bound():
    rows = [
        {
            "signal_date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=k),
            "exit_date": pd.Timestamp("2024-06-01"),
            "status": "closed",
            "r_net": (-1) ** k * 1.0 - 0.05,
            "exit_rule": e,
            "base_depth": 0.05,
            "vol_ratio": 3.0,
            "breadth_ok": True,
            "nifty_up": True,
        }
        for k in range(40)
        for e in swing_trades.EXITS
    ]
    sel = swing_brain.select(pd.DataFrame(rows), pd.Timestamp("2025-01-01"))
    assert sel["variant"] is None


def test_logistic_fit_recovers_direction():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 1))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(0.5 + 2.0 * x[:, 0])))).astype(float)
    w = swing_brain.fit_logistic(x, y, ridge=0.0)
    assert w[1] == pytest.approx(2.0, abs=0.25) and w[0] == pytest.approx(0.5, abs=0.2)


def _feat():
    # 1-7 Dec 2026 (5 sessions). Entry 3 Dec at the open (110), stop 103 (base low).
    # 7 Dec: low 103.5 stays above the stop, close 103.8 is below SMA50 104 -> sell next open.
    days = pd.bdate_range("2026-12-01", periods=5)
    return pd.DataFrame(
        {
            "date": days,
            "symbol": "AAA",
            "open": [100, 100, 110, 112, 105],
            "high": [101, 101, 113, 114, 106],
            "low": [99, 99, 109, 111, 103.5],
            "close": [100, 100, 112, 113, 103.8],
            "sma20": np.nan,
            "sma50": [90, 90, 95, 96, 104],
        }
    )


def test_paper_ledger_entry_and_trail_exit_are_booked_once():
    feat = _feat()
    ledger = load_ledger(__import__("pathlib").Path("does-not-exist.json"), 500_000)
    ledger["year"], ledger["last_equity"] = 2026, 500_000
    ledger["pending"] = [
        {
            "symbol": "AAA",
            "signal_date": "2026-12-02",
            "base_high": 108.0,
            "base_low": 103.0,
            "rs_pct": 90.0,
            "exit_rule": "trail50",
            "variant": "x",
            "size_mult": 1.0,
        }
    ]
    no_cands = pd.DataFrame(columns=["symbol"])
    for d in feat["date"][2:]:
        ledger = step(ledger, feat, no_cands, None, d, RATES)
    opened = ledger["positions"]
    assert (
        len(opened) == 1 and opened[0]["entry"] == 110 and opened[0]["stop"] == pytest.approx(103.0)
    )
    assert opened[0]["journal_open_pending"] is True
    # close 103.8 < SMA50 104 on 2026-12-07 -> sell at the next open; no next bar yet -> still open
    assert ledger["closed"] == []
    feat2 = pd.concat(
        [
            feat,
            pd.DataFrame(
                {
                    "date": [pd.Timestamp("2026-12-08")],
                    "symbol": ["AAA"],
                    "open": [104.5],
                    "high": [105.0],
                    "low": [104.0],
                    "close": [104.2],
                    "sma20": [np.nan],
                    "sma50": [104.0],
                }
            ),
        ]
    )
    ledger = step(ledger, feat2, no_cands, None, pd.Timestamp("2026-12-08"), RATES)
    closed = ledger["closed"]
    assert (
        len(closed) == 1 and closed[0]["exit"] == 104.5 and closed[0]["exit_reason"] == "trail_exit"
    )
    assert (
        ledger["positions"] == []
        and closed[0]["pnl"] < 0
        and closed[0]["journal_close_pending"] is True
    )


def test_paper_skips_chasing_open():
    feat = _feat()
    ledger = load_ledger(__import__("pathlib").Path("x.json"), 500_000)
    ledger["year"], ledger["last_equity"] = 2026, 500_000
    ledger["pending"] = [
        {
            "symbol": "AAA",
            "signal_date": "2026-12-02",
            "base_high": 100.0,
            "base_low": 95.0,
            "rs_pct": 90.0,
            "exit_rule": "trail50",
            "variant": "x",
            "size_mult": 1.0,
        }
    ]
    ledger = step(ledger, feat, pd.DataFrame(columns=["symbol"]), None, feat["date"][2], RATES)
    assert (
        ledger["positions"] == [] and ledger["events"][-1]["event"] == "skipped_chase"
    )  # open 110 > 105


def test_paper_skips_open_at_or_below_base_low_instead_of_crashing():
    feat = _feat()
    feat.loc[2, ["open", "low"]] = [90.0, 89.0]
    ledger = load_ledger(__import__("pathlib").Path("x.json"), 500_000)
    ledger["year"], ledger["last_equity"] = 2026, 500_000
    ledger["pending"] = [
        {
            "symbol": "AAA",
            "signal_date": "2026-12-02",
            "base_high": 101.0,
            "base_low": 95.0,
            "rs_pct": 90.0,
            "exit_rule": "trail50",
            "variant": "x",
            "size_mult": 1.0,
        }
    ]
    ledger = step(ledger, feat, pd.DataFrame(columns=["symbol"]), None, feat["date"][2], RATES)
    assert ledger["positions"] == [] and ledger["events"][-1]["event"] == "skipped_no_risk"


def test_paper_rescales_stored_prices_after_a_later_split():
    feat = (
        _feat()
        .astype({"open": float, "high": float, "low": float, "close": float, "sma50": float})
        .assign(adj_mult=1.0)
    )
    ledger = load_ledger(__import__("pathlib").Path("x.json"), 500_000)
    ledger["year"], ledger["last_equity"] = 2026, 500_000
    ledger["pending"] = [
        {
            "symbol": "AAA",
            "signal_date": "2026-12-02",
            "base_high": 108.0,
            "base_low": 103.0,
            "rs_pct": 90.0,
            "exit_rule": "trail50",
            "variant": "x",
            "size_mult": 1.0,
            "adj_ref": 1.0,
        }
    ]
    ledger = step(
        ledger, feat.iloc[:3], pd.DataFrame(columns=["symbol"]), None, feat["date"][2], RATES
    )
    shares = ledger["positions"][0]["shares"]
    # A 1:2 split appears on 4 Dec: the rebuilt panel halves every earlier price.
    split = feat.iloc[:4].copy()
    for col in ("open", "high", "low", "close", "sma50"):
        split.loc[:2, col] = split.loc[:2, col] * 0.5
    split.loc[3, ["open", "high", "low", "close"]] = [56.0, 57.0, 55.5, 56.5]
    split.loc[3, "sma50"] = 48.0
    split.loc[:2, "adj_mult"] = 0.5
    ledger = step(ledger, split, pd.DataFrame(columns=["symbol"]), None, feat["date"][3], RATES)
    p = ledger["positions"][0]
    assert p["entry"] == pytest.approx(55.0) and p["stop"] == pytest.approx(51.5)
    assert p["shares"] == pytest.approx(shares * 2) and ledger["closed"] == []  # no false stop-out


def test_month_variants_and_journal_sync_are_idempotent(tmp_path, monkeypatch):
    log = tmp_path / "log.csv"
    log.write_text(
        "month,variant,train_trades\n2026-11,,10\n2026-12,0.2|1.0|breadth|trail50,1189\n",
        encoding="utf-8",
    )
    rules = month_variants(log)
    assert rules["2026-11"] is None and rules["2026-12"]["regime_filter"] == "breadth"
    import india_paper

    calls = []
    monkeypatch.setattr(india_paper, "journal_open", lambda *a: calls.append("open") or "th_9")
    monkeypatch.setattr(india_paper, "journal_close", lambda *a: calls.append("close"))
    ledger = {
        "positions": [{"symbol": "A", "journal_open_pending": True}],
        "closed": [
            {
                "symbol": "B",
                "journal_open_pending": False,
                "thesis_id": "th_1",
                "journal_close_pending": True,
            }
        ],
    }
    saves = []
    sync_journal(ledger, tmp_path, tmp_path, lambda: saves.append(1))
    sync_journal(ledger, tmp_path, tmp_path, lambda: saves.append(1))  # rerun writes nothing new
    assert (
        calls == ["open", "close"]
        and len(saves) == 2
        and ledger["positions"][0]["thesis_id"] == "th_9"
    )


def _fill(symbol="GLEN"):
    return {
        "symbol": symbol,
        "signal_date": "2026-12-16",
        "variant": "0.2|1.0|breadth|trail50",
        "entry_date": "2026-12-17",
        "entry": 3113.0,
        "fill": 3116.11,
        "stop": 2863.96,
        "shares": 19,
        "thesis_id": None,
        "journal_open_pending": True,
    }


def test_journal_open_with_the_real_trader_memory_cli(tmp_path):
    """No mocks: the paper journal must parse the CLI's real output (17 Dec failure)."""
    import india_paper

    theses = tmp_path / "theses"
    theses.mkdir()
    pos = _fill()
    saves = []
    tid = india_paper.journal_open(theses, pos, tmp_path, lambda: saves.append(1))
    assert tid and tid.startswith("th_glen")
    assert pos["thesis_id"] == tid and saves  # id saved before the transitions run
    text = (theses / f"{tid}.yaml").read_text(encoding="utf-8")
    assert "status: ACTIVE" in text
    assert "stop_loss: 2863.96" in text
    # rerun after a crash between steps resumes the same thesis, no duplicate
    assert india_paper.journal_open(theses, pos, tmp_path, lambda: None) == tid
    assert len(list(theses.glob("th_*.yaml"))) == 1
