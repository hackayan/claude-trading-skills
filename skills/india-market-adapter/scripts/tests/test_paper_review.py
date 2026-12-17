"""Tests for the weekly paper-ledger review."""

import pandas as pd
from india_paper_review import JUDGE_AT, equity_series, render, summarize


def _ledger(rs, history=None):
    return {
        "capital": 100_000.0,
        "started": "2026-12-16",
        "last_session": "2026-12-18",
        "positions": [{"symbol": "A"}],
        "pending": [],
        "closed": [{"r": r, "pnl": r * 1000} for r in rs],
        "halted": False,
        "equity_history": history or [],
    }


def test_equity_series_seeds_start_with_capital():
    s = equity_series(_ledger([], [{"date": "2026-12-17", "equity": 101_000.0}]))
    assert list(s.index) == [pd.Timestamp("2026-12-16"), pd.Timestamp("2026-12-17")]
    assert s.iloc[0] == 100_000.0


def test_summary_return_drawdown_and_nifty():
    hist = [{"date": "2026-12-17", "equity": 90_000.0}, {"date": "2026-12-18", "equity": 99_000.0}]
    nifty = pd.Series(
        [100.0, 98.0, 101.0], index=pd.to_datetime(["2026-12-16", "2026-12-17", "2026-12-18"])
    )
    s = summarize(_ledger([1.0, -1.0], hist), nifty, None)
    assert s["return_pct"] == -1.0
    assert s["max_drawdown_pct"] == -10.0
    assert s["nifty_return_pct"] == 1.0
    assert s["closed"]["trades"] == 2 and s["realized_pnl"] == 0
    assert not s["judge_ready"]
    assert "2 of 30 closed trades" in render(s, "2026-12-19")


def test_verdict_after_thirty_trades():
    hist_fills = {"trades": 300, "win_rate_pct": 38, "mean_r": 0.26, "mean_r_95ci": [0.05, 0.5]}
    bad = summarize(
        _ledger([-1.0] * JUDGE_AT), pd.Series(dtype=float), {"brain_portfolio_fills": hist_fills}
    )
    assert bad["judge_ready"]
    assert "BELOW the historical range" in render(bad, "2027-03-01")
    good = summarize(
        _ledger([2.0, 1.5, -1.0] * 10),
        pd.Series(dtype=float),
        {"brain_portfolio_fills": hist_fills},
    )
    assert "edge has held" in render(good, "2027-03-01")


def test_monte_carlo_band_in_review():
    import numpy as np

    hist_r = np.array([2.0, -1.0, -1.0] * 100)
    wide = {"trades": 300, "win_rate_pct": 33, "mean_r": 0.0, "mean_r_95ci": [-5.0, 5.0]}
    s = summarize(
        _ledger([-1.0] * JUDGE_AT),
        pd.Series(dtype=float),
        {"brain_equal_size_portfolio_fills": wide, "brain_portfolio_fills": None},
        hist_r,
    )
    assert s["history_portfolio_fills"] == wide  # the base-risk portfolio is preferred
    assert s["mc_band"]["trades"] == JUDGE_AT and s["mc_band"]["percentile"] < 5
    text = render(s, "2027-03-01")
    assert "Monte Carlo band" in text and "BELOW the historical range" in text
