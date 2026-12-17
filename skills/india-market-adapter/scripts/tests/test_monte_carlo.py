"""Tests for the Monte Carlo risk checks."""

import numpy as np
import pandas as pd
import pytest
from monte_carlo import (
    band_position,
    daily_returns,
    longest_streak,
    paper_band,
    path_metrics,
    path_risk,
    r_drawdown,
    random_entry_matrix,
    random_entry_test,
    stationary_bootstrap,
    trade_risk,
)


def test_stationary_bootstrap_bounds_and_blocks():
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap(10, 50, 200, 5, rng)
    assert idx.shape == (200, 50) and idx.min() >= 0 and idx.max() <= 9
    # a huge mean block never jumps: each path walks forward and wraps around
    long = stationary_bootstrap(10, 25, 3, 1e12, np.random.default_rng(1))
    assert ((np.diff(long, axis=1) % 10) == 1).all()
    # mean block 1 is the i.i.d. bootstrap: no forced continuation
    iid = stationary_bootstrap(1000, 2000, 1, 1, np.random.default_rng(2))
    assert ((np.diff(iid[0]) % 1000) == 1).mean() < 0.01
    with pytest.raises(ValueError):
        stationary_bootstrap(0, 5, 5, 2, rng)


def test_path_metrics_drawdown_counts_start_as_peak():
    m = path_metrics(np.array([[0.10, -0.50, 0.20], [-0.10, 0.0, 0.0]]))
    assert m["total"][0] == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert m["max_dd"][0] == pytest.approx(-0.5)
    assert m["max_dd"][1] == pytest.approx(-0.1)  # a fall from the start is a drawdown
    assert m["low_vs_start"][0] == pytest.approx(0.55 - 1)


def test_streak_and_r_drawdown():
    r = np.array([[1.0, -1, -1, -1, 2, -1, -1, 3.0]])
    assert longest_streak(r <= 0)[0] == 3
    assert r_drawdown(r)[0] == pytest.approx(-3.0)  # from +1 down to -2
    assert r_drawdown(np.array([[-1.0, -1.0]]))[0] == pytest.approx(-2.0)


def test_paper_band_and_position_with_constant_r():
    r = np.ones(40)
    band = paper_band(r, 10, 500, 5, 3)
    assert band["10"]["p5"] == band["10"]["p95"] == 10.0
    assert band["3"]["p_negative"] == 0.0
    pos = band_position(r, np.array([1.0, 1.0, -1.0]), sims=500)
    assert pos["trades"] == 3 and pos["cum_r"] == 1.0 and pos["percentile"] == 0.0
    assert band_position(r, np.array([])) is None


def test_band_position_percentile_is_monotone():
    rng = np.random.default_rng(5)
    hist = rng.normal(0.25, 1.5, 300)
    lo = band_position(hist, np.full(30, -1.0), sims=2000)
    hi = band_position(hist, np.full(30, 2.0), sims=2000)
    assert lo["percentile"] < 5 < 95 < hi["percentile"]


def test_trade_risk_history_fields():
    r = np.array([1.0, -1, -1, 2, -1, -1, -1, -1, 3, -1] * 5)
    out = trade_risk(r, 20, 300, 3, 1)
    assert out["trades_per_year"] == 20
    assert out["history"]["longest_losing_streak"] == 4
    assert out["one_year_longest_losing_streak"]["p5"] >= 1


def test_path_risk_joint_draws_and_history():
    idx = pd.bdate_range("2021-01-01", periods=600)
    rng = np.random.default_rng(9)
    a = pd.Series(np.cumprod(1 + rng.normal(0.0008, 0.01, 600)), index=idx)
    curves = {
        "A": a,
        "B": a * 1.0,
        "N": pd.Series(np.cumprod(1 + rng.normal(0, 0.01, 600)), index=idx),
    }
    rets, years = daily_returns(curves)
    assert len(rets) == 599 and years == pytest.approx((idx[-1] - idx[0]).days / 365.25)
    out = path_risk(rets, years, 300, 10, 4, benchmark="N")
    # identical series drawn with the same blocks give identical distributions
    assert out["A"]["one_year_return_pct"] == out["B"]["one_year_return_pct"]
    assert out["A"]["p_one_year_behind_benchmark"] == out["B"]["p_one_year_behind_benchmark"]
    assert "p_one_year_behind_benchmark" not in out["N"]
    hist_total = a.iloc[-1] / a.iloc[0]
    assert out["A"]["history"]["cagr_pct"] == pytest.approx(
        (hist_total ** (1 / years) - 1) * 100, abs=0.01
    )


def _feat():
    days = pd.bdate_range("2024-01-01", periods=6)
    rows = []
    for sym, drift in (("UP", 2.0), ("FLAT", 0.0), ("DOWN", -3.0), ("SIG", 1.0)):
        for k, d in enumerate(days):
            px = 100 + drift * k
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": px,
                    "high": px + 0.5,
                    "low": px - 0.5,
                    "close": px,
                    "sma20": np.nan,
                    "sma50": np.nan,
                    "member": True,
                }
            )
    return pd.DataFrame(rows), days


def test_random_entries_use_same_day_stop_and_rule():
    feat, days = _feat()
    trade = pd.DataFrame(
        [
            {
                "symbol": "SIG",
                "signal_date": days[0],
                "entry": 101.0,
                "stop": 95.95,  # 5% stop distance
                "exit_rule": "time20",
                "r_net": 0.5,
            }
        ]
    )
    import swing_trades

    # UP (+2/day) and FLAT neither stop out nor reach a 10% target or 20 sessions, so
    # they stay open (excluded); DOWN (-3/day) is entered at the next open 97 with a 5%
    # stop (92.15) and the session opening at 91 gaps through it: exit at that open.
    slip, frac = swing_trades.SLIPPAGE_BPS / 10_000, swing_trades.cost_fraction()
    entry, stop, out = 97.0, 97.0 * 0.95, 91.0
    expected = (out * (1 - slip) - entry * (1 + slip) - frac * entry * (1 + slip)) / (entry - stop)
    assert -1.4 < expected < -1.2
    for rule in ("time20", "target2R"):
        trade.loc[0, "exit_rule"] = rule
        mat = random_entry_matrix(trade, feat, 40, 0)
        assert mat.shape == (1, 40)
        vals = mat[~np.isnan(mat)]
        assert 0 < vals.size < 40 and np.allclose(vals, expected)


def test_random_entry_test_p_value():
    real = np.array([1.0, 1.0, 1.0])
    rnd = np.array([[0.0, -1.0, np.nan], [0.0, 0.5, 0.0], [np.nan, np.nan, np.nan]])
    out = random_entry_test(real, rnd, 1000, 0)
    assert out["trades"] == 2  # the trade without any random counterpart is dropped
    assert out["signals_mean_r"] == 1.0
    assert out["p_value"] == pytest.approx(1 / 1001) and out["p_value_at_floor"] is True
    assert out["dropped_no_counterpart"] == 1
    with pytest.raises(ValueError):
        random_entry_test(real[:1], rnd[2:], 10, 0)
