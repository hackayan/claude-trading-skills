"""Tests for the risk-adjusted strategy scorecard."""

import math

import numpy as np
import pandas as pd
import pytest
from strategy_scorecard import (
    band,
    bootstrap,
    curve_stats,
    daily_rf,
    drawdown_stats,
    sharpe,
    sortino,
    trade_stats,
)


def test_sharpe_and_sortino_definitions():
    r = np.array([0.01, -0.01, 0.02, -0.005])
    rf = 0.0
    ex = r - rf
    assert sharpe(r, rf) == pytest.approx(ex.mean() / ex.std(ddof=1) * math.sqrt(252))
    dd = math.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    assert sortino(r, rf) == pytest.approx(ex.mean() / dd * math.sqrt(252))
    # upside-only volatility does not hurt Sortino but does hurt Sharpe
    calm = np.array([0.001] * 9 + [-0.002])
    jumpy = np.array([0.001] * 8 + [0.05, -0.002])
    assert sortino(jumpy, 0) > sortino(calm, 0)
    assert math.isnan(sortino(np.array([0.01, 0.02]), 0))  # no downside at all
    assert daily_rf(6.5) == pytest.approx(1.065 ** (1 / 252) - 1)


def test_bands_follow_the_rule_of_thumb():
    assert [band(x) for x in (0.5, 1.0, 1.9, 2.0, 3.1)] == [
        "weak",
        "good",
        "good",
        "excellent",
        "excellent",
    ]
    assert band(float("nan")) == "n/a"


def test_drawdown_and_underwater_days():
    idx = pd.to_datetime(["2024-01-01", "2024-01-11", "2024-01-21", "2024-02-10", "2024-03-01"])
    eq = pd.Series([100, 80, 90, 101, 95], index=idx, dtype=float)
    d = drawdown_stats(eq)
    assert d["max_drawdown_pct"] == -20.0
    assert d["longest_underwater_days"] == 40  # 1 Jan peak, new peak on 10 Feb
    assert d["current_drawdown_pct"] == pytest.approx((95 / 101 - 1) * 100, abs=0.01)
    assert d["still_underwater_days"] == 20  # below the 10 Feb peak since then
    c = curve_stats(eq, 0.0)
    assert c["calmar"] == pytest.approx(c["cagr_pct"] / 20.0, abs=0.01)


def test_trade_stats_payoff_and_expectancy():
    fills = pd.DataFrame(
        {
            "entry": [100.0, 100.0, 100.0, 100.0],
            "exit": [120.0, 95.0, 96.0, 110.0],
            "r_net": [2.0, -1.0, -0.8, 1.0],
        }
    )
    t = trade_stats(fills, months=2)
    assert t["trades"] == 4 and t["trades_per_month"] == 2.0 and t["win_rate_pct"] == 50.0
    assert t["payoff_ratio"] == pytest.approx(1.5 / 0.9, abs=0.01)
    assert t["expectancy_r"] == pytest.approx(0.3)
    assert t["avg_win_pct"] == 15.0 and t["avg_loss_pct"] == -4.5
    assert trade_stats(pd.DataFrame(columns=["entry", "exit", "r_net"]), 1) == {"trades": 0}


def test_bootstrap_compares_jointly_with_benchmark():
    rng = np.random.default_rng(3)
    n = 800
    bench = rng.normal(0.0004, 0.01, n)
    better = bench + 0.0015  # same noise, higher return every day
    rets = pd.DataFrame({"S": better, "B": bench})
    out = bootstrap(rets, 0.0, 400, 20, 1, "B")
    assert out["S"]["p_sortino_above_benchmark"] == 1.0
    lo, hi = out["S"]["sortino_90pct"]
    assert lo < hi
    assert "p_sortino_above_benchmark" not in out["B"]
