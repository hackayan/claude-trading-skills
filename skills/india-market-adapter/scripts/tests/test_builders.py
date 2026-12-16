"""Known-answer tests for the universe, breadth and uptrend builders."""

import numpy as np
import pandas as pd
import pytest
from build_breadth_csv import above_ma, breadth_block, build, trend_with_hysteresis
from build_uptrend_csv import ratio_rows, uptrend_flags
from india_universe import liquidity_universe


def test_hysteresis_matches_upstream_rule():
    s = pd.Series([0.5, 0.5005, 0.502, 0.5025, 0.5017, 0.4990, 0.4995])
    # +0.0005 (flat), +0.0015 (up), +0.0005 (stay up), -0.0008 (stay: needs < -0.001),
    # -0.0025 (down), +0.0005 (stay down)
    assert trend_with_hysteresis(s).tolist() == [0, 0, 1, 1, 1, -1, -1]


def test_above_ma_eligibility_and_strictness():
    close = pd.DataFrame({"A": [1.0, 2.0, 3.0, 3.0], "B": [1.0, np.nan, 1.0, 1.0]})
    flags = above_ma(close, 2)
    assert np.isnan(flags.loc[0, "A"])  # MA not yet computable
    assert flags["A"].tolist()[1:] == [1.0, 1.0, 0.0]  # equal to MA is not above
    # A gap blanks every window that contains it (rows 1-2), as upstream; row 3 is eligible.
    assert flags["B"].iloc[:3].isna().all() and flags["B"].iloc[3] == 0.0


def test_liquidity_universe_uses_only_prior_month():
    days = pd.bdate_range("2024-01-01", "2024-04-30")
    value = pd.DataFrame({"A": 100.0, "B": 50.0, "C": 10.0}, index=days)
    # C becomes the most traded stock in March; it must not enter until April.
    value.loc["2024-03-01":, "C"] = 1000.0
    member = liquidity_universe(value, size=2, window=20, min_coverage=0.9)
    assert not member.loc["2024-01-31"].any()  # January has no prior ranking month
    assert member.loc["2024-02-15"].tolist() == [True, True, False]
    assert member.loc["2024-03-15"].tolist() == [True, True, False]
    assert member.loc["2024-04-15"].tolist() == [True, False, True]


def test_liquidity_universe_requires_trading_coverage():
    days = pd.bdate_range("2024-01-01", "2024-02-29")
    value = pd.DataFrame({"A": 100.0, "B": 500.0}, index=days)
    value.loc[days[::2], "B"] = np.nan  # B trades only half the sessions
    member = liquidity_universe(value, size=2, window=20, min_coverage=0.8)
    assert member.loc["2024-02-15"].tolist() == [True, False]


def test_breadth_known_answer():
    days = pd.bdate_range("2023-01-02", periods=260)
    up = pd.Series(np.linspace(100, 200, 260), index=days)
    down = pd.Series(np.linspace(200, 100, 260), index=days)
    close = pd.DataFrame({"U1": up, "U2": up * 2, "D1": down, "D2": down / 2})
    member = pd.DataFrame(True, index=days, columns=close.columns)
    price = up.rename("price")
    detail, summary, diag = build(close, member, price, size=4)
    # Two of four members trend up -> raw breadth exactly 0.5 once MA-eligible.
    assert detail["Breadth_Index_Raw"].eq(0.5).all()
    assert detail["Date"].iloc[0] == days[199].strftime("%Y-%m-%d")
    assert detail["Coverage_200"].eq(1.0).all()
    assert list(summary["Metric"][:2]) == ["Average Peaks (200MA)", "Average Troughs (8MA < 0.4)"]
    required = {
        "Date",
        "S&P500_Price",
        "Breadth_Index_Raw",
        "Breadth_Index_200MA",
        "Breadth_Index_8MA",
        "Breadth_200MA_Trend",
        "Bearish_Signal",
        "Is_Peak",
        "Is_Trough",
        "Is_Trough_8MA_Below_04",
    }
    assert required <= set(detail.columns)


def test_breadth_block_flags_peak_and_bearish():
    t = np.arange(600)
    raw = pd.Series(0.5 + 0.3 * np.sin(t / 60.0))
    flags = pd.DataFrame({"x": raw})  # mean over one column = raw
    block = breadth_block(flags, 200, 50, 0.015, 0.4)
    assert len(block["peaks"]) >= 1
    trend = block["trend"]
    bearish = (trend == -1) & (block["short"] < block["long"])
    assert bearish.any() and (~bearish).any()


def _panel(symbol, closes, value=2e7, start="2023-01-02", raw=None):
    days = pd.bdate_range(start, periods=len(closes))
    closes = np.asarray(closes, dtype=float)
    raw = closes if raw is None else np.asarray(raw, dtype=float)
    return pd.DataFrame(
        {
            "date": days,
            "symbol": symbol,
            "close": closes,
            "raw_close": raw,
            "low": closes * 0.99,
            "value": value,
        }
    )


def test_uptrend_flags_conditions():
    n = 300
    rising = np.linspace(100, 300, n)  # meets every condition at the end
    falling = np.linspace(300, 100, n)  # fails SMA tests
    cheap = np.linspace(5, 15, n)  # rising but below the Rs 20 price floor -> not in base
    thin = rising.copy()  # rising but traded value below the floor -> not in base
    panel = pd.concat(
        [
            _panel("UP", rising),
            _panel("DOWN", falling),
            _panel("CHEAP", cheap),
            _panel("THIN", thin, value=1e5),
        ],
        ignore_index=True,
    )
    base, up = uptrend_flags(panel, min_price=20, min_traded_value=1e7)
    last = base.index[-1]
    assert base.loc[last].to_dict() == {"CHEAP": False, "DOWN": True, "THIN": False, "UP": True}
    assert up.loc[last].to_dict() == {"CHEAP": False, "DOWN": False, "THIN": False, "UP": True}
    # Before 200 traded sessions SMA200 is missing, so nothing is in uptrend yet.
    assert not up.iloc[150].any()


def test_uptrend_indicators_use_own_trading_days():
    n = 300
    rising = _panel("GAP", np.linspace(100, 300, n))
    rising = rising.drop(index=[250])  # one non-trading session late in the history
    other = _panel("OTHER", np.linspace(100, 300, n))
    base, up = uptrend_flags(pd.concat([rising, other], ignore_index=True), 20, 1e7)
    # The gap does not blank SMA200 for the following sessions.
    assert bool(up["GAP"].iloc[-1]) is True


def test_ratio_rows_match_dashboard_formula():
    days = pd.bdate_range("2024-01-01", periods=12)
    base = pd.DataFrame(True, index=days, columns=["A", "B", "C", "D"])
    up = pd.DataFrame(False, index=days, columns=base.columns)
    up.iloc[:, 0] = True
    up.iloc[6:, 1] = True
    rows = ratio_rows("all", base, up)
    expected_ratio = [0.25] * 6 + [0.5] * 6
    assert rows["ratio"].tolist() == pytest.approx(expected_ratio)
    assert rows["ma_10"].iloc[9] == pytest.approx(np.mean(expected_ratio[:10]))
    assert rows["slope"].iloc[10] == pytest.approx(
        np.mean(expected_ratio[1:11]) - np.mean(expected_ratio[:10])
    )
    assert rows["trend"].iloc[10] == "up" and rows["trend"].iloc[0] == "down"


def test_price_floor_uses_raw_close_not_split_adjusted_history():
    # Traded at Rs 100-300 (raw); a later 1:10 split scales the adjusted history to 10-30.
    raw = np.linspace(100, 300, 300)
    panel = _panel("SPLIT", raw / 10, raw=raw)
    base, _ = uptrend_flags(panel, min_price=20, min_traded_value=1e7)
    # Row 20 (traded-value window filled): raw ~Rs 113 passes the Rs 20 floor while the
    # adjusted ~Rs 11 would not.
    assert bool(base["SPLIT"].iloc[20]) is True
