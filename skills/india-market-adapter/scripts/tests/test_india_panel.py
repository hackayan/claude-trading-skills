"""Known-answer tests for corporate-action adjustment and symbol joins."""

import numpy as np
import pandas as pd
from india_panel import adjustment_factors, apply_symbol_changes, select_equities


def _rows(symbol, closes, prevs, start="2024-01-01", isin="INE000A01011", series="EQ"):
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame(
        {
            "date": dates,
            "symbol": symbol,
            "series": series,
            "isin": isin,
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "prevclose": prevs,
            "volume": 1000.0,
            "value": [c * 1000 for c in closes],
            "trades": 10,
        }
    )


def _ca(symbol, ex_date, factor):
    return pd.DataFrame(
        {"symbol": [symbol], "ex_date": [pd.Timestamp(ex_date)], "factor": [factor]}
    )


def test_split_is_back_adjusted_from_exchange_prevclose():
    # 1:2 split on day 3: exchange prevclose 50 vs last close 100 (UDiFF-style adjustment).
    frame = _rows("AAA", [100, 100, 51, 52], [100, 100, 50, 51])
    out, events = adjustment_factors(frame)
    assert events["status"].tolist() == ["adjusted"] and events["source"].tolist() == ["prevclose"]
    np.testing.assert_allclose(out["close"] * out["adj_mult"], [50, 50, 51, 52])
    np.testing.assert_allclose(out["volume"] / out["adj_mult"], [2000, 2000, 1000, 1000])


def test_nse_corporate_action_adjusts_when_prevclose_is_unadjusted():
    # Old bhavcopy format: prevclose stays at the unadjusted 400 on the bonus ex-date.
    frame = _rows("AAA", [400, 400, 205], [400, 400, 400])
    out, events = adjustment_factors(frame, _ca("AAA", frame["date"][2], 0.5))
    assert events["source"].tolist() == ["nse_ca"] and events["status"].tolist() == ["adjusted"]
    np.testing.assert_allclose(out["close"] * out["adj_mult"], [200, 200, 205])
    assert set(out["symbol"]) == {"AAA"}


def test_ex_date_on_non_trading_day_maps_to_next_session():
    frame = _rows("AAA", [400, 205], [400, 400], start="2024-01-05")  # Fri, Mon
    out, events = adjustment_factors(frame, _ca("AAA", "2024-01-06", 0.5))  # Saturday ex-date
    assert events["status"].tolist() == ["adjusted"]
    np.testing.assert_allclose(out["close"] * out["adj_mult"], [200, 205])


def test_event_that_does_not_fit_continuous_prices_is_ignored():
    frame = _rows("AAA", [100, 100, 101], [100, 100, 100])
    out, events = adjustment_factors(frame, _ca("AAA", frame["date"][2], 0.5))
    assert events["status"].tolist() == ["ignored_event"]
    assert (out["adj_mult"] == 1).all() and set(out["symbol"]) == {"AAA"}


def test_event_that_does_not_fit_a_price_jump_breaks_the_series():
    # Record says 1:1 bonus (0.5) but the price fell 90%: residual 0.2 -> break.
    frame = _rows("AAA", [100, 100, 10], [100, 100, 100])
    out, events = adjustment_factors(frame, _ca("AAA", frame["date"][2], 0.5))
    assert events["status"].tolist() == ["rejected_break"]
    assert (out["adj_mult"] == 1).all()
    day = frame["date"][2].strftime("%Y%m%d")
    assert out["symbol"].tolist() == [f"AAA~{day}", f"AAA~{day}", "AAA"]


def test_unexplained_gaps_break_series_without_guessing():
    frame = _rows("AAA", [100, 40, 41, 100], [100, 100, 40, 41])
    out, events = adjustment_factors(frame)
    assert events["status"].tolist() == ["unexplained_break", "unexplained_break"]
    d1, d3 = (frame["date"][i].strftime("%Y%m%d") for i in (1, 3))
    assert out["symbol"].tolist() == [f"AAA~{d1}", f"AAA~{d3}", f"AAA~{d3}", "AAA"]
    assert (out["adj_mult"] == 1).all()


def test_no_event_when_prevclose_matches_to_the_paisa():
    frame = _rows("AAA", [100.05, 101.10, 99.95], [100.0, 100.05, 101.10])
    out, events = adjustment_factors(frame)
    assert events.empty and (out["adj_mult"] == 1).all()


def test_two_events_compound():
    frame = _rows("AAA", [400, 210, 105], [400, 200, 105])  # prevclose split 0.5, then CA bonus
    out, events = adjustment_factors(frame, _ca("AAA", frame["date"][2], 0.5))
    assert events["status"].tolist() == ["adjusted", "adjusted"]
    np.testing.assert_allclose(out["close"] * out["adj_mult"], [100, 105, 105])


def test_implausible_prevclose_factor_is_ignored_when_prices_are_continuous():
    frame = _rows("AAA", [100, 100, 100], [100, 100, 0.5])
    out, events = adjustment_factors(frame)
    assert events["status"].tolist() == ["ignored_event"]
    assert (out["adj_mult"] == 1).all()


def test_symbols_are_independent():
    # BBB's first prevclose (10) differs from AAA's last close (90): a shift that leaked
    # across symbols would invent an event. Ordinary moves with matching prevclose are none.
    a = _rows("AAA", [100, 90], [100, 100])
    b = _rows("BBB", [10, 11], [10, 10], isin="INE000B01011")
    out, events = adjustment_factors(pd.concat([a, b], ignore_index=True))
    assert events.empty


def test_select_equities_filters_and_dedupes():
    a = _rows("AAA", [100, 101], [100, 100])
    etf = _rows("ETF", [10, 10], [10, 10], isin="INF000A01011")
    be_dup = _rows("AAA", [100, 101], [100, 100], series="BE")
    bad = _rows("BAD", [0, 10], [10, 0], isin="INE000Z01011")
    rights = _rows("AAA-RE", [5, 6], [5, 5], isin="INE000A20011", series="BE")
    out, qc = select_equities(pd.concat([a, etf, be_dup, bad, rights], ignore_index=True))
    assert qc["non_share_security_rows_dropped"] == 2
    assert set(out["symbol"]) == {"AAA"}
    assert (out["series"] == "EQ").all() and len(out) == 2
    assert qc["non_company_isin_rows_dropped"] == 2
    assert qc["duplicate_symbol_series_rows_dropped"] == 2
    assert qc["nonpositive_or_missing_price_rows_dropped"] == 2


def test_rename_joined_only_when_chain_continuous():
    old = _rows("OLDCO", [100, 101], [100, 100], start="2024-01-01")
    new = _rows("NEWCO", [102, 103], [101, 102], start="2024-01-03")
    changes = pd.DataFrame(
        {"old": ["OLDCO"], "new": ["NEWCO"], "effective": [pd.Timestamp("2024-01-03")]}
    )
    frame, log = apply_symbol_changes(pd.concat([old, new], ignore_index=True), changes)
    assert log[0]["joined"] is True
    assert set(frame["symbol"]) == {"NEWCO"} and len(frame) == 4


def test_rename_rejected_when_new_symbol_traded_before():
    old = _rows("OLDCO", [100, 101], [100, 100], start="2024-01-01")
    new = _rows("NEWCO", [5, 5, 102], [5, 5, 101], start="2024-01-01")
    changes = pd.DataFrame(
        {"old": ["OLDCO"], "new": ["NEWCO"], "effective": [pd.Timestamp("2024-01-03")]}
    )
    frame, log = apply_symbol_changes(pd.concat([old, new], ignore_index=True), changes)
    assert log[0]["joined"] is False
    assert "OLDCO" in set(frame["symbol"])


def test_prevclose_factor_must_be_a_standard_ratio():
    # prevclose 87 vs last close 100: not a bonus/split ratio -> never rescale history.
    frame = _rows("AAA", [100, 100, 88], [100, 100, 87])
    out, events = adjustment_factors(frame)
    assert events["status"].tolist() == ["ignored_event"]
    assert (out["adj_mult"] == 1).all()
    # The same mismatch on a discontinuous day breaks the series instead.
    jump = _rows("BBB", [100, 100, 55], [100, 100, 87], isin="INE000B01011")
    out, events = adjustment_factors(jump)
    assert events["status"].tolist() == ["rejected_break"]


def test_standard_ratio_set():
    from india_panel import is_standard_ratio

    for r in (0.5, 2 / 3, 0.25, 0.1, 0.2, 10.0, 0.5 * 2 / 3):
        assert is_standard_ratio(r)
    assert not is_standard_ratio(0.87) and not is_standard_ratio(5.3)


def test_rename_rejected_for_different_isin_and_price_jump():
    old = _rows("OLDCO", [100, 101], [100, 100], start="2024-01-01", isin="INE000A01011")
    new = _rows("NEWCO", [505, 510], [505, 505], start="2024-01-03", isin="INE999Z01011")
    changes = pd.DataFrame(
        {"old": ["OLDCO"], "new": ["NEWCO"], "effective": [pd.Timestamp("2024-01-03")]}
    )
    frame, log = apply_symbol_changes(pd.concat([old, new], ignore_index=True), changes)
    assert log[0]["joined"] is False and "different ISIN" in log[0]["reason"]
    assert {"OLDCO", "NEWCO"} <= set(frame["symbol"])


def test_rename_joined_on_same_isin_even_with_a_price_move():
    old = _rows("OLDCO", [100, 101], [100, 100], start="2024-01-01")
    new = _rows("NEWCO", [120, 121], [110, 120], start="2024-01-03")  # same default ISIN
    changes = pd.DataFrame(
        {"old": ["OLDCO"], "new": ["NEWCO"], "effective": [pd.Timestamp("2024-01-03")]}
    )
    frame, log = apply_symbol_changes(pd.concat([old, new], ignore_index=True), changes)
    assert log[0]["joined"] is True and log[0]["reason"] == "same ISIN"


def _yahoo(symbol, day, ratio):
    return pd.DataFrame(
        {
            "symbol": [symbol],
            "ex_date": [pd.Timestamp(day)],
            "factor": [1 / ratio],
            "ratio": [ratio],
        }
    )


def test_yahoo_split_explains_an_unexplained_break():
    # 1:5 split missing from NSE's file: close 1000 -> 190 (gap 0.19, residual 0.95 at 0.2).
    frame = _rows("AAA", [1000, 1000, 190, 192], [1000, 1000, 1000, 190])
    out, events = adjustment_factors(frame, None, _yahoo("AAA", frame["date"][2], 5.0))
    assert events["status"].tolist() == ["adjusted"] and events["source"].tolist() == [
        "yahoo_split"
    ]
    np.testing.assert_allclose(out["close"] * out["adj_mult"], [200, 200, 190, 192])
    assert set(out["symbol"]) == {"AAA"}


def test_yahoo_ratio_outside_tight_band_still_breaks():
    # Yahoo says 2:1 (0.5) but the gap is 0.383: residual 0.766 is outside [0.80, 1.25].
    frame = _rows("AAA", [1563.35, 1563.35, 599.30], [1563.35, 1563.35, 1563.35])
    out, events = adjustment_factors(frame, None, _yahoo("AAA", frame["date"][2], 2.0))
    assert events["status"].tolist() == ["unexplained_break"]


def test_yahoo_event_too_far_from_the_break_is_ignored():
    frame = _rows("AAA", [1000, 1000, 190], [1000, 1000, 1000], start="2024-01-01")
    out, events = adjustment_factors(frame, None, _yahoo("AAA", "2023-12-01", 5.0))
    assert events["status"].tolist() == ["unexplained_break"]


def test_yahoo_never_overrides_an_accepted_nse_record():
    frame = _rows("AAA", [400, 400, 205], [400, 400, 400])
    out, events = adjustment_factors(
        frame, _ca("AAA", frame["date"][2], 0.5), _yahoo("AAA", frame["date"][2], 4.0)
    )
    assert events["source"].tolist() == ["nse_ca"]
    np.testing.assert_allclose(out["close"] * out["adj_mult"], [200, 200, 205])
