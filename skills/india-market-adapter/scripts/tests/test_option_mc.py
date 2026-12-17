"""Tests for the index-option Monte Carlo."""

import io
import math
import zipfile

import numpy as np
import pandas as pd
import pytest
from option_mc import (
    b76_delta,
    b76_price,
    chain,
    charges,
    implied_vol,
    index_windows,
    iron_condor,
    load_rates,
    parse_fno,
    parse_legs,
    payoff_points,
    profile,
    sessions_to_expiry,
    summarize_pnl,
    vol_ratio,
)

R = 0.065


def test_black76_parity_iv_roundtrip_and_delta():
    F, K, T = 100.0, 105.0, 30 / 365
    c, p = b76_price(F, K, T, 0.2, "CE", R), b76_price(F, K, T, 0.2, "PE", R)
    assert c - p == pytest.approx(math.exp(-R * T) * (F - K))
    assert implied_vol(c, F, K, T, "CE", R) == pytest.approx(0.2, abs=1e-6)
    assert math.isnan(implied_vol(0.0, F, K, T, "CE", R))
    dc, dp = b76_delta(F, K, T, 0.2, "CE", R), b76_delta(F, K, T, 0.2, "PE", R)
    assert dc - dp == pytest.approx(math.exp(-R * T))


def _legs():
    return [
        {"side": 1, "type": "PE", "strike": 90.0, "premium": 1.0},
        {"side": -1, "type": "PE", "strike": 95.0, "premium": 2.5},
        {"side": -1, "type": "CE", "strike": 105.0, "premium": 2.5},
        {"side": 1, "type": "CE", "strike": 110.0, "premium": 1.0},
    ]


def test_iron_condor_payoff_profile():
    legs = _legs()
    assert payoff_points(legs, np.array([100.0]))[0] == pytest.approx(3.0)
    assert payoff_points(legs, np.array([80.0, 130.0])).tolist() == pytest.approx([-2.0, -2.0])
    p = profile(legs)
    assert p["net_credit_points"] == 3.0
    assert p["max_profit_points"] == 3.0 and p["max_loss_points"] == -2.0
    assert p["breakevens"] == pytest.approx([92.0, 108.0], abs=0.01)


def test_profile_flags_unlimited_loss():
    naked_call = [{"side": -1, "type": "CE", "strike": 100.0, "premium": 2.0}]
    assert profile(naked_call)["max_loss_points"] is None


def test_charges_stt_on_sold_premium_and_long_itm_only():
    rates = load_rates()
    legs = _legs()
    out = charges(legs, 100, np.array([100.0, 80.0, 120.0]), rates)
    o = rates["options"]
    assert out["entry"]["stt"] == pytest.approx(2 * 2.5 * 100 * o["stt_sell_premium_pct"] / 100)
    assert out["entry"]["stamp"] == pytest.approx(
        2 * 1.0 * 100 * o["stamp_buy_pct"] / 100, abs=0.01
    )
    base = 4 * o["brokerage_at_expiry_per_leg_rupees"] * (1 + rates["gst_pct"] / 100)
    stt_ex = o["stt_exercise_intrinsic_pct"] / 100
    # inside the wings: no exercise STT; below 90 the long put is 10 in the money; above
    # 110 the long call is 10 in the money (short legs pay no exercise STT)
    assert out["expiry_total"].tolist() == pytest.approx(
        [base, base + 10 * 100 * stt_ex, base + 10 * 100 * stt_ex]
    )


def _bhav_zip():
    rows = [
        "TradDt,TckrSymb,FinInstrmTp,XpryDt,StrkPric,OptnTp,ClsPric,SttlmPric,UndrlygPric,OpnIntrst,TtlTradgVol,NewBrdLotQty,Extra"
    ]
    F, T = 1000.0, 13 / 365
    rows.append(f"2026-12-16,IDX,IDF,2026-12-29,,,{F},{F},995,10,10,25,x")
    for k in range(800, 1201, 5):
        for cp in ("CE", "PE"):
            px = round(b76_price(F, k, T, 0.2, cp, R), 2)
            if px > 0.05:
                rows.append(f"2026-12-16,IDX,IDO,2026-12-29,{k},{cp},{px},{px},995,100,5,25,x")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("bhav.csv", "\n".join(rows))
    return buf.getvalue()


def test_parse_chain_and_condor_selection():
    fno = parse_fno(_bhav_zip())
    assert {"symbol", "strike", "settle", "lot"} <= set(fno.columns)
    ch = chain(fno, "IDX", pd.Timestamp("2026-12-29"), R)
    assert ch["forward"] == 1000.0 and ch["lot"] == 25 and ch["forward_from"] == "future"
    assert ch["atm_iv"] == pytest.approx(0.2, abs=0.002)
    legs = iron_condor(ch, 0.15, 25)
    assert [leg["side"] for leg in legs] == [1, -1, -1, 1]
    assert legs[2]["delta"] == pytest.approx(0.15, abs=0.05)
    assert legs[1]["delta"] == pytest.approx(-0.15, abs=0.05)
    assert legs[3]["strike"] - legs[2]["strike"] == 25
    assert legs[1]["strike"] - legs[0]["strike"] == 25
    custom = parse_legs("S:1050CE,B:1100CE", ch)
    assert [(leg["side"], leg["strike"]) for leg in custom] == [(-1, 1050.0), (1, 1100.0)]
    with pytest.raises(ValueError):
        parse_legs("S:1051CE", ch)
    with pytest.raises(ValueError):
        chain(fno, "IDX", pd.Timestamp("2027-01-26"), R)


def test_sessions_windows_and_summary():
    # 17 Dec-29 Dec 2026: nine weekdays, less Christmas (a fixed NSE holiday)
    assert sessions_to_expiry(pd.Timestamp("2026-12-16"), pd.Timestamp("2026-12-29")) == 8
    extra = ["2026-12-28"]
    assert sessions_to_expiry(pd.Timestamp("2026-12-16"), pd.Timestamp("2026-12-29"), extra) == 7
    assert vol_ratio(0.02, np.array([0.005, 0.02, 0.1])).tolist() == [2.0, 1.0, 0.5]
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    closes = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))), index=idx)
    w = index_windows(closes, 10)
    # vol needs 20 daily changes (first at row 20); a change needs 10 sessions ahead
    assert len(w) == 300 - 10 - 20
    t0 = w.index[0]
    assert t0 == idx[20]
    assert w["change"].iloc[0] == pytest.approx(math.log(closes.iloc[30] / closes.iloc[20]))
    gross = np.array([3.0, 3.0, -2.0, 1.0])
    net = gross * 100 - 50
    s = summarize_pnl(gross, net, {"max_profit_points": 3.0, "max_loss_points": -2.0})
    assert s["p_max_profit"] == 0.5 and s["p_max_loss"] == 0.25 and s["p_profit"] == 0.75


def test_chain_guards_expiry_day_and_missing_values():
    fno = parse_fno(_bhav_zip())
    same_day = fno.assign(date=pd.Timestamp("2026-12-29"))
    with pytest.raises(ValueError, match="on or after expiry"):
        chain(same_day, "IDX", pd.Timestamp("2026-12-29"), R)
    gaps = fno.copy()
    gaps.loc[gaps["instrument"] == "IDO", ["oi", "volume"]] = np.nan
    ch = chain(gaps, "IDX", pd.Timestamp("2026-12-29"), R)
    legs = iron_condor(ch, 0.15, 25)
    assert all(leg["oi"] == 0 and leg["volume"] == 0 for leg in legs)
