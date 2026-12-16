"""Known-answer tests for the NSE/Dhan charge schedule and cost-aware sizing."""

import pytest
from india_costs import load_rates, order_charges, round_trip_loss, size_position

RATES = load_rates()


def test_rates_file_is_dated_and_sourced():
    assert RATES["verified_on"] == "2026-12-15"
    assert any("dhan.co/pricing" in s["url"] for s in RATES["sources"])


def test_delivery_buy_one_lakh():
    c = order_charges("buy", "delivery", 1000.0, 100, RATES)
    # STT 0.1% = 100, stamp 0.015% = 15, NSE 0.0030699% = 3.07, SEBI 0.10,
    # IPFT 0.0001 -> 0.00, GST 18% of (0 + 3.07 + 0.10 + 0) = 0.57.
    assert (c["brokerage"], c["stt"], c["stamp"], c["exchange"], c["sebi"], c["ipft"]) == (
        0.0,
        100.0,
        15.0,
        3.07,
        0.10,
        0.0,
    )
    assert c["gst"] == 0.57 and c["dp"] == 0.0
    assert c["total"] == pytest.approx(118.74)


def test_delivery_sell_adds_dp_charge_not_stamp():
    c = order_charges("sell", "delivery", 1000.0, 100, RATES)
    assert c["stamp"] == 0.0 and c["stt"] == 100.0
    assert c["dp"] == pytest.approx(14.75)  # 12.50 + 18% GST
    assert c["total"] == pytest.approx(118.49)


def test_intraday_brokerage_cap_and_sell_side_stt():
    buy = order_charges("buy", "intraday", 1000.0, 100, RATES)
    sell = order_charges("sell", "intraday", 1000.0, 100, RATES)
    assert buy["brokerage"] == 20.0  # 0.03% = 30, capped at 20
    assert buy["stt"] == 0.0 and buy["stamp"] == 3.0
    assert buy["total"] == pytest.approx(30.34)
    assert sell["stt"] == 25.0 and sell["total"] == pytest.approx(52.34)
    small = order_charges("buy", "intraday", 100.0, 10, RATES)
    assert small["brokerage"] == pytest.approx(0.30)  # 0.03% of 1,000 is below the cap


def test_stt_rounds_half_up_to_rupee():
    # 0.1% of 2,500 = 2.50 -> 3 (half-up), not banker's rounding to 2.
    assert order_charges("buy", "delivery", 250.0, 10, RATES)["stt"] == 3.0


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        order_charges("short", "delivery", 100.0, 1, RATES)
    with pytest.raises(ValueError):
        order_charges("buy", "delivery", -1.0, 1, RATES)
    with pytest.raises(ValueError):
        order_charges("buy", "delivery", 100.0, 1.5, RATES)


def test_round_trip_includes_slippage_on_both_legs():
    rt = round_trip_loss(1000.0, 1000.0, 100, "delivery", 10.0, RATES)
    assert rt["fill_entry"] == pytest.approx(1001.0) and rt["fill_exit"] == pytest.approx(999.0)
    assert rt["price_loss"] == pytest.approx(200.0)
    assert rt["loss"] == pytest.approx(rt["price_loss"] + rt["charges"])


def test_size_respects_all_in_risk_budget():
    out = size_position(500_000, 1.0, 1520.0, 1450.0, slippage_bps=10.0, rates=RATES)
    assert out["risk_budget"] == 5000.0
    assert out["loss_at_stop"] <= 5000.0
    # One more share would break the budget after costs.
    worse = round_trip_loss(1520.0, 1450.0, out["shares"] + 1, "delivery", 10.0, RATES)
    assert worse["loss"] > 5000.0
    assert out["gap_scenario"]["loss"] > out["loss_at_stop"]
    assert out["breakeven_exit"] > 1520.0


def test_size_caps_by_position_pct_and_cash():
    capped = size_position(500_000, 5.0, 100.0, 99.0, max_position_pct=10, rates=RATES)
    assert capped["binding_constraint"] == "max_position_pct"
    assert capped["position_value"] <= 50_000
    cash = size_position(500_000, 5.0, 100.0, 99.0, cash=20_000, rates=RATES)
    assert cash["position_value"] <= 20_000


def test_size_too_small_budget_returns_zero():
    out = size_position(10_000, 0.1, 5000.0, 4900.0, rates=RATES)
    assert out["shares"] == 0 and out["binding_constraint"] == "budget_too_small_for_one_share"


def test_size_rejects_stop_above_entry():
    with pytest.raises(ValueError):
        size_position(100_000, 1.0, 100.0, 101.0, rates=RATES)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cash": -1000},
        {"cash": float("nan")},
        {"max_position_pct": -5},
        {"max_position_pct": 150},
        {"gap_pct": 150},
        {"slippage_bps": float("nan")},
    ],
)
def test_size_rejects_invalid_optional_inputs(kwargs):
    with pytest.raises(ValueError):
        size_position(500_000, 1.0, 1520.0, 1450.0, rates=RATES, **kwargs)


def test_zero_cash_reports_cash_constraint():
    out = size_position(500_000, 1.0, 1520.0, 1450.0, cash=0, rates=RATES)
    assert out["shares"] == 0 and out["binding_constraint"] == "cash"


def test_tight_stop_large_budget_is_fast_and_exact():
    out = size_position(1e9, 2.0, 1000.0, 999.95, slippage_bps=0.0, rates=RATES)
    loss = round_trip_loss(1000.0, 999.95, out["shares"], "delivery", 0.0, RATES)["loss"]
    over = round_trip_loss(1000.0, 999.95, out["shares"] + 1, "delivery", 0.0, RATES)["loss"]
    assert loss <= out["risk_budget"] < over or out["binding_constraint"].startswith("cash")
