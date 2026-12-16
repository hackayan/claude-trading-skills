"""Known-answer tests for the NIFTY trend / India VIX inputs and the percentile summary."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from build_india_regime import build, nifty_trend, vix_stress
from india_context import percentile, reading

SKILLS = Path(__file__).resolve().parents[3]


def _series(values, start="2024-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_trend_rule_states():
    up = _series(np.linspace(100, 130, 80))  # rising: close well above rising SMA50
    down = _series(np.linspace(130, 100, 80))
    flat = _series([100.0] * 80)
    assert nifty_trend(up)["state"] == "uptrend"
    assert nifty_trend(down)["state"] == "downtrend"
    assert nifty_trend(flat)["state"] == "sideways"


def test_trend_band_is_strict_and_needs_slope():
    # Rising SMA but close only 1% above it: inside the band -> sideways.
    s = _series(list(np.linspace(100, 105, 79)) + [0.0])
    # Last close c exactly 1% above the SMA50 that includes it: c = 1.01 * (rest + c) / 50.
    rest = s.iloc[-50:-1].sum()
    s.iloc[-1] = 1.01 * rest / (50 - 1.01)
    out = nifty_trend(s)
    assert out["pct_vs_sma50"] == pytest.approx(1.0, abs=0.01)
    assert out["state"] == "sideways"


def test_trend_needs_enough_history():
    with pytest.raises(ValueError):
        nifty_trend(_series(np.linspace(100, 110, 30)))


def test_vix_percentile_uses_only_prior_sessions():
    prior = list(range(1, 253))  # 252 prior closes 1..252
    s = _series(prior + [126.5])
    out = vix_stress(s)
    assert out["percentile_vs_prior_252"] == pytest.approx(126 / 252 * 100, abs=0.05)
    high = vix_stress(_series(prior + [500.0]))
    assert high["percentile_vs_prior_252"] == 100.0 and high["above_prior_252_p80"] is True


def test_build_scores_follow_coach_convention():
    days = pd.bdate_range("2024-01-01", periods=300)
    nifty = pd.DataFrame({"date": days, "index": "Nifty 50", "close": np.linspace(100, 130, 300)})
    vix = pd.DataFrame(
        {"date": days, "index": "India VIX", "close": np.r_[np.full(299, 12.0), 30.0]}
    )
    regime, risk = build(pd.concat([nifty, vix], ignore_index=True))
    assert regime["regime"] == "nifty_uptrend" and regime["regime_score"] == 80
    assert risk["top_risk_score"] == 0  # VIX above every prior close -> most cautious


def test_exposure_coach_reads_the_flat_inputs():
    sys.path.insert(0, str(SKILLS / "exposure-coach" / "scripts"))
    import calculate_exposure as ce

    assert ce.extract_regime_score({"regime": "nifty_uptrend", "regime_score": 80}) == 80
    assert (
        ce.extract_regime_name({"regime": "nifty_uptrend", "regime_score": 80}) == "Nifty_uptrend"
    )
    assert (
        ce.extract_top_risk_score({"signal": "india_vix_market_stress", "top_risk_score": 35}) == 35
    )
    assert ce.extract_institutional_score({"institutional_score": 62, "details": {}}) == 62


def test_exposure_command_adds_institutional_only_when_fresh(tmp_path):
    import os
    import time

    import india_daily

    for name in ("market_breadth_2026.json", "uptrend_analysis_x.json", "india_regime.json"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "india_vix_risk.json").write_text("{}")
    inst = tmp_path / "india_institutional.json"
    inst.write_text("{}")
    since = time.time() - 60
    assert "--institutional" not in india_daily.exposure_command(str(tmp_path), since)  # default
    cmd = india_daily.exposure_command(str(tmp_path), since, use_institutional=True)
    assert cmd[cmd.index("--institutional") + 1] == str(inst)
    os.utime(inst, (since - 100, since - 100))  # left over from an earlier run
    assert "--institutional" not in india_daily.exposure_command(str(tmp_path), since, True)


def test_percentile_and_reading():
    s = pd.Series([0.1, 0.2, 0.3, 0.4, 0.25], index=pd.bdate_range("2024-01-01", periods=5))
    assert percentile(s.iloc[:-1], 0.25) == 50.0
    r = reading(s)
    assert r["latest"] == 0.25 and r["pct_full_history"] == 50.0 and r["sessions"] == 5
