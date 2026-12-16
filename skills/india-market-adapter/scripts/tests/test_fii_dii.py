"""Tests for the FII/DII participant open-interest reader."""

from datetime import date

import fii_dii
import numpy as np
import pandas as pd
import pytest
from nse_archive import ArchiveError

SAMPLE = (
    b"Participant wise Open Interest (no. of contracts) in Equity Derivatives as on Dec 16, 2026\n"
    b"Client Type,Future Index Long,Future Index Short ,Future Stock Long,Future Stock Short\t,"
    b"Option Index Call Long,Total Long Contracts,Total Short Contracts\n"
    b"Client,100,200,300,400,1,2,3\n"
    b"DII,50,150,1000,10,1,2,3\n"
    b'FII,"1,200",800,500,600,1,2,3\n'
    b"Pro,10,10,10,10,1,2,3\n"
    b"TOTAL,1360,1160,1810,1020,4,8,12\n"
)


def test_parse_oi_reads_participants_and_thousands():
    frame = fii_dii.parse_oi(SAMPLE, date(2026, 12, 16))
    assert list(frame["Client Type"]) == ["Client", "DII", "FII", "Pro"]
    fii = frame.set_index("Client Type").loc["FII"]
    assert fii["Future Index Long"] == 1200
    assert fii["Future Index Short"] == 800
    assert (frame["date"] == pd.Timestamp("2026-12-16")).all()


def test_parse_oi_rejects_missing_header_or_participant():
    with pytest.raises(ArchiveError):
        fii_dii.parse_oi(b"nothing here\n1,2,3\n", date(2026, 12, 16))
    no_dii = SAMPLE.replace(b"DII,50,150,1000,10,1,2,3\n", b"")
    with pytest.raises(ArchiveError):
        fii_dii.parse_oi(no_dii, date(2026, 12, 16))


def test_series_computes_long_share_and_net(tmp_path):
    for i, d in enumerate(pd.bdate_range("2026-01-01", periods=7)):
        frame = fii_dii.parse_oi(SAMPLE, d.date())
        frame.loc[frame["Client Type"] == "FII", "Future Index Long"] = 1200 + i * 100
        path = fii_dii.oi_path(tmp_path, d.date())
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    s = fii_dii.series(tmp_path)
    assert len(s) == 7
    assert s["fii_idx_long_share"].iloc[0] == pytest.approx(1200 / 2000)
    assert s["fii_idx_net"].iloc[-1] == 1800 - 800
    assert s["dii_idx_long_share"].iloc[0] == pytest.approx(50 / 200)
    assert np.isnan(s["fii_idx_net_chg5"].iloc[4])
    assert s["fii_idx_net_chg5"].iloc[5] == 500


def test_score_uses_only_earlier_sessions():
    values = pd.Series(np.arange(fii_dii.WINDOW + 3, dtype=float))
    sc = fii_dii.score(values)
    assert sc.iloc[: fii_dii.WINDOW].isna().all()
    assert sc.iloc[fii_dii.WINDOW] == 100.0  # larger than all 252 earlier values
    low = values.copy()
    low.iloc[-1] = -1.0
    assert fii_dii.score(low).iloc[-1] == 0.0
    # Changing a later value never changes an earlier score.
    assert fii_dii.score(low).iloc[-2] == sc.iloc[-2]
