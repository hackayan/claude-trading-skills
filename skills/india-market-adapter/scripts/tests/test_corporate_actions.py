"""Purpose-text parsing and event building for NSE corporate actions."""

import io
import zipfile
from datetime import date

import nse_archive
import pandas as pd
import pytest
from corporate_actions import build_events, parse_purpose


@pytest.mark.parametrize(
    "purpose,expected",
    [
        ("BONUS 1:1", [("bonus", 0.5)]),
        ("BONUS 1:2", [("bonus", 2 / 3)]),
        ("BONUS 3:1", [("bonus", 0.25)]),
        (
            "FACE VALUE SPLIT (SUB-DIVISION) - FROM RS 10/- PER SHARE TO RE 1/- PER SHARE",
            [("split", 0.1)],
        ),
        ("FV SPLIT RS.10 TO RS.2", [("split", 0.2)]),
        ("STOCK SPLIT FROM RS 5/- TO RE 1/-", [("split", 0.2)]),
        ("CONSOLIDATION OF SHARES FROM RE 1 TO RS 10", [("consolidation", 10.0)]),
        ("INTERIM DIVIDEND - RS 5 PER SHARE", []),
        ("AGM/DIVIDEND RS 5 / FV SPLIT FROM RS 10 TO RS 2", [("split", 0.2)]),
        ("RIGHTS 1:5 @ PREMIUM RS 90", []),
        ("MERGER/DEMERGER", []),
        ("FVSPLT FRM RS 10 TO RE 1", [("split", 0.1)]),
        ("FV SPLT FRM RS 5 TO RE 1", [("split", 0.2)]),
        ("BONUS- 1:2", [("bonus", 2 / 3)]),
        ("SCH AGMT-BONUS NCRPS 4:1", []),
        ("SCH AGMT-BONUS DEBT1:1", []),
        ("BONUS NCRPS1:116", []),
        ("CONSOLIDATION-RE1 TO RS10", [("consolidation", 10.0)]),
        ("FVSPLTFRM10TO1", [("split", 0.1)]),
        ("FV SPLT FRM RS 10 TO 2", [("split", 0.2)]),
        ("FV SPLT FRM761.25TO76.125", [("split", 0.1)]),
        ("BON 1:1/SPLIT RS10 TO RE1", [("bonus", 0.5), ("split", 0.1)]),
        ("BONUS1:1/FVSPLIT10TO5", [("bonus", 0.5), ("split", 0.5)]),
        ("FV SPLT FRM RS 10/- TO RS", []),
        ("FVSPLT RS10 TO RS2PERSH", [("split", 0.2)]),
    ],
)
def test_parse_purpose(purpose, expected):
    got = parse_purpose(purpose)
    assert [k for k, _ in got] == [k for k, _ in expected]
    for (_, g), (_, e) in zip(got, expected):
        assert g == pytest.approx(e)


def _rows(entries):
    return pd.DataFrame(
        [
            {
                "file_date": pd.Timestamp(f),
                "kind": "bc",
                "symbol": s,
                "series": series,
                "ex_date": pd.Timestamp(ex),
                "record_date": pd.NaT,
                "purpose": p,
                "corp_ind": "",
            }
            for f, s, series, ex, p in entries
        ]
    )


def test_build_events_dedupes_series_and_days_and_multiplies_combined_actions():
    rows = _rows(
        [
            ("2018-03-13", "IOC", "EQ", "2018-03-15", "BONUS 1:1"),
            ("2018-03-14", "IOC", "BE", "2018-03-15", "BONUS 1:1"),
            ("2018-03-15", "IOC", "EQ", "2018-03-15", "BONUS 1:1"),
            ("2018-06-20", "AVANTI", "EQ", "2018-06-26", "FV SPLIT FROM RS 2 TO RE 1"),
            ("2018-06-20", "AVANTI", "EQ", "2018-06-26", "BONUS 1:2"),
            ("2018-06-20", "ODD", "EQ", "2018-06-26", "SPLIT 1:5"),
        ]
    )
    events, unparsed = build_events(rows)
    ioc = events[events["symbol"] == "IOC"]
    assert len(ioc) == 1 and ioc["factor"].iloc[0] == pytest.approx(0.5)
    avanti = events[events["symbol"] == "AVANTI"]
    assert avanti["factor"].iloc[0] == pytest.approx(0.5 * 2 / 3)  # split x bonus
    assert unparsed["symbol"].tolist() == ["ODD"]  # reported, never guessed


def _pr_zip(bc_name, bc_text, pd_name, pd_text):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(bc_name, bc_text)
        z.writestr(pd_name, pd_text)
    return buf.getvalue()


def test_parse_pr_old_and_new_formats():
    old = _pr_zip(
        "Bc150318.csv",
        "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
        "EQ,IOC,Indian Oil,17/03/2018, , ,15/03/2018, , ,BONUS 1:1                \n"
        "SM,SMEX,SME Co,17/03/2018, , ,15/03/2018, , ,BONUS 1:1\n",
        "Pd150318.csv",
        "MKT,SERIES,SYMBOL,SECURITY,PREV_CL_PR,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRICE,"
        "NET_TRDVAL,NET_TRDQTY,IND_SEC,CORP_IND,TRADES,HI_52_WK,LO_52_WK\n"
        "N,EQ,IOC,INDIAN OIL,395.05,191,193.25,189.25,192.05,1,1,Y,XB,1,462.95,189.25\n",
    )
    frame = nse_archive.parse_pr(old, date(2018, 3, 15))
    bc = frame[frame["kind"] == "bc"]
    assert bc["symbol"].tolist() == ["IOC"]  # SME series dropped
    assert bc["ex_date"].iloc[0] == pd.Timestamp("2018-03-15")
    assert bc["purpose"].iloc[0] == "BONUS 1:1"
    assert frame[frame["kind"] == "ind"]["corp_ind"].tolist() == ["XB"]

    new = _pr_zip(
        "bc11122026.csv",
        "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
        "EQ,AAA,Aaa Ltd,2026-12-12,,,2026-12-11,,,BONUS 1:1\n",
        "pd11122026.csv",
        "MKT,SERIES,SYMBOL,SECURITY,PREV_CL_PR,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRICE,"
        "NET_TRDVAL,NET_TRDQTY,IND_SEC,CORP_IND,TRADES,HI_52_WK,LO_52_WK\n",
    )
    frame = nse_archive.parse_pr(new, date(2026, 12, 11))
    assert frame.loc[frame["kind"] == "bc", "ex_date"].iloc[0] == pd.Timestamp("2026-12-11")


def test_parse_pr_rejects_zip_without_bc_file():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Pr150318.csv", "x")
    with pytest.raises(nse_archive.ArchiveError):
        nse_archive.parse_pr(buf.getvalue(), date(2018, 3, 15))


def test_amended_ex_date_uses_latest_published_file():
    rows = _rows(
        [
            ("2024-03-01", "AAA", "EQ", "2024-03-12", "BONUS 1:1"),
            ("2024-03-05", "AAA", "EQ", "2024-03-12", "BONUS 1:1"),
            ("2024-03-08", "AAA", "EQ", "2024-03-14", "BONUS 1:1"),  # NSE revised the ex-date
            ("2026-01-05", "AAA", "EQ", "2026-01-09", "BONUS 1:1"),  # a separate later bonus
        ]
    )
    events, _ = build_events(rows)
    assert events["ex_date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-03-14", "2026-01-09"]


def test_parse_pr_handles_commas_in_names_and_cp1252_bytes():
    bc = (
        "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
        "EQ,ABC,ABC Industries, Ltd,17/03/2018, , ,15/03/2018, , ,BONUS 1:2\n"
    ).encode("cp1252")
    pdx = (
        "MKT,SERIES,SYMBOL,SECURITY,PREV_CL_PR,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRICE,"
        "NET_TRDVAL,NET_TRDQTY,IND_SEC,CORP_IND,TRADES,HI_52_WK,LO_52_WK\n"
        "N,EQ,ABC,ABC Ind\u00bf, Ltd,10,5,5,5,5,1,1,Y,XB,1,10,5\n"
    ).encode("cp1252", errors="replace")
    frame = nse_archive.parse_pr(
        _pr_zip("Bc150318.csv", bc, "Pd150318.csv", pdx), date(2018, 3, 15)
    )
    bcrow = frame[frame["kind"] == "bc"].iloc[0]
    assert bcrow["purpose"] == "BONUS 1:2" and bcrow["ex_date"] == pd.Timestamp("2018-03-15")
    assert frame[frame["kind"] == "ind"]["corp_ind"].tolist() == ["XB"]


def test_parse_pr_accepts_zero_byte_bc_file_but_not_empty_pd():
    pdx = (
        "MKT,SERIES,SYMBOL,SECURITY,PREV_CL_PR,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRICE,"
        "NET_TRDVAL,NET_TRDQTY,IND_SEC,CORP_IND,TRADES,HI_52_WK,LO_52_WK\n"
        "N,EQ,ABC,ABC Ltd,10,5,5,5,5,1,1,Y,XD,1,10,5\n"
    )
    frame = nse_archive.parse_pr(
        _pr_zip("Bc100122.csv", "", "Pd100122.csv", pdx), date(2022, 1, 10)
    )
    assert (frame["kind"] == "bc").sum() == 0 and frame["corp_ind"].tolist() == ["XD"]
    with pytest.raises(nse_archive.ArchiveError):
        nse_archive.parse_pr(_pr_zip("Bc100122.csv", "", "Pd100122.csv", ""), date(2022, 1, 10))


def test_yahoo_events_from_cache():
    from corporate_actions import yahoo_events

    events = yahoo_events(
        {"AAA": {"splits": [["2025-01-10", 5.0]], "retrieved_at": "x"}, "BBB": {"error": "no data"}}
    )
    assert events["symbol"].tolist() == ["AAA"]
    assert events["factor"].iloc[0] == pytest.approx(0.2)
