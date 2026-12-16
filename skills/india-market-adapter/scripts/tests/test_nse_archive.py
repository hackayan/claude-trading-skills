"""Offline tests for the NSE archive parser and sync bookkeeping."""

import io
import zipfile
from datetime import date

import nse_archive
import pandas as pd
import pytest


def _zip(name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, text)
    return buffer.getvalue()


OLD = (
    "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,"
    "TOTALTRADES,ISIN,\n"
    "AAA,EQ,10,11,9.5,10.5,10.5,10,1000,10500,02-JAN-2023,12,INE000A01011,\n"
    "BBB,BE,20,21,19,20,20,20.5,50,1000,02-JAN-2023,3,INE000B01011,\n"
    "GSEC,GS,100,100,100,100,100,99,5,500,02-JAN-2023,1,IN0020010081,\n"
    "SMEX,SM,30,31,29,30,30,30,10,300,02-JAN-2023,1,INE000C01011,\n"
)
UDIFF_HEADER = (
    "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,"
    "FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,"
    "LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,"
    "TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4\n"
)
UDIFF_ROW = (
    "2026-12-11,2026-12-11,CM,NSE,STK,1,INE000A01011,AAA,EQ,,,,,AAA LTD,10,11,9,10.5,"
    "10.5,10,,10.5,,,1000,10500,7,F1,1,,,,,\n"
)


def test_old_format_keeps_equity_series_only():
    frame = nse_archive.parse_cm(_zip("cm02JAN2023bhav.csv", OLD), date(2023, 1, 2))
    assert list(frame.columns) == nse_archive.CM_SCHEMA
    assert sorted(frame["symbol"]) == ["AAA", "BBB"]  # GS and SM series dropped
    row = frame.set_index("symbol").loc["AAA"]
    assert row["close"] == 10.5 and row["prevclose"] == 10 and row["value"] == 10500
    assert row["date"] == pd.Timestamp("2023-01-02")


def test_udiff_format_maps_to_same_schema():
    payload = _zip("x.csv", UDIFF_HEADER + UDIFF_ROW)
    frame = nse_archive.parse_cm(payload, date(2026, 12, 11))
    assert list(frame.columns) == nse_archive.CM_SCHEMA
    assert frame.loc[0, "symbol"] == "AAA" and frame.loc[0, "trades"] == 7


def test_trade_date_mismatch_is_rejected():
    with pytest.raises(nse_archive.ArchiveError, match="does not match"):
        nse_archive.parse_cm(_zip("x.csv", OLD), date(2023, 1, 3))


def test_bad_zip_and_missing_columns_are_rejected():
    with pytest.raises(nse_archive.ArchiveError, match="bad zip"):
        nse_archive.parse_cm(b"not a zip", date(2023, 1, 2))
    broken = OLD.replace("PREVCLOSE", "PREV_CLOSE")
    with pytest.raises(nse_archive.ArchiveError, match="missing columns"):
        nse_archive.parse_cm(_zip("x.csv", broken), date(2023, 1, 2))


def test_index_file_parse_and_date_check():
    text = (
        "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
        "Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,"
        "Div Yield\n"
        "Nifty 500,11-12-2026,23986.4,24247,23945.45,24227.25,1,1,1,1,1,1,1\n"
        "Nifty X,11-12-2026,-,-,-,100,1,1,1,1,1,1,1\n"
    )
    frame = nse_archive.parse_index(text.encode(), date(2026, 12, 11))
    assert frame.set_index("index").loc["Nifty 500", "close"] == 24227.25
    assert pd.isna(frame.set_index("index").loc["Nifty X", "open"])
    with pytest.raises(nse_archive.ArchiveError):
        nse_archive.parse_index(text.encode(), date(2026, 12, 12))


def test_url_switches_format_on_udiff_start():
    assert "cm05JUL2024bhav" in nse_archive.cm_url(date(2024, 7, 5))
    assert "BhavCopy_NSE_CM_0_0_0_20240708" in nse_archive.cm_url(date(2024, 7, 8))
    assert nse_archive.index_url(date(2026, 2, 1)).endswith("ind_close_all_01022026.csv")


class _Session:
    """Fake requests session keyed by URL substring."""

    def __init__(self, routes):
        self.routes = routes

    def get(self, url, headers=None, timeout=None):
        assert timeout, "every request needs a timeout"
        for key, (status, body) in self.routes.items():
            if key in url:
                return type("R", (), {"status_code": status, "content": body})()
        return type("R", (), {"status_code": 404, "content": b""})()


def test_fetch_day_statuses(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_archive.time, "sleep", lambda s: None)
    idx = (
        b"Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
        b"Closing Index Value\nNifty 500,02-01-2023,1,2,0.5,1.5\n"
    )
    day = date(2023, 1, 2)
    ok = _Session({"cm02JAN2023": (200, _zip("a.csv", OLD)), "ind_close_all": (200, idx)})
    assert nse_archive.fetch_day(ok, tmp_path, day)["status"] == "session"
    assert nse_archive.cm_path(tmp_path, day).exists()

    holiday = _Session({})
    assert nse_archive.fetch_day(holiday, tmp_path, day)["status"] == "no_session"

    half = _Session({"ind_close_all": (200, idx)})
    assert nse_archive.fetch_day(half, tmp_path, day)["status"] == "error"

    flaky = _Session({"cm02JAN2023": (503, b""), "ind_close_all": (200, idx)})
    result = nse_archive.fetch_day(flaky, tmp_path, day)
    assert result["status"] == "error" and "HTTP 503" in result["detail"]


def test_days_to_fetch_skips_final_days_but_rechecks_tail():
    manifest = {
        "2026-12-10": {"status": "session"},
        "2026-12-11": {"status": "error"},
        "2026-12-12": {"status": "no_session"},
        "2026-12-13": {"status": "no_session"},
    }
    todo = nse_archive.days_to_fetch(date(2026, 12, 10), date(2026, 12, 14), manifest, 2)
    assert todo == [date(2026, 12, 11), date(2026, 12, 13), date(2026, 12, 14)]


def test_manifest_roundtrip_and_sessions(tmp_path):
    rows = {
        "2026-02-01": {"date": "2026-02-01", "status": "session"},
        "2026-01-31": {"date": "2026-01-31", "status": "no_session"},
        "2026-02-02": {"date": "2026-02-02", "status": "error"},
    }
    nse_archive.write_manifest(tmp_path, rows)
    assert nse_archive.sessions(tmp_path) == [date(2026, 2, 1)]


class _CountingSession(_Session):
    def __init__(self, routes):
        super().__init__(routes)
        self.urls = []

    def get(self, url, headers=None, timeout=None):
        self.urls.append(url)
        return super().get(url, headers=headers, timeout=timeout)


def test_refusal_stops_without_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_archive.time, "sleep", lambda s: None)
    session = _CountingSession({"cm02JAN2023": (403, b"")})
    with pytest.raises(nse_archive.AccessRefused):
        nse_archive.fetch_day(session, tmp_path, date(2023, 1, 2))
    assert len(session.urls) == 1  # a refusal is never retried


def test_sync_stops_on_refusal_and_keeps_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_archive.time, "sleep", lambda s: None)
    calls = []

    def fake_fetch(session, cache, day):
        calls.append(day)
        if day == date(2023, 1, 3):
            raise nse_archive.AccessRefused("HTTP 403")
        return {"date": day.isoformat(), "status": "no_session", "cm_rows": 0, "index_rows": 0}

    monkeypatch.setattr(nse_archive, "fetch_day", fake_fetch)
    counts = nse_archive.sync(date(2023, 1, 2), date(2023, 1, 5), tmp_path, interval=0.5)
    assert counts["refused"] == 1 and counts["no_session"] == 1
    assert calls == [date(2023, 1, 2), date(2023, 1, 3)]  # nothing after the refusal
    assert nse_archive.read_manifest(tmp_path)["2023-01-02"]["status"] == "no_session"


def test_weekend_without_bhavcopy_needs_one_request(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_archive.time, "sleep", lambda s: None)
    session = _CountingSession({})
    result = nse_archive.fetch_day(session, tmp_path, date(2026, 1, 31))  # Saturday
    assert result["status"] == "no_session" and len(session.urls) == 1


def test_old_format_two_digit_year_timestamp():
    text = OLD.replace("02-JAN-2023", "02-Jan-23")
    frame = nse_archive.parse_cm(_zip("cm02JAN2023bhav.csv", text), date(2023, 1, 2))
    assert sorted(frame["symbol"]) == ["AAA", "BBB"]


def test_index_file_month_first_date_is_accepted_for_its_own_day():
    text = (
        "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
        "Closing Index Value\nNifty 500,04-06-2023,1,2,0.5,1.5\n"
    )
    frame = nse_archive.parse_index(text.encode(), date(2023, 4, 6))  # MM-DD-YYYY file
    assert frame["close"].iloc[0] == 1.5
    with pytest.raises(nse_archive.ArchiveError):
        nse_archive.parse_index(text.encode(), date(2023, 4, 7))
