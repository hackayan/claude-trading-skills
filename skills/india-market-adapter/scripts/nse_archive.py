#!/usr/bin/env python3
"""Download and cache NSE's public end-of-day archives (no login, no API key).

Two daily files are cached per session:

* the cash-market bhavcopy (old ``cmDDMONYYYYbhav.csv.zip`` format before
  2024-07-08, UDiFF ``BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip`` from then on),
  normalized to one schema and reduced to listed equity series;
* the all-index closing file ``ind_close_all_DDMMYYYY.csv``.

Every calendar day in the requested range is probed, weekends included, because
NSE holds occasional weekend sessions (Budget-day and Muhurat sessions). A day is
recorded in ``manifest.csv`` as ``session`` (file present), ``no_session`` (HTTP
404 for both files) or ``error`` (network failure or a file that does not parse).
``error`` days are never treated as holidays; rerunning the command retries them.

Usage:
    python3 nse_archive.py --start 2018-01-01 --end 2026-12-14
    python3 nse_archive.py --days 10            # refresh the last 10 calendar days
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

try:
    import pandas as pd
    import pyarrow  # noqa: F401  (parquet engine for the cache; fail fast if absent)
    import requests
except ImportError as exc:  # pragma: no cover - exercised by the dependency smoke test
    print(
        f"ERROR: missing dependency ({exc.name}); "
        "install with: pip install -r skills/india-market-adapter/requirements.txt",
        file=sys.stderr,
    )
    sys.exit(2)

HOST = "https://archives.nseindia.com"
UDIFF_START = date(2024, 7, 8)
TIMEOUT = 30
HEADERS = {"User-Agent": "Mozilla/5.0 (research script; end-of-day archive download)"}
DEFAULT_CACHE = Path(".cache") / "india" / "nse"

# Listed equity series kept from the cash bhavcopy. SME (SM/ST), debt, ETF-only
# and other series are dropped here; universe rules downstream decide the rest.
EQUITY_SERIES = ("EQ", "BE", "BZ")

OLD_COLUMNS = {
    "SYMBOL": "symbol",
    "SERIES": "series",
    "ISIN": "isin",
    "OPEN": "open",
    "HIGH": "high",
    "LOW": "low",
    "CLOSE": "close",
    "PREVCLOSE": "prevclose",
    "TOTTRDQTY": "volume",
    "TOTTRDVAL": "value",
    "TOTALTRADES": "trades",
}
UDIFF_COLUMNS = {
    "TckrSymb": "symbol",
    "SctySrs": "series",
    "ISIN": "isin",
    "OpnPric": "open",
    "HghPric": "high",
    "LwPric": "low",
    "ClsPric": "close",
    "PrvsClsgPric": "prevclose",
    "TtlTradgVol": "volume",
    "TtlTrfVal": "value",
    "TtlNbOfTxsExctd": "trades",
}
NUMERIC = ["open", "high", "low", "close", "prevclose", "volume", "value", "trades"]
CM_SCHEMA = ["date", "symbol", "series", "isin", *NUMERIC]

INDEX_COLUMNS = {
    "Index Name": "index",
    "Index Date": "index_date",
    "Open Index Value": "open",
    "High Index Value": "high",
    "Low Index Value": "low",
    "Closing Index Value": "close",
}

MANIFEST_FIELDS = ["date", "status", "cm_rows", "index_rows", "detail", "checked_at"]


class ArchiveError(RuntimeError):
    """A file exists but cannot be used (bad zip, missing columns, wrong date)."""


class AccessRefused(RuntimeError):
    """NSE answered 403/429: the client is being rate limited. Stop all requests."""


def cm_url(day: date) -> str:
    if day < UDIFF_START:
        month = day.strftime("%b").upper()
        return (
            f"{HOST}/content/historical/EQUITIES/{day:%Y}/{month}/"
            f"cm{day:%d}{month}{day:%Y}bhav.csv.zip"
        )
    return f"{HOST}/content/cm/BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"


def index_url(day: date) -> str:
    return f"{HOST}/content/indices/ind_close_all_{day:%d%m%Y}.csv"


class Pacer:
    """Minimum interval between consecutive requests (NSE rate-limits bursts with 403)."""

    def __init__(self, interval: float):
        self.interval = interval
        self._last = 0.0

    def wait(self) -> None:
        delay = self._last + self.interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()


_PACER = Pacer(1.2)


def _get(session: requests.Session, url: str, retries: int = 3) -> bytes | None:
    """Return the body, ``None`` for HTTP 404, raise on any other failure.

    403/429 raise ``AccessRefused`` at once, without retrying: retrying a refusal
    extends the block. Other failures retry with a growing pause.
    """
    last: Exception | None = None
    for attempt in range(retries):
        _PACER.wait()
        try:
            response = session.get(url, headers=HEADERS, timeout=TIMEOUT)
        except requests.RequestException as exc:
            last = exc
        else:
            if response.status_code == 404:
                return None
            if response.status_code in (403, 429):
                raise AccessRefused(f"HTTP {response.status_code} for {url}")
            if response.status_code == 200 and response.content:
                return response.content
            last = RuntimeError(f"HTTP {response.status_code} for {url}")
        time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"download failed after {retries} attempts: {last}")


def parse_cm(payload: bytes, day: date) -> pd.DataFrame:
    """Parse one cash bhavcopy (either format) into the normalized schema."""
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            if len(names) != 1:
                raise ArchiveError(f"expected one CSV in archive, found {names}")
            with archive.open(names[0]) as raw:
                frame = pd.read_csv(raw, low_memory=False, dtype=str)
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"bad zip: {exc}") from exc

    frame.columns = [c.strip() for c in frame.columns]
    if "TckrSymb" in frame.columns:
        mapping = UDIFF_COLUMNS
        file_date = pd.to_datetime(frame["TradDt"].str.strip(), format="%Y-%m-%d", errors="coerce")
    else:
        mapping = OLD_COLUMNS
        stamp = frame["TIMESTAMP"].str.strip()
        # Usually 02-JAN-2023; some re-issued files use a two-digit year (13-Jul-20).
        file_date = pd.to_datetime(stamp, format="%d-%b-%Y", errors="coerce").fillna(
            pd.to_datetime(stamp, format="%d-%b-%y", errors="coerce")
        )
    missing = sorted(set(mapping) - set(frame.columns))
    if missing:
        raise ArchiveError(f"missing columns {missing}")
    dates = set(file_date.dropna().dt.date)
    if dates != {day}:
        raise ArchiveError(f"file trade date {sorted(dates)} does not match {day}")

    out = frame[list(mapping)].rename(columns=mapping)
    for col in ("symbol", "series", "isin"):
        out[col] = out[col].astype(str).str.strip()
    out = out[out["series"].isin(EQUITY_SERIES)].copy()
    for col in NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out.insert(0, "date", pd.Timestamp(day))
    return out[CM_SCHEMA].reset_index(drop=True)


def parse_index(payload: bytes, day: date) -> pd.DataFrame:
    """Parse one all-index closing file."""
    frame = pd.read_csv(io.BytesIO(payload), dtype=str)
    frame.columns = [c.strip() for c in frame.columns]
    missing = sorted(set(INDEX_COLUMNS) - set(frame.columns))
    if missing:
        raise ArchiveError(f"index file missing columns {missing}")
    out = frame[list(INDEX_COLUMNS)].rename(columns=INDEX_COLUMNS)
    out["index"] = out["index"].str.strip()
    text = out["index_date"].str.strip()
    # Normally DD-MM-YYYY; a few 2023 files use MM-DD-YYYY. The URL fixes the day, so the
    # file is accepted when every row parses to that exact date under one of the formats.
    seen = []
    for fmt in ("%d-%m-%Y", "%m-%d-%Y", "%d-%b-%Y", "%d/%m/%Y"):
        stamped = pd.to_datetime(text, format=fmt, errors="coerce")
        dates = set(stamped.dropna().dt.date)
        seen.append(sorted(dates))
        if dates == {day} and stamped.notna().all():
            break
    else:
        raise ArchiveError(f"index file date {seen[0]} != {day}")
    for col in ("open", "high", "low", "close"):
        # Some rows carry '-' for open/high/low on indices without intraday values.
        out[col] = pd.to_numeric(out[col].str.replace(",", "", regex=False), errors="coerce")
    out.insert(0, "date", pd.Timestamp(day))
    return out[["date", "index", "open", "high", "low", "close"]].reset_index(drop=True)


def cm_path(cache: Path, day: date) -> Path:
    return cache / "cm" / f"{day:%Y}" / f"{day:%Y%m%d}.parquet"


def index_path(cache: Path, day: date) -> Path:
    return cache / "indices" / f"{day:%Y}" / f"{day:%Y%m%d}.parquet"


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def fetch_day(session: requests.Session, cache: Path, day: date) -> dict:
    """Fetch, validate and cache both files for one day; return a manifest row."""
    row = {"date": day.isoformat(), "cm_rows": 0, "index_rows": 0, "detail": ""}
    try:
        cm_raw = _get(session, cm_url(day))
        # A weekend without a cash bhavcopy is not a session; skip the second request.
        # On weekdays the index file is still checked so a half-published day is caught.
        if cm_raw is None and day.weekday() >= 5:
            return {**row, "status": "no_session"}
        idx_raw = _get(session, index_url(day))
    except AccessRefused:
        raise
    except RuntimeError as exc:
        return {**row, "status": "error", "detail": str(exc)[:300]}

    if cm_raw is None and idx_raw is None:
        return {**row, "status": "no_session"}
    if cm_raw is None or idx_raw is None:
        which = "cash bhavcopy" if cm_raw is None else "index close file"
        return {**row, "status": "error", "detail": f"{which} missing while the other exists"}
    try:
        cm = parse_cm(cm_raw, day)
        idx = parse_index(idx_raw, day)
    except (ArchiveError, ValueError, KeyError) as exc:
        return {**row, "status": "error", "detail": f"parse: {exc}"[:300]}
    if cm.empty:
        return {**row, "status": "error", "detail": "no equity rows in cash bhavcopy"}
    _atomic_parquet(cm, cm_path(cache, day))
    _atomic_parquet(idx, index_path(cache, day))
    return {**row, "status": "session", "cm_rows": len(cm), "index_rows": len(idx)}


def read_manifest(cache: Path) -> dict[str, dict]:
    path = cache / "manifest.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {r["date"]: r for r in csv.DictReader(handle)}


def write_manifest(cache: Path, rows: dict[str, dict]) -> None:
    path = cache / "manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow({k: rows[key].get(k, "") for k in MANIFEST_FIELDS})
    tmp.replace(path)


def days_to_fetch(start: date, end: date, manifest: dict[str, dict], refresh_tail: int) -> list:
    """Days without a final status, plus the last ``refresh_tail`` days always."""
    todo = []
    tail_start = end - timedelta(days=max(refresh_tail - 1, 0))
    day = start
    while day <= end:
        status = manifest.get(day.isoformat(), {}).get("status")
        if status not in ("session", "no_session") or day >= tail_start:
            todo.append(day)
        day += timedelta(days=1)
    return todo


def sync(start: date, end: date, cache: Path, interval: float = 1.2, refresh_tail: int = 0) -> dict:
    """Bring the cache up to date for [start, end]; return status counts.

    Requests are strictly sequential with at least ``interval`` seconds between
    them. A 403/429 stops the run immediately (the manifest keeps what finished);
    the caller should wait before rerunning.
    """
    _PACER.interval = interval
    manifest = read_manifest(cache)
    todo = days_to_fetch(start, end, manifest, refresh_tail)
    print(f"NSE archive sync {start}..{end}: {len(todo)} day(s) to check", flush=True)
    session = requests.Session()
    refused = None
    for done, day in enumerate(todo, start=1):
        try:
            result = fetch_day(session, cache, day)
        except AccessRefused as exc:
            refused = str(exc)
            break
        result["checked_at"] = datetime.now().isoformat(timespec="seconds")
        manifest[result["date"]] = result
        if done % 25 == 0 or done == len(todo):
            write_manifest(cache, manifest)
            print(f"  checked {done}/{len(todo)} (last {day})", flush=True)
    write_manifest(cache, manifest)
    counts: dict[str, int] = {"refused": 1} if refused else {}
    if refused:
        print(
            f"STOPPED: NSE refused a request ({refused}). Wait before rerunning.", file=sys.stderr
        )
    for key, row in manifest.items():
        if start.isoformat() <= key <= end.isoformat():
            counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


def sessions(cache: Path, start: date | None = None, end: date | None = None) -> list:
    """Sorted session dates recorded in the manifest."""
    out = []
    for key, row in read_manifest(cache).items():
        if row["status"] != "session":
            continue
        day = date.fromisoformat(key)
        if (start is None or day >= start) and (end is None or day <= end):
            out.append(day)
    return sorted(out)


# --- corporate actions (PR zip: Bc = announced actions with ex-dates, Pd = ex-date flags) ---

CA_SCHEMA = [
    "file_date",
    "kind",
    "symbol",
    "series",
    "ex_date",
    "record_date",
    "purpose",
    "corp_ind",
]


def pr_url(day: date) -> str:
    return f"{HOST}/archives/equities/bhavcopy/pr/PR{day:%d%m%y}.zip"


def ca_path(cache: Path, day: date) -> Path:
    return cache / "ca" / f"{day:%Y}" / f"{day:%Y%m%d}.parquet"


def _parse_date_any(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip()
    iso = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    return iso.fillna(dmy)


BC_COLUMNS = [
    "SERIES", "SYMBOL", "SECURITY", "RECORD_DT", "BC_STRT_DT", "BC_END_DT",
    "EX_DT", "ND_STRT_DT", "ND_END_DT", "PURPOSE",
]  # fmt: skip


def _read_loose_csv(
    payload: bytes, free_text: str, empty_columns: list | None = None
) -> pd.DataFrame:
    """Read NSE's PR CSVs, which are not strictly CSV.

    Company names are unquoted and sometimes contain commas, and some files are not
    UTF-8 (cp1252 bytes). Decode as cp1252 (falling back to latin-1, which never
    fails) and rejoin extra fields into the free-text column so every other column
    keeps its position.
    """
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = payload.decode("cp1252")
        except UnicodeDecodeError:
            text = payload.decode("latin-1")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        if empty_columns is not None:
            # NSE occasionally publishes a zero-byte Bc file (e.g. 10 Jan 2022). Bc lists
            # actions about two weeks ahead, so neighbouring days still carry them.
            return pd.DataFrame(columns=empty_columns, dtype=str)
        raise ArchiveError("empty PR CSV")
    header = [h.strip().upper() for h in rows[0]]
    if free_text not in header:
        raise ArchiveError(f"PR CSV lacks {free_text} column")
    pos = header.index(free_text)
    fixed = []
    for row in rows[1:]:
        if not row or all(not c.strip() for c in row):
            continue
        extra = len(row) - len(header)
        if extra > 0:
            row = row[:pos] + [",".join(row[pos : pos + extra + 1])] + row[pos + extra + 1 :]
        elif extra < 0:
            row = row + [""] * (-extra)
        fixed.append(row)
    return pd.DataFrame(fixed, columns=header, dtype=str)


def parse_pr(payload: bytes, day: date) -> pd.DataFrame:
    """Corporate-action rows from one PR zip (old 'Bc150318.csv' and new 'bc11122026.csv')."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"bad PR zip: {exc}") from exc
    with archive:
        names = {n.lower(): n for n in archive.namelist()}
        bc_name = next((names[n] for n in names if n.startswith("bc") and n.endswith(".csv")), None)
        pd_name = next((names[n] for n in names if n.startswith("pd") and n.endswith(".csv")), None)
        if bc_name is None or pd_name is None:
            raise ArchiveError(f"PR zip lacks Bc/Pd files: {sorted(names)}")
        bc = _read_loose_csv(archive.read(bc_name), free_text="SECURITY", empty_columns=BC_COLUMNS)
        pdf = _read_loose_csv(archive.read(pd_name), free_text="SECURITY")
    bc.columns = [c.strip().upper() for c in bc.columns]
    pdf.columns = [c.strip().upper() for c in pdf.columns]
    need_bc = {"SERIES", "SYMBOL", "EX_DT", "RECORD_DT", "PURPOSE"}
    need_pd = {"SERIES", "SYMBOL", "CORP_IND"}
    if not need_bc <= set(bc.columns) or not need_pd <= set(pdf.columns):
        raise ArchiveError("PR files missing expected columns")
    bc = bc[bc["SERIES"].str.strip().isin(EQUITY_SERIES)]
    events = pd.DataFrame(
        {
            "kind": "bc",
            "symbol": bc["SYMBOL"].str.strip(),
            "series": bc["SERIES"].str.strip(),
            "ex_date": _parse_date_any(bc["EX_DT"]),
            "record_date": _parse_date_any(bc["RECORD_DT"]),
            "purpose": bc["PURPOSE"].str.strip().str.upper(),
            "corp_ind": "",
        }
    )
    flagged = pdf[
        pdf["SERIES"].str.strip().isin(EQUITY_SERIES) & pdf["CORP_IND"].str.strip().ne("")
    ]
    flags = pd.DataFrame(
        {
            "kind": "ind",
            "symbol": flagged["SYMBOL"].str.strip(),
            "series": flagged["SERIES"].str.strip(),
            "ex_date": pd.Timestamp(day),
            "record_date": pd.NaT,
            "purpose": "",
            "corp_ind": flagged["CORP_IND"].str.strip().str.upper(),
        }
    )
    out = pd.concat([events, flags], ignore_index=True)
    out.insert(0, "file_date", pd.Timestamp(day))
    return out[CA_SCHEMA].reset_index(drop=True)


def sync_ca(cache: Path, start: date, end: date, interval: float = 1.5) -> dict:
    """Fetch the PR zip for every cached session lacking corporate-action data."""
    _PACER.interval = interval
    todo = [d for d in sessions(cache, start, end) if not ca_path(cache, d).exists()]
    print(f"Corporate-action sync: {len(todo)} session(s) to fetch", flush=True)
    session = requests.Session()
    counts = {"fetched": 0, "missing": 0, "error": 0}
    for n, day in enumerate(todo, start=1):
        try:
            payload = _get(session, pr_url(day))
        except AccessRefused as exc:
            print(
                f"STOPPED: NSE refused a request ({exc}). Wait before rerunning.", file=sys.stderr
            )
            counts["refused"] = 1
            break
        except RuntimeError as exc:
            print(f"WARN: {day}: {exc}", file=sys.stderr)
            counts["error"] += 1
            continue
        if payload is None:
            counts["missing"] += 1
            print(f"WARN: {day}: PR zip not published (404)", file=sys.stderr)
            continue
        try:
            frame = parse_pr(payload, day)
        except (ArchiveError, ValueError, KeyError) as exc:
            print(f"WARN: {day}: {exc}", file=sys.stderr)
            counts["error"] += 1
            continue
        _atomic_parquet(frame, ca_path(cache, day))
        counts["fetched"] += 1
        if n % 25 == 0 or n == len(todo):
            print(f"  fetched {n}/{len(todo)} (last {day})", flush=True)
    return counts


def load_ca(cache: Path, days: list) -> pd.DataFrame:
    frames = [pd.read_parquet(ca_path(cache, d)) for d in days if ca_path(cache, d).exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CA_SCHEMA)


def load_cm(cache: Path, days: list) -> pd.DataFrame:
    frames = [pd.read_parquet(cm_path(cache, d)) for d in days]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CM_SCHEMA)


def load_index(cache: Path, days: list, names: list | None = None) -> pd.DataFrame:
    frames = []
    for d in days:
        frame = pd.read_parquet(index_path(cache, d))
        if names is not None:
            frame = frame[frame["index"].isin(names)]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--start", type=date.fromisoformat, help="First calendar day (YYYY-MM-DD)")
    parser.add_argument("--end", type=date.fromisoformat, help="Last calendar day (default today)")
    parser.add_argument("--days", type=int, help="Check the last N calendar days ending --end")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--interval",
        type=float,
        default=1.2,
        help="Minimum seconds between requests (default 1.2; NSE blocks bursts)",
    )
    parser.add_argument(
        "--corporate-actions",
        action="store_true",
        help="Fetch the PR zip (corporate actions) for cached sessions instead of bhavcopies",
    )
    parser.add_argument(
        "--refresh-tail",
        type=int,
        default=3,
        help="Always recheck this many trailing days (late files, default 3)",
    )
    args = parser.parse_args(argv)
    args.end = args.end or date.today()
    if args.days:
        args.start = args.end - timedelta(days=args.days - 1)
    if args.start is None:
        parser.error("give --start or --days")
    if args.start > args.end:
        parser.error("--start is after --end")
    if args.interval < 0.5:
        parser.error("--interval below 0.5 s risks an NSE block")
    return args


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.corporate_actions:
        counts = sync_ca(args.cache_dir, args.start, args.end, args.interval)
        print("Corporate-action counts:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        if counts.get("refused") or counts.get("error"):
            print("ERROR: corporate-action sync incomplete; rerun later", file=sys.stderr)
            return 1
        return 0
    counts = sync(args.start, args.end, args.cache_dir, args.interval, args.refresh_tail)
    print("Status counts:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if counts.get("refused"):
        return 1
    if counts.get("error"):
        print(
            "ERROR: some days could not be downloaded or parsed; rerun to retry "
            f"(see {args.cache_dir / 'manifest.csv'})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
