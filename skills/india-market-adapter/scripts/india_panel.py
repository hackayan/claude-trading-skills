#!/usr/bin/env python3
"""Build a corporate-action-adjusted NSE equity panel from the cached bhavcopies.

Adjustment factors come from NSE's own corporate-action records (bonus, split,
consolidation; see corporate_actions.py) and, where NSE publishes an adjusted
previous close, from ``prevclose / last close`` when that ratio is a standard
bonus/split ratio. The old bhavcopy format (before July 2024) does NOT adjust
``PREVCLOSE`` on ex-dates, so the corporate-action file is the main source. Every
accepted factor must leave an ordinary-day residual move; anything that does not
fit, and any large unexplained gap, breaks the series instead (see
``adjustment_factors``). Prices before an event are multiplied by the product of
later factors; volumes are divided by it. Traded value (rupees) is left unadjusted.
The panel is point-in-time: it contains every listed equity (ISIN prefix ``INE``)
that traded on each session, including later-delisted names, so a universe chosen
from it has no survivorship bias.

Symbol renames are joined using NSE's ``symbolchange.csv`` only when the ISIN is
unchanged or the new symbol's first previous close equals the old symbol's last
close (within 1%); otherwise the rename is reported and left unjoined.

Usage:
    python3 india_panel.py --start 2018-01-01 --end 2026-12-14
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import date
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import requests
except ImportError as exc:  # pragma: no cover
    print(
        f"ERROR: missing dependency ({exc.name}); "
        "install with: pip install -r skills/india-market-adapter/requirements.txt",
        file=sys.stderr,
    )
    sys.exit(2)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corporate_actions  # noqa: E402
import nse_archive  # noqa: E402

SERIES_PRIORITY = {"EQ": 0, "BE": 1, "BZ": 2}
SYMBOL_CHANGE_URL = f"{nse_archive.HOST}/content/equities/symbolchange.csv"
# prevclose and the last close are quoted to the paisa; anything beyond this is an adjustment.
PRICE_TOL = 0.011
# Factors outside this band are treated as data errors, not corporate actions.
FACTOR_MIN, FACTOR_MAX = 0.01, 20.0
# An accepted event must leave an ordinary-day residual move. NSE price bands cap most
# stocks at 20% a day, so a residual beyond -25%/+33% means the factor does not fit.
RESIDUAL_BAND = (0.75, 1.0 / 0.75)
# A rename is joined when the ISIN is unchanged or the new symbol's first previous close
# equals the old symbol's last close within this relative tolerance.
RENAME_PRICE_TOL = 0.01
# Yahoo split records (secondary source) are accepted only for would-be breaks, dated
# within this many calendar days, and with a tighter residual band than NSE's records.
SECONDARY_WINDOW_DAYS = 3
SECONDARY_RESIDUAL_BAND = (0.80, 1.25)
# A close-to-close move outside this band with no corporate action breaks the series.
GAP_BAND = (0.70, 1.0 / 0.70)
PANEL_COLUMNS = [
    "date",
    "symbol",
    "series",
    "isin",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "value",
    "trades",
    "raw_close",
    "factor",
    "adj_mult",
]


def select_equities(cm: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep company equity shares (ISIN 'INE', type '01') and one row per (date, symbol)."""
    qc: dict = {"input_rows": int(len(cm))}
    frame = cm[cm["isin"].str.startswith("INE", na=False)].copy()
    qc["non_company_isin_rows_dropped"] = int(len(cm) - len(frame))
    # ISIN characters 8-9 give the security type: "01" = equity shares. Rights
    # entitlements ("20", symbols like RIL-RE) trade in series BE but are not shares.
    is_share = frame["isin"].str[7:9] == "01"
    qc["non_share_security_rows_dropped"] = int((~is_share).sum())
    frame = frame[is_share]
    bad = frame[["open", "high", "low", "close", "prevclose"]].le(0).any(axis=1) | frame[
        ["open", "high", "low", "close", "prevclose", "volume"]
    ].isna().any(axis=1)
    qc["nonpositive_or_missing_price_rows_dropped"] = int(bad.sum())
    frame = frame[~bad]
    inconsistent = (frame["high"] < frame[["open", "close", "low"]].max(axis=1) - 1e-9) | (
        frame["low"] > frame[["open", "close"]].min(axis=1) + 1e-9
    )
    qc["ohlc_inconsistent_rows_dropped"] = int(inconsistent.sum())
    frame = frame[~inconsistent]
    frame["_prio"] = frame["series"].map(SERIES_PRIORITY).fillna(9)
    frame = frame.sort_values(["date", "symbol", "_prio"])
    dup = frame.duplicated(["date", "symbol"], keep="first")
    qc["duplicate_symbol_series_rows_dropped"] = int(dup.sum())
    frame = frame[~dup].drop(columns="_prio")
    qc["output_rows"] = int(len(frame))
    return frame.reset_index(drop=True), qc


def load_symbol_changes(cache: Path, refresh: bool = False) -> pd.DataFrame:
    """NSE symbol-change list as (old, new, effective) rows, cached locally."""
    path = cache / "symbolchange.csv"
    if refresh or not path.exists():
        response = requests.get(SYMBOL_CHANGE_URL, headers=nse_archive.HEADERS, timeout=30)
        response.raise_for_status()
        if b"OLD SYMBOL" not in response.content[:500].upper():
            raise ValueError("symbolchange.csv download is not the expected CSV (header missing)")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    raw = pd.read_csv(io.BytesIO(path.read_bytes()), dtype=str, encoding="latin-1")
    raw.columns = [c.strip().upper() for c in raw.columns]
    out = pd.DataFrame(
        {
            "old": raw["OLD SYMBOL"].str.strip(),
            "new": raw["NEW SYMBOL"].str.strip(),
            "effective": pd.to_datetime(
                raw["EFFECTIVE DATE"].str.strip(), format="%d-%b-%Y", errors="coerce"
            ),
        }
    )
    bad = out.isna().any(axis=1)
    if bad.any():
        print(
            f"WARN: {int(bad.sum())} symbol-change row(s) unparsable and skipped", file=sys.stderr
        )
    if bad.mean() > 0.2:
        raise ValueError("symbolchange.csv format changed: most rows did not parse")
    return out[~bad].sort_values("effective").reset_index(drop=True)


def _standard_ratios() -> list:
    """Bonus a:b (a, b <= 10), face-value splits/consolidations among Rs 1/2/5/10/100,
    and a split combined with a common bonus (a, b <= 3) on the same ex-date."""
    bonus = {b / (a + b) for a in range(1, 11) for b in range(1, 11)}
    faces = (1, 2, 5, 10, 100)
    split = {f / big for big in faces for f in faces if f != big}
    common_bonus = {b / (a + b) for a in range(1, 4) for b in range(1, 4)}
    combined = {s * b for s in split if s < 1 for b in common_bonus}
    return sorted(bonus | split | combined)


STANDARD_RATIOS = _standard_ratios()


def is_standard_ratio(ratio: float, rel_tol: float = 0.005) -> bool:
    """True when ``ratio`` is within ``rel_tol`` of a bonus, split or split x bonus ratio."""
    return any(abs(ratio / r - 1) <= rel_tol for r in STANDARD_RATIOS)


def apply_symbol_changes(frame: pd.DataFrame, changes: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Rename pre-change rows to the new symbol when the price chain is continuous."""
    log = []
    present = set(frame["symbol"].unique())
    for change in changes.itertuples(index=False):
        if change.old not in present or change.old == change.new:
            continue
        before = frame[(frame["symbol"] == change.old) & (frame["date"] < change.effective)]
        after = frame[(frame["symbol"] == change.new) & (frame["date"] >= change.effective)]
        if before.empty or after.empty:
            continue
        overlap = frame[(frame["symbol"] == change.new) & (frame["date"] < change.effective)]
        last_close = float(before.sort_values("date")["close"].iloc[-1])
        first_prev = float(after.sort_values("date")["prevclose"].iloc[0])
        ratio = first_prev / last_close
        entry = {
            "old": change.old,
            "new": change.new,
            "effective": change.effective.date().isoformat(),
            "last_close_old": last_close,
            "first_prevclose_new": first_prev,
        }
        if not overlap.empty:
            log.append({**entry, "joined": False, "reason": "new symbol already traded earlier"})
            continue
        same_isin = (
            before.sort_values("date")["isin"].iloc[-1] == after.sort_values("date")["isin"].iloc[0]
        )
        continuous = abs(ratio - 1) <= RENAME_PRICE_TOL
        if not (same_isin or continuous):
            reason = f"different ISIN and price chain ratio {ratio:.4f}"
            log.append({**entry, "joined": False, "reason": reason})
            continue
        frame.loc[before.index, "symbol"] = change.new
        present.add(change.new)
        reason = "same ISIN" if same_isin else f"continuous price chain (ratio {ratio:.4f})"
        log.append({**entry, "joined": True, "reason": reason})
    return frame, log


def _map_events_to_rows(frame: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """Factor per panel row: each event lands on the symbol's first traded session >= ex-date."""
    factor = pd.Series(np.nan, index=frame.index)
    if events is None or events.empty:
        return factor
    by_symbol = {s: g for s, g in frame[["symbol", "date"]].groupby("symbol", sort=False)}
    for ev in events.itertuples(index=False):
        g = by_symbol.get(ev.symbol)
        if g is None:
            continue
        later = g[g["date"] >= ev.ex_date]
        if later.empty or later.index[0] == g.index[0]:
            continue  # ex-date after the panel or on the symbol's first row: nothing to adjust
        row = later.index[0]
        if (later["date"].iloc[0] - ev.ex_date).days > 10:
            continue  # not traded near the ex-date; leave to the gap check
        factor.loc[row] = ev.factor if np.isnan(factor.loc[row]) else factor.loc[row] * ev.factor
    return factor


def _map_secondary_events(frame, events, candidates, window_days) -> pd.Series:
    """Factor per row from secondary-source events, only onto rows in ``candidates``.

    Each event lands on the symbol's candidate row (a would-be break) whose date is
    within ``window_days`` calendar days of the event date; if several, the nearest.
    """
    factor = pd.Series(np.nan, index=frame.index)
    if events is None or events.empty or not candidates.any():
        return factor
    rows = frame.loc[candidates, ["symbol", "date"]]
    by_symbol = {s: g for s, g in rows.groupby("symbol", sort=False)}
    for ev in events.itertuples(index=False):
        g = by_symbol.get(ev.symbol)
        if g is None:
            continue
        dist = (g["date"] - ev.ex_date).abs().dt.days
        near = dist[dist <= window_days]
        if near.empty:
            continue
        row = near.idxmin()
        factor.loc[row] = ev.factor if np.isnan(factor.loc[row]) else factor.loc[row] * ev.factor
    return factor


def adjustment_factors(
    frame: pd.DataFrame,
    ca_events: pd.DataFrame | None = None,
    secondary_events: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add ``factor``/``adj_mult`` and break series at unexplained price discontinuities.

    Evidence, in priority order, for a row's adjustment factor:
    1. NSE corporate-action records (bonus/split/consolidation parsed from the PR
       archive), placed on the first traded session on/after the ex-date;
    2. an exchange-adjusted previous close (prevclose differs from the last close).
    An event is accepted only if the residual move (close-to-close gap / factor)
    stays within ``RESIDUAL_BAND``, i.e. an ordinary day's move. A rejected event,
    or a gap outside ``GAP_BAND`` with no event, breaks the series: rows before the
    break are renamed ``SYMBOL~YYYYMMDD`` so no moving average spans an unexplained
    discontinuity. Nothing is guessed.
    """
    frame = frame.sort_values(["symbol", "date"]).reset_index(drop=True)
    last_close = frame.groupby("symbol")["close"].shift(1)
    gap = frame["close"] / last_close
    prev_ratio = (frame["prevclose"] / last_close).where(
        last_close.notna() & ((frame["prevclose"] - last_close).abs() > PRICE_TOL)
    )
    # A prevclose-only factor must be a standard bonus/split/consolidation ratio: its own
    # residual (close / prevclose) is an ordinary move by construction, so the band
    # cannot vet it. Anything else (a glitch, a rights/demerger price) breaks the series.
    present = prev_ratio.dropna()
    prev_ok = pd.Series(False, index=frame.index)
    if not present.empty:
        prev_ok.loc[present.index] = [is_standard_ratio(r) for r in present]
    ca_factor = _map_events_to_rows(frame, ca_events)
    source = np.where(ca_factor.notna(), "nse_ca", np.where(prev_ratio.notna(), "prevclose", ""))
    candidate = ca_factor.fillna(prev_ratio)
    residual = gap / candidate
    from_prevclose_only = ca_factor.isna() & prev_ratio.notna()
    accepted = (
        candidate.notna()
        & candidate.between(FACTOR_MIN, FACTOR_MAX)
        & residual.between(*RESIDUAL_BAND)
        & (~from_prevclose_only | prev_ok)
    )
    discontinuous = last_close.notna() & ~gap.between(*GAP_BAND)
    # An event that does not fit breaks the series only if the prices themselves jump;
    # when the close-to-close move is ordinary the record is ignored (logged), as the
    # price chain is continuous (e.g. a small dividend-type prevclose adjustment).
    rejected = candidate.notna() & ~accepted & discontinuous
    ignored = candidate.notna() & ~accepted & ~discontinuous
    unexplained = candidate.isna() & discontinuous
    # Secondary source (Yahoo splits) may explain a would-be break, under a tighter band.
    sec_factor = _map_secondary_events(
        frame, secondary_events, rejected | unexplained, SECONDARY_WINDOW_DAYS
    )
    sec_residual = gap / sec_factor
    sec_ok = (
        sec_factor.notna()
        & sec_factor.between(FACTOR_MIN, FACTOR_MAX)
        & sec_residual.between(*SECONDARY_RESIDUAL_BAND)
    )
    candidate = candidate.where(~sec_ok, sec_factor)
    residual = residual.where(~sec_ok, sec_residual)
    source = np.where(sec_ok, "yahoo_split", source)
    accepted = accepted | sec_ok
    rejected = rejected & ~sec_ok
    unexplained = unexplained & ~sec_ok
    frame["factor"] = np.where(accepted, candidate, 1.0)
    breaks = rejected | unexplained

    log_rows = pd.DataFrame(
        {
            "symbol": frame["symbol"],
            "date": frame["date"],
            "source": source,
            "candidate_factor": candidate,
            "gap": gap,
            "residual": residual,
            "status": np.select(
                [accepted, rejected, unexplained, ignored],
                ["adjusted", "rejected_break", "unexplained_break", "ignored_event"],
                "",
            ),
        }
    )
    events = log_rows[log_rows["status"] != ""].reset_index(drop=True)

    # Break series: every row before a break gets the suffix of the next break date.
    if breaks.any():
        # For each row, the date of the first break strictly after it within the symbol.
        break_date = frame["date"].where(breaks)
        next_row_break = break_date.groupby(frame["symbol"]).shift(-1)
        next_break = next_row_break.groupby(frame["symbol"]).bfill()
        has = next_break.notna()
        frame.loc[has, "symbol"] = (
            frame.loc[has, "symbol"] + "~" + next_break[has].dt.strftime("%Y%m%d")
        )
    log_f = np.log(frame["factor"])
    total = log_f.groupby(frame["symbol"]).transform("sum")
    through = log_f.groupby(frame["symbol"]).cumsum()
    frame["adj_mult"] = np.exp(total - through)
    return frame, events


def build_panel(cache: Path, start: date, end: date, refresh_symbols: bool = False) -> dict:
    days = nse_archive.sessions(cache, start, end)
    if not days:
        raise SystemExit(f"ERROR: no cached sessions between {start} and {end}")
    manifest = nse_archive.read_manifest(cache)
    errors = [
        k
        for k, r in manifest.items()
        if r["status"] == "error" and start.isoformat() <= k <= end.isoformat()
    ]
    cm = nse_archive.load_cm(cache, days)
    frame, qc = select_equities(cm)
    changes = load_symbol_changes(cache, refresh=refresh_symbols)
    frame, rename_log = apply_symbol_changes(frame, changes)
    ca_rows = nse_archive.load_ca(cache, days)
    ca_missing_days = [d.isoformat() for d in days if not nse_archive.ca_path(cache, d).exists()]
    ca_events, unparsed = corporate_actions.build_events(ca_rows)
    for r in rename_log:  # corporate actions are filed under the symbol in use at the time
        if r["joined"] and not ca_events.empty:
            mask = (ca_events["symbol"] == r["old"]) & (
                ca_events["ex_date"] < pd.Timestamp(r["effective"])
            )
            ca_events.loc[mask, "symbol"] = r["new"]
    yahoo_path = cache.parent / "yahoo_splits.json"
    yahoo = None
    if yahoo_path.exists():
        yahoo = corporate_actions.yahoo_events(json.loads(yahoo_path.read_text(encoding="utf-8")))
    frame, events = adjustment_factors(frame, ca_events, yahoo)
    frame["raw_close"] = frame["close"]
    for col in ("open", "high", "low", "close"):
        frame[col] = frame[col] * frame["adj_mult"]
    frame["volume"] = frame["volume"] / frame["adj_mult"]
    frame = frame.sort_values(["date", "symbol"]).reset_index(drop=True)[PANEL_COLUMNS]

    qc.update(
        {
            "start": days[0].isoformat(),
            "end": days[-1].isoformat(),
            "sessions": len(days),
            "error_days_in_range": errors,
            "weekend_sessions": [d.isoformat() for d in days if d.weekday() >= 5],
            "symbols": int(frame["symbol"].nunique()),
            "corporate_action_events_parsed": int(len(ca_events)),
            "corporate_action_purposes_unparsed": int(len(unparsed)),
            "sessions_without_corporate_action_file": len(ca_missing_days),
            "adjusted_events_by_source": events[events["status"] == "adjusted"]["source"]
            .value_counts()
            .to_dict(),
            "yahoo_split_records_loaded": 0 if yahoo is None else int(len(yahoo)),
            "rejected_event_breaks": int((events["status"] == "rejected_break").sum()),
            "ignored_events_continuous_prices": int((events["status"] == "ignored_event").sum()),
            "unexplained_gap_breaks": int((events["status"] == "unexplained_break").sum()),
            "renames_joined": int(sum(1 for r in rename_log if r["joined"])),
            "renames_rejected": int(sum(1 for r in rename_log if not r["joined"])),
            "rows_per_session_min": int(frame.groupby("date").size().min()),
            "rows_per_session_median": float(frame.groupby("date").size().median()),
        }
    )
    qc["sessions_without_corporate_action_file_list"] = ca_missing_days[:50]
    return {
        "panel": frame,
        "events": events,
        "renames": rename_log,
        "qc": qc,
        "ca_events": ca_events,
        "unparsed": unparsed,
    }


def panel_path(cache: Path) -> Path:
    return cache.parent / "panel" / "nse_equity_panel.parquet"


def load_panel(cache: Path = nse_archive.DEFAULT_CACHE) -> pd.DataFrame:
    path = panel_path(cache)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run india_panel.py first")
    return pd.read_parquet(path)


def save(result: dict, cache: Path) -> Path:
    path = panel_path(cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    result["panel"].to_parquet(tmp, index=False)
    tmp.replace(path)
    result["events"].to_csv(path.with_name("adjustment_log.csv"), index=False)
    result["ca_events"].to_csv(path.with_name("corporate_action_events.csv"), index=False)
    result["unparsed"].to_csv(path.with_name("corporate_action_unparsed.csv"), index=False)
    pd.DataFrame(result["renames"]).to_csv(path.with_name("symbol_renames.csv"), index=False)
    path.with_name("panel_qc.json").write_text(json.dumps(result["qc"], indent=2), encoding="utf-8")
    return path


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the adjusted NSE equity panel")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    parser.add_argument("--refresh-symbol-changes", action="store_true")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Write the panel even if some archive days failed to download (not recommended)",
    )
    args = parser.parse_args(argv)
    result = build_panel(args.cache_dir, args.start, args.end, args.refresh_symbol_changes)
    qc = result["qc"]
    print(json.dumps(qc, indent=2))
    if qc["error_days_in_range"] and not args.allow_incomplete:
        print(
            f"ERROR: {len(qc['error_days_in_range'])} archive day(s) failed to download; the panel "
            "was NOT written. Rerun nse_archive.py, or pass --allow-incomplete.",
            file=sys.stderr,
        )
        return 1
    if qc["sessions_without_corporate_action_file"]:
        print(
            f"WARN: {qc['sessions_without_corporate_action_file']} session(s) lack the NSE "
            "corporate-action file; large unexplained gaps on those days break the series.",
            file=sys.stderr,
        )
    path = save(result, args.cache_dir)
    print(f"Panel written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
