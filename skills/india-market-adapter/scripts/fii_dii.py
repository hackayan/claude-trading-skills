#!/usr/bin/env python3
"""FII / DII positioning from NSE's public participant-wise open-interest archive.

NSE's cash-market FII/DII buy/sell figures are served only by the nseindia.com website
API (not an open download), so this script uses the public end-of-day archive file
``content/nsccl/fao_participant_oi_DDMMYYYY.csv`` instead: open interest (contracts)
held by Client, DII, FII and Pro participants in equity derivatives.

Reading used (fixed in advance):
* FII index-futures long share = long / (long + short) index-futures contracts.
  High = FIIs positioned for a rise. ``institutional_score`` for exposure-coach is the
  percentile of today's share among the previous 252 sessions (0-100).
* Reported alongside: FII net index-futures contracts and their 5-session change (the
  "flow" in positioning), and the DII index-futures long share.

These are derivatives positions, not cash buying/selling, and part of FII futures
exposure hedges cash holdings. The script reports how the score related to the next
20 sessions' NIFTY 50 return in the downloaded history, so its value is measured,
not assumed.

Usage:
    python3 fii_dii.py --start 2020-01-01 --output-dir reports/india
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
import nse_archive  # noqa: E402

WINDOW = 252
HORIZON = 20
PARTICIPANTS = ("Client", "DII", "FII", "Pro")


def oi_url(day: date) -> str:
    return f"{nse_archive.HOST}/content/nsccl/fao_participant_oi_{day:%d%m%Y}.csv"


def oi_path(cache: Path, day: date) -> Path:
    return cache / "participant_oi" / f"{day:%Y}" / f"{day:%Y%m%d}.parquet"


def parse_oi(payload: bytes, day: date) -> pd.DataFrame:
    text = payload.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    head = next(
        (i for i, ln in enumerate(lines) if ln.strip().lower().startswith("client type")), None
    )
    if head is None:
        raise nse_archive.ArchiveError("participant OI file lacks the 'Client Type' header")
    frame = pd.read_csv(io.StringIO("\n".join(lines[head:])))
    frame.columns = [c.strip() for c in frame.columns]
    frame["Client Type"] = frame["Client Type"].astype(str).str.strip()
    frame = frame[frame["Client Type"].isin(PARTICIPANTS)]
    if set(frame["Client Type"]) != set(PARTICIPANTS):
        raise nse_archive.ArchiveError(f"participants missing: {sorted(set(frame['Client Type']))}")
    need = ["Future Index Long", "Future Index Short", "Future Stock Long", "Future Stock Short"]
    missing = [c for c in need if c not in frame.columns]
    if missing:
        raise nse_archive.ArchiveError(f"columns missing {missing}")
    out = frame[["Client Type", *need]].copy()
    for c in need:
        out[c] = pd.to_numeric(out[c].astype(str).str.replace(",", ""), errors="coerce")
    out.insert(0, "date", pd.Timestamp(day))
    return out.reset_index(drop=True)


def sync(cache: Path, start: date, end: date, interval: float = 1.5) -> dict:
    nse_archive._PACER.interval = interval
    days = [d for d in nse_archive.sessions(cache, start, end) if not oi_path(cache, d).exists()]
    print(f"Participant OI: {len(days)} session(s) to fetch", flush=True)
    session = requests.Session()
    counts = {"fetched": 0, "missing": 0, "error": 0}
    for n, d in enumerate(days, start=1):
        try:
            body = nse_archive._get(session, oi_url(d))
        except nse_archive.AccessRefused as exc:
            print(f"STOPPED: NSE refused a request ({exc}); wait before rerunning", file=sys.stderr)
            counts["refused"] = 1
            break
        except RuntimeError as exc:
            print(f"WARN: {d}: {exc}", file=sys.stderr)
            counts["error"] += 1
            continue
        if body is None:
            counts["missing"] += 1
            continue
        try:
            frame = parse_oi(body, d)
        except (nse_archive.ArchiveError, ValueError) as exc:
            print(f"WARN: {d}: {exc}", file=sys.stderr)
            counts["error"] += 1
            continue
        path = oi_path(cache, d)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        counts["fetched"] += 1
        if n % 50 == 0 or n == len(days):
            print(f"  fetched {n}/{len(days)} (last {d})", flush=True)
    return counts


def series(cache: Path) -> pd.DataFrame:
    files = sorted((cache / "participant_oi").glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError("no participant OI files cached")
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    piv = raw.pivot_table(
        index="date", columns="Client Type", values=["Future Index Long", "Future Index Short"]
    )
    out = pd.DataFrame(index=piv.index.sort_values())
    for who in ("FII", "DII"):
        lo, sh = piv[("Future Index Long", who)], piv[("Future Index Short", who)]
        out[f"{who.lower()}_idx_long_share"] = lo / (lo + sh)
        out[f"{who.lower()}_idx_net"] = lo - sh
    out["fii_idx_net_chg5"] = out["fii_idx_net"].diff(5)
    return out


def score(s: pd.Series) -> pd.Series:
    """Percentile of each value among the previous WINDOW observations (strictly earlier)."""
    return s.rolling(WINDOW + 1, min_periods=WINDOW + 1).apply(
        lambda w: (w[:-1] < w[-1]).mean() * 100, raw=True
    )


def diagnostic(sc: pd.Series, nifty: pd.Series) -> dict:
    fwd = nifty.shift(-HORIZON) / nifty - 1
    df = pd.DataFrame({"score": sc, "fwd": fwd.reindex(sc.index)}).dropna()
    if len(df) < 100:
        return {"observations": int(len(df))}
    top, bottom = df[df["score"] >= 80], df[df["score"] <= 20]
    return {
        "observations": int(len(df)),
        "spearman_score_vs_next20d_nifty": round(
            float(df["score"].rank().corr(df["fwd"].rank())), 3
        ),
        "mean_next20d_when_score_ge_80_pct": round(float(top["fwd"].mean() * 100), 2)
        if len(top)
        else None,
        "mean_next20d_when_score_le_20_pct": round(float(bottom["fwd"].mean() * 100), 2)
        if len(bottom)
        else None,
        "mean_next20d_all_pct": round(float(df["fwd"].mean() * 100), 2),
        "note": "Overlapping 20-session windows; treat as descriptive, not a significance test.",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="FII/DII positioning from NSE participant open interest"
    )
    ap.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    ap.add_argument("--output-dir", type=Path, default=Path("reports") / "india")
    ap.add_argument("--start", type=date.fromisoformat, default=date(2020, 1, 1))
    ap.add_argument("--end", type=date.fromisoformat, default=date.today())
    ap.add_argument("--interval", type=float, default=1.5)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args(argv)
    if not args.skip_download:
        counts = sync(args.cache_dir, args.start, args.end, args.interval)
        print("Participant OI counts:", counts)
        if counts.get("refused"):
            return 1
    s = series(args.cache_dir)
    s["fii_score"] = score(s["fii_idx_long_share"])
    idx = nse_archive.load_index(args.cache_dir, [d.date() for d in s.index])
    nifty = idx[idx["index"].str.upper() == "NIFTY 50"].set_index("date")["close"].sort_index()
    latest = s.dropna(subset=["fii_score"]).iloc[-1] if s["fii_score"].notna().any() else None
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    s.to_csv(out_dir / "fii_dii_positioning.csv")
    if latest is None:
        print(
            f"ERROR: need more than {WINDOW} sessions of participant OI for a score",
            file=sys.stderr,
        )
        return 1
    as_of = s.dropna(subset=["fii_score"]).index[-1]
    cash_sessions = nse_archive.sessions(args.cache_dir, None, args.end)
    last_cash = max(cash_sessions) if cash_sessions else as_of.date()
    result = {
        "schema_version": "1.0",
        "source": "NSE participant-wise open interest archive (content/nsccl/fao_participant_oi_*.csv)",
        "as_of": as_of.strftime("%Y-%m-%d"),
        "latest_cash_session": last_cash.isoformat(),
        "stale": as_of.date() < last_cash,
        "institutional_score": int(round(latest["fii_score"])),
        "method": "Percentile of FII index-futures long share among the previous 252 sessions; derivatives positioning, not cash flows.",
        "details": {
            "fii_index_futures_long_share_pct": round(float(latest["fii_idx_long_share"]) * 100, 1),
            "fii_index_futures_net_contracts": int(latest["fii_idx_net"]),
            "fii_net_change_5_sessions": None
            if np.isnan(latest["fii_idx_net_chg5"])
            else int(latest["fii_idx_net_chg5"]),
            "dii_index_futures_long_share_pct": round(float(latest["dii_idx_long_share"]) * 100, 1),
        },
        "history_check": diagnostic(s["fii_score"], nifty),
    }
    (out_dir / "india_institutional.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
