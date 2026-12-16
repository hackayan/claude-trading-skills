#!/usr/bin/env python3
"""Read-only Dhan holdings snapshot (free Trading API plan; no orders, ever).

This module can call exactly one endpoint, ``GET https://api.dhan.co/v2/holdings``
(documented response fields: exchange, tradingSymbol, securityId, isin, totalQty,
dpQty, t1Qty, mtf_t1_qty, mtf_qty, availableQty, collateralQty, avgCostPrice,
lastTradedPrice). There is no code path for orders, positions changes, or any
other write endpoint.

Credentials: the access token is read only from the ``DHAN_ACCESS_TOKEN``
environment variable (generate it on web.dhan.co under Profile -> Trading & Data
APIs). It is never accepted on the command line, printed, logged or written to
disk. Never paste a token into a chat.

The snapshot holds private account data. It is written under ``state/india/``,
which git ignores.

Usage:
    python3 dhan_holdings.py                     # writes state/india/dhan_holdings_<date>.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import requests
except ImportError as exc:  # pragma: no cover
    print(
        f"ERROR: missing dependency ({exc.name}); "
        "install with: pip install -r skills/india-market-adapter/requirements.txt",
        file=sys.stderr,
    )
    sys.exit(2)

HOLDINGS_URL = "https://api.dhan.co/v2/holdings"
TOKEN_ENV = "DHAN_ACCESS_TOKEN"
TIMEOUT = 20
INT_FIELDS = ("totalQty", "dpQty", "t1Qty", "availableQty", "collateralQty")
FLOAT_FIELDS = ("avgCostPrice", "lastTradedPrice")


class DhanError(RuntimeError):
    """A sanitized error (never contains the token)."""


def _token() -> str:
    token = os.environ.get(TOKEN_ENV, "").strip()
    if not token:
        raise DhanError(
            f"{TOKEN_ENV} is not set. Generate a token on web.dhan.co (Profile -> Trading & "
            f"Data APIs) and set it in your local environment only."
        )
    return token


def fetch_holdings(session: requests.Session | None = None) -> list:
    """GET the holdings list. Raises DhanError with a sanitized message on failure."""
    session = session or requests.Session()
    try:
        response = session.get(
            HOLDINGS_URL,
            headers={"access-token": _token(), "Accept": "application/json"},
            timeout=TIMEOUT,
            allow_redirects=False,  # never forward the token header to another host
        )
    except requests.RequestException as exc:
        raise DhanError(f"network error contacting Dhan ({type(exc).__name__})") from None
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code != 200:
        detail = ""
        if isinstance(body, dict):
            detail = f" {body.get('errorCode', '')} {body.get('errorMessage', '')}".rstrip()
        raise DhanError(f"Dhan returned HTTP {response.status_code}{detail}")
    if not isinstance(body, list):
        raise DhanError("unexpected holdings response shape (expected a JSON list)")
    return body


def normalize(raw: list) -> list:
    """Keep documented fields, coerce types, reject rows that cannot be valued."""
    rows = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise DhanError(f"holding {i} is not an object")
        row = {
            "symbol": str(item.get("tradingSymbol", "")).strip(),
            "isin": str(item.get("isin", "")).strip(),
            "exchange": str(item.get("exchange", "")).strip(),
            "security_id": str(item.get("securityId", "")).strip(),
        }
        if not row["symbol"]:
            raise DhanError(f"holding {i} has no tradingSymbol")
        for field in INT_FIELDS:
            value = item.get(field, 0)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or int(value) != value
            ):
                raise DhanError(f"holding {row['symbol']}: invalid {field}")
            row[field] = int(value)
        for field in FLOAT_FIELDS:
            value = item.get(field)
            valid = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value > 0
            )
            row[field] = float(value) if valid else None
        rows.append(row)
    return rows


def snapshot(rows: list) -> dict:
    return {
        "schema_version": "1.0",
        "source": "dhan_v2_holdings",
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "holdings": rows,
        "notes": [
            "totalQty = T1 + delivered; quantities exclude intraday positions.",
            "lastTradedPrice is Dhan's value at retrieval time; reviews may re-mark at the NSE close.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Dhan holdings snapshot")
    parser.add_argument("--output-dir", type=Path, default=Path("state") / "india")
    args = parser.parse_args(argv)
    try:
        rows = normalize(fetch_holdings())
    except DhanError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if not rows:
        print("WARN: Dhan returned no holdings; writing an empty snapshot", file=sys.stderr)
    data = snapshot(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"dhan_holdings_{datetime.now():%Y-%m-%d}.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{len(rows)} holding(s) written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
