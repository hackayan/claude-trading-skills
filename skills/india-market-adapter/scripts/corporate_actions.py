"""Parse NSE corporate-action purposes into price adjustment factors.

Source rows come from the NSE PR archive's Bc file (``nse_archive.parse_pr``),
where each action carries an ex-date and a free-text purpose such as
``BONUS 1:1`` or ``FACE VALUE SPLIT (SUB-DIVISION) - FROM RS 10/- PER SHARE TO RE 1/- PER SHARE``.

Factor convention: multiply pre-ex-date prices by ``factor`` (volumes divide by it).

* Bonus a:b (a new shares for every b held): factor = b / (a + b).
* Split / sub-division from face value F to f: factor = f / F.
* Consolidation from F to f (f > F): factor = f / F.

Rights issues, demergers, capital reductions and other actions are not converted
(they need prices or ratios the purpose text does not state reliably); large price
breaks they cause are handled downstream by breaking the series instead.
"""

from __future__ import annotations

import re

import pandas as pd

_NUM = r"(\d+(?:\.\d+)?)"
# "BONUS 1:1", "BONUS- 1:2", "BONUS ISSUE 1:1". A bonus of debentures or preference
# shares ("SCH AGMT-BONUS NCRPS 4:1", "BONUS DEBT1:1") does not change the equity count.
BONUS = re.compile(r"\bBON(?:US)?(?:\s*ISSUE)?[\s:\-]*(\d+)\s*:\s*(\d+)")
NON_EQUITY_BONUS = re.compile(r"BON(?:US)?\s*-?\s*(?:NCRPS|CRPS|RPS|PREF|DEBT|DEB|NCD|BOND)")
# NSE abbreviates: "FVSPLT FRM RS 10 TO RE 1", "FV SPLT FRM RS 5 TO RE 1".
SPLIT_WORDS = re.compile(r"SPLIT|SPLT|SUB[\s-]*DIVISION|SUBDIVISION|SUB[\s-]*DIV\b")
CONSOL_WORDS = re.compile(r"CONSOLIDAT")
# Face values around "TO": "FRM RS 10 TO RE 1", "FRM RS 10/- TO RS 2/-", "FVSPLTFRM10TO1",
# "FRM761.25TO76.125". The first number before TO is the old value, the next the new one.
_CUR = r"(?:RS|RE|INR|RUPEES?)?\s*\.?\s*"
FACE_PAIR = re.compile(_NUM + r"\s*(?:/-)?\s*(?:PER\s*SH(?:ARE)?)?\s*TO\s*" + _CUR + _NUM)


def parse_purpose(purpose: str) -> list:
    """Return a list of (kind, factor) parsed from one purpose string."""
    text = (purpose or "").upper()
    out = []
    if NON_EQUITY_BONUS.search(text):
        return out
    for a, b in BONUS.findall(text):
        a, b = int(a), int(b)
        if a > 0 and b > 0:
            out.append(("bonus", b / (a + b)))
    split_hit = SPLIT_WORDS.search(text)
    consol_hit = CONSOL_WORDS.search(text)
    is_split, is_consol = bool(split_hit), bool(consol_hit)
    if is_split or is_consol:
        # Read face values only after the keyword, so a dividend amount earlier in a
        # combined purpose ("DIV RS 5 / FV SPLIT RS 10 TO RS 2") is not mistaken for one.
        start = min(h.start() for h in (split_hit, consol_hit) if h)
        pair = FACE_PAIR.search(text[start:])
        amounts = [float(pair.group(1)), float(pair.group(2))] if pair else []
        if len(amounts) == 2 and amounts[0] > 0 and amounts[1] > 0 and amounts[0] != amounts[1]:
            factor = amounts[1] / amounts[0]
            kind = "consolidation" if factor > 1 else "split"
            if (kind == "split" and is_split) or (kind == "consolidation" and is_consol):
                out.append((kind, factor))
    return out


AMENDMENT_WINDOW_DAYS = 45


def _latest_ex_dates(bc: pd.DataFrame) -> pd.DataFrame:
    """Keep one ex-date per action when NSE revised it between daily files.

    Rows with the same symbol and purpose whose ex-dates lie within
    ``AMENDMENT_WINDOW_DAYS`` of each other describe one action; the ex-date from the
    most recently published file wins. Genuinely separate actions (e.g. two 1:1
    bonuses years apart) fall in different clusters and are both kept.
    """
    if bc.empty:
        return bc
    keep = []
    for _, g in bc.sort_values("ex_date").groupby(["symbol", "purpose"], sort=False):
        cluster_id = (g["ex_date"].diff().dt.days.fillna(0) > AMENDMENT_WINDOW_DAYS).cumsum()
        for _, cluster in g.groupby(cluster_id):
            latest_file = cluster["file_date"].max()
            keep.append(cluster[cluster["file_date"] == latest_file])
    return pd.concat(keep, ignore_index=True)


def build_events(ca_rows: pd.DataFrame) -> tuple:
    """Unique (symbol, ex_date) adjustment events and the unparsed relevant purposes.

    A purpose listed under several series or on several days counts once. Two
    different actions on one ex-date (e.g. a split and a bonus) multiply.
    """
    bc = ca_rows[(ca_rows["kind"] == "bc") & ca_rows["ex_date"].notna()]
    bc = _latest_ex_dates(bc)
    bc = bc.drop_duplicates(["symbol", "ex_date", "purpose"])
    rows, unparsed = [], []
    for r in bc.itertuples(index=False):
        parsed = parse_purpose(r.purpose)
        if parsed:
            for kind, factor in parsed:
                rows.append(
                    {
                        "symbol": r.symbol,
                        "ex_date": r.ex_date,
                        "kind": kind,
                        "factor": factor,
                        "purpose": r.purpose,
                    }
                )
        elif re.search(r"BONUS|SPLIT|SPLT|SUB[\s-]*DIV|CONSOLIDAT", r.purpose or "") and not (
            NON_EQUITY_BONUS.search(r.purpose or "")
        ):
            unparsed.append({"symbol": r.symbol, "ex_date": r.ex_date, "purpose": r.purpose})
    events = pd.DataFrame(rows, columns=["symbol", "ex_date", "kind", "factor", "purpose"])
    if not events.empty:
        events = (
            events.drop_duplicates(["symbol", "ex_date", "kind", "factor"])
            .groupby(["symbol", "ex_date"], as_index=False)
            .agg(
                factor=("factor", "prod"),
                kind=("kind", "+".join),
                purpose=("purpose", " | ".join),
            )
        )
    return events, pd.DataFrame(unparsed, columns=["symbol", "ex_date", "purpose"])


def factor_for(events: pd.DataFrame, symbol: str, ex_date) -> float | None:
    hit = events[(events["symbol"] == symbol) & (events["ex_date"] == ex_date)]
    return float(hit["factor"].iloc[0]) if not hit.empty else None


def yahoo_events(cache_data: dict) -> pd.DataFrame:
    """Cached Yahoo split records as adjustment events (factor = 1 / ratio).

    ``cache_data`` maps NSE symbol -> {"splits": [[YYYY-MM-DD, ratio], ...]} as written by
    yahoo_splits.py. Yahoo records bonuses as splits (a 1:1 bonus is ratio 2.0).
    """
    rows = []
    for symbol, entry in cache_data.items():
        for day, ratio in entry.get("splits", []):
            if ratio and ratio > 0:
                rows.append(
                    {
                        "symbol": symbol,
                        "ex_date": pd.Timestamp(day),
                        "factor": 1.0 / ratio,
                        "ratio": ratio,
                    }
                )
    return pd.DataFrame(rows, columns=["symbol", "ex_date", "factor", "ratio"])
