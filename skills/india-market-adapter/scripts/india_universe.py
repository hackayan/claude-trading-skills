"""Point-in-time NSE universes and wide matrices built from the adjusted panel.

``liquidity_universe`` reproduces the role of a broad index (default: 500 names,
a Nifty 500 stand-in) without survivorship bias. At each month end it ranks every
company equity by its median daily traded value over the trailing window, using
only sessions up to that month end, and holds the selection through the next
calendar month. Stocks need trades on at least ``min_coverage`` of the window's
sessions. Membership therefore never uses information from the month it applies to.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SIZE = 500
DEFAULT_WINDOW = 126
DEFAULT_MIN_COVERAGE = 0.8

# NSE "Industry" (Nifty index constituent lists) -> uptrend-dashboard sector worksheet.
INDUSTRY_TO_WORKSHEET = {
    "Financial Services": "sec_financial",
    "Information Technology": "sec_technology",
    "Healthcare": "sec_healthcare",
    "Automobile and Auto Components": "sec_consumercyclical",
    "Consumer Durables": "sec_consumercyclical",
    "Consumer Services": "sec_consumercyclical",
    "Textiles": "sec_consumercyclical",
    "Fast Moving Consumer Goods": "sec_consumerdefensive",
    "Capital Goods": "sec_industrials",
    "Construction": "sec_industrials",
    "Services": "sec_industrials",
    "Diversified": "sec_industrials",
    "Chemicals": "sec_basicmaterials",
    "Metals & Mining": "sec_basicmaterials",
    "Construction Materials": "sec_basicmaterials",
    "Forest Materials": "sec_basicmaterials",
    "Oil Gas & Consumable Fuels": "sec_energy",
    "Power": "sec_utilities",
    "Utilities": "sec_utilities",
    "Telecommunication": "sec_communicationservices",
    "Media Entertainment & Publication": "sec_communicationservices",
    "Realty": "sec_realestate",
}


def wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    """Sessions x symbols matrix of one panel column (NaN where the stock did not trade)."""
    return panel.pivot(index="date", columns="symbol", values=column).sort_index()


def liquidity_universe(
    value: pd.DataFrame,
    size: int = DEFAULT_SIZE,
    window: int = DEFAULT_WINDOW,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> pd.DataFrame:
    """Boolean sessions x symbols membership, reconstituted monthly from prior data only."""
    sessions = value.index
    month = sessions.to_period("M")
    member = pd.DataFrame(False, index=sessions, columns=value.columns)
    median_value = value.rolling(window, min_periods=1).median()
    traded = value.notna().rolling(window, min_periods=1).sum()
    month_ends = pd.Series(sessions, index=sessions).groupby(month).max()
    for i in range(len(month_ends) - 1):
        rank_day = month_ends.iloc[i]
        position = sessions.get_loc(rank_day)
        if position + 1 < window:
            continue  # not enough history to rank on
        eligible = traded.loc[rank_day] >= np.ceil(min_coverage * window)
        scores = median_value.loc[rank_day].where(eligible).dropna()
        chosen = scores.sort_values(ascending=False).index[:size]
        apply_month = month_ends.index[i + 1]
        rows = month == apply_month
        member.loc[rows, chosen] = True
    return member


def first_full_month(member: pd.DataFrame, size: int = DEFAULT_SIZE) -> pd.Timestamp | None:
    counts = member.sum(axis=1)
    full = counts[counts >= size]
    return full.index[0] if not full.empty else None


# NSE industry labels come from Nifty Total Market (750 = Nifty 500 + Microcap 250; the
# Microcap 250 list adds nothing beyond it, checked 16 Dec 2026). Stocks outside it are
# "Unclassified" and count only in the "all" uptrend worksheet.
LIST_FILES = ("ind_niftytotalmarket_list.csv", "ind_nifty500list.csv")


def ensure_industry_lists(cache: Path, refresh: bool = False) -> list:
    """Cache NSE's current Nifty Total Market and Nifty 500 constituent lists."""
    import nse_archive
    import requests

    paths = []
    session = requests.Session()
    for name in LIST_FILES:
        path = Path(cache) / name
        if refresh or not path.exists():
            body = nse_archive._get(session, f"{nse_archive.HOST}/content/indices/{name}")
            if body is None:
                raise FileNotFoundError(f"NSE list {name} not found (HTTP 404)")
            head = body[:300].decode("utf-8", "replace")
            if "Symbol" not in head or "Industry" not in head:
                raise ValueError(f"NSE list {name} is not the expected CSV (header missing)")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        paths.append(path)
    return paths


def load_industry_map(paths: list) -> pd.Series:
    """Symbol -> NSE industry from one or more Nifty constituent CSV files."""
    frames = []
    for path in paths:
        frame = pd.read_csv(Path(path), dtype=str)
        frame.columns = [c.strip() for c in frame.columns]
        frames.append(frame[["Symbol", "Industry"]])
    if not frames:
        return pd.Series(dtype=str)
    merged = pd.concat(frames).dropna()
    merged["Symbol"] = merged["Symbol"].str.strip()
    merged["Industry"] = merged["Industry"].str.strip()
    merged = merged.drop_duplicates("Symbol", keep="first")
    return merged.set_index("Symbol")["Industry"]
