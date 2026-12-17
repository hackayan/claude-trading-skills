#!/usr/bin/env python3
"""Monte Carlo of an NSE index-option position held to expiry (practice only; no orders).

Prices are the settlement prices in NSE's end-of-day F&O bhavcopy (UDiFF) for one date,
downloaded once (paced, stops on 403/429) and cached under ``.cache/india/nse/fno``.
Implied volatility and delta come from Black-76 on the same-expiry future. The default
position is an iron condor: sell the call and put nearest the chosen delta (15 by
default) and buy wings a fixed number of points further out; ``--legs`` takes any
other combination.

The index level at expiry is simulated three ways:

* ``historical``: every overlapping h-session change of the index since 2018, up to
  the data date only (h = trading sessions from the data date to expiry).
* ``vol_scaled``: the same changes, each rescaled by today's 20-session realized
  volatility over the realized volatility when that change began (filtered historical
  simulation): past shapes at today's volatility.
* ``implied``: lognormal around the expiry future at the at-the-money implied
  volatility. This is the market's own pricing, so its expected P&L should be near
  minus the charges; it checks the pricing code (the volatility smile makes it inexact).

Charges (``references/india_fo_charges.json``): brokerage per leg at entry and again at
expiry, STT on sold premium and on the intrinsic value of long legs that finish in
the money, exchange, SEBI, IPFT, stamp and GST. Results are per lot set (``--lots``).
Sessions to expiry count weekdays minus NSE's fixed national holidays; festival
holidays move each year, so pass them with ``--holidays`` (or give ``--sessions``).
The volatility rescaling ratio is clipped to 0.5-2 because 20-session volatilities are
noisy. Not modelled: early exits and adjustments, margin, and slippage beyond
settlement prices.

Usage:
    python3 option_mc.py --symbol BANKNIFTY --expiry 2026-12-29 --short-delta 0.15 --width 500
    python3 option_mc.py --symbol NIFTY --expiry 2026-12-29 --legs S:26200CE,B:26400CE
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
from datetime import date, datetime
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
import monte_carlo  # noqa: E402
import nse_archive  # noqa: E402

RATES_PATH = Path(__file__).resolve().parents[1] / "references" / "india_fo_charges.json"
INDEX_NAMES = {
    "NIFTY": "Nifty 50",
    "BANKNIFTY": "Nifty Bank",
    "FINNIFTY": "Nifty Financial Services",
    "MIDCPNIFTY": "Nifty Midcap Select",
    "NIFTYNXT50": "Nifty Next 50",
}
DEFAULT_WIDTH = {"NIFTY": 200.0, "BANKNIFTY": 500.0}
FNO_COLUMNS = {
    "TradDt": "date",
    "TckrSymb": "symbol",
    "FinInstrmTp": "instrument",
    "XpryDt": "expiry",
    "StrkPric": "strike",
    "OptnTp": "option_type",
    "ClsPric": "close",
    "SttlmPric": "settle",
    "UndrlygPric": "underlying",
    "OpnIntrst": "oi",
    "TtlTradgVol": "volume",
    "NewBrdLotQty": "lot",
}
VOL_WINDOW = 20
VOL_RATIO_CLIP = (0.5, 2.0)  # bound on today's vol / vol at a window's start (noisy 20-day vols)
EV_BLOCK_FACTOR = 3  # bootstrap block = 3 x h: window overlap plus volatility clustering
# NSE closes on these dates every year (national holidays); others (festivals) move, so
# pass them with --holidays or give --sessions directly.
FIXED_HOLIDAYS = ("01-26", "05-01", "08-15", "10-02", "12-25")


# ---------------------------------------------------------------- Black-76


def ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def b76_price(F: float, K: float, T: float, sigma: float, cp: str, r: float) -> float:
    df = math.exp(-r * T)
    if sigma <= 0 or T <= 0:
        return df * max(0.0, F - K if cp == "CE" else K - F)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if cp == "CE":
        return df * (F * ncdf(d1) - K * ncdf(d2))
    return df * (K * ncdf(-d2) - F * ncdf(-d1))


def implied_vol(price: float, F: float, K: float, T: float, cp: str, r: float) -> float:
    """Bisection on Black-76; NaN when the price is at or below intrinsic value."""
    if T <= 0 or price <= b76_price(F, K, T, 0.0, cp, r) + 1e-9:
        return float("nan")
    lo, hi = 1e-4, 5.0
    if b76_price(F, K, T, hi, cp, r) < price:
        return float("nan")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if b76_price(F, K, T, mid, cp, r) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def b76_delta(F: float, K: float, T: float, sigma: float, cp: str, r: float) -> float:
    if not sigma or sigma != sigma or T <= 0:
        return float("nan")
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
    df = math.exp(-r * T)
    return df * ncdf(d1) if cp == "CE" else -df * ncdf(-d1)


# ---------------------------------------------------------------- F&O bhavcopy


def fno_url(day: date) -> str:
    folder = "f" + "o"  # NSE's archive folder for F&O files (split to keep codespell quiet)
    return f"{nse_archive.HOST}/content/{folder}/BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"


def fno_path(cache: Path, day: date) -> Path:
    return cache / "fno" / f"{day:%Y}" / f"{day:%Y%m%d}.csv.zip"


def parse_fno(payload: bytes) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(payload), compression="zip")
    missing = sorted(set(FNO_COLUMNS) - set(raw.columns))
    if missing:
        raise nse_archive.ArchiveError(f"F&O bhavcopy lacks columns {missing}")
    df = raw[list(FNO_COLUMNS)].rename(columns=FNO_COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    df["expiry"] = pd.to_datetime(df["expiry"])
    for c in ("strike", "close", "settle", "underlying", "oi", "volume", "lot"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df["option_type"] = df["option_type"].fillna("").astype(str).str.strip()
    return df


def load_fno(cache: Path, day: date, download: bool = True) -> pd.DataFrame:
    path = fno_path(cache, day)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} not cached (run without --no-download)")
        with requests.Session() as session:
            body = nse_archive._get(session, fno_url(day))  # paced; AccessRefused on 403/429
        if body is None:
            raise nse_archive.ArchiveError(
                f"no F&O bhavcopy for {day} (holiday, or not yet published)"
            )
        parse_fno(body)  # validate before caching
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)
    return parse_fno(path.read_bytes())


# ---------------------------------------------------------------- chain and legs


def chain(fno: pd.DataFrame, symbol: str, expiry: pd.Timestamp, rate: float) -> dict:
    opt = fno[(fno["symbol"] == symbol) & (fno["instrument"] == "IDO") & (fno["expiry"] == expiry)]
    if opt.empty:
        have = sorted(
            fno.loc[(fno["symbol"] == symbol) & (fno["instrument"] == "IDO"), "expiry"]
            .dt.strftime("%Y-%m-%d")
            .unique()
        )
        raise ValueError(f"no {symbol} options expiring {expiry:%Y-%m-%d}; available: {have}")
    opt = opt.copy()
    opt["price"] = opt["settle"].where(opt["settle"] > 0, opt["close"])
    trade_day = opt["date"].iloc[0]
    T = ((expiry - trade_day).days) / 365.0  # both at the 15:30 close
    if T <= 0:
        raise ValueError(
            f"price date {trade_day:%Y-%m-%d} is on or after expiry {expiry:%Y-%m-%d}: no time value left"
        )
    fut = fno[(fno["symbol"] == symbol) & (fno["instrument"] == "IDF") & (fno["expiry"] == expiry)]
    if not fut.empty and fut["settle"].iloc[0] > 0:
        F, forward_from = float(fut["settle"].iloc[0]), "future"
    else:  # put-call parity at the strike where call and put prices are closest
        wide = opt.pivot_table(index="strike", columns="option_type", values="price").dropna()
        k = (wide["CE"] - wide["PE"]).abs().idxmin()
        F = float(k + math.exp(rate * T) * (wide.at[k, "CE"] - wide.at[k, "PE"]))
        forward_from = "put-call parity"
    opt["iv"] = [
        implied_vol(p, F, k, T, cp, rate)
        for p, k, cp in zip(opt["price"], opt["strike"], opt["option_type"])
    ]
    opt["delta"] = [
        b76_delta(F, k, T, s, cp, rate)
        for k, s, cp in zip(opt["strike"], opt["iv"], opt["option_type"])
    ]
    atm = opt.iloc[(opt["strike"] - F).abs().argsort()[:2]]
    if not np.isfinite(atm["iv"]).any():
        raise ValueError(
            "no valid implied volatility at the money (prices at or below intrinsic value)"
        )
    return {
        "symbol": symbol,
        "date": trade_day,
        "expiry": expiry,
        "forward": F,
        "forward_from": forward_from,
        "spot": float(opt["underlying"].iloc[0]),
        "lot": int(opt["lot"].iloc[0]),
        "T": T,
        "atm_iv": float(atm["iv"].dropna().mean()),
        "options": opt.sort_values(["option_type", "strike"]).reset_index(drop=True),
    }


def _leg(row, side: int) -> dict:
    return {
        "side": side,
        "type": row["option_type"],
        "strike": float(row["strike"]),
        "premium": float(row["price"]),
        "iv": None if row["iv"] != row["iv"] else round(float(row["iv"]), 4),
        "delta": None if row["delta"] != row["delta"] else round(float(row["delta"]), 3),
        "oi": int(row["oi"]) if row["oi"] == row["oi"] else 0,
        "volume": int(row["volume"]) if row["volume"] == row["volume"] else 0,
    }


def _find(opts: pd.DataFrame, cp: str, strike: float):
    hit = opts[(opts["option_type"] == cp) & (np.isclose(opts["strike"], strike))]
    if hit.empty:
        raise ValueError(f"strike {strike:g} {cp} is not listed for this expiry")
    return hit.iloc[0]


def iron_condor(ch: dict, short_delta: float, width: float) -> list:
    """Short call/put nearest +/-short_delta (out of the money), long wings +/-width."""
    o, F = ch["options"], ch["forward"]
    calls = o[(o["option_type"] == "CE") & (o["strike"] > F) & o["delta"].notna()]
    puts = o[(o["option_type"] == "PE") & (o["strike"] < F) & o["delta"].notna()]
    if calls.empty or puts.empty:
        raise ValueError("no out-of-the-money strikes with a valid implied volatility")
    sc = calls.loc[(calls["delta"] - short_delta).abs().idxmin()]
    sp = puts.loc[(puts["delta"] + short_delta).abs().idxmin()]
    lc = _find(o, "CE", sc["strike"] + width)
    lp = _find(o, "PE", sp["strike"] - width)
    return [_leg(lp, +1), _leg(sp, -1), _leg(sc, -1), _leg(lc, +1)]


def parse_legs(text: str, ch: dict) -> list:
    legs = []
    for part in text.split(","):
        m = re.fullmatch(r"\s*([SB]):(\d+(?:\.\d+)?)(CE|PE)\s*", part.upper())
        if not m:
            raise ValueError(f"bad leg {part!r}; use S:61300PE or B:66200CE")
        side = -1 if m.group(1) == "S" else 1
        legs.append(_leg(_find(ch["options"], m.group(3), float(m.group(2))), side))
    return legs


# ---------------------------------------------------------------- payoff and charges


def intrinsic(leg: dict, s: np.ndarray) -> np.ndarray:
    if leg["type"] == "CE":
        return np.maximum(s - leg["strike"], 0.0)
    return np.maximum(leg["strike"] - s, 0.0)


def payoff_points(legs: list, s: np.ndarray) -> np.ndarray:
    """P&L per unit of the underlying at expiry, before charges."""
    s = np.asarray(s, dtype=float)
    return sum(leg["side"] * (intrinsic(leg, s) - leg["premium"]) for leg in legs)


def profile(legs: list) -> dict:
    """Exact expiry profile: the payoff is linear between strikes, so kinks suffice."""
    pts = np.array([0.0, *sorted({leg["strike"] for leg in legs})])
    pay = payoff_points(legs, pts)
    up_slope = sum(leg["side"] for leg in legs if leg["type"] == "CE")  # slope above the top strike
    breakevens = []
    for a, b, va, vb in zip(pts[:-1], pts[1:], pay[:-1], pay[1:]):
        if va == 0 and a > 0:
            breakevens.append(float(a))
        elif va * vb < 0:
            breakevens.append(float(a - va * (b - a) / (vb - va)))
    if pay[-1] == 0:
        breakevens.append(float(pts[-1]))
    elif up_slope != 0 and np.sign(up_slope) != np.sign(pay[-1]):
        breakevens.append(float(pts[-1] - pay[-1] / up_slope))
    return {
        "net_credit_points": round(-sum(leg["side"] * leg["premium"] for leg in legs), 2),
        "max_profit_points": None if up_slope > 0 else round(float(pay.max()), 2),
        "max_loss_points": None if up_slope < 0 else round(float(pay.min()), 2),
        "breakevens": [round(b, 2) for b in breakevens],
    }


def load_rates(path: Path = RATES_PATH) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "options" not in data or "gst_pct" not in data:
        raise ValueError(f"{path} lacks options rates")
    return data


def charges(legs: list, units: int, s_t: np.ndarray, rates: dict) -> dict:
    """Entry charges (scalar) and expiry charges (per simulated index level), in rupees."""
    o, gst = rates["options"], rates["gst_pct"] / 100
    entry = {"brokerage": 0.0, "stt": 0.0, "exchange": 0.0, "sebi": 0.0, "ipft": 0.0, "stamp": 0.0}
    for leg in legs:
        turnover = leg["premium"] * units
        entry["brokerage"] += o["brokerage_per_order_rupees"]
        entry["exchange"] += turnover * o["exchange_txn_premium_pct"] / 100
        entry["sebi"] += turnover * o["sebi_fee_pct"] / 100
        entry["ipft"] += turnover * o["ipft_pct"] / 100
        if leg["side"] < 0:
            entry["stt"] += turnover * o["stt_sell_premium_pct"] / 100
        else:
            entry["stamp"] += turnover * o["stamp_buy_pct"] / 100
    entry["gst"] = gst * (entry["brokerage"] + entry["exchange"] + entry["sebi"] + entry["ipft"])
    entry_total = sum(entry.values())
    s_t = np.asarray(s_t, dtype=float)
    expiry_brokerage = len(legs) * o["brokerage_at_expiry_per_leg_rupees"] * (1 + gst)
    exercise_stt = sum(
        intrinsic(leg, s_t) * units * o["stt_exercise_intrinsic_pct"] / 100
        for leg in legs
        if leg["side"] > 0
    )
    return {
        "entry": {k: round(v, 2) for k, v in entry.items()},
        "entry_total": round(entry_total, 2),
        "expiry_brokerage": round(expiry_brokerage, 2),
        "expiry_total": expiry_brokerage + exercise_stt,
    }


# ---------------------------------------------------------------- index scenarios


def sessions_to_expiry(trade_day: pd.Timestamp, expiry: pd.Timestamp, extra_holidays=()) -> int:
    """Trading sessions after the data date up to and including expiry: weekdays minus
    NSE's fixed national holidays and any ``extra_holidays`` (YYYY-MM-DD)."""
    start = (trade_day + pd.Timedelta(days=1)).date()
    end = (expiry + pd.Timedelta(days=1)).date()
    years = range(start.year, end.year + 1)
    hol = [f"{y}-{md}" for y in years for md in FIXED_HOLIDAYS] + list(extra_holidays)
    return int(np.busday_count(start, end, holidays=np.array(hol, dtype="datetime64[D]")))


def vol_ratio(current_vol: float, vol_at_start: np.ndarray) -> np.ndarray:
    return np.clip(current_vol / vol_at_start, *VOL_RATIO_CLIP)


def index_windows(closes: pd.Series, h: int) -> pd.DataFrame:
    """Overlapping h-session log changes and the realized vol at each window's start."""
    c = closes.sort_index().astype(float)
    lr = np.log(c).diff()
    vol = lr.rolling(VOL_WINDOW).std()
    change = np.log(c.shift(-h) / c)
    out = pd.DataFrame({"change": change, "vol_at_start": vol}).dropna()
    out = out[out["vol_at_start"] > 0]
    if len(out) < 50:
        raise ValueError(f"only {len(out)} {h}-session windows in the index history")
    return out


def scenario_levels(
    method: str, ch: dict, windows: pd.DataFrame, current_vol: float, sims: int, rng
) -> tuple[np.ndarray, np.ndarray | None]:
    """Index levels at expiry, and for the historical methods the window each came from."""
    if method == "implied":
        sig, T = ch["atm_iv"], ch["T"]
        z = rng.standard_normal(sims)
        return ch["forward"] * np.exp(-0.5 * sig * sig * T + sig * math.sqrt(T) * z), None
    change = windows["change"].to_numpy()
    if method == "vol_scaled":
        change = change * vol_ratio(current_vol, windows["vol_at_start"].to_numpy())
    pick = rng.integers(len(change), size=sims)
    return ch["spot"] * np.exp(change[pick]), pick


def summarize_pnl(
    gross_points: np.ndarray, net_rupees: np.ndarray, prof: dict, tol: float = 1e-6
) -> dict:
    worst = np.sort(net_rupees)[: max(1, int(0.05 * len(net_rupees)))]
    out = {
        "p_profit": round(float((net_rupees > 0).mean()), 3),
        "expected_pnl_rupees": round(float(net_rupees.mean()), 0),
        "median_pnl_rupees": round(float(np.median(net_rupees)), 0),
        "p5_pnl_rupees": round(float(np.percentile(net_rupees, 5)), 0),
        "cvar5_rupees": round(float(worst.mean()), 0),
    }
    if prof["max_profit_points"] is not None:
        out["p_max_profit"] = round(
            float((gross_points >= prof["max_profit_points"] - tol).mean()), 3
        )
    if prof["max_loss_points"] is not None:
        out["p_max_loss"] = round(float((gross_points <= prof["max_loss_points"] + tol).mean()), 3)
    return out


def ev_range(net_by_window: np.ndarray, h: int, reps: int, seed: int) -> list:
    """90% range of the historical mean P&L: stationary bootstrap over the window series
    with mean block EV_BLOCK_FACTOR x h (overlapping windows share most of their days, and
    volatility clusters beyond one window)."""
    rng = np.random.default_rng(seed)
    n = len(net_by_window)
    means = np.empty(reps)
    done = 0
    while done < reps:
        b = min(200, reps - done)
        idx = monte_carlo.stationary_bootstrap(n, n, b, max(EV_BLOCK_FACTOR * h, 1), rng)
        means[done : done + b] = net_by_window[idx].mean(axis=1)
        done += b
    return [round(float(np.percentile(means, 5)), 0), round(float(np.percentile(means, 95)), 0)]


def simulate(
    ch: dict,
    legs: list,
    closes: pd.Series,
    lots: int,
    sims: int,
    seed: int,
    rates: dict,
    h: int | None = None,
) -> dict:
    units = ch["lot"] * lots
    prof = profile(legs)
    if h is None:
        h = sessions_to_expiry(ch["date"], ch["expiry"])
    if h < 1:
        raise ValueError("no trading session left before expiry")
    history = closes[closes.index <= ch["date"]]
    windows = index_windows(history, h)
    lr = np.log(history.sort_index()).diff().dropna()
    current_vol = float(lr.iloc[-VOL_WINDOW:].std())
    base = charges(legs, units, np.array([ch["spot"]]), rates)
    out = {
        "sessions_to_expiry": h,
        "history_windows": int(len(windows)),
        "history_from": history.index.min().strftime("%Y-%m-%d"),
        "current_20d_vol_annual_pct": round(current_vol * math.sqrt(252) * 100, 1),
        "vol_scaled_share_clipped": round(
            float(
                (
                    (current_vol / windows["vol_at_start"] < VOL_RATIO_CLIP[0])
                    | (current_vol / windows["vol_at_start"] > VOL_RATIO_CLIP[1])
                ).mean()
            ),
            3,
        ),
        "atm_iv_pct": round(ch["atm_iv"] * 100, 1),
        "models": {},
    }
    rng = np.random.default_rng(seed)
    for method in ("historical", "vol_scaled", "implied"):
        s_t, pick = scenario_levels(method, ch, windows, current_vol, sims, rng)
        gross = payoff_points(legs, s_t)
        fees = charges(legs, units, s_t, rates)
        net = gross * units - fees["entry_total"] - fees["expiry_total"]
        res = summarize_pnl(gross, net, prof)
        if pick is not None:  # range of the mean that respects overlapping windows
            change = windows["change"].to_numpy()
            if method == "vol_scaled":
                change = change * vol_ratio(current_vol, windows["vol_at_start"].to_numpy())
            s_all = ch["spot"] * np.exp(change)
            all_fees = charges(legs, units, s_all, rates)
            net_all = (
                payoff_points(legs, s_all) * units
                - all_fees["entry_total"]
                - all_fees["expiry_total"]
            )
            res["expected_pnl_90pct_range"] = ev_range(net_all, h, 1000, seed)
        out["models"][method] = res
    out["profile"] = prof
    out["charges_at_entry"] = base["entry"]
    out["charges_entry_total"] = base["entry_total"]
    out["charges_expiry_brokerage"] = base["expiry_brokerage"]
    out["units"] = units
    rupee = {
        k: (None if v is None else round(v * units, 0))
        for k, v in prof.items()
        if k.endswith("_points")
    }
    out["profile_rupees_before_charges"] = rupee
    return out


# ---------------------------------------------------------------- report


def _fmt_p(x) -> str:
    return "-" if x is None else f"{x:.0%}"


def render(ch: dict, legs: list, res: dict, lots: int) -> str:
    p = res["profile"]
    lines = [
        f"# Option Monte Carlo - {ch['symbol']} expiring {ch['expiry']:%Y-%m-%d} "
        f"(prices of {ch['date']:%Y-%m-%d})",
        "",
        "Practice analysis only; no orders. NSE settlement prices; held to expiry.",
        "",
        f"- Spot {ch['spot']:.2f}; forward {ch['forward']:.2f} ({ch['forward_from']}); lot {ch['lot']} x {lots}; "
        f"{res['sessions_to_expiry']} sessions to expiry; ATM implied vol {res['atm_iv_pct']}%, "
        f"20-session realized vol {res['current_20d_vol_annual_pct']}%.",
        "",
        "| Leg | Strike | Price | IV | Delta | OI | Volume |",
        "|---|---|---|---|---|---|---|",
    ]
    for leg in legs:
        lines.append(
            f"| {'BUY' if leg['side'] > 0 else 'SELL'} {leg['type']} | {leg['strike']:g} | {leg['premium']:.2f} | "
            f"{leg['iv']} | {leg['delta']} | {leg['oi']:,} | {leg['volume']:,} |"
        )
    thin = [f"{leg['strike']:g}{leg['type']}" for leg in legs if leg["volume"] == 0]
    if thin:
        lines.append(
            f"\nNo trades on {', '.join(thin)} that day: its settlement price is a model value."
        )
    r = res["profile_rupees_before_charges"]
    lines += [
        "",
        f"- Net credit {p['net_credit_points']} points; before charges: max profit Rs {r['max_profit_points']}, "
        f"max loss Rs {r['max_loss_points']} (None = unlimited); breakevens {p['breakevens']}.",
        f"- Charges at entry Rs {res['charges_entry_total']:,.0f} {res['charges_at_entry']}; "
        f"brokerage at expiry Rs {res['charges_expiry_brokerage']:,.0f}, plus STT on long legs that finish in the money.",
        "",
        "| Model | P(profit) | P(max profit) | P(max loss) | Expected P&L (Rs) | 90% range of expectation | Median | 5% worst | Mean of worst 5% |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in res["models"].items():
        lines.append(
            f"| {name} | {m['p_profit']:.0%} | {_fmt_p(m.get('p_max_profit'))} | {_fmt_p(m.get('p_max_loss'))} | "
            f"{m['expected_pnl_rupees']:,.0f} | {m.get('expected_pnl_90pct_range', '-')} | {m['median_pnl_rupees']:,.0f} | "
            f"{m['p5_pnl_rupees']:,.0f} | {m['cvar5_rupees']:,.0f} |"
        )
    lines += [
        "",
        f"Historical models use {res['history_windows']} overlapping {res['sessions_to_expiry']}-session index changes "
        f"since {res['history_from']}; the 90% range of the expectation uses blocks of {EV_BLOCK_FACTOR}x that length "
        "for their overlap and volatility clustering. The volatility-scaled model clips the scaling ratio to "
        f"{VOL_RATIO_CLIP[0]}-{VOL_RATIO_CLIP[1]} ({res['vol_scaled_share_clipped']:.0%} of windows clipped). "
        "The implied model is the market's own pricing: an expectation near minus the charges there means the "
        "pricing is consistent.",
        "",
        "Sessions to expiry exclude weekends and NSE's fixed national holidays; add festival holidays with --holidays.",
        "Not modelled: early exit or adjustment, margin, slippage beyond settlement prices.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Monte Carlo of an NSE index-option position")
    ap.add_argument("--symbol", default="BANKNIFTY")
    ap.add_argument("--expiry", help="YYYY-MM-DD; default: the nearest listed expiry")
    ap.add_argument(
        "--date", help="price date YYYY-MM-DD; default: latest NSE session in the cache"
    )
    ap.add_argument("--short-delta", type=float, default=0.15)
    ap.add_argument("--width", type=float, help="wing width in points (NIFTY 200, BANKNIFTY 500)")
    ap.add_argument("--legs", help="custom legs, e.g. S:61300PE,B:60800PE,S:65700CE,B:66200CE")
    ap.add_argument("--lots", type=int, default=1)
    ap.add_argument("--sims", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rate", type=float, default=6.5, help="annual risk-free rate, percent")
    ap.add_argument(
        "--holidays",
        default="",
        help="extra NSE holidays before expiry, comma-separated YYYY-MM-DD (fixed national ones are built in)",
    )
    ap.add_argument("--sessions", type=int, help="trading sessions to expiry (overrides the count)")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=nse_archive.DEFAULT_CACHE)
    ap.add_argument("--report-dir", type=Path, default=Path("reports") / "india")
    args = ap.parse_args(argv)
    symbol = args.symbol.upper()
    if symbol not in INDEX_NAMES:
        print(f"ERROR: --symbol must be one of {sorted(INDEX_NAMES)}", file=sys.stderr)
        return 1
    if args.lots < 1 or args.sims < 1000 or not 0 < args.short_delta < 0.5:
        print(
            "ERROR: need --lots >= 1, --sims >= 1000 and 0 < --short-delta < 0.5", file=sys.stderr
        )
        return 1
    sessions = nse_archive.sessions(args.cache_dir)
    if not sessions:
        print("ERROR: empty NSE cache; run nse_archive.py first", file=sys.stderr)
        return 1
    day = date.fromisoformat(args.date) if args.date else sessions[-1]
    try:
        fno = load_fno(args.cache_dir, day, download=not args.no_download)
    except nse_archive.AccessRefused as exc:
        print(f"ERROR: NSE refused the download ({exc}); wait before retrying", file=sys.stderr)
        return 1
    except (nse_archive.ArchiveError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    listed = sorted(
        fno.loc[(fno["symbol"] == symbol) & (fno["instrument"] == "IDO"), "expiry"].unique()
    )
    if not listed:
        print(f"ERROR: no {symbol} options in the {day} bhavcopy", file=sys.stderr)
        return 1
    expiry = pd.Timestamp(args.expiry) if args.expiry else pd.Timestamp(listed[0])
    rate = args.rate / 100
    try:
        ch = chain(fno, symbol, expiry, rate)
        if args.legs:
            legs = parse_legs(args.legs, ch)
        else:
            width = args.width or DEFAULT_WIDTH.get(symbol)
            if not width:
                print(f"ERROR: give --width for {symbol}", file=sys.stderr)
                return 1
            legs = iron_condor(ch, args.short_delta, width)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    days = [d for d in sessions if d <= day]
    idx = nse_archive.load_index(args.cache_dir, days, names=[INDEX_NAMES[symbol]])
    if idx.empty:
        print(f"ERROR: no {INDEX_NAMES[symbol]} closes in the index cache", file=sys.stderr)
        return 1
    closes = idx.set_index(pd.to_datetime(idx["date"]))["close"].astype(float).sort_index()
    closes = closes[~closes.index.duplicated()]
    try:
        extra = [d.strip() for d in args.holidays.split(",") if d.strip()]
        for d in extra:
            date.fromisoformat(d)
        h = args.sessions or sessions_to_expiry(ch["date"], expiry, extra)
        res = simulate(ch, legs, closes, args.lots, args.sims, args.seed, load_rates(), h)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    out = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "symbol": symbol,
        "price_date": f"{ch['date']:%Y-%m-%d}",
        "expiry": f"{expiry:%Y-%m-%d}",
        "spot": ch["spot"],
        "forward": ch["forward"],
        "lot": ch["lot"],
        "lots": args.lots,
        "legs": legs,
        "settings": {"sims": args.sims, "seed": args.seed, "rate_pct": args.rate},
        **res,
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    stem = args.report_dir / f"option_mc_{symbol}_{expiry:%Y%m%d}"
    stem.with_suffix(".json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    stem.with_suffix(".md").write_text(render(ch, legs, res, args.lots), encoding="utf-8")
    print(f"Option Monte Carlo -> {stem.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
