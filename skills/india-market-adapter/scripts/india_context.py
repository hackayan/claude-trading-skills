#!/usr/bin/env python3
"""One-page NSE market summary: analyzer zones next to India's own percentiles.

The breadth and uptrend analyzers score against levels set on US data (see
references/india_calibration.md). This report keeps their scores and zones unchanged
and adds, for each reading, its percentile in India's own history: the share of past
sessions with a lower value, over the full history and over the last three years
(756 sessions). It also shows the NIFTY trend and India VIX inputs and the
exposure-coach result.

Usage:
    python3 india_context.py --report-dir reports/india
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime
from pathlib import Path

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    print(
        f"ERROR: missing dependency ({exc.name}); "
        "install with: pip install -r skills/india-market-adapter/requirements.txt",
        file=sys.stderr,
    )
    sys.exit(2)

RECENT = 756
SECTOR_NAMES = {
    "basicmaterials": "Basic Materials",
    "communicationservices": "Communication Services",
    "consumercyclical": "Consumer Cyclical",
    "consumerdefensive": "Consumer Defensive",
    "energy": "Energy",
    "financial": "Financial",
    "healthcare": "Healthcare",
    "industrials": "Industrials",
    "realestate": "Real Estate",
    "technology": "Technology",
    "utilities": "Utilities",
}


def percentile(series: pd.Series, value: float) -> float:
    """Share (%) of observations strictly below ``value``."""
    clean = series.dropna()
    return round(float((clean < value).mean() * 100), 1) if len(clean) else float("nan")


def reading(series: pd.Series) -> dict:
    series = series.dropna()
    latest = float(series.iloc[-1])
    history = series.iloc[:-1]
    return {
        "latest": round(latest, 4),
        "pct_full_history": percentile(history, latest),
        "pct_last_3y": percentile(history.iloc[-RECENT:], latest),
        "history_start": str(series.index[0])[:10],
        "sessions": int(len(series)),
    }


def _latest(pattern: str):
    files = sorted(glob.glob(pattern), key=os.path.getmtime)
    return files[-1] if files else None


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def build(report_dir: Path) -> dict:
    breadth = pd.read_csv(report_dir / "market_breadth_data.csv", parse_dates=["Date"]).set_index(
        "Date"
    )
    ts = pd.read_csv(report_dir / "uptrend_ratio_timeseries.csv", parse_dates=["date"])
    allrows = ts[ts["worksheet"] == "all"].set_index("date")
    sectors = {}
    for sheet, g in ts[ts["worksheet"] != "all"].groupby("worksheet"):
        g = g.set_index("date")
        sectors[sheet.replace("sec_", "")] = {
            **reading(g["ratio"]),
            "total": int(g["total"].iloc[-1]),
        }
    out = {
        "as_of": str(breadth.index[-1])[:10],
        "breadth": {
            "share_above_200dma": reading(breadth["Breadth_Index_Raw"]),
            "ema8": reading(breadth["Breadth_Index_8MA"]),
            "ema200": reading(breadth["Breadth_Index_200MA"]),
            "ema200_trend": int(breadth["Breadth_200MA_Trend"].iloc[-1]),
            "bearish_signal": bool(breadth["Bearish_Signal"].iloc[-1]),
        },
        "uptrend": {
            "ratio": reading(allrows["ratio"]),
            "ma_10": reading(allrows["ma_10"]),
            "trend": str(allrows["trend"].iloc[-1]),
            "count_total": f"{int(allrows['count'].iloc[-1])}/{int(allrows['total'].iloc[-1])}",
            "sectors": sectors,
        },
    }
    for key, pattern, path in (
        ("breadth_analyzer", "market_breadth_2*.json", ("composite",)),
        ("uptrend_analyzer", "uptrend_analysis_*.json", ("composite",)),
    ):
        data = _load(_latest(str(report_dir / pattern)))
        comp = data.get(path[0], {}) if data else {}
        out[key] = {
            "score": comp.get("composite_score"),
            "zone": comp.get("zone"),
            "exposure_guidance": comp.get("exposure_guidance"),
        }
    out["regime_input"] = (
        _load(report_dir / "india_regime.json")
        if (report_dir / "india_regime.json").exists()
        else None
    )
    out["vix_input"] = (
        _load(report_dir / "india_vix_risk.json")
        if (report_dir / "india_vix_risk.json").exists()
        else None
    )
    out["institutional_input"] = (
        _load(report_dir / "india_institutional.json")
        if (report_dir / "india_institutional.json").exists()
        else None
    )
    exposure = _load(_latest(str(report_dir / "exposure_posture_*.json")))
    if exposure:
        out["exposure"] = {
            k: exposure.get(k)
            for k in (
                "exposure_ceiling_pct",
                "recommendation",
                "bias",
                "confidence",
                "composite_score",
                "inputs_missing",
                "component_scores",
            )
        }
    return out


def _line(name: str, r: dict, fmt: str = "{:.1%}") -> str:
    return (
        f"| {name} | {fmt.format(r['latest'])} | {r['pct_full_history']} | {r['pct_last_3y']} | "
        f"{r['history_start']} |"
    )


def render(s: dict) -> str:
    b, u = s["breadth"], s["uptrend"]
    lines = [
        f"# NSE market summary - {s['as_of']}",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M}. Review aid only; no orders.",
        "",
        "## Analyzer scores (US-calibrated thresholds, unchanged)",
        "",
        "| Analyzer | Score | Zone | Exposure guidance |",
        "|---|---|---|---|",
    ]
    for key, label in (("breadth_analyzer", "Market breadth"), ("uptrend_analyzer", "Uptrend")):
        a = s.get(key, {})
        lines.append(
            f"| {label} | {a.get('score')} | {a.get('zone')} | {a.get('exposure_guidance')} |"
        )
    lines += [
        "",
        "## Readings and India percentiles",
        "",
        "Percentile = share of earlier NSE sessions with a lower value.",
        "",
        "| Reading | Latest | Pct, full history | Pct, last 3 years | History from |",
        "|---|---|---|---|---|",
        _line("Share of top-500 above 200-day SMA", b["share_above_200dma"]),
        _line("Breadth 8-session EMA", b["ema8"]),
        _line("Breadth 200-session EMA", b["ema200"]),
        _line(f"Uptrend ratio ({u['count_total']})", u["ratio"]),
        _line("Uptrend ratio 10-session MA", u["ma_10"]),
        "",
        f"Breadth 200-EMA trend: {'rising' if b['ema200_trend'] == 1 else 'falling' if b['ema200_trend'] == -1 else 'flat'}; "
        f"bearish signal: {'yes' if b['bearish_signal'] else 'no'}; uptrend ratio trend: {u['trend']}.",
        "",
        "### Sector uptrend ratios",
        "",
        "| Sector | Ratio | Stocks | Pct, full history | Pct, last 3 years |",
        "|---|---|---|---|---|",
    ]
    for name, r in sorted(s["uptrend"]["sectors"].items(), key=lambda kv: -kv[1]["latest"]):
        lines.append(
            f"| {SECTOR_NAMES.get(name, name)} | {r['latest']:.1%} | {r['total']} | {r['pct_full_history']} | {r['pct_last_3y']} |"
        )
    reg, vix = s.get("regime_input"), s.get("vix_input")
    lines += ["", "## Exposure inputs and result", ""]
    if reg:
        d = reg["details"]
        lines.append(
            f"- NIFTY trend: **{reg['regime']}** (score {reg['regime_score']}); NIFTY 50 {d['close']} is "
            f"{d['pct_vs_sma50']:+.2f}% vs SMA50 {d['sma50']} (band {d['lower_band']}-{d['upper_band']})."
        )
    if vix:
        d = vix["details"]
        lines.append(
            f"- India VIX: {d['latest']}, at percentile {d['percentile_vs_prior_252']} of the prior 252 "
            f"sessions (median {d['prior_252_median']}, 80th pct {d['prior_252_p80']}); stress score "
            f"{vix['top_risk_score']}."
        )
    inst = s.get("institutional_input")
    if inst:
        d = inst["details"]
        chg = d.get("fii_net_change_5_sessions")
        lines.append(
            f"- FII/DII positioning ({inst['as_of']}{', STALE' if inst.get('stale') else ''}): FII index-futures "
            f"long share {d['fii_index_futures_long_share_pct']}% (net {d['fii_index_futures_net_contracts']:+,} "
            f"contracts{'' if chg is None else f', 5-session change {chg:+,}'}); DII long share "
            f"{d['dii_index_futures_long_share_pct']}%; institutional score {inst['institutional_score']} "
            "(percentile vs prior 252 sessions). Shown only: it did not anticipate NIFTY's next "
            "20 sessions in 2020-2026 history, so exposure-coach does not use it by default."
        )
    e = s.get("exposure")
    if e:
        lines.append(
            f"- exposure-coach: ceiling **{e['exposure_ceiling_pct']}%**, {e['recommendation']}, bias "
            f"{e['bias']}, confidence {e['confidence']} (composite {e['composite_score']}; missing: "
            f"{', '.join(e['inputs_missing'] or []) or 'none'})."
        )
    lines += [
        "",
        "## Notes",
        "",
        "- Zones and exposure bands come from thresholds set on US data; NSE readings are more "
        "dispersed (references/india_calibration.md). Use the percentiles for the Indian context.",
        "- The NIFTY trend and India VIX inputs stand in for the US-only macro-regime and "
        "market-top skills; India VIX measures volatility stress, not topping risk.",
        "- FII/DII figures are derivatives open interest from NSE's participant archive, not "
        "cash-market buying/selling; part of FII futures exposure hedges cash holdings.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="NSE market summary with India percentiles")
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / "india")
    args = parser.parse_args(argv)
    try:
        summary = build(args.report_dir)
    except (FileNotFoundError, KeyError, IndexError) as exc:
        print(f"ERROR: cannot build summary: {exc}", file=sys.stderr)
        return 1
    stem = args.report_dir / f"india_market_summary_{summary['as_of']}"
    stem.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    stem.with_suffix(".md").write_text(render(summary), encoding="utf-8")
    print(f"Summary written to {stem}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
