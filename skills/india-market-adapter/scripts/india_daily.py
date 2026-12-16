#!/usr/bin/env python3
"""Run the NSE daily routine end to end and stop at the first failure.

Steps: update NSE archives (bhavcopy + index closes, then corporate actions) ->
rebuild the adjusted panel -> breadth and uptrend CSVs -> market-breadth-analyzer
and uptrend-analyzer (unchanged, on local CSVs) -> NIFTY trend, India VIX and FII/DII
positioning inputs -> exposure-coach -> NSE VCP screen
-> relative-strength snapshot and ranking. Every step's command and exit code is
written to ``<output-dir>/india_daily_run.json``. No orders are placed.

Usage:
    python3 india_daily.py --output-dir reports/india            # incremental update
    python3 india_daily.py --skip-download --output-dir reports/india
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parents[1]


def _latest(pattern: str):
    files = sorted(glob.glob(pattern), key=os.path.getmtime)
    return files[-1] if files else None


def plan(args) -> list:
    out = str(args.output_dir)
    py = sys.executable
    steps = []
    if not args.skip_download:
        steps += [
            ("archives", [py, str(HERE / "nse_archive.py"), "--days", str(args.days)]),
            (
                "corporate_actions",
                [py, str(HERE / "nse_archive.py"), "--corporate-actions", "--days", str(args.days)],
            ),
        ]
    steps += [
        ("panel", [py, str(HERE / "india_panel.py"), "--start", args.history_start]),
        # Yahoo split cross-check for new unexplained breaks (non-fatal), then a second
        # panel pass only if Yahoo answered something new (see main()).
        ("yahoo_splits", [py, str(HERE / "yahoo_splits.py")]),
        ("panel_with_yahoo", [py, str(HERE / "india_panel.py"), "--start", args.history_start]),
        ("breadth_csv", [py, str(HERE / "build_breadth_csv.py"), "--output-dir", out]),
        ("uptrend_csv", [py, str(HERE / "build_uptrend_csv.py"), "--output-dir", out]),
        (
            "breadth_analyzer",
            [
                py,
                str(SKILLS / "market-breadth-analyzer" / "scripts" / "market_breadth_analyzer.py"),
                "--detail-url",
                str(Path(out) / "market_breadth_data.csv"),
                "--summary-url",
                str(Path(out) / "market_breadth_summary.csv"),
                "--market-timezone",
                "Asia/Kolkata",
                "--output-dir",
                out,
            ],
        ),
        (
            "uptrend_analyzer",
            [
                py,
                str(SKILLS / "uptrend-analyzer" / "scripts" / "uptrend_analyzer.py"),
                "--timeseries-url",
                str(Path(out) / "uptrend_ratio_timeseries.csv"),
                "--sector-summary-url",
                str(Path(out) / "sector_summary.csv"),
                "--market-timezone",
                "Asia/Kolkata",
                "--output-dir",
                out,
            ],
        ),
        ("india_inputs", [py, str(HERE / "build_india_regime.py"), "--output-dir", out]),
        # FII/DII index-futures positioning (NSE participant OI archive); non-fatal.
        ("institutional", institutional_command(args, out)),
        ("exposure_coach", None),  # built after the analyzers have written their JSON
        ("vcp", [py, str(HERE / "india_vcp.py"), "--output-dir", out]),
        (
            "rs_snapshot",
            [
                py,
                str(HERE / "build_rs_snapshot.py"),
                "--output",
                str(Path(out) / "rs_snapshot.json"),
            ],
        ),
        (
            "rs_rank",
            [
                py,
                str(SKILLS / "relative-strength-ranker" / "scripts" / "rank_rs.py"),
                "--input",
                str(Path(out) / "rs_snapshot.json"),
                "--output-dir",
                str(Path(out) / "rs"),
            ],
        ),
        ("summary", [py, str(HERE / "india_context.py"), "--report-dir", out]),
        # Monthly walk-forward review (rules for the current month) and forward paper trading.
        (
            "swing_brain",
            [py, str(HERE / "swing_brain.py"), "--output-dir", out, "--capital", str(args.capital)],
        ),
        (
            "paper",
            [py, str(HERE / "india_paper.py"), "--report-dir", out, "--capital", str(args.capital)],
        ),
    ]
    return steps


def institutional_command(args, out: str) -> list:
    cmd = [sys.executable, str(HERE / "fii_dii.py"), "--output-dir", out]
    if args.skip_download:
        return cmd + ["--skip-download"]
    # Only recent sessions are requested; older ones are already cached.
    start = date.today() - timedelta(days=args.days)
    return cmd + ["--start", start.isoformat()]


def exposure_command(out: str, since: float, use_institutional: bool = False) -> list:
    breadth = _latest(str(Path(out) / "market_breadth_2*.json"))
    uptrend = _latest(str(Path(out) / "uptrend_analysis_*.json"))
    if not breadth or not uptrend:
        raise FileNotFoundError("breadth or uptrend analyzer JSON missing")
    stale = [p for p in (breadth, uptrend) if os.path.getmtime(p) < since]
    if stale:
        raise FileNotFoundError(
            f"analyzer JSON not written by this run: {[Path(p).name for p in stale]}"
        )
    regime = Path(out) / "india_regime.json"
    vix = Path(out) / "india_vix_risk.json"
    stale = [p.name for p in (regime, vix) if not p.exists() or os.path.getmtime(p) < since]
    if stale:
        raise FileNotFoundError(f"India regime/VIX inputs not written by this run: {stale}")
    institutional = Path(out) / "india_institutional.json"
    extra = []
    # Off by default: in 2020-2026 history the score did not anticipate NIFTY's next
    # 20 sessions (see india_institutional.json "history_check"), so it is shown, not used.
    if use_institutional and institutional.exists() and os.path.getmtime(institutional) >= since:
        extra = ["--institutional", str(institutional)]
    return [
        sys.executable,
        str(SKILLS / "exposure-coach" / "scripts" / "calculate_exposure.py"),
        "--breadth",
        breadth,
        "--uptrend",
        uptrend,
        "--regime",
        str(regime),
        "--top-risk",
        str(vix),
        *extra,
        "--output-dir",
        out,
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="NSE daily routine (no orders)")
    parser.add_argument("--output-dir", type=Path, default=Path("reports") / "india")
    parser.add_argument("--days", type=int, default=10, help="Calendar days to refresh")
    parser.add_argument("--history-start", default="2018-01-01")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--capital", type=float, default=500_000.0, help="Paper account size (Rs)")
    parser.add_argument(
        "--institutional-in-exposure",
        action="store_true",
        help="Also pass the FII/DII positioning score to exposure-coach (default: report only)",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = {"started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "steps": []}
    status = 0
    partial = False
    run_started = time.time() - 1.0
    yahoo_cache = Path(".cache") / "india" / "yahoo_splits.json"
    yahoo_before = None
    for name, cmd in plan(args):
        if name == "yahoo_splits":
            yahoo_before = os.path.getmtime(yahoo_cache) if yahoo_cache.exists() else None
        if name == "panel_with_yahoo":
            after = os.path.getmtime(yahoo_cache) if yahoo_cache.exists() else None
            if after == yahoo_before:
                log["steps"].append(
                    {"step": name, "exit_code": None, "note": "skipped: no new Yahoo records"}
                )
                continue
        if cmd is None:
            try:
                cmd = exposure_command(
                    str(args.output_dir), run_started, args.institutional_in_exposure
                )
            except FileNotFoundError as exc:
                log["steps"].append({"step": name, "exit_code": None, "error": str(exc)})
                print(f"ERROR: {name}: {exc}", file=sys.stderr)
                status = 1
                break
        print(f"\n=== {name} ===", flush=True)
        code = subprocess.run(cmd, check=False).returncode
        log["steps"].append(
            {
                "step": name,
                "command": [Path(c).name if os.sep in c else c for c in cmd],
                "exit_code": code,
            }
        )
        if code != 0 and name == "yahoo_splits":
            # A Yahoo rate limit or outage must not stop the NSE routine: cached answers stay.
            print(
                "WARN: Yahoo cross-check incomplete; continuing with cached records",
                file=sys.stderr,
            )
            continue
        if code != 0 and name == "institutional":
            # Exposure-coach runs without the institutional input; the run still ends with 1.
            print(
                "WARN: FII/DII positioning not updated; exposure runs without it", file=sys.stderr
            )
            partial = True
            continue
        if code != 0:
            print(f"ERROR: step {name} exited {code}; stopping", file=sys.stderr)
            status = 1
            break
    if partial and status == 0:
        status = 1
    log["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (args.output_dir / "india_daily_run.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8"
    )
    return status


if __name__ == "__main__":
    sys.exit(main())
