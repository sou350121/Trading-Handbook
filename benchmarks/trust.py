"""Recalculate a released wealth ledger and replay its split account.

Python 3.10+, offline standard library. This does not retrain the predictor,
rerun the controller, infer fills, or certify unseen price paths.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date
import hashlib
import io
import json
import math
from pathlib import Path
import sys

SAMPLE = Path(__file__).with_name("trust.csv")
COLUMNS = ("date", "safe_wealth", "satellite_wealth", "protected_wealth")
PAPER_URL = "https://arxiv.org/html/2611.04826v1"
ANCILLARY = "https://arxiv.org/src/2611.04826v1/anc/v2_reproduction/results/"
DAILY_FILE = "real_clean_full_raw_full_daily.csv"
DAILY_SHA256 = "5a850786078e1f052e77a08bd15577446b729c60836c5067b69bbc4d70c8f7bd"
SUMMARY_SHA256 = "649c97eb1276db8c5afe4243ed91ffd6e43a0082beb75cd8ac5611f89736cf5f"
FIXTURE_SHA256 = "59d39008b45cef8bcb0e989c21c39b7f070c11e950c9479e5634506cf5cb6fc7"


@dataclass(frozen=True)
class Observation:
    date: date
    safe: float
    satellite: float
    protected: float


def bounded(value: float, name: str, upper: float = 1.0, inclusive: bool = True) -> None:
    if not math.isfinite(value) or value < 0 or value > upper or (not inclusive and value == upper):
        end = "]" if inclusive else ")"
        raise ValueError(f"{name} must be finite and in [0, {upper}{end}")


def validate_rows(rows: list[Observation], recorded_rho: float) -> None:
    bounded(recorded_rho, "recorded_rho", inclusive=False)
    if len(rows) < 2:
        raise ValueError("at least two dated observations are required")
    previous = None
    for row in rows:
        if previous is not None and row.date <= previous:
            raise ValueError("dates must be unique and strictly increasing")
        previous = row.date
        if not all(math.isfinite(v) for v in (row.safe, row.satellite, row.protected)):
            raise ValueError("wealth values must be finite")
        if row.safe <= 0 or row.satellite < 0 or row.protected < 0:
            raise ValueError("Safe must be positive; satellite and protected wealth must be nonnegative")
        if not math.isclose(recorded_rho * row.safe + row.satellite, row.protected,
                            rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"{row.date}: protected != recorded_rho * Safe + satellite")


def read_rows(text: str, recorded_rho: float = .8) -> list[Observation]:
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    if reader.fieldnames != list(COLUMNS):
        raise ValueError("CSV header must be " + ",".join(COLUMNS))
    rows = []
    for line, item in enumerate(reader, 2):
        if None in item or any(value is None or value.strip() == "" for value in item.values()):
            raise ValueError(f"line {line}: missing or extra fields")
        try:
            stamp = date.fromisoformat(item["date"])
            if stamp.isoformat() != item["date"]:
                raise ValueError("date must use YYYY-MM-DD")
            rows.append(Observation(stamp, *(float(item[key]) for key in COLUMNS[1:])))
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"line {line}: {exc}") from exc
    validate_rows(rows, recorded_rho)
    return rows


def canonical_hash(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def paper_ablation() -> dict:
    # clean_full_raw rows of the released real_ablation_summary.csv.
    values = [
        ("full", -15.936682039274785, 15.93671393452678),
        ("no_gate", -10.615687126902529, 10.61776872358311),
        ("no_budget", -16.456805646656303, 16.45681955833922),
        ("neither", -26.768346540791967, 26.773121467403847),
        ('always_safe', -1.1102230246251565e-12, 5.551115123125783e-12),
        ('always_follow', 13.428743893131312, 18.184152470094304),
        ('always_reverse', -45.87452727664143, 57.3226186341369),
    ]
    return {
        "evidence": "released_summary_only; exploratory; fixed 0.8 core; not rerun",
        "source_url": ANCILLARY + "real_ablation_summary.csv",
        "source_sha256": SUMMARY_SHA256,
        "rows": [{"variant": key, "terminal_relative_gain_bps": terminal,
                  "worst_relative_shortfall_bps": worst} for key, terminal, worst in values],
        "full_minus_no_gate_shortfall_bps": values[0][2] - values[1][2],
    }


def replay(rows: list[Observation], rho: float = .8, recorded_rho: float = .8,
           safe_shock: float = 0.0, shock_row: int = 1000, series: bool = False) -> dict:
    """Reblend recorded accounts, then optionally apply a common wealth haircut.

    No future observation enters a date's wealth. No allocation is optimized.
    Satellite unit wealth is V/(1-recorded_rho); all recorded trading costs stay.
    """
    validate_rows(rows, recorded_rho)
    bounded(rho, "rho")
    bounded(safe_shock, "safe_shock", inclusive=False)
    if type(shock_row) is not int or shock_row < 0 or (safe_shock > 0 and shock_row >= len(rows)):
        raise ValueError("shock_row must be a nonnegative integer inside the series when shock is enabled")
    safe_peak = protected_peak = 1.0
    protected_peak_date = "initial"
    drawdown_peak_date = drawdown_trough_date = "initial"
    drawdown_peak_wealth = drawdown_trough_wealth = 1.0
    safe_dd = protected_dd = 0.0
    worst_ratio = math.inf
    minimum_safe = minimum_protected = 1.0
    below_initial = floor_violations = 0
    trace = []
    identity_error = 0.0
    for index, row in enumerate(rows):
        multiplier = 1.0 - safe_shock if safe_shock and index >= shock_row else 1.0
        safe = row.safe * multiplier
        satellite_unit = row.satellite / (1.0 - recorded_rho) * multiplier
        protected = rho * safe + (1.0 - rho) * satellite_unit
        ratio = protected / safe
        if not all(math.isfinite(v) for v in (safe, satellite_unit, protected, ratio)) or safe <= 0:
            raise ValueError("wealth arithmetic overflow or underflow")
        identity_error = max(identity_error, abs(row.protected - recorded_rho * row.safe - row.satellite))
        safe_peak = max(safe_peak, safe)
        if protected > protected_peak:
            protected_peak, protected_peak_date = protected, row.date.isoformat()
        sd = 1.0 - safe / safe_peak
        pd = 1.0 - protected / protected_peak
        if pd > protected_dd:
            protected_dd = pd
            drawdown_peak_date, drawdown_trough_date = protected_peak_date, row.date.isoformat()
            drawdown_peak_wealth, drawdown_trough_wealth = protected_peak, protected
        safe_dd = max(safe_dd, sd)
        if ratio < worst_ratio:
            worst_ratio, worst_date = ratio, row.date.isoformat()
        minimum_safe = min(minimum_safe, safe)
        minimum_protected = min(minimum_protected, protected)
        below_initial += protected < 1.0
        floor_violations += ratio < rho - 1e-10
        if series:
            trace.append({"date": row.date.isoformat(), "safe_wealth": safe,
                          "protected_wealth": protected, "relative_gain_bps": 10000 * (ratio - 1),
                          "safe_drawdown_pct": 100 * sd, "protected_drawdown_pct": 100 * pd})
    experiment = "observed_account_recalculation"
    if rho != recorded_rho:
        experiment = "fixed_path_capital_replay"
    if safe_shock:
        experiment = "synthetic_common_shock_on_fixed_path"
    result = {
        "experiment": experiment,
        "settings": {"rho": rho, "recorded_rho": recorded_rho, "safe_shock": safe_shock,
                     "shock_row_zero_based": shock_row if safe_shock else None},
        "observations": len(rows), "start_date": rows[0].date.isoformat(),
        "end_date": rows[-1].date.isoformat(),
        "metrics": {
            "terminal_relative_gain_bps": 10000 * (ratio - 1),
            "worst_relative_shortfall_bps": max(0.0, 10000 * (1 - worst_ratio)),
            "minimum_relative_wealth": worst_ratio, "worst_relative_date": worst_date,
            "certified_floor_relative_wealth": rho, "floor_violations": floor_violations,
            "terminal_wealth": protected, "minimum_wealth": minimum_protected,
            "minimum_safe_wealth": minimum_safe, "max_drawdown_pct": 100 * protected_dd,
            "safe_max_drawdown_pct": 100 * safe_dd,
            "drawdown_peak_date": drawdown_peak_date, "drawdown_trough_date": drawdown_trough_date,
            "drawdown_peak_wealth": drawdown_peak_wealth, "drawdown_trough_wealth": drawdown_trough_wealth,
            "days_below_initial_wealth": below_initial,
            "source_split_identity_max_abs_error": identity_error,
        },
    }
    if series:
        result["series"] = trace
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="custom CSV; labelled unverified even if it matches the fixture")
    parser.add_argument("--rho", type=float, default=.8, help="replayed initial Safe allocation, [0,1]")
    parser.add_argument("--recorded-rho", type=float, default=.8, help="original core fraction; custom data only")
    parser.add_argument("--safe-shock", type=float, default=0, help="synthetic common haircut to BOTH accounts, [0,1)")
    parser.add_argument("--shock-row", type=int, default=1000, help="zero-based haircut row; default 1000")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--series", action="store_true", help="include dated replay values in JSON")
    args = parser.parse_args(argv)
    try:
        if args.data is None and args.recorded_rho != .8:
            raise ValueError("the released fixture has recorded_rho=0.8; use --data for custom records")
        path = args.data if args.data is not None else SAMPLE
        text = path.read_text(encoding="utf-8")
        digest = canonical_hash(text)
        if args.data is None and digest != FIXTURE_SHA256:
            raise ValueError("bundled fixture hash mismatch; use --data for an explicitly custom experiment")
        rows = read_rows(text, args.recorded_rho)
        result = replay(rows, args.rho, args.recorded_rho, args.safe_shock, args.shock_row, args.series)
        result["evidence"] = "custom_unverified_daily_ledger" if args.data is not None else "released_daily_ledger_exploratory"
        result["data_sha256_lf"] = digest
        result["source"] = None if args.data is not None else {
            "paper_version": "2611.04826v1", "package_protocol": "paired_safety_v2",
            "daily_url": ANCILLARY + DAILY_FILE, "daily_sha256": DAILY_SHA256,
            "selection": "all 2166 daily rows; clean_full_raw; full controller; four columns",
        }
        result["published_ablation"] = paper_ablation()
        if args.json:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        else:
            m = result["metrics"]
            print(f"{result['evidence']} | {result['experiment']} | {len(rows)} dates")
            print(f"Terminal vs Safe: {m['terminal_relative_gain_bps']:.6f} bp; "
                  f"worst relative shortfall: {m['worst_relative_shortfall_bps']:.6f} bp")
            print(f"Protected max drawdown: {m['max_drawdown_pct']:.4f}%; "
                  f"minimum wealth: {m['minimum_wealth']:.6f}; floor violations: {m['floor_violations']}")
            print("Fixed recorded accounts; no controller rerun, new alpha test, or absolute capital guarantee.")
        return 0
    except (OSError, UnicodeError, ValueError, OverflowError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
