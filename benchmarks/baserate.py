#!/usr/bin/env python3
"""Audit author-released fold results and evaluate fresh paired direction windows."""
import argparse
import csv
from datetime import date, timedelta
from fractions import Fraction as F
import hashlib
import heapq
import io
import json
from pathlib import Path
import re

SOURCE = "https://arxiv.org/html/2607.12248v1"
FIXTURE = Path(__file__).with_name("baserate.csv")
FIXTURE_SHA = "575d54c93efda212a87a0a4a4b064e7381229de348c948244ba212f999d7c352"
COMMIT = "3c5179a5133bb244f4fba14c05a6f5ef2de608db"
AUTHOR = "https://github.com/taizhenC/when-directional-accuracy-lies/blob/" + COMMIT
VERSIONS = {"nasdaq": "nasdaq100_2005-01-01_2026-01-01_f2026-06-16",
            "sp500": "sp500_2005-01-01_2026-01-01_f2026-06-04"}
PAPER_COLUMNS = ["universe", "method", "horizon", "fold", "n_windows", "n_trades",
                 "model_accuracy", "always_up_accuracy", "reported_excess"]
WINDOW_COLUMNS = ["asset", "start", "end", "actual", "prediction"]


def read_csv(text, columns):
    reader = csv.reader(io.StringIO(text), strict=True)
    if next(reader, None) != columns:
        raise ValueError("Expected CSV header: " + ",".join(columns))
    result = []
    for row in reader:
        if len(row) != len(columns) or any(v != v.strip() for v in row):
            raise ValueError(f"Malformed CSV line {reader.line_num}")
        result.append(dict(zip(columns, row)))
    if not result:
        raise ValueError("CSV has no rows")
    return result


def hit_count(rate, n):
    value = F(rate)
    if not 0 <= value <= 1:
        raise ValueError("Accuracy outside [0,1]")
    hits = round(value * n)
    if abs(value * n - hits) > F(".000000001"):
        raise ValueError("Source rate incompatible with integer window denominator")
    return hits


def paper_audit(universe="nasdaq", method="pooled", horizon=128, weighting="fold", omit=(), path=FIXTURE):
    text = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    if hashlib.sha256(text.encode()).hexdigest() != FIXTURE_SHA:
        raise ValueError("Paper fixture identity mismatch; do not relabel edited data as paper")
    rows = read_csv(text, PAPER_COLUMNS)
    if len(set(omit)) != len(omit) or set(omit) - {0, 1, 2}:
        raise ValueError("Unknown or repeated omitted fold")
    if weighting not in ("fold", "window"):
        raise ValueError("Unknown weighting")
    selected = [r for r in rows if r["universe"] == universe and r["method"] == method
                and int(r["horizon"]) == horizon and int(r["fold"]) not in omit]
    if not selected:
        raise ValueError("No source folds for requested selection")
    folds = []
    for r in selected:
        n = int(r["n_windows"])
        model_hits = hit_count(r["model_accuracy"], n)
        base_hits = hit_count(r["always_up_accuracy"], n)
        delta = F(model_hits - base_hits, n)
        if abs(delta - F(r["reported_excess"])) > F(".000000001"):
            raise ValueError("Author excess disagrees with source counts")
        folds.append({"fold": int(r["fold"]), "n_windows": n, "n_trades": int(r["n_trades"]),
                      "model_correct": model_hits, "always_up_correct": base_hits,
                      "excess_accuracy": float(delta)})
    n_total = sum(r["n_windows"] for r in folds)
    weights = [F(1, len(folds)) if weighting == "fold" else F(r["n_windows"], n_total) for r in folds]
    model = sum(w * F(r["model_correct"], r["n_windows"]) for w, r in zip(weights, folds))
    base = sum(w * F(r["always_up_correct"], r["n_windows"]) for w, r in zip(weights, folds))
    return {"universe": universe, "method": method, "horizon": horizon, "source": SOURCE,
            "author_results": AUTHOR + "/results/benchmark/" + VERSIONS[universe] + "/raw.json",
            "model_accuracy": float(model), "always_up_accuracy": float(base),
            "always_down_accuracy": float(1-base),
            "excess_vs_down": float(model - (1-base)),
            "scoring_population": "nonzero_predictions_and_nonflat_targets",
            "excess_accuracy": float(model - base), "n_windows": n_total,
            "n_trades": sum(r["n_trades"] for r in folds), "fold_rows": folds,
            "weighting": weighting, "omitted_folds": sorted(omit),
            "independence_assumed": False, "inference": "descriptive_only"}


def read_windows(text):
    result, seen = [], set()
    for row in read_csv(text, WINDOW_COLUMNS):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", row["asset"]):
            raise ValueError("Invalid asset ID")
        for key in ("start", "end"):
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", row[key]):
                raise ValueError("Dates must use YYYY-MM-DD")
            row[key] = date.fromisoformat(row[key])
        if row["end"] <= row["start"]:
            raise ValueError("end must be later than start")
        identity = (row["asset"], row["start"], row["end"])
        if identity in seen:
            raise ValueError("Duplicate asset/start/end window")
        seen.add(identity)
        for key in ("actual", "prediction"):
            if row[key] not in ("", "-1", "0", "1"):
                raise ValueError("Directions must be -1, 0, 1, or empty")
            row[key] = int(row[key]) if row[key] else None
        result.append(row)
    return sorted(result, key=lambda r: (r["asset"], r["start"], r["end"]))


def synthetic(scenario):
    """Twenty invented windows. No TimesFM inference or paper prediction data."""
    if scenario not in ("drift", "balanced", "skill"):
        raise ValueError("Unknown synthetic scenario")
    n_up = 10 if scenario == "balanced" else 16
    rows = []
    for i in range(20):
        rows.append({"asset": "DEMO", "start": date(2020, 1, 1) + timedelta(days=i),
                     "end": date(2020, 1, 2) + timedelta(days=i),
                     "actual": 1 if i < n_up else -1,
                     "prediction": -1 if scenario == "skill" and i >= 17 else 1})
    return rows


def summarize(rows, missing="error", overlap="error", abstention="miss"):
    if missing not in ("error", "drop") or overlap not in ("error", "report"):
        raise ValueError("Invalid missing/overlap policy")
    if abstention not in ("miss", "exclude"):
        raise ValueError("Unknown abstention policy")
    missing_rows = sum(r["actual"] is None or r["prediction"] is None for r in rows)
    if missing_rows and missing == "error":
        raise ValueError("Missing direction; use --missing drop to exclude whole pairs explicitly")
    complete = [r for r in rows if r["actual"] is not None and r["prediction"] is not None]
    actual_zero = sum(r["actual"] == 0 for r in complete)
    eligible = [r for r in complete if r["actual"] != 0]
    no_calls = sum(r["prediction"] == 0 for r in eligible)
    scored = [r for r in eligible if abstention == "miss" or r["prediction"] != 0]
    if not scored:
        raise ValueError("No eligible windows after applying scoring policy")
    # Half-open return intervals (start, end]; touching endpoints do not overlap.
    ordered = sorted(scored, key=lambda r: (r["asset"], r["start"], r["end"]))
    overlaps, active, previous_asset = 0, [], None
    for r in ordered:
        if r["asset"] != previous_asset:
            active = []
        while active and active[0] <= r["start"]:
            heapq.heappop(active)
        overlaps += len(active)
        heapq.heappush(active, r["end"])
        previous_asset = r["asset"]
    if overlaps and overlap == "error":
        raise ValueError("Overlapping same-asset windows; use --overlap report for description only")
    n = len(scored)
    model_correct = [r["actual"] == r["prediction"] for r in scored]
    base_correct = [r["actual"] == 1 for r in scored]
    wins = sum(m and not b for m, b in zip(model_correct, base_correct))
    losses = sum(b and not m for m, b in zip(model_correct, base_correct))
    n_up = sum(base_correct)
    n_down = n - n_up
    recall_up = F(sum(m and r["actual"] == 1 for m, r in zip(model_correct, scored)), n_up) if n_up else None
    recall_down = F(sum(m and r["actual"] == -1 for m, r in zip(model_correct, scored)), n_down) if n_down else None
    balanced = (recall_up + recall_down) / 2 if n_up and n_down else None
    return {"n_input": len(rows), "n_scored": n, "missing_pairs": missing_rows,
            "flat_targets_excluded": actual_zero, "prediction_abstentions": no_calls,
            "abstention_policy": abstention, "call_rate_nonflat": 1 - no_calls / len(eligible),
            "coverage": n / len(rows), "up_targets": n_up, "down_targets": n_down,
            "model_accuracy": sum(model_correct) / n, "always_up_accuracy": n_up / n,
            "always_down_accuracy": n_down / n, "excess_vs_down": (sum(model_correct) - n_down) / n,
            "excess_accuracy": (wins - losses) / n,
            "balanced_accuracy": float(balanced) if balanced is not None else None,
            "wins": wins, "losses": losses, "ties": n - wins - losses,
            "overlap_pairs": overlaps, "independence_assumed": False,
            "aggregation": "equal_weight_per_scored_window", "inference": "descriptive_only",
            "point_in_time_provenance": "not_verified"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scenario", choices=["drift", "balanced", "skill"])
    group.add_argument("--csv", type=Path, help="private window CSV outside the repository")
    parser.add_argument("--universe", choices=["nasdaq", "sp500"], default="nasdaq")
    parser.add_argument("--method", choices=["pooled", "per_sector"], default="pooled")
    parser.add_argument("--horizon", type=int, choices=[2, 4, 8, 16, 32, 64, 128], default=128)
    parser.add_argument("--weighting", choices=["fold", "window"], default="fold")
    parser.add_argument("--omit-fold", type=int, choices=[0, 1, 2], action="append", default=[])
    parser.add_argument("--missing", choices=["error", "drop"], default="error")
    parser.add_argument("--overlap", choices=["error", "report"], default="error")
    parser.add_argument("--abstention", choices=["miss", "exclude"], default="miss",
                        help="custom CSV only: count zeros as misses or exclude both sides on those rows")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.csv and (args.missing != "error" or args.overlap != "error" or args.abstention != "miss"):
            raise ValueError("Scoring policy switches apply only to --csv")
        result = {"schema_version": 1, "paper_audit": None, "paired": None}
        if args.csv or args.scenario:
            if args.universe != "nasdaq" or args.method != "pooled" or args.horizon != 128 or args.weighting != "fold" or args.omit_fold:
                raise ValueError("Paper selection switches cannot change window experiments")
            rows = read_windows(args.csv.read_text(encoding="utf-8-sig")) if args.csv else synthetic(args.scenario)
            result.update(evidence_kind="custom_windows" if args.csv else "synthetic_control",
                          scenario=args.scenario, paired=summarize(rows, args.missing, args.overlap, args.abstention))
        else:
            result.update(evidence_kind="author_fold_summary", paper_audit=paper_audit(args.universe, args.method, args.horizon, args.weighting, args.omit_fold))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, sort_keys=True, ensure_ascii=True, allow_nan=False))
    else:
        data = result["paper_audit"] or result["paired"]
        print(result["evidence_kind"])
        print(f"Model {data['model_accuracy']:.3%} | always-up {data['always_up_accuracy']:.3%} | always-down {data['always_down_accuracy']:.3%}")
        print(f"Excess vs up {100 * data['excess_accuracy']:+.3f} pp | vs down {100 * data['excess_vs_down']:+.3f} pp")
        if result["paper_audit"]:
            print(f"Windows {data['n_windows']}; trades {data['n_trades']}; weighting {data['weighting']}; descriptive only")
        else:
            print(f"Paired windows {data['n_scored']}/{data['n_input']}; wins/losses/ties {data['wins']}/{data['losses']}/{data['ties']}; descriptive only")
    return result


if __name__ == "__main__":
    main()
