#!/usr/bin/env python3
"""Recalculate paired, post-gate rank IC from QBX v1 Table 11 (no training)."""
import argparse
import csv
from fractions import Fraction as F
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import median

SOURCE = "https://arxiv.org/html/2612.10760v1"
SAMPLE = Path(__file__).with_name("qbx.csv")
SAMPLE_SHA = "f7c5f06f03d601abfcaee02f85f289934d88191af14f68d86949ce2b1d314a94"
COLUMNS = ["run", "free_new", "qbx_new", "free_same", "qbx_same"]


def decimal(s, limit=1):
    if len(s) > 32 or not re.fullmatch(r"-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", s):
        raise ValueError("Expected a finite decimal without units")
    x = F(s)
    if not -limit <= x <= limit:
        raise ValueError(f"Value outside [-{limit}, {limit}]")
    return x


def read_pairs(text):
    rows = csv.reader(io.StringIO(text), strict=True)
    if next(rows, None) != COLUMNS:
        raise ValueError("Expected " + ",".join(COLUMNS))
    pairs = {}
    for row in rows:
        try:
            name, a, b, c, d = [v.strip() for v in row]
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name) or name in pairs:
                raise ValueError("Invalid or repeated run ID")
            pairs[name] = {"new": (decimal(a), decimal(b)), "same": (decimal(c), decimal(d))}
        except ValueError as e:
            raise ValueError(f"CSV line {rows.line_num}: {e}") from e
    if len(pairs) < 2:
        raise ValueError("Need at least two complete run pairs")
    return pairs


def summarize(pairs, cohort, omit=(), margin=F(0)):
    """Descriptive sensitivity only. No inferred daily series or confidence interval."""
    excluded = set(omit)
    if len(excluded) != len(omit) or excluded - pairs.keys():
        raise ValueError("Unknown or repeated omitted run")
    book = {k: v[cohort] for k, v in pairs.items() if k not in excluded}
    n = len(book)
    if n < 2:
        raise ValueError("Keep at least two run pairs")
    diffs = {k: b - a for k, (a, b) in book.items()}
    total = sum(diffs.values())
    delta = total / n
    loo = {k: (total - d) / (n - 1) for k, d in diffs.items()}
    # Among all groups of size n-k, removing the k largest paired gains
    # minimizes the remaining mean. Tie breaks use run ID, never a second metric.
    remaining, dropped = total, []
    for key in sorted(diffs, key=lambda k: (-diffs[k], k)):
        left = n - len(dropped)
        if remaining <= margin * left or left == 1:
            break
        remaining -= diffs[key]
        dropped.append(key)
    erase = None
    if remaining <= margin * (n - len(dropped)):
        erase = {"drop": dropped, "remaining_mean": float(remaining / (n - len(dropped)))}
    return {
        "cohort": cohort, "omitted": list(omit), "n": n,
        "free_mean": float(sum(x for x, _ in book.values()) / n),
        "qbx_mean": float(sum(x for _, x in book.values()) / n),
        "delta": float(delta), "median": float(median(diffs.values())),
        "wins": sum(d > 0 for d in diffs.values()), "ties": sum(d == 0 for d in diffs.values()),
        "losses": sum(d < 0 for d in diffs.values()), "margin": float(margin),
        "above_margin": delta > margin, "all_leave_one_above": min(loo.values()) > margin,
        "minimum_removal": erase, "paired_ic_delta": {k: float(v) for k, v in diffs.items()},
        "leave_one_out": {k: float(v) for k, v in loo.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="custom matched final runs, qbx.csv schema")
    parser.add_argument("--cohort", choices=["new", "same"], default="new")
    parser.add_argument("--omit-run", action="append", default=[], help="drop a whole pair (repeatable)")
    parser.add_argument("--min-gain", default="0", help="compare mean gain strictly above this IC margin")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        text = (args.csv or SAMPLE).read_text(encoding="utf-8-sig")
        if not args.csv and hashlib.sha256(text.encode()).hexdigest() != SAMPLE_SHA:
            raise ValueError("Table 11 data changed; use --csv for a custom ledger")
        out = summarize(read_pairs(text), args.cohort, args.omit_run, decimal(args.min_gain, 2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    out["source"] = "custom CSV" if args.csv else SOURCE + " Table 11 (rounded)"
    if args.json:
        print(json.dumps(out, allow_nan=False))
        return
    print(out["source"])
    print(f"sample={out['cohort']}  n={out['n']}  omitted={out['omitted']}")
    print(f"Free={out['free_mean']:.7f}  QBX={out['qbx_mean']:.7f}  "
          f"mean gain={out['delta']:+.7f}  median gain={out['median']:+.7f}")
    print(f"wins/ties/losses={out['wins']}/{out['ties']}/{out['losses']}")
    print(f"mean > {out['margin']}: {out['above_margin']}  "
          f"after every single omission: {out['all_leave_one_above']}")
    for run, value in out["leave_one_out"].items():
        print(f"  run {run}  delta={out['paired_ic_delta'][run]:+.7f}  mean without it={value:+.7f}")
    print("Fewest removals to erase strict lead over margin:", out["minimum_removal"])
    print("Sensitivity of rounded pairs only. No resampling of trading days.")


if __name__ == "__main__":
    main()
