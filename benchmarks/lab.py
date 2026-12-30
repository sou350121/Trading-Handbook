#!/usr/bin/env python3
"""Recompute every bundled scenario with its public CLI. No network or third-party packages.

Run without arguments to verify the standalone page. --html PATH creates a new
copy with recomputed data. Keep private ledgers outside this public demo.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PAGE = HERE / "lab.html"
START = '<script type="application/json" id="results">'
END = '</script>'
FIXTURES = {
    "qbx": "f7c5f06f03d601abfcaee02f85f289934d88191af14f68d86949ce2b1d314a94",
    "latency": "a6925b613d99ea0552112718d9196452e908a9df771aa7f943f2c727eaef0dcd",
    "execution": "455593441870866206eceb5bdf12e721bd7215b43f2237b08a7ea9e7857c9a10",
    "risk": "13728414accacc816f116bb502a5b59d4654d8624fc613fa2adca5224e2ed78d",
}
# One entry per control setting. Never execute commands from a page or user file.
CASES = {
    "qbx": ["", "--omit-run 1", "--omit-run 1 --omit-run 4",
            "--omit-run 1 --omit-run 4 --omit-run 6", "--cohort same", "--cohort same --omit-run 2"],
    "latency": ["", "--latency-ms 100", "--fee-bps 1", "--spread-multiplier 10"],
    "execution": ["", "--scales 1,1,1", "--scales 1,1,20", "--scales 1,20,1"],
    "risk": ["", "--alpha 0.01", "--alpha 0.01 --pooled", "--test-scale 2"],
}


def parts(page):
    if page.count(START) != 1:
        raise ValueError("Missing or duplicate results block")
    before, body = page.split(START)
    raw, after = body.split(END, 1)
    return before + START, raw, END + after


def pick(obj, *keys):
    return {k: obj[k] for k in keys}


def metrics(name, case, result):
    if name == "qbx":
        return pick(result, "n", "delta", "median", "wins", "losses", "ties",
                    "paired_ic_delta", "cohort")
    if name == "latency":
        row = result["trade"]
        if row["status"] != "filled" or row["side"] != 1:
            raise ValueError("Example should be a filled buy, then sell")
        return pick(row, "target_log_bp", "entry_price", "exit_price", "entry_time_ms",
                    "exit_time_ms", "gross_bp", "fee_bp", "net_bp")
    if name == "execution":
        if result["data_status"] != "rounded_paper_tables":
            raise ValueError("Expected Table 5 and Table 9 data")
        if not case:
            audit = result["paper_audit"]
            return dict(pick(audit, "grpo_better_orders", "difference_sum", "top3_difference_sum",
                             "other_difference_sum", "grpo_over_rloo_total_cost_pct"),
                        costs=[audit["methods"][k]["sum_cost"] for k in ("rloo", "grpo")])
        trial = result["quadratic"]
        return dict(pick(trial, "grpo_better_orders", "grpo_over_desk_cost_pct"),
                    costs=[trial["methods"][k]["sum_cost"] for k in ("desk", "grpo")],
                    theta=[trial["methods"][k]["theta"] for k in ("desk", "grpo")])
    if name == "risk":
        exp = result["experiment"]
        return dict(pick(exp, "coverage", "gated_certificate_breach_rate",
                         "gated_loss_budget_breach_rate", "mean_gated_risky_weight"),
                    stress=exp["by_bucket"]["stress"]["coverage"],
                    calm=exp["by_bucket"]["calm"]["coverage"])
    raise ValueError(name)


def compute():
    data = {}
    for name, cases in CASES.items():
        raw = (HERE / (name + ".csv")).read_text(encoding="utf-8-sig").encode()
        if hashlib.sha256(raw).hexdigest() != FIXTURES[name]:
            raise ValueError(f"{name}.csv changed. Keep private runs separate from the public demo.")
        data[name] = []
        for case in cases:
            args = ["benchmarks/" + name + ".py", *case.split(), "--json"]
            raw = subprocess.check_output([sys.executable, "-B", "-I", *args],
                                          cwd=HERE.parent, timeout=30)
            result = metrics(name, case, json.loads(raw))
            data[name].append(dict(command="python " + " ".join(args), **result))
    # Round only this display layer to hide cross-platform libm noise.
    serialized = json.dumps(data, allow_nan=False)
    return json.loads(serialized, parse_float=lambda s: round(float(s), 10))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html", type=Path, help="write new standalone file, never overwrite")
    args = p.parse_args(argv)
    try:
        start, current, end = parts(PAGE.read_text(encoding="utf-8"))
        computed = compute()
        if args.html:
            block = json.dumps(computed, ensure_ascii=True, allow_nan=False, indent=2)
            with args.html.open("x", encoding="utf-8", newline="\n") as f:
                f.write(start + "\n" + block.replace("<", "\\u003c") + "\n" + end)
        elif json.loads(current) != computed:
            raise ValueError("Published scenario results differ from actual CLI output")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        p.error(str(exc))
    action = "Wrote" if args.html else "Verified"
    print(f"{action} {sum(map(len, computed.values()))} scenarios across {len(computed)} papers.")


if __name__ == "__main__":
    main()
