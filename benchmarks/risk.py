"""Offline certificate audit. Python 3.10+, standard library only.

Paper table arithmetic is separate from the synthetic scalar experiment.
The latter freezes a calibration snapshot; it is not a replication of PPO,
the daily rolling procedure, or the paper's multi-asset conic projection.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from typing import TextIO

SAMPLE = Path(__file__).with_name("risk.csv")
COLUMNS = ("date", "phase", "bucket", "return", "center", "scale", "proposal", "budget")
PAPER_URL = "https://arxiv.org/html/2611.14699v1"


def finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def valid_alpha(alpha: float) -> None:
    finite(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")


@dataclass(frozen=True)
class Observation:
    date: date
    phase: str
    bucket: str
    realized: float
    center: float
    scale: float
    proposal: float
    budget: float

    def validate(self) -> None:
        if self.phase not in {"calibration", "evaluation"}:
            raise ValueError("phase must be calibration or evaluation")
        if not self.bucket or self.bucket != self.bucket.strip():
            raise ValueError("bucket must be a nonempty name without surrounding spaces")
        for name in ("realized", "center", "scale", "proposal", "budget"):
            finite(getattr(self, name), name)
        if self.realized < -1:
            raise ValueError("simple return must be at least -1")
        if self.scale <= 0:
            raise ValueError("scale must be positive")
        if not 0 <= self.proposal <= 1:
            raise ValueError("proposal must be between 0 and 1")
        if self.budget < 0:
            raise ValueError("budget must be nonnegative")
        self.score()

    def score(self) -> float:
        return finite(abs(self.realized - self.center) / self.scale, "nonconformity score")


def read_rows(source: TextIO) -> list[Observation]:
    reader = csv.DictReader(source)
    if reader.fieldnames != list(COLUMNS):
        raise ValueError("CSV header must be " + ",".join(COLUMNS))
    rows = []
    for line, record in enumerate(reader, 2):
        if None in record or any(value is None for value in record.values()):
            raise ValueError(f"line {line} has missing or extra fields")
        try:
            row = Observation(
                date.fromisoformat(record["date"]), record["phase"], record["bucket"],
                *(float(record[key]) for key in COLUMNS[3:]),
            )
            if row.date.isoformat() != record["date"]:
                raise ValueError("date must use YYYY-MM-DD")
            row.validate()
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"line {line}: {exc}") from exc
        rows.append(row)
    validate_rows(rows)
    return rows


def validate_rows(rows: list[Observation]) -> None:
    if not rows:
        raise ValueError("CSV must contain observations")
    previous = None
    evaluation_started = False
    phases = set()
    for row in rows:
        row.validate()
        if previous is not None and row.date <= previous:
            raise ValueError("dates must be unique and strictly increasing")
        if evaluation_started and row.phase == "calibration":
            raise ValueError("all calibration dates must precede evaluation dates")
        evaluation_started |= row.phase == "evaluation"
        phases.add(row.phase)
        previous = row.date
    if phases != {"calibration", "evaluation"}:
        raise ValueError("both calibration and evaluation rows are required")


def conformal_radius(scores: list[float], alpha: float) -> tuple[float, int]:
    """Eq. 10 rank. Reject n+1 instead of silently clipping it to n."""
    valid_alpha(alpha)
    if not scores:
        raise ValueError("at least one calibration score is required")
    for score in scores:
        if finite(score, "score") < 0:
            raise ValueError("scores must be nonnegative")
    rank = int((Decimal(len(scores) + 1) * (Decimal(1) - Decimal(str(alpha))))
               .to_integral_value(rounding=ROUND_CEILING))
    if rank > len(scores):
        raise ValueError(
            f"rank {rank} exceeds n={len(scores)}; no finite conformal radius; "
            "add calibration data or increase alpha"
        )
    return max(sorted(scores)[rank - 1], 0.005), rank


def select_radius(history: list[Observation], bucket: str, alpha: float,
                  pooled: bool = False) -> tuple[float, int, int, str]:
    """Select from the final 504 calibration rows, never evaluation returns."""
    recent = history[-504:]
    matching = [row.score() for row in recent if row.bucket == bucket]
    if not pooled and len(matching) >= 60:
        selected, mode = matching, "bucket"
    else:
        if len(recent) < 126:
            raise ValueError(
                f"pooled calibration needs 126 historical scores; got {len(recent)} "
                f"with {len(matching)} matching bucket {bucket!r}"
            )
        selected = [row.score() for row in recent]
        mode = "pooled_control" if pooled else "pooled_fallback"
    radius, rank = conformal_radius(selected, alpha)
    return radius, rank, len(selected), mode


def exceeds(value: float, bound: float) -> bool:
    # Allow only relative floating-point roundoff. A zero budget has no slack.
    return value > bound and not math.isclose(
        value, bound, rel_tol=4 * sys.float_info.epsilon, abs_tol=0.0)


def scalar_gate(proposal: float, center: float, scale: float,
                radius: float, budget: float) -> tuple[float, float, float]:
    """Eq. 12 in 1D with only 0<=weight<=1 and a fixed loss budget."""
    for name, value in (("proposal", proposal), ("center", center), ("scale", scale),
                        ("radius", radius), ("budget", budget)):
        finite(value, name)
    if not 0 <= proposal <= 1 or scale <= 0 or radius < 0 or budget < 0:
        raise ValueError("invalid scalar gate inputs")
    unit_loss = finite(-center + radius * scale, "unit certificate loss")
    raw_loss = finite(proposal * unit_loss, "raw certificate loss")
    weight = min(proposal, budget / unit_loss) if raw_loss > budget else proposal
    return weight, raw_loss, finite(weight * unit_loss, "gated certificate loss")


def exact_mcnemar(b: int, c: int) -> Fraction:
    """Two-sided exact binomial McNemar p for discordant paired counts."""
    if any(type(x) is not int or x < 0 for x in (b, c)):
        raise ValueError("discordant counts must be nonnegative integers")
    n = b + c
    if n == 0:
        return Fraction(1)
    return min(Fraction(1), Fraction(2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)), 2**n))


def paper_recalculation() -> dict:
    p = exact_mcnemar(0, 51)
    return {
        "source": PAPER_URL + "#S5.T10", "version": "2611.14699v1",
        "paired_days": 1256, "gated_breaches": 0, "raw_breaches": 51,
        "raw_breach_rate": 51 / 1256, "discordant_gated_only": 0,
        "discordant_raw_only": 51, "exact_mcnemar_p": float(p),
        "exact_mcnemar_fraction": str(p), "gated_vs_hard_p": float(exact_mcnemar(0, 0)),
        "scope": "published-count arithmetic, not an independent backtest",
    }


def rank_check() -> dict:
    """Exact enumeration of exchangeable roles, not a market simulation."""
    outcomes = []
    population = list(range(1, 101))
    for held_out in population:
        radius, _ = conformal_radius([x for x in population if x != held_out], 0.1)
        outcomes.append(held_out <= radius)
    return {"calibration_n": 99, "possible_test_roles": 100, "rank": 90,
            "marginal_coverage": sum(outcomes) / 100,
            "largest_ten_coverage": sum(outcomes[-10:]) / 10,
            "scope": "synthetic uniform random assignment of a held-out role"}


def experiment(rows: list[Observation], alpha: float = 0.1,
               test_scale: float = 1.0, pooled: bool = False) -> dict:
    validate_rows(rows)
    valid_alpha(alpha)
    if finite(test_scale, "test_scale") <= 0:
        raise ValueError("test_scale must be positive")
    history = [row for row in rows if row.phase == "calibration"]
    evaluation = [row for row in rows if row.phase == "evaluation"]
    selected = {bucket: select_radius(history, bucket, alpha, pooled)
                for bucket in sorted({row.bucket for row in evaluation})}
    results = []
    for row in evaluation:
        radius, rank, count, mode = selected[row.bucket]
        realized = finite(row.center + (row.realized - row.center) * test_scale, "scaled return")
        if realized < -1:
            raise ValueError("test_scale would make a simple return less than -1")
        score = finite(abs(realized - row.center) / row.scale, "evaluation score")
        weight, raw_certificate, gated_certificate = scalar_gate(
            row.proposal, row.center, row.scale, radius, row.budget)
        results.append({
            "bucket": row.bucket, "covered": not exceeds(score, radius),
            "raw_certificate_breach": exceeds(raw_certificate, row.budget),
            "gated_certificate_breach": exceeds(gated_certificate, row.budget),
            "raw_loss_budget_breach": exceeds(-row.proposal * realized, row.budget),
            "gated_loss_budget_breach": exceeds(-weight * realized, row.budget),
            "gated_risky_weight": weight,
            "gated_loss": finite(-weight * realized, "gated loss"),
            "intervened": exceeds(row.proposal, weight),
            "fallback": mode == "pooled_fallback",
        })
    n = len(results)
    rate = lambda key: math.fsum(item[key] for item in results) / n
    by_bucket = {}
    for bucket, (radius, rank, count, mode) in selected.items():
        subset = [item for item in results if item["bucket"] == bucket]
        by_bucket[bucket] = {
            "n": len(subset), "coverage": sum(item["covered"] for item in subset) / len(subset),
            "gated_loss_budget_breach_rate": sum(item["gated_loss_budget_breach"] for item in subset) / len(subset),
            "radius": radius, "quantile_rank": rank, "calibration_n": count, "calibration_mode": mode,
        }
    return {
        "calibration_n": len(history[-504:]), "evaluation_n": n,
        "alpha": alpha, "target_coverage": 1 - alpha, "test_scale": test_scale,
        "pooled_control": pooled, "calibration_frozen": True,
        "coverage": rate("covered"),
        "worst_bucket_coverage": min(item["coverage"] for item in by_bucket.values()),
        "raw_certificate_breach_rate": rate("raw_certificate_breach"),
        "gated_certificate_breach_rate": rate("gated_certificate_breach"),
        "raw_loss_budget_breach_rate": rate("raw_loss_budget_breach"),
        "gated_loss_budget_breach_rate": rate("gated_loss_budget_breach"),
        "mean_gated_risky_weight": rate("gated_risky_weight"),
        "mean_gated_loss": rate("gated_loss"), "intervention_rate": rate("intervened"),
        "fallback_rate": rate("fallback"), "by_bucket": by_bucket,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=SAMPLE, help="replacement chronological CSV")
    parser.add_argument("--alpha", type=float, default=0.1, help="miscoverage target, default 0.1")
    parser.add_argument("--test-scale", type=float, default=1.0, help="multiply evaluation residuals only")
    parser.add_argument("--pooled", action="store_true", help="force pooled calibration as a control")
    parser.add_argument("--json", action="store_true", help="finite JSON summary to stdout")
    args = parser.parse_args(argv)
    try:
        with args.csv.open(encoding="utf-8-sig", newline="") as source:
            rows = read_rows(source)
        result = {
            "schema_version": 1,
            "data_kind": "bundled_synthetic" if args.csv.resolve() == SAMPLE.resolve() else "user_supplied",
            "paper_recalculation": paper_recalculation(), "rank_check": rank_check(),
            "experiment": experiment(rows, args.alpha, args.test_scale, args.pooled),
        }
        encoded = json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2)
    except (ValueError, OSError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(encoded)
    else:
        p, exp = result["paper_recalculation"], result["experiment"]
        print(f"Paper Table 10 arithmetic: 51/1256 = {p['raw_breach_rate']:.9%}; exact p = {p['exact_mcnemar_p']:.12g}")
        print(f"Frozen scalar experiment ({result['data_kind']}): coverage {exp['coverage']:.2%}; worst bucket {exp['worst_bucket_coverage']:.2%}")
        print(f"Certificate breaches raw/gated: {exp['raw_certificate_breach_rate']:.2%} / {exp['gated_certificate_breach_rate']:.2%}")
        print(f"Realized loss-budget breaches raw/gated: {exp['raw_loss_budget_breach_rate']:.2%} / {exp['gated_loss_budget_breach_rate']:.2%}")
        print(f"Mean gated risky weight: {exp['mean_gated_risky_weight']:.3%}; fallback {exp['fallback_rate']:.2%}")
        print("This is a formula audit and synthetic counterexample, not a portfolio backtest or a loss guarantee.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
