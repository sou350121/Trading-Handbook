"""Rounded-paper audit and exact quadratic weighting experiment. Python 3.10+."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean


SOURCE = "https://arxiv.org/html/2612.09851v1"
DEFAULT_CSV = Path(__file__).with_suffix(".csv")
PAPER_DATA_SHA256 = "455593441870866206eceb5bdf12e721bd7215b43f2237b08a7ea9e7857c9a10"
FIELDS = ("order", "x", "sigma", "risk_aversion", "eta", "rloo_regret",
          "grpo_regret", "predicted_difference")


def number(value, name, minimum=0.0, strict=False, maximum=1e6):
    """Restrict the numerical domain; reject non-finite and bool inputs."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not bool")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if (not math.isfinite(value) or value > maximum or
            (value <= minimum if strict else value < minimum)):
        boundary = ">" if strict else ">="
        raise ValueError(f"{name} must be finite, {boundary} {minimum} and <= {maximum}")
    return value


def load_orders(path):
    raw = Path(path).read_bytes()
    canonical = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    reader = csv.DictReader(io.StringIO(canonical))
    if reader.fieldnames != list(FIELDS):
        raise ValueError("CSV header must be " + ",".join(FIELDS))
    orders, seen = [], set()
    for line, row in enumerate(reader, 2):
        if None in row or any(v is None or not v.strip() for v in row.values()):
            raise ValueError(f"CSV row {line} has missing or extra fields")
        order = row["order"].strip()
        if order in seen:
            raise ValueError(f"duplicate order {order}")
        seen.add(order)
        parsed = {"order": order}
        for field in FIELDS[1:]:
            parsed[field] = number(row[field], f"row {line} {field}",
                                   minimum=-1e6 if field == "predicted_difference" else 0,
                                   strict=field in ("x", "eta"))
        orders.append(parsed)
    if len(orders) < 2:
        raise ValueError("CSV needs at least two orders")
    return orders, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ac_schedule(order, periods=20, horizon=1.0):
    """Equation 2, using a stable sinh ratio and the exact discrete kappa."""
    if isinstance(periods, bool) or not isinstance(periods, int) or periods < 2:
        raise ValueError("periods must be an integer >= 2")
    horizon = number(horizon, "horizon", strict=True)
    x = number(order["x"], "x", strict=True)
    sigma = number(order["sigma"], "sigma")
    risk = number(order["risk_aversion"], "risk_aversion")
    eta = number(order["eta"], "eta", strict=True)
    tau = horizon / periods
    kappa = 2 * math.asinh(0.5 * tau * sigma * math.sqrt(risk / eta)) / tau
    if kappa * horizon < 1e-8:
        holdings = [x * (1 - k / periods) for k in range(periods + 1)]
    else:
        denominator = -math.expm1(-2 * kappa * horizon)
        holdings = [x * math.exp(-kappa * k * tau) *
                    (-math.expm1(-2 * kappa * (horizon - k * tau))) / denominator
                    for k in range(periods + 1)]
    holdings[0], holdings[-1] = x, 0.0
    return holdings


def ac_cost(order, holdings, horizon=1.0):
    tau = horizon / (len(holdings) - 1)
    impact = order["eta"] / tau * math.fsum(
        (before - after) ** 2 for before, after in zip(holdings, holdings[1:]))
    risk = order["risk_aversion"] * order["sigma"] ** 2 * tau * math.fsum(
        x * x for x in holdings[1:-1])
    return impact + risk


def correlation(x, y):
    """Return null for an undefined coefficient, never NaN."""
    dx = [v - fmean(x) for v in x]
    dy = [v - fmean(y) for v in y]
    denominator = math.sqrt(math.fsum(v*v for v in dx) * math.fsum(v*v for v in dy))
    return math.fsum(a*b for a, b in zip(dx, dy)) / denominator if denominator else None


def audit(orders):
    rows = []
    for order in orders:
        ideal = ac_cost(order, ac_schedule(order))
        rows.append({**order, "ideal_cost": ideal,
                     "realized_difference": order["grpo_regret"] - order["rloo_regret"]})
    ideal_total = math.fsum(row["ideal_cost"] for row in rows)
    methods = {}
    for name in ("rloo", "grpo"):
        regret = math.fsum(row[name + "_regret"] for row in rows)
        methods[name] = {
            "mean_regret": regret / len(rows), "sum_regret": regret,
            "sum_cost": ideal_total + regret,
            "book_above_ideal_pct": 100 * regret / ideal_total,
            "mean_order_above_ideal_pct": 100 * fmean(
                row[name + "_regret"] / row["ideal_cost"] for row in rows)}
    top = sorted(rows, key=lambda r: r["realized_difference"], reverse=True)[:3]
    excluded = {row["order"] for row in top}
    rest = [row for row in rows if row["order"] not in excluded]
    realized = [row["realized_difference"] for row in rows]
    return {
        "orders": len(rows), "ideal_sum_cost": ideal_total, "methods": methods,
        "grpo_better_orders": sum(v < 0 for v in realized),
        "grpo_worse_orders": sum(v > 0 for v in realized),
        "tied_orders": sum(v == 0 for v in realized),
        "grpo_over_rloo_total_cost_pct": 100 * (
            methods["grpo"]["sum_cost"] / methods["rloo"]["sum_cost"] - 1),
        "difference_sum": math.fsum(realized),
        "predicted_difference_mean": fmean(row["predicted_difference"] for row in rows),
        "prediction_correlation": correlation(
            [row["predicted_difference"] for row in rows], realized),
        "prediction_sign_disagreement_ids": [row["order"] for row in rows
            if row["predicted_difference"] * row["realized_difference"] < 0],
        "correlation_excluding_top3": correlation(
            [row["predicted_difference"] for row in rest],
            [row["realized_difference"] for row in rest]) if len(rest) >= 2 else None,
        "top3_order_ids": [row["order"] for row in top],
        "top3_difference_sum": math.fsum(row["realized_difference"] for row in top),
        "other_difference_sum": math.fsum(row["realized_difference"] for row in rest),
        "top3_ideal_cost_share_pct": 100 * math.fsum(row["ideal_cost"] for row in top) / ideal_total,
        "rows": rows}


def toy_inputs(targets, scales, s, epsilon, noise):
    if len(targets) != len(scales) or len(targets) < 2:
        raise ValueError("targets and scales need matching lengths of at least two")
    targets = [number(v, "target", minimum=-100, maximum=100) for v in targets]
    scales = [number(v, "scale", minimum=1e-6) for v in scales]
    s = number(s, "s", minimum=1e-6, maximum=100)
    epsilon = number(epsilon, "epsilon")
    noise = number(noise, "noise")
    return targets, scales, s, epsilon, noise


def reward_sd(theta, target, scale, s, noise=0.0):
    # noise is independent, zero-mean reward noise in model cost units.
    return math.hypot(scale * s * math.hypot(2 * (theta - target), math.sqrt(2) * s), noise)


def normalized_cost_direction(theta, targets, scales, s, epsilon=0.0, noise=0.0):
    # The reward update has the opposite sign. Do not differentiate the denominator.
    return fmean(2 * a * (theta - c) / (reward_sd(theta, c, a, s, noise) + epsilon)
                 for c, a in zip(targets, scales))


def normalized_root(targets, scales, s, epsilon=0.0, noise=0.0):
    # Each d/sqrt(A*d*d+B), or d/(sqrt(A*d*d+B)+epsilon), is increasing.
    low, high = min(targets), max(targets)
    for _ in range(160):
        mid = (low + high) / 2
        if mid == low or mid == high:
            break
        direction = normalized_cost_direction(mid, targets, scales, s, epsilon, noise)
        if direction > 0:
            high = mid
        elif direction < 0:
            low = mid
        else:
            return mid
    return (low + high) / 2


def quadratic_experiment(targets, scales, s=0.05, epsilon=0.0, noise=0.0):
    targets, scales, s, epsilon, noise = toy_inputs(targets, scales, s, epsilon, noise)
    desk = math.fsum(a*c for a, c in zip(scales, targets)) / math.fsum(scales)
    unit = fmean(targets)
    grpo = normalized_root(targets, scales, s, epsilon, noise)
    methods = {}
    for name, theta in (("desk", desk), ("scale_adjusted", unit),
                        ("grpo", grpo), ("book_common", desk)):
        costs = [a * ((theta-c)**2 + s*s) for c, a in zip(targets, scales)]
        methods[name] = {
            "theta": theta, "sum_cost": math.fsum(costs),
            "mean_cost": fmean(costs),
            "mean_scale_adjusted_cost": fmean(cost/a for cost, a in zip(costs, scales)),
            "per_order_costs": costs,
            "desk_cost_gradient": fmean(2*a*(theta-c) for c, a in zip(targets, scales)),
            "grpo_cost_direction": normalized_cost_direction(
                theta, targets, scales, s, epsilon, noise)}
    differences = [g-d for g, d in zip(methods["grpo"]["per_order_costs"],
                                       methods["desk"]["per_order_costs"])]
    compromise = math.fsum(a * (desk-c)**2 for c, a in zip(targets, scales))
    extra = math.fsum(differences)
    return {
        "targets": targets, "scales": scales, "s": s, "epsilon": epsilon,
        "noise": noise, "methods": methods,
        "grpo_over_desk_cost_pct": 100 * (methods["grpo"]["sum_cost"] /
                                         methods["desk"]["sum_cost"] - 1),
        "grpo_better_orders": sum(d < -1e-12 for d in differences),
        "grpo_minus_desk_per_order_cost": differences,
        "irreducible_exploration_sum_cost": s*s*math.fsum(scales),
        "desk_compromise_cost": compromise,
        "grpo_extra_cost": extra,
        "extra_over_compromise_ratio": extra / compromise if compromise else None,
        "two_order_corollary_ratio": ((scales[0]-scales[1])**2 /
            (4*scales[0]*scales[1])) if len(targets) == 2 and targets[0] != targets[1]
            and epsilon == 0 and noise == 0 else None,
        "grpo_root_residual": abs(methods["grpo"]["grpo_cost_direction"])}


def vector(value):
    try:
        return [float(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated numbers") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--targets", type=vector, default=[0.0, 1.0, 5.0])
    parser.add_argument("--scales", type=vector, default=[1.0, 1.0, 1.0])
    parser.add_argument("--s", type=float, default=0.05)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        orders, digest = load_orders(args.csv)
        result = {"source": SOURCE, "schema_version": 1,
                  "csv_sha256": digest,
                  "csv_hash_normalization": "UTF-8, remove BOM, normalize CRLF/CR to LF",
                  "data_status": "rounded_paper_tables" if digest == PAPER_DATA_SHA256
                  else "user_data_not_paper_reproduction",
                  "cost_unit": "model_units_not_dollars_or_bp",
                  "paper_audit": audit(orders),
                  "quadratic": quadratic_experiment(
                      args.targets, args.scales, args.s, args.epsilon, args.noise)}
        encoded = json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2)
    except (OSError, UnicodeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        parser.error(str(exc))
    if args.json:
        print(encoded)
    else:
        paper, toy = result["paper_audit"], result["quadratic"]
        label = "Rounded-table audit" if result["data_status"] == "rounded_paper_tables" else "User-data audit"
        print(f"{label}; model units, not dollars or bp.")
        print(f"Mean regret RLOO={paper['methods']['rloo']['mean_regret']:.8f}, "
              f"GRPO={paper['methods']['grpo']['mean_regret']:.8f}; "
              f"GRPO improves {paper['grpo_better_orders']}/{paper['orders']} orders.")
        print(f"Ratio of reconstructed total costs: GRPO/RLOO - 1 = "
              f"{paper['grpo_over_rloo_total_cost_pct']:.6f}% (not a bootstrap CI).")
        print("Quadratic experiment; exact large-group direction, no RL training.")
        for name, values in toy["methods"].items():
            print(f"{name:14s} theta={values['theta']:.8f} "
                  f"sum_cost={values['sum_cost']:.8f} "
                  f"mean_scale_adjusted_cost={values['mean_scale_adjusted_cost']:.8f}")
        print(f"GRPO excess total cost vs desk={toy['grpo_over_desk_cost_pct']:.6f}%; "
              f"root residual={toy['grpo_root_residual']:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
