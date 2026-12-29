#!/usr/bin/env python3
"""Replay two fixed daily ledgers under a linear transaction fee. No network."""
import argparse
import csv
import datetime as dt
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys

SAMPLE = Path(__file__).resolve().parents[1] / "benchmarks" / "example.csv"
COLUMNS = ["date", "strategy", "gross_bp", "buy_nav", "sell_nav", "short_nav"]


@dataclass(frozen=True)
class Day:
    gross: Fraction  # daily basis points before fees and borrow
    traded: Fraction  # (buy notional + sell notional) / starting NAV
    short: Fraction  # nonnegative short notional / starting NAV


def number(text, *, signed=False):
    if not re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)", text, re.ASCII) or len(text) > 30:
        raise ValueError("Expected a finite decimal number")
    x = Fraction(text)
    if not signed and x < 0:
        raise ValueError("Expected a nonnegative value")
    return x


def read_ledger(stream):
    rows = csv.reader(stream, strict=True)
    if next(rows, None) != COLUMNS:
        raise ValueError("Expected columns: " + ",".join(COLUMNS))
    books = {"A": {}, "B": {}}
    for row in rows:
        try:
            date, name, gross, buy, sell, short = (s.strip() for s in row)
            if name not in books or dt.date.fromisoformat(date).isoformat() != date:
                raise ValueError("Use strategy A or B and ISO dates YYYY-MM-DD")
            if date in books[name]:
                raise ValueError("Duplicate strategy/date")
            books[name][date] = Day(number(gross, signed=True), number(buy) + number(sell), number(short))
        except ValueError as exc:
            raise ValueError(f"CSV line {rows.line_num}: {exc}") from exc
    if books["A"].keys() != books["B"].keys() or len(books["A"]) < 2:
        raise ValueError("A and B require identical trading dates and at least two observations")
    dates = sorted(books["A"])
    return dates, [[book[d] for d in dates] for book in books.values()]


def mean(values):
    return sum(values, Fraction()) / len(values)


@dataclass(frozen=True)
class Replay:
    """Sufficient statistics of the fixed ledger. No assumption of constant volatility."""
    base: Fraction
    volume: Fraction
    var_base: Fraction
    var_volume: Fraction
    cov: Fraction
    # Reject scenarios that wipe out NAV, even if the time average looks healthy.
    max_fee: Fraction | None

    @classmethod
    def from_days(cls, days, annual_borrow_bp):
        if len(days) < 2 or annual_borrow_bp < 0:
            raise ValueError("Invalid sample or annual borrow fee")
        base = [d.gross - d.short * annual_borrow_bp / 252 for d in days]
        traded = [d.traded for d in days]
        if min(base) <= -10000:
            raise ValueError("Daily NAV depleted before transaction fees")
        limit = min(((10000 + r) / v for r, v in zip(base, traded) if v), default=None)
        r0, v0 = mean(base), mean(traded)
        r = [x - r0 for x in base]
        v = [x - v0 for x in traded]

        def cov(x, y):
            return sum(a * b for a, b in zip(x, y)) / (len(x) - 1)

        return cls(r0, v0, cov(r, r), cov(v, v), cov(r, v), limit)

    def at(self, cost):
        if cost < 0 or (self.max_fee is not None and cost >= self.max_fee):
            raise ValueError("Negative fee or daily NAV depleted")
        net = self.base - cost * self.volume
        variance = self.var_base - 2 * cost * self.cov + cost * cost * self.var_volume
        return net, float(net) / math.sqrt(float(variance)) if variance else None


def crossing(a, b):
    """Equal arithmetic daily means only. No Sharpe threshold is implied."""
    if a.volume == b.volume:
        return "all" if a.base == b.base else "parallel"
    fee = (a.base - b.base) / (a.volume - b.volume)
    if fee < 0 or any(x.max_fee is not None and fee >= x.max_fee for x in (a, b)):
        return "outside"
    return fee


def text_result(models, bps, divisor):
    results = [model.at(bps / divisor) for model in models]
    a, b = (r[0] for r in results)
    winner = "A" if a > b else "B" if b > a else "tie"
    print(f"basis={'buy+sell' if divisor == 1 else 'half (diagnostic)'}  mean leader={winner}")
    for name, (avg, sr) in zip("AB", results):
        ratio = "undefined" if sr is None else f"{sr:.6f}"
        print(f"  {name}  net_bp/day={float(avg):.6f}  daily_Sharpe={ratio}")
    x = crossing(*models)
    print("  equal mean at fee_bp=" + (x if isinstance(x, str) else f"{float(x * divisor):.6f}"))


def write_html(path, models, dates, borrow, sample, initial):
    # The visual uses this exact calculation, never a second implementation in JS.
    if initial > 50 or (initial * 4).denominator != 1:
        raise ValueError("For --html use 0–50 bp in 0.25 bp increments")
    grid = []
    for step in range(401):  # 0..50 bp in eighths; full-volume uses every other step
        cost = Fraction(step, 8)
        if any(m.max_fee is not None and cost >= m.max_fee for m in models):
            raise ValueError("Chart includes NAV depletion. Use the CLI with a lower fee")
        pair = [m.at(cost) for m in models]
        delta = pair[0][0] - pair[1][0]
        grid.append([float(pair[0][0]), float(pair[1][0]), pair[0][1], pair[1][1],
                     1 if delta > 0 else -1 if delta < 0 else 0])
    x = crossing(*models)
    data = dict(start=dates[0], end=dates[-1], count=len(dates), borrow=float(borrow),
                sample=sample, initial=float(initial),
                cross=x if isinstance(x, str) else float(x), grid=grid)
    template = Path(__file__).with_name("cost_replay.html").read_text(encoding="utf-8")
    with path.open("x", encoding="utf-8") as out:
        out.write(template.replace("/*DATA*/null", json.dumps(data, allow_nan=False)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=SAMPLE)
    parser.add_argument("--bps", default="12", help="fee per dollar of buys or sells, in bp")
    parser.add_argument("--borrow", default="50", help="annual short fee in bp, divided by 252")
    parser.add_argument("--html", type=Path, help="create a new offline 0–50 bp comparison (0.25 bp steps)")
    args = parser.parse_args(argv)
    try:
        fee, borrow = number(args.bps), number(args.borrow)
        with args.csv.open("r", encoding="utf-8-sig", newline="") as stream:
            dates, ledgers = read_ledger(stream)
        models = [Replay.from_days(days, borrow) for days in ledgers]
        sample = args.csv.resolve() == SAMPLE.resolve()
        print(f"{'SYNTHETIC' if sample else 'CSV'}  {dates[0]}..{dates[-1]}  n={len(dates)}  "
              f"fee_bp={args.bps}  borrow_bp/year={args.borrow}  benchmark=0")
        for divisor in (1, 2):
            text_result(models, fee, divisor)
        if args.html:
            write_html(args.html, models, dates, borrow, sample, fee)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
