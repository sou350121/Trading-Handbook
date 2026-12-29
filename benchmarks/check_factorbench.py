#!/usr/bin/env python3
"""Optional offline accounting probe; neither a market backtest nor paper reproduction.

Supply the original backtest.py yourself. No downloads, provider calls, or source
changes occur. Only the pinned bytes (allowing CRLF to LF) may execute. pandas
and numpy must already be installed; they are imported only after the hash check.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import sys
import types


COMMIT = "936595160bd75a2924aebcb792d96624d88e1ce8"
SHA256 = "18ebb49ffb0a8ba344d2b5cb058dd30e3bccc3922df355dad516900a781d2bf8"
PERMALINK = (
    "https://github.com/ZhuoHan1998/FactorBench-Release/blob/"
    f"{COMMIT}/factor_bench/portfolio/backtest.py"
)


class ProbeFailure(Exception):
    """An input or accounting expectation failed."""


def checked_source(path: Path) -> bytes:
    # Bound the read, then use these same verified bytes; never re-open on import.
    with path.open("rb") as handle:
        raw = handle.read(65537)
    if len(raw) > 65536:
        raise ProbeFailure("source exceeds the pinned file's size bound")
    normalized = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(normalized).hexdigest() != SHA256:
        raise ProbeFailure("SHA-256 mismatch; source was not executed")
    return normalized


def close(label: str, actual: float, expected: float) -> None:
    # Explicit exceptions still check every expectation under python -O.
    if not math.isfinite(float(actual)) or not math.isclose(
        float(actual), expected, rel_tol=1e-10, abs_tol=1e-12
    ):
        raise ProbeFailure(f"{label}: got {actual!r}, expected {expected!r}")


def run_probe(source: bytes) -> None:
    try:
        import numpy as np
        import pandas as pd
    except ImportError as exc:
        raise ProbeFailure("optional probe requires installed pandas and numpy") from exc

    # dataclasses resolves annotations through sys.modules. No upstream folder
    # is added to sys.path and no .pyc is written for the supplied source.
    name = "_factorbench_pinned_accounting_probe"
    module = types.ModuleType(name)
    sys.modules[name] = module
    try:
        exec(compile(source, PERMALINK, "exec"), module.__dict__)
        dates = pd.date_range("2025-01-06", periods=4, freq="B")
        scores = pd.DataFrame(
            {"A": [2.0, 0.0, 2.0, 2.0], "B": [1.0, 2.0, 1.0, 1.0]},
            index=dates,
        )
        zeros = pd.DataFrame(0.0, index=dates, columns=["A", "B"])

        def config(**overrides):
            values = dict(
                rebalance_days=20, cost_bps=0.0, quantile=0.5,
                min_names=1, borrow_bps_per_year=0.0,
            )
            values.update(overrides)
            return module.BacktestConfig(**values)

        # Four dates: t=0 signal enters at t=2; t=1 rotation enters at t=3.
        book = module.backtest(
            scores, zeros, config(rebalance_days=1, cost_bps=10.0)
        )
        close("entry turnover", book.iloc[2].turnover, 0.5)
        close("entry cost", book.iloc[2].trade_cost, 0.0005)
        close("entry net", book.iloc[2].net, -0.0005)
        print("PASS entry: upstream 5 bp; literal 10 bp per traded dollar gives 10 bp")
        close("rotation turnover", book.iloc[3].turnover, 1.0)
        close("rotation cost", book.iloc[3].trade_cost, 0.001)
        close("rotation net", book.iloc[3].net, -0.001)
        print("PASS rotation: upstream 10 bp; sell 100% + buy 100% gives 20 bp")

        book = module.backtest(
            scores, zeros, config(borrow_bps_per_year=50.0), "long_short"
        )
        daily_borrow = 0.005 * 0.5 / 252
        close("pre-entry borrow", book.iloc[1].borrow_cost, 0.0)
        for row in (2, 3):
            close(f"borrow day {row}", book.iloc[row].borrow_cost, daily_borrow)
            close(f"borrow net day {row}", book.iloc[row].net, -daily_borrow)
        print(f"PASS borrow: 50 bp/year on 50% short = {daily_borrow * 10000:.9f} bp/day")

        returns = zeros.copy()
        returns.loc[dates[1], "A"] = 0.2
        returns.loc[dates[2], "A"] = 0.1
        book = module.backtest(scores, returns, config())
        close("signal day return", book.iloc[0].gross, 0.0)
        close("next day return", book.iloc[1].gross, 0.0)
        close("first earned return", book.iloc[2].gross, 0.1)
        print("PASS lag: close-t signal first earns r[t+2] at execution_lag=1")

        scores3 = pd.DataFrame(
            {"A": [3.0] * 4, "B": [2.0] * 4, "C": [1.0] * 4}, index=dates
        )
        returns3 = pd.DataFrame(0.0, index=dates, columns=["A", "B", "C"])
        returns3.loc[dates[2:], "A"] = 0.1
        book = module.backtest(scores3, returns3, config(quantile=2 / 3))
        close("long-only first return", book.iloc[2].gross, 0.05)
        close("long-only drift", book.iloc[3].gross, (0.55 / 1.05) * 0.1)
        close("long-only drift has no trade", book.iloc[3].turnover, 0.0)
        print("PASS long-only drift: next return 5.238095238%, no scheduled trade")

        returns = zeros.copy()
        returns.loc[dates[2], :] = 0.1
        returns.loc[dates[3], "A"] = 0.1
        book = module.backtest(scores, returns, config(), "long_short")
        close("long-short equal rise", book.iloc[2].gross, 0.0)
        close("upstream gross re-normalization", book.iloc[3].gross_exposure, 1.0)
        close("upstream next return", book.iloc[3].gross, 0.05)
        close("no billed rebalancing", book.iloc[3].turnover, 0.0)
        # Initial cash=1, positions=+0.5/-0.5. Both rise 10%: NAV remains 1,
        # positions become +0.55/-0.55. Without trades next A-only rise earns .055.
        ledger_nav = 1.0 + 0.55 - 0.55
        ledger_return = 0.55 * 0.1 / ledger_nav
        close("fixed-share ledger", ledger_return, 0.055)
        print("PASS long-short drift: upstream 5.0%; fixed-share NAV ledger 5.5%")
        print(f"PASS 6 synthetic probes (numpy {np.__version__}, pandas {pd.__version__})")
        print("Boundary: observed code conventions; no corrected paper ranking or market result.")
    finally:
        sys.modules.pop(name, None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backtest_path", type=Path, help="user-supplied pinned upstream backtest.py")
    args = parser.parse_args(argv)
    try:
        source = checked_source(args.backtest_path)
        print(f"Verified SHA-256 {SHA256}")
        print(f"Source: {PERMALINK}")
        run_probe(source)
    except (ProbeFailure, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
