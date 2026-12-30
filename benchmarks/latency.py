"""Offline latency counterexamples. Python 3.10+, standard library only.

Paper numbers are transcribed from arXiv:2611.14117v1, section 6, Table 9.
The quote tape, queue arrivals, and OBI trading rule are synthetic teaching data.
No correlation is converted into PnL. No network or output-file writes occur.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
from typing import TextIO


SAMPLE = Path(__file__).with_name("latency.csv")
COLUMNS = ("ts_ms", "bid", "ask", "bid_size", "ask_size")
PAPER_URL = "https://arxiv.org/html/2611.14117v1"
PAPER_RATE = 247.0


def number(value: float, name: str, *, positive: bool = False) -> float:
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        bound = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {bound}")
    return value


@dataclass(frozen=True)
class Quote:
    ts_ms: float
    bid: float
    ask: float
    bid_size: float
    ask_size: float

    def __post_init__(self) -> None:
        number(self.ts_ms, "ts_ms")
        for name in COLUMNS[1:]:
            number(getattr(self, name), name, positive=True)
        if self.bid > self.ask:
            raise ValueError("crossed book: bid exceeds ask")
        if not math.isfinite(self.bid_size + self.ask_size):
            raise ValueError("total touch size is too large")

    @property
    def microprice(self) -> float:
        # Algebraically equivalent to (bid * Qa + ask * Qb) / (Qa + Qb).
        return self.bid + (self.ask - self.bid) * (
            self.bid_size / (self.bid_size + self.ask_size)
        )

    @property
    def imbalance(self) -> float:
        return (self.bid_size - self.ask_size) / (self.bid_size + self.ask_size)

    def scaled(self, multiplier: float) -> Quote:
        number(multiplier, "spread_multiplier")
        half = (self.ask - self.bid) / 2
        mid = self.bid + half
        return Quote(self.ts_ms, mid - half * multiplier,
                     mid + half * multiplier, self.bid_size, self.ask_size)


def validate_quotes(quotes: list[Quote]) -> None:
    if len(quotes) < 2:
        raise ValueError("at least two quotes are required")
    if any(b.ts_ms <= a.ts_ms for a, b in zip(quotes, quotes[1:])):
        raise ValueError("quote times must be strictly increasing; resolve ties first")


def read_quotes(source: TextIO) -> list[Quote]:
    reader = csv.DictReader(source)
    if reader.fieldnames != list(COLUMNS):
        raise ValueError("CSV header must be " + ",".join(COLUMNS))
    quotes = []
    for line, row in enumerate(reader, 2):
        if None in row or any(row.get(name) is None for name in COLUMNS):
            raise ValueError(f"CSV line {line}: wrong number of fields")
        try:
            quotes.append(Quote(*(float(row[name]) for name in COLUMNS)))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"CSV line {line}: {exc}") from exc
    validate_quotes(quotes)
    return quotes


def quote_at(quotes: list[Quote], ts_ms: float) -> Quote:
    """As-of exchange book, including an event exactly at the requested time.

    The caller must supply a complete, ordered book-update tape. We do not use
    the first *future* quote, interpolate, or extrapolate beyond the last row.
    """
    number(ts_ms, "query time")
    if not quotes or ts_ms < quotes[0].ts_ms or ts_ms > quotes[-1].ts_ms:
        raise ValueError("quote tape does not cover requested time")
    return quotes[bisect_right([q.ts_ms for q in quotes], ts_ms) - 1]


def finite_result(result: dict) -> dict:
    # Also checks deeply nested structures; JSON never emits NaN or Infinity.
    json.dumps(result, allow_nan=False)
    return result


def replay(quotes: list[Quote], *, latency_ms: float = 4.0,
           hold_ms: float = 200.0, signal_ms: float = 0.0,
           fee_bps: float = 0.0, spread_multiplier: float = 1.0,
           quantity: float = 1.0) -> dict:
    validate_quotes(quotes)
    for name, value in (("latency_ms", latency_ms), ("signal_ms", signal_ms),
                        ("fee_bps", fee_bps), ("spread_multiplier", spread_multiplier)):
        number(value, name)
    number(hold_ms, "hold_ms", positive=True)
    number(quantity, "quantity", positive=True)
    scaled = [q.scaled(spread_multiplier) for q in quotes]
    observation = quote_at(scaled, signal_ms)
    if observation.ts_ms != signal_ms:
        raise ValueError("signal_ms must identify an actual post-event quote")
    # Signal sees only this post-event book. Future prices are evaluation only.
    side = (observation.imbalance > 0) - (observation.imbalance < 0)
    # Add decimal millisecond offsets before rounding once to the tape's float
    # representation. 0.3 + 0.6 in binary would incorrectly miss a 0.9 update.
    start, delay, window = (Fraction(str(v)) for v in (signal_ms, latency_ms, hold_ms))
    target = quote_at(scaled, float(start + window))
    entry_ms = float(start + delay)
    exit_ms = float(start + delay + window)
    if exit_ms <= entry_ms or (delay and entry_ms <= signal_ms):
        raise ValueError("quote clock cannot resolve requested time increments")
    entry = quote_at(scaled, entry_ms)
    exit_quote = quote_at(scaled, exit_ms)
    target_log_bp = (math.log(target.microprice) - math.log(observation.microprice)) * 10000
    result = {
        "signal_time_ms": signal_ms, "signal_imbalance": observation.imbalance,
        "side": side, "target_log_bp": target_log_bp,
        "target_direction_correct": bool(side * target_log_bp > 0),
        "latency_ms": latency_ms, "hold_ms": hold_ms, "fee_bps_per_side": fee_bps,
        "spread_multiplier": spread_multiplier, "quantity": quantity,
        "entry_time_ms": entry_ms, "exit_time_ms": exit_ms,
        "entry_quote_time_ms": entry.ts_ms, "exit_quote_time_ms": exit_quote.ts_ms,
        "status": "filled" if side else "no_signal",
    }
    if not side:
        result.update(entry_price=0.0, exit_price=0.0, entry_notional=0.0,
                      gross_bp=0.0, fee_bp=0.0, net_bp=0.0, pnl_quote=0.0,
                      break_even_fee_bps=0.0)
        return finite_result(result)
    if side > 0:
        entry_price, exit_price = entry.ask, exit_quote.bid
        available = min(entry.ask_size, exit_quote.bid_size)
    else:
        entry_price, exit_price = entry.bid, exit_quote.ask
        available = min(entry.bid_size, exit_quote.ask_size)
    if quantity > available:
        raise ValueError("order exceeds displayed touch size; depth replay is required")
    notional = quantity * entry_price
    if not math.isfinite(notional) or notional <= 0:
        raise ValueError("entry notional is outside representable range")
    gross_quote = quantity * side * (exit_price - entry_price)
    fee_quote = quantity * (entry_price + exit_price) * (fee_bps / 10000)
    result.update(
        entry_price=entry_price, exit_price=exit_price, entry_notional=notional,
        gross_bp=gross_quote / notional * 10000,
        fee_bp=fee_quote / notional * 10000,
        net_bp=(gross_quote - fee_quote) / notional * 10000,
        pnl_quote=gross_quote - fee_quote,
        break_even_fee_bps=side * (exit_price - entry_price) / (entry_price + exit_price) * 10000,
    )
    return finite_result(result)


def fifo_queue(*, event_rate: float = 1000.0, events: int = 1000,
               service_ms: float = 1000 / PAPER_RATE, horizon_ms: float = 200.0) -> dict:
    """Uniform synthetic arrivals, one non-preemptive server, no dropped events."""
    for name, value in (("event_rate", event_rate), ("service_ms", service_ms),
                        ("horizon_ms", horizon_ms)):
        number(value, name, positive=True)
    if isinstance(events, bool) or not isinstance(events, int) or not 1 <= events <= 1000000:
        raise ValueError("events must be an integer between 1 and 1000000")
    # For a uniform FIFO, age(i) = service + i * max(service - spacing, 0).
    # Count endpoints without subtracting two large, drifting clock readings.
    service, horizon = (Fraction(str(v)) for v in (service_ms, horizon_ms))
    spacing = 1000 / Fraction(str(event_rate))
    if 1000 / event_rate == service_ms:
        spacing = service
    lag = max(service - spacing, 0)
    max_age = float(service + (events - 1) * lag)
    if service >= horizon:
        expired = events
    elif lag:
        expired = max(0, events - math.ceil((horizon - service) / lag))
    else:
        expired = 0
    return finite_result({
        "event_rate_per_second": event_rate, "events": events,
        "service_ms": service_ms, "horizon_ms": horizon_ms,
        "utilization": event_rate * service_ms / 1000,
        "max_age_ms": max_age, "expired_count": expired,
        "expired_fraction": expired / events,
    })


def paper_arithmetic() -> dict:
    return {
        "source": PAPER_URL, "version": "2611.14117v1", "table": 9,
        "p50_ms": 4.0, "p99_ms": 4.1, "reported_events_per_second": PAPER_RATE,
        "rounded_p50_reciprocal_events_per_second": 1000 / 4.0,
        "reported_rate_implied_service_ms": 1000 / PAPER_RATE,
        "shortest_horizon_ms": 200.0, "p50_horizon_fraction": 4.0 / 200.0,
        "median_event_rate": 199.0, "median_rate_utilization": 199 / PAPER_RATE,
        "burst_event_rate_approx": 1000.0, "burst_rate_utilization": 1000 / PAPER_RATE,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=SAMPLE, help="replacement exchange quote tape")
    parser.add_argument("--latency-ms", type=float, default=4.0, help="total observation-to-entry delay")
    parser.add_argument("--hold-ms", type=float, default=200.0)
    parser.add_argument("--signal-ms", type=float, default=0.0)
    parser.add_argument("--fee-bps", type=float, default=0.0, help="fee on each fill notional")
    parser.add_argument("--spread-multiplier", type=float, default=1.0)
    parser.add_argument("--quantity", type=float, default=1.0)
    parser.add_argument("--event-rate", type=float, default=1000.0, help="synthetic FIFO arrivals/second")
    parser.add_argument("--burst-events", type=int, default=1000)
    parser.add_argument("--service-ms", type=float, default=1000 / PAPER_RATE)
    parser.add_argument("--json", action="store_true", help="one finite JSON summary, no extra stdout")
    args = parser.parse_args(argv)
    try:
        raw = args.csv.read_bytes()
        quotes = read_quotes(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        result = {
            "schema_version": 1,
            "quote_data": "synthetic_default" if args.csv.resolve() == SAMPLE.resolve() else "external_quotes",
            "quote_sha256": hashlib.sha256(raw).hexdigest(),
            "paper": paper_arithmetic(),
            "queue": fifo_queue(event_rate=args.event_rate, events=args.burst_events,
                                service_ms=args.service_ms, horizon_ms=args.hold_ms),
            "trade": replay(quotes, latency_ms=args.latency_ms, hold_ms=args.hold_ms,
                            signal_ms=args.signal_ms, fee_bps=args.fee_bps,
                            spread_multiplier=args.spread_multiplier, quantity=args.quantity),
        }
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True)
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(payload)
    else:
        paper, queue, trade = result["paper"], result["queue"], result["trade"]
        print(f"Paper Table 9: 1000 / 4.0 = {paper['rounded_p50_reciprocal_events_per_second']:.0f}/s; "
              f"reported {PAPER_RATE:.0f}/s; model-only p50 / 200 ms = 2%.")
        print(f"Synthetic FIFO: max age {queue['max_age_ms']:.6f} ms; "
              f"expired {queue['expired_count']}/{queue['events']}.")
        print(f"Quote replay ({result['quote_data']}): target {trade['target_log_bp']:+.6f} log-bp; "
              f"gross {trade['gross_bp']:+.6f} bp; fees {trade['fee_bp']:.6f} bp; "
              f"net {trade['net_bp']:+.6f} bp; {trade['status']}.")
        print("FIFO and trading replay are separate experiments. No FM prediction or real-market PnL is reproduced.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
