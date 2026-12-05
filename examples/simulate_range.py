"""Replay three LP range strategies on a Meteora DLMM pool's recent hourly history.

    python examples/simulate_range.py [POOL_ADDRESS] [DAYS] [--offline]

Default pool: SOL-USDC. Reads public data only (no key, no wallet). Results are SIMULATED and
ESTIMATED: fee share and costs come from the stated assumptions, not from a real position.

Add ``--offline`` to replay the bundled recording (default arguments only, no network);
``--record`` refreshes that recording from the live API.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from veltrex_meteora.lp_market import build_bars, build_pool_spec
from veltrex_meteora.lp_sim import simulate
from veltrex_meteora.lp_strategies import DynamicRebalance, StaticRange, VolatilityRange
from veltrex_meteora.replay import example_client

SOL_USDC = "5rCf1DM8LjKTw4YqhnoLcngyZYeNnQqztScTogYHAS6"
CASSETTE = Path(__file__).resolve().parent / "fixtures" / "simulate_range.json"


def main() -> None:
    live_now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    client, end, args, recorder = example_client(sys.argv[1:], CASSETTE, live_now)
    address = args[0] if args else SOL_USDC
    days = int(args[1]) if len(args) > 1 else 14
    pool = client.get_pool(address)
    warm_start, start = end - timedelta(days=days + 3), end - timedelta(days=days)
    candles = client.get_ohlcv_range(address, "1h", warm_start, end)
    buckets = client.get_volume_range(address, "24h", warm_start - timedelta(days=1), end)
    bars = build_bars(candles, buckets)
    warmup = [b for b in bars if b.timestamp < start]
    window = [b for b in bars if b.timestamp >= start]
    spec = build_pool_spec(pool)
    print(f"{spec.symbol_x}-{spec.symbol_y}, bin step {spec.bin_step}, {len(window)} hourly bars")
    print("SIMULATED, ESTIMATED: not a forecast and not financial advice.\n")
    strategies = [
        StaticRange("static 10 %", Decimal(10)),
        DynamicRebalance("re-centre 5 %", Decimal(5)),
        VolatilityRange("2x volatility"),
    ]
    print(
        f"{'strategy':<16}{'net %':>9}{'hold %':>9}{'vs hold':>9}{'fees':>9}{'costs':>8}"
        f"{'rebal':>7}{'in range':>10}"
    )
    for strategy in strategies:
        r = simulate(spec, window, strategy, warmup=warmup)
        print(
            f"{r.strategy:<16}{r.net_return_pct:>9.2f}{r.hold_return_pct:>9.2f}"
            f"{r.excess_vs_hold_pct:>9.2f}{r.fees_earned:>9.2f}{r.costs_total:>8.2f}"
            f"{r.rebalances:>7}{r.time_in_range_pct:>9.1f}%"
        )
    print(
        "\nCapital 1,000 in the quote token; 'vs hold' compares with holding the starting tokens."
    )
    if recorder:
        recorder.save(CASSETTE, end)


if __name__ == "__main__":
    main()
