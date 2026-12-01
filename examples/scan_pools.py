"""Scan the busiest Meteora DLMM pools and rank them by estimated net daily fee yield.

    python examples/scan_pools.py [TOP]

Reads public data only (no key, no wallet). Pools are gated first (blacklist, TVL, age,
unverified token with freeze authority); the rest are ranked on fee yield after estimated
rebalancing costs, not on the provider's APR.
Yields are ESTIMATED from the last 14 days: not a forecast.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

from veltrex_meteora.client import MeteoraClient
from veltrex_meteora.models import Candle, VolumeBucket
from veltrex_meteora.scanner import DEFAULT_CONFIG, scan_all


def main() -> None:
    top = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    client = MeteoraClient()
    now = datetime.now(UTC).replace(microsecond=0)
    page = client.list_pools(
        page_size=top, sort_by="volume_24h:desc", filter_by="is_blacklisted=false && tvl>50000"
    )

    def history(address: str) -> tuple[list[Candle], list[VolumeBucket]]:
        candles = client.get_ohlcv_range(address, "1h", now - timedelta(days=7), now)
        days = DEFAULT_CONFIG.history_days
        return candles, client.get_volume_range(address, "24h", now - timedelta(days=days), now)

    scans = scan_all(page.pools, history, now=now)
    print(f"{len(scans)} pools by 24 h volume, ranked. ESTIMATED: not a forecast.\n")
    print(f"{'pair':<18}{'status':<10}{'net %/day':>10}{'exits/day':>10}  notes")
    for s in scans:
        net = s.estimates.get("net_daily_yield_pct") or "-"
        exits = s.estimates.get("range_exits_per_day") or "-"
        notes = "; ".join(s.exclusions or s.flags)
        print(f"{s.pair[:17]:<18}{s.status:<10}{net:>10}{exits:>10}  {notes}")
    print(
        "\nnet %/day = median fee/TVL minus rebalancing cost on a 1,000 USD position, 10 % range."
    )


if __name__ == "__main__":
    main()
