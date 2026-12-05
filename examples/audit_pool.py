"""Audit a Meteora DLMM pool's hourly history before trusting it for a backtest.

    python examples/audit_pool.py [POOL_ADDRESS] [DAYS] [--offline]

Default pool: SOL-USDC. Fetches the last DAYS of hourly candles and daily volume from the public
Data API and checks coverage, gaps, timestamp alignment, hourly-vs-daily volume reconciliation and
pool activity. Every gap is re-asked from the source to tell a collection failure from an hour the
source itself does not have. A missing bar is never filled.

Add ``--offline`` to replay the bundled recording (default arguments only, no network);
``--record`` refreshes that recording from the live API.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from veltrex_meteora.data_quality import HOUR, Gap, evaluate
from veltrex_meteora.replay import example_client

SOL_USDC = "5rCf1DM8LjKTw4YqhnoLcngyZYeNnQqztScTogYHAS6"
CASSETTE = Path(__file__).resolve().parent / "fixtures" / "audit_pool.json"


def main() -> None:
    live_now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    client, end, args, recorder = example_client(sys.argv[1:], CASSETTE, live_now)
    address = args[0] if args else SOL_USDC
    days = int(args[1]) if len(args) > 1 else 14
    pool = client.get_pool(address)
    start = end - timedelta(days=days)
    candles = client.get_ohlcv_range(address, "1h", start, end)
    buckets = client.get_volume_range(address, "24h", start - timedelta(days=1), end)

    def source_gap_hours(gap: Gap) -> list[datetime]:
        again = client.get_ohlcv_range(address, "1h", gap.first_missing, gap.last_missing + HOUR)
        return [c.timestamp for c in again]

    audit = evaluate(
        address, pool.pair(), pool.config.bin_step, candles, buckets, pool.tvl or 0,
        start, end, source_gap_hours,
    )  # fmt: skip
    c = audit.coverage
    print(
        f"{audit.pair}, bin step {audit.bin_step}, {start:%Y-%m-%d %H:%M} to {end:%m-%d %H:%M} UTC"
    )
    print(
        f"hourly bars {c.present}/{c.expected} ({c.coverage_pct:.2f} %), gaps {len(c.gaps)}, "
        f"longest {c.longest_gap_hours} h, zero-volume bars {c.zero_volume_bars}"
    )
    for f in audit.findings:
        print(f"  gap {f.gap.first_missing:%m-%d %H:00} +{f.gap.hours} h: {f.label}")
    recon = [r.mismatch_pct for r in audit.reconciliation]
    if recon:
        print(
            f"volume reconciliation: {len(recon)} days, worst {max(recon):.3f} % "
            f"(limit {audit.thresholds.max_day_volume_mismatch_pct} %)"
        )
        for r in audit.reconciliation:
            if r.mismatch_pct > audit.thresholds.max_day_volume_mismatch_pct:
                print(f"  {r.day}: hourly sum {r.hourly_sum:.0f} vs daily {r.source_daily:.0f}")
    a = audit.activity
    print(f"median daily fees / TVL: {a.median_daily_fee_to_tvl_pct:.4f} % over {a.days} days\n")
    for name, ok in audit.checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    verdict = "ELIGIBLE" if audit.eligible else "NOT ELIGIBLE"
    print(f"\n{verdict} for a confirmatory study under the default thresholds.")
    if recorder:
        recorder.save(CASSETTE, end)


if __name__ == "__main__":
    main()
