"""Record Meteora pool observations and API history into the local store."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from veltrex_meteora.client import MeteoraApiError, MeteoraClient
from veltrex_meteora.models import Candle, VolumeBucket
from veltrex_meteora.scanner import PoolScan, ScanConfig, scan_all
from veltrex_meteora.store import MeteoraStore


@dataclass(frozen=True, slots=True)
class IngestResult:
    pool: str
    recorded: bool
    candles_1h: int = 0
    volume_buckets_24h: int = 0
    errors: tuple[str, ...] = field(default_factory=tuple)


def record_pools(
    client: MeteoraClient,
    store: MeteoraStore,
    addresses: Sequence[str],
    *,
    with_history: bool = False,
    history_days: int = 14,
    now: datetime | None = None,
) -> list[IngestResult]:
    """Fetch and record each pool; one pool failing never aborts the others.

    History (``with_history``) is fetched from the API as-is and merged by timestamp; nothing
    is inferred for ranges the API does not return.
    """
    moment = now or datetime.now(UTC)
    results: list[IngestResult] = []
    for address in addresses:
        errors: list[str] = []
        recorded = False
        candles = buckets = 0
        try:
            snapshot = client.get_pool(address)
            store.record_pool(snapshot)
            recorded = True
        except (MeteoraApiError, ValueError) as exc:
            errors.append(f"pool: {exc}")
        if with_history and recorded:
            start = moment - timedelta(days=history_days)
            try:
                candles = store.merge_candles(
                    address, "1h", client.get_ohlcv_range(address, "1h", start, moment)
                )
                buckets = store.merge_volume(
                    address, "24h", client.get_volume_range(address, "24h", start, moment)
                )
            except (MeteoraApiError, ValueError) as exc:
                errors.append(f"history: {exc}")
        results.append(IngestResult(address, recorded, candles, buckets, tuple(errors)))
    return results


def scan_live(
    client: MeteoraClient,
    store: MeteoraStore,
    *,
    top: int = 30,
    sort_by: str = "volume_24h:desc",
    filter_by: str = "is_blacklisted=false && tvl>50000",
    config: ScanConfig | None = None,
    now: datetime | None = None,
) -> list[PoolScan]:
    """Fetch the candidate pools and their history, record both, and rank them."""
    moment = now or datetime.now(UTC).replace(microsecond=0)
    cfg = config or ScanConfig()
    page = client.list_pools(page_size=top, sort_by=sort_by, filter_by=filter_by)
    for snapshot in page.pools:
        store.record_pool(snapshot)

    def history(address: str) -> tuple[list[Candle], list[VolumeBucket]]:
        try:
            store.merge_candles(
                address,
                "1h",
                client.get_ohlcv_range(address, "1h", moment - timedelta(days=7), moment),
            )
            store.merge_volume(
                address,
                "24h",
                client.get_volume_range(
                    address, "24h", moment - timedelta(days=cfg.history_days), moment
                ),
            )
        except (MeteoraApiError, ValueError):
            pass  # scan with whatever the store already holds; absence lowers coverage
        cutoff = moment - timedelta(days=7)
        return (
            [c for c in store.read_candles(address, "1h") if c.timestamp >= cutoff],
            store.read_volume(address, "24h")[-cfg.history_days :],
        )

    return scan_all(page.pools, history, config=cfg, now=moment)
