"""Local, append-only store for recorded Meteora observations.

Layout under the data directory (``root``):

    pools/<address>.jsonl       one PoolSnapshot per line, label RECORDED, in recording order
    history/<address>/<kind>.json   API history (ohlcv-<tf> / volume-<tf>) merged by timestamp

Point-in-time snapshots are the only way to build a TVL / volume history of our own: the API offers
no historical TVL, so absence before the first recording is reported as missing, never filled.

Crash safety: a snapshot is one ``write`` + ``fsync`` of a single line. A crash can leave a torn
LAST line; readers skip an unparsable last line and raise for corruption anywhere else (the same
rule as the paper runtime journals).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from veltrex_meteora.addresses import validate_public_key
from veltrex_meteora.models import Candle, PoolSnapshot, VolumeBucket, parse_iso


class StoreCorruptError(ValueError):
    pass


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


class MeteoraStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _pool_file(self, address: str) -> Path:
        return self.root / "pools" / f"{validate_public_key(address)}.jsonl"

    # -- pool snapshots ------------------------------------------------------------------------

    def record_pool(self, snapshot: PoolSnapshot) -> None:
        """Append ``snapshot`` as RECORDED; never go backwards or double-record an observation."""
        path = self._pool_file(snapshot.address)
        last = self.latest_pool(snapshot.address)
        if last is not None and last.fetched_at >= snapshot.fetched_at:
            return  # never go backwards or double-record the same observation
        line = json.dumps(replace(snapshot, label="RECORDED").to_dict(), sort_keys=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def iter_pool(self, address: str) -> Iterator[PoolSnapshot]:
        path = self._pool_file(address)
        if not path.is_file():
            return
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                yield PoolSnapshot.from_dict(json.loads(line))
            except (ValueError, KeyError, TypeError) as exc:
                if index == len(lines) - 1:
                    return  # torn last line from a crash
                raise StoreCorruptError(f"{path.name}: line {index + 1} unreadable: {exc}") from exc

    def latest_pool(self, address: str) -> PoolSnapshot | None:
        snapshots = list(self.iter_pool(address))
        return snapshots[-1] if snapshots else None

    def recorded_pools(self) -> list[str]:
        folder = self.root / "pools"
        return sorted(p.stem for p in folder.glob("*.jsonl")) if folder.is_dir() else []

    # -- API history ---------------------------------------------------------------------------

    def _history_file(self, address: str, kind: str) -> Path:
        return self.root / "history" / validate_public_key(address) / f"{kind}.json"

    def _read_history(self, address: str, kind: str) -> dict[str, dict[str, str]]:
        path = self._history_file(address, kind)
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise StoreCorruptError(f"{path}: {exc}") from exc
        rows = data.get("rows") if isinstance(data, dict) else None
        if not isinstance(rows, dict):
            raise StoreCorruptError(f"{path}: no rows object")
        return rows

    def merge_candles(self, address: str, timeframe: str, candles: list[Candle]) -> int:
        """Merge by timestamp (newer fetch replaces); returns the number of stored candles."""
        kind = f"ohlcv-{timeframe}"
        rows = self._read_history(address, kind)
        for c in candles:
            rows[_iso(c.timestamp)] = {
                "open": str(c.open), "high": str(c.high), "low": str(c.low),
                "close": str(c.close), "volume": str(c.volume),
            }  # fmt: skip
        self._write_history(address, kind, rows, label="API_HISTORICAL")
        return len(rows)

    def merge_volume(self, address: str, timeframe: str, buckets: list[VolumeBucket]) -> int:
        kind = f"volume-{timeframe}"
        rows = self._read_history(address, kind)
        for b in buckets:
            rows[_iso(b.timestamp)] = {
                "volume": str(b.volume), "fees": str(b.fees), "protocol_fees": str(b.protocol_fees),
            }  # fmt: skip
        self._write_history(address, kind, rows, label="API_HISTORICAL")
        return len(rows)

    def _write_history(self, address: str, kind: str, rows: dict[str, Any], *, label: str) -> None:
        body = {"label": label, "rows": dict(sorted(rows.items()))}
        _atomic_write(self._history_file(address, kind), json.dumps(body, sort_keys=True))

    def read_candles(self, address: str, timeframe: str) -> list[Candle]:
        rows = self._read_history(address, f"ohlcv-{timeframe}")
        return [
            Candle(
                parse_iso(ts), Decimal(r["open"]), Decimal(r["high"]), Decimal(r["low"]),
                Decimal(r["close"]), Decimal(r["volume"]),
            )
            for ts, r in sorted(rows.items())
        ]  # fmt: skip

    def read_volume(self, address: str, timeframe: str) -> list[VolumeBucket]:
        rows = self._read_history(address, f"volume-{timeframe}")
        return [
            VolumeBucket(
                parse_iso(ts), Decimal(r["volume"]), Decimal(r["fees"]), Decimal(r["protocol_fees"])
            )
            for ts, r in sorted(rows.items())
        ]
