"""Read-only client for the official Meteora DLMM Data API.

Base URL ``https://dlmm.datapi.meteora.ag`` -- public, no key, 30 requests/s documented limit
(https://docs.meteora.ag/developer-guides/dlmm/api-reference/overview.md). Only HTTP GET is ever
issued; the transport has no method to send a body, a header with credentials or a non-GET verb.

Stdlib ``urllib`` only; tests inject a fake ``Transport`` so the
test session never opens a socket. JSON is parsed with ``parse_float=Decimal`` so no binary float
enters a money path.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol

from veltrex_meteora.addresses import validate_public_key
from veltrex_meteora.models import (
    Candle,
    MeteoraDataError,
    PoolSnapshot,
    VolumeBucket,
    parse_candles,
    parse_pool,
    parse_volume_buckets,
)

BASE_URL = "https://dlmm.datapi.meteora.ag"
TIMEFRAMES = ("5m", "30m", "1h", "2h", "4h", "12h", "24h")
#: ``sort_by`` grammar from the official /pools reference: ``<field>:<asc|desc>`` where a windowed
#: metric is ``<metric>_<window>`` (volume_24h, fee_1h, fee_tvl_ratio_24h, apr_24h).
POOL_SORT_FIELDS = ("tvl", "fee_pct", "bin_step", "pool_created_at", "farm_apy")
POOL_SORT_METRICS = ("volume", "fee", "fee_tvl_ratio", "apr")
SORT_WINDOWS = ("5m", "30m", "1h", "2h", "4h", "12h", "24h")


def _check_sort(sort_by: str) -> None:
    field_name, _, direction = sort_by.partition(":")
    metric, _, window = field_name.rpartition("_")
    windowed = metric in POOL_SORT_METRICS and window in SORT_WINDOWS
    if direction not in ("asc", "desc") or not (windowed or field_name in POOL_SORT_FIELDS):
        raise ValueError(f"unsupported sort_by {sort_by!r}; use e.g. volume_24h:desc or tvl:desc")


MAX_PAGE_SIZE = 1000

#: Politeness bound: well under the documented 30 req/s.
MIN_REQUEST_INTERVAL_MS = 150
MAX_ATTEMPTS = 3

#: Seconds per candle for each timeframe.
TIMEFRAME_SECONDS = {
    "5m": 300,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "12h": 43200,
    "24h": 86400,
}
#: EMPIRICAL (2026-10-20, not documented): a request spanning 91 buckets succeeded and one spanning
#: 121 failed with "time range too large". Range helpers chunk to stay safely below that.
MAX_BUCKETS_PER_REQUEST = 80


class MeteoraApiError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class Transport(Protocol):
    def get_json(self, url: str) -> tuple[int, Mapping[str, str], Any]: ...


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect could leave the locked host: it is returned as an error status, never followed."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused: {msg}", headers, fp)


_OPENER = urllib.request.build_opener(_RefuseRedirect)


class UrllibTransport:
    """Real HTTP GET transport. Cannot send a request body or credentials; never follows a
    redirect."""

    def __init__(self, timeout: int = 20, user_agent: str = "veltrex-meteora/0.2 research") -> None:
        self._timeout = timeout
        self._user_agent = user_agent

    def get_json(self, url: str) -> tuple[int, Mapping[str, str], Any]:
        status, headers, body = self.get_raw(url)
        if status < 400:  # urllib returned it: the body must be JSON
            return status, headers, _loads(body)
        return status, headers, _loads(body or b"null", tolerant=True)

    def get_raw(self, url: str) -> tuple[int, Mapping[str, str], bytes]:
        """The response body as received, so it can be recorded byte for byte."""
        if not url.startswith(BASE_URL + "/"):
            raise MeteoraApiError(f"refusing to fetch outside {BASE_URL}")
        request = urllib.request.Request(
            url,
            method="GET",
            headers={"User-Agent": self._user_agent, "Accept": "application/json"},
        )
        try:
            with _OPENER.open(request, timeout=self._timeout) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers), exc.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise MeteoraApiError(f"network error: {exc}") from exc


def _loads(body: bytes, *, tolerant: bool = False) -> Any:
    try:
        return json.loads(body, parse_float=Decimal)
    except ValueError:
        if tolerant:
            return None
        raise MeteoraApiError("response is not JSON") from None


def _now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


@dataclass(frozen=True, slots=True)
class PoolPage:
    total: int
    pages: int
    page: int
    page_size: int
    pools: tuple[PoolSnapshot, ...]
    fetched_at: datetime
    source_url: str


class MeteoraClient:
    def __init__(
        self,
        transport: Transport | None = None,
        *,
        now: Callable[[], datetime] = _now,
        sleep: Callable[[float], None] = time.sleep,
        min_interval_ms: int = MIN_REQUEST_INTERVAL_MS,
    ) -> None:
        self._transport: Transport = transport or UrllibTransport()
        self._now = now
        self._sleep = sleep
        self._min_interval_ms = min_interval_ms
        self._last_request_ns = 0

    # -- plumbing ------------------------------------------------------------------------------

    def _throttle(self) -> None:
        wait_ms = self._min_interval_ms - (time.monotonic_ns() - self._last_request_ns) // 1_000_000
        if self._last_request_ns and wait_ms > 0:
            self._sleep(wait_ms / 1000)
        self._last_request_ns = time.monotonic_ns()

    def _get(self, path: str, query: Mapping[str, str | int] | None = None) -> tuple[Any, str]:
        url = BASE_URL + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        last: MeteoraApiError | None = None
        for attempt in range(MAX_ATTEMPTS):
            self._throttle()
            status, headers, payload = self._transport.get_json(url)
            if status == 200:
                return payload, url
            message = payload.get("message") if isinstance(payload, Mapping) else None
            last = MeteoraApiError(
                f"HTTP {status} for {path}: {message or 'no message'}", status=status
            )
            if status != 429 and status < 500:
                raise last
            retry_after = headers.get("Retry-After") or headers.get("retry-after")
            delay_s = (
                int(retry_after) if retry_after and retry_after.isdigit() else 2 ** (attempt + 1)
            )
            self._sleep(min(delay_s, 30))
        assert last is not None
        raise last

    # -- pools ---------------------------------------------------------------------------------

    def list_pools(
        self,
        *,
        page: int = 1,
        page_size: int = 50,
        query: str | None = None,
        sort_by: str | None = None,
        filter_by: str | None = None,
    ) -> PoolPage:
        if not 1 <= page_size <= MAX_PAGE_SIZE:
            raise ValueError(f"page_size must be 1..{MAX_PAGE_SIZE}")
        params: dict[str, str | int] = {"page": page, "page_size": page_size}
        if query:
            params["query"] = query
        if sort_by:
            _check_sort(sort_by)
            params["sort_by"] = sort_by
        if filter_by:
            params["filter_by"] = filter_by
        payload, url = self._get("/pools", params)
        if not isinstance(payload, Mapping) or not isinstance(payload.get("data"), list):
            raise MeteoraDataError("pools payload without data list")
        fetched_at = self._now()
        pools = tuple(parse_pool(p, fetched_at=fetched_at, source_url=url) for p in payload["data"])
        return PoolPage(
            total=int(payload.get("total") or 0),
            pages=int(payload.get("pages") or 0),
            page=int(payload.get("current_page") or page),
            page_size=int(payload.get("page_size") or page_size),
            pools=pools,
            fetched_at=fetched_at,
            source_url=url,
        )

    def get_pool(self, address: str) -> PoolSnapshot:
        address = validate_public_key(address)
        payload, url = self._get(f"/pools/{address}")
        return parse_pool(payload, fetched_at=self._now(), source_url=url)

    # -- history (API_HISTORICAL) --------------------------------------------------------------

    def _history_params(
        self, timeframe: str, start: datetime | None, end: datetime | None
    ) -> dict[str, str | int]:
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"timeframe must be one of {TIMEFRAMES}")
        params: dict[str, str | int] = {"timeframe": timeframe}
        if start is not None:
            params["start_time"] = int(start.timestamp())
        if end is not None:
            params["end_time"] = int(end.timestamp())
        return params

    def get_ohlcv(
        self,
        address: str,
        timeframe: str = "1h",
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[Candle]:
        address = validate_public_key(address)
        payload, _ = self._get(
            f"/pools/{address}/ohlcv", self._history_params(timeframe, start, end)
        )
        return parse_candles(payload)

    def get_volume_history(
        self,
        address: str,
        timeframe: str = "24h",
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[VolumeBucket]:
        address = validate_public_key(address)
        payload, _ = self._get(
            f"/pools/{address}/volume/history", self._history_params(timeframe, start, end)
        )
        return parse_volume_buckets(payload)

    def _chunks(
        self, timeframe: str, start: datetime, end: datetime
    ) -> list[tuple[datetime, datetime]]:
        if end <= start:
            raise ValueError("end must be after start")
        step = timedelta(seconds=TIMEFRAME_SECONDS[timeframe] * MAX_BUCKETS_PER_REQUEST)
        out: list[tuple[datetime, datetime]] = []
        cursor = start
        while cursor < end:
            out.append((cursor, min(cursor + step, end)))
            cursor += step + timedelta(seconds=TIMEFRAME_SECONDS[timeframe])
        return out

    def get_ohlcv_range(
        self, address: str, timeframe: str, start: datetime, end: datetime
    ) -> list[Candle]:
        """OHLCV over any span, fetched in API-sized chunks; duplicates by timestamp collapse."""
        merged: dict[datetime, Candle] = {}
        for lo, hi in self._chunks(timeframe, start, end):
            for candle in self.get_ohlcv(address, timeframe, lo, hi):
                merged[candle.timestamp] = candle
        return [merged[k] for k in sorted(merged)]

    def get_volume_range(
        self, address: str, timeframe: str, start: datetime, end: datetime
    ) -> list[VolumeBucket]:
        merged: dict[datetime, VolumeBucket] = {}
        for lo, hi in self._chunks(timeframe, start, end):
            for bucket in self.get_volume_history(address, timeframe, lo, hi):
                merged[bucket.timestamp] = bucket
        return [merged[k] for k in sorted(merged)]

    def get_protocol_metrics(self) -> tuple[Mapping[str, Any], str]:
        payload, url = self._get("/stats/protocol_metrics")
        if not isinstance(payload, Mapping):
            raise MeteoraDataError("protocol metrics payload is not an object")
        return payload, url

    # -- wallet (public address only; see wallet.py for normalization) -------------------------

    def get_open_portfolio_raw(
        self, wallet: str, *, page: int = 1, page_size: int = 50
    ) -> tuple[Any, str]:
        wallet = validate_public_key(wallet)
        return self._get("/portfolio/open", {"user": wallet, "page": page, "page_size": page_size})

    def get_position_pnl_raw(
        self,
        pool_address: str,
        wallet: str,
        *,
        status: str = "open",
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[Any, str]:
        pool_address = validate_public_key(pool_address)
        wallet = validate_public_key(wallet)
        if status not in ("open", "closed", "all"):
            raise ValueError("status must be open, closed or all")
        return self._get(
            f"/positions/{pool_address}/pnl",
            {"user": wallet, "status": status, "page": page, "page_size": page_size},
        )
