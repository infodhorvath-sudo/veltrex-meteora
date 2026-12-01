"""Study: Meteora read-only connector -- parsing, client, bin math, store (no network)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any

import pytest

from veltrex_meteora import bins
from veltrex_meteora.addresses import InvalidAddressError, validate_public_key
from veltrex_meteora.client import BASE_URL, MeteoraApiError, MeteoraClient, UrllibTransport
from veltrex_meteora.models import (
    MeteoraDataError,
    PoolSnapshot,
    freshness,
    parse_candles,
    parse_pool,
    parse_volume_buckets,
    to_decimal,
)
from veltrex_meteora.store import MeteoraStore, StoreCorruptError

FIX = Path(__file__).resolve().parents[0] / "fixtures" / "meteora"
SOL_USDC = "5rCf1DM8LjKTw4YqhnoLcngyZYeNnQqztScTogYHAS6"
T0 = datetime(2026, 10, 20, 23, 0, 0, tzinfo=UTC)


def load(name: str) -> Any:
    return json.loads((FIX / name).read_text(encoding="utf-8"), parse_float=Decimal)


class FakeTransport:
    def __init__(self, responses: list[tuple[int, Mapping[str, str], Any]]) -> None:
        self.responses = list(responses)
        self.urls: list[str] = []

    def get_json(self, url: str) -> tuple[int, Mapping[str, str], Any]:
        self.urls.append(url)
        return self.responses.pop(0)


def client(
    responses: list[tuple[int, Mapping[str, str], Any]],
) -> tuple[MeteoraClient, FakeTransport]:
    transport = FakeTransport(responses)
    return MeteoraClient(transport, now=lambda: T0, sleep=lambda _s: None), transport


# -- parsing --------------------------------------------------------------------------------------


def test_parse_pool_from_recorded_api_payload() -> None:
    pool = parse_pool(load("pool_sol_usdc.json"), fetched_at=T0, source_url="u")
    assert pool.address == SOL_USDC
    assert pool.token_x.symbol == "SOL" and pool.token_x.decimals == 9
    assert pool.token_y.decimals == 6
    assert pool.config.bin_step == 4
    assert isinstance(pool.tvl, Decimal) and pool.tvl > 0
    assert pool.volume["24h"] > 0 and pool.fees["24h"] > 0
    assert set(pool.volume) == {"30m", "1h", "2h", "4h", "12h", "24h"}
    assert pool.created_at == datetime(2024, 3, 30, 2, 47, 42, tzinfo=UTC)
    assert pool.label == "API_OBSERVED" and pool.fetched_at == T0


def test_missing_fields_stay_none_not_defaulted() -> None:
    raw = load("pool_sol_usdc.json")
    for key in (
        "tvl",
        "current_price",
        "volume",
        "fees",
        "created_at",
        "apr",
        "cumulative_metrics",
    ):
        del raw[key]
    pool = parse_pool(raw, fetched_at=T0, source_url="u")
    assert pool.tvl is None and pool.current_price is None and pool.created_at is None
    assert pool.volume == {} and pool.fees == {}
    assert pool.provider_apr_pct is None and pool.cumulative_volume is None


@pytest.mark.parametrize("mutate", [
    lambda r: r.pop("address"),
    lambda r: r.pop("pool_config"),
    lambda r: r["pool_config"].update(bin_step=0),
    lambda r: r["token_x"].update(decimals=None),
    lambda r: r["token_y"].update(decimals=99),
])  # fmt: skip
def test_structurally_unusable_pool_is_rejected(mutate: Any) -> None:
    raw = load("pool_sol_usdc.json")
    mutate(raw)
    with pytest.raises(MeteoraDataError):
        parse_pool(raw, fetched_at=T0, source_url="u")


def test_binary_float_is_refused() -> None:
    with pytest.raises(MeteoraDataError):
        to_decimal(1.5)
    raw = json.loads((FIX / "pool_sol_usdc.json").read_text())  # default json -> float
    with pytest.raises(MeteoraDataError):
        parse_pool(raw, fetched_at=T0, source_url="u")


def test_snapshot_round_trips_through_dict() -> None:
    pool = parse_pool(load("pool_sol_usdc.json"), fetched_at=T0, source_url="u")
    again = PoolSnapshot.from_dict(json.loads(json.dumps(pool.to_dict())))
    assert again == pool


def test_candles_and_volume_buckets() -> None:
    candles = parse_candles(load("ohlcv_sol_usdc_1h.json"))
    assert candles == sorted(candles, key=lambda c: c.timestamp)
    assert all(c.low <= c.open <= c.high and c.low <= c.close <= c.high for c in candles)
    buckets = parse_volume_buckets(load("volume_sol_usdc_24h.json"))
    assert buckets and all(b.fees <= b.volume for b in buckets)
    with pytest.raises(MeteoraDataError):
        parse_candles({"data": [{"timestamp": 1, "open": Decimal(1)}]})


def test_freshness() -> None:
    assert freshness(None, T0, timedelta(minutes=5)) == "UNAVAILABLE"
    assert freshness(T0 - timedelta(minutes=4), T0, timedelta(minutes=5)) == "FRESH"
    assert freshness(T0 - timedelta(minutes=6), T0, timedelta(minutes=5)) == "STALE"


# -- addresses ------------------------------------------------------------------------------------


def test_address_validation_rejects_seed_phrases_and_secret_keys() -> None:
    assert validate_public_key(SOL_USDC) == SOL_USDC
    for bad in (
        "abandon ability able about above absent absorb abstract absurd abuse access accident",
        "../../etc/passwd",
        "0OIl" * 9,  # characters outside base58
        "1" * 31,
        "z" * 88,  # secret-key sized
        "",
    ):
        with pytest.raises(InvalidAddressError):
            validate_public_key(bad)


# -- client ---------------------------------------------------------------------------------------


def test_get_pool_builds_get_url_and_validates_address() -> None:
    c, t = client([(200, {}, load("pool_sol_usdc.json"))])
    pool = c.get_pool(SOL_USDC)
    assert t.urls == [f"{BASE_URL}/pools/{SOL_USDC}"]
    assert pool.source_url == t.urls[0] and pool.fetched_at == T0
    with pytest.raises(InvalidAddressError):
        c.get_pool("not an address")
    assert len(t.urls) == 1  # nothing was requested for the invalid address


def test_list_pools_pagination_fields() -> None:
    c, t = client([(200, {}, load("pools_page.json"))])
    page = c.list_pools(page_size=3, sort_by="tvl:desc")
    assert "sort_by=tvl%3Adesc" in t.urls[0] and "page_size=3" in t.urls[0]
    assert len(page.pools) == 3 and page.total > 3 and page.page == 1
    with pytest.raises(ValueError):
        c.list_pools(page_size=1001)
    for bad in ("volume24h:desc", "tvl", "tvl:up", "volume_3d:desc", "price:asc"):
        with pytest.raises(ValueError):
            c.list_pools(sort_by=bad)
    for good in ("volume_24h:desc", "fee_tvl_ratio_1h:asc", "bin_step:asc"):
        client([(200, {}, load("pools_page.json"))])[0].list_pools(sort_by=good)


def test_history_params_and_timeframe_validation() -> None:
    c, t = client(
        [(200, {}, load("ohlcv_sol_usdc_1h.json")), (200, {}, load("volume_sol_usdc_24h.json"))]
    )
    c.get_ohlcv(SOL_USDC, "1h", start=T0 - timedelta(hours=3), end=T0)
    c.get_volume_history(SOL_USDC, "24h")
    assert f"start_time={int((T0 - timedelta(hours=3)).timestamp())}" in t.urls[0]
    assert "/volume/history?timeframe=24h" in t.urls[1]
    with pytest.raises(ValueError):
        c.get_ohlcv(SOL_USDC, "15m")


def test_retries_429_then_succeeds_and_gives_up_on_404() -> None:
    sleeps: list[float] = []
    t = FakeTransport([(429, {"Retry-After": "3"}, None), (200, {}, load("pool_sol_usdc.json"))])
    c = MeteoraClient(t, now=lambda: T0, sleep=sleeps.append)
    c.get_pool(SOL_USDC)
    assert 3 in sleeps and len(t.urls) == 2
    c2, t2 = client([(404, {}, {"message": "pool not found"})])
    with pytest.raises(MeteoraApiError, match="pool not found") as err:
        c2.get_pool(SOL_USDC)
    assert err.value.status == 404 and len(t2.urls) == 1


def test_persistent_5xx_raises_after_max_attempts() -> None:
    c, t = client([(503, {}, None)] * 3)
    with pytest.raises(MeteoraApiError):
        c.get_pool(SOL_USDC)
    assert len(t.urls) == 3


def test_transport_only_fetches_the_official_host() -> None:
    with pytest.raises(MeteoraApiError):
        UrllibTransport().get_json("https://example.com/pools")


def test_wallet_endpoints_validate_both_addresses() -> None:
    c, t = client([(200, {}, {"pools": []})])
    c.get_open_portfolio_raw(SOL_USDC)
    assert "/portfolio/open?user=" + SOL_USDC in t.urls[0]
    with pytest.raises(InvalidAddressError):
        c.get_position_pnl_raw(SOL_USDC, "seed words here")


# -- bin math -------------------------------------------------------------------------------------


def test_bin_zero_is_price_one_and_neighbour_ratio_is_bin_step() -> None:
    assert bins.raw_bin_price(0, 25) == 1
    ratio = bins.raw_bin_price(1, 25) / bins.raw_bin_price(0, 25)
    assert ratio == Decimal("1.0025")


def test_ui_price_applies_decimals() -> None:
    # SOL (9) / USDC (6): raw price 1 means 1000 USDC-units per... UI = raw * 10^3
    assert bins.bin_price(0, 4, 9, 6) == Decimal(1000)
    assert bins.bin_price(0, 4, 6, 9) == Decimal("0.001")


@pytest.mark.parametrize("bin_step", [1, 4, 25, 100, 400])
@pytest.mark.parametrize("bin_id", [-5000, -70, -1, 0, 1, 69, 70, 8000, 20000])
def test_bin_price_round_trip(bin_step: int, bin_id: int) -> None:
    price = bins.bin_price(bin_id, bin_step, 9, 6)
    assert bins.bin_id_from_price(price, bin_step, 9, 6) == bin_id
    assert bins.bin_id_from_price(price, bin_step, 9, 6, rounding=ROUND_CEILING) == bin_id
    between = price * (1 + Decimal(bin_step) / Decimal(20_000))  # half way to the next bin
    assert bins.bin_id_from_price(between, bin_step, 9, 6) == bin_id
    assert bins.bin_id_from_price(between, bin_step, 9, 6, rounding=ROUND_CEILING) == bin_id + 1


def test_active_bin_derived_from_live_sol_usdc_price() -> None:
    pool = parse_pool(load("pool_sol_usdc.json"), fetched_at=T0, source_url="u")
    assert pool.current_price is not None
    active = bins.bin_id_from_price(pool.current_price, 4, 9, 6)
    low = bins.bin_price(active, 4, 9, 6)
    assert low <= pool.current_price < bins.bin_price(active + 1, 4, 9, 6)


def test_bin_array_index_handles_negative_ids() -> None:
    assert [bins.bin_array_index(i) for i in (0, 69, 70, -1, -70, -71)] == [0, 0, 1, -1, -1, -2]


def test_range_from_prices_covers_requested_prices() -> None:
    r = bins.range_from_prices(Decimal(100), Decimal(110), 25, 9, 6)
    assert bins.bin_price(r.lower_bin_id, 25, 9, 6) <= 100
    assert bins.bin_price(r.upper_bin_id, 25, 9, 6) >= 110
    assert r.contains(r.lower_bin_id) and not r.contains(r.upper_bin_id + 1)
    with pytest.raises(ValueError):
        bins.range_from_prices(Decimal(2), Decimal(1), 25, 9, 6)
    assert bins.width_pct(0, 100, 100) > Decimal(170)  # (1.01)^100 - 1 ~ 170 %


# -- store ----------------------------------------------------------------------------------------


def test_store_records_snapshots_in_order_and_ignores_duplicates(tmp_path: Path) -> None:
    store = MeteoraStore(tmp_path)
    first = parse_pool(load("pool_sol_usdc.json"), fetched_at=T0, source_url="u")
    second = parse_pool(
        load("pool_sol_usdc.json"), fetched_at=T0 + timedelta(hours=1), source_url="u"
    )
    store.record_pool(first)
    store.record_pool(first)  # duplicate observation
    store.record_pool(second)
    store.record_pool(first)  # older than the latest: refused
    seen = list(store.iter_pool(SOL_USDC))
    assert [s.fetched_at for s in seen] == [T0, T0 + timedelta(hours=1)]
    assert all(s.label == "RECORDED" for s in seen)
    assert store.latest_pool(SOL_USDC) == seen[-1] and store.recorded_pools() == [SOL_USDC]
    assert store.latest_pool("11111111111111111111111111111111") is None


def test_store_survives_torn_last_line_but_not_interior_corruption(tmp_path: Path) -> None:
    store = MeteoraStore(tmp_path)
    pool = parse_pool(load("pool_sol_usdc.json"), fetched_at=T0, source_url="u")
    store.record_pool(pool)
    path = tmp_path / "pools" / f"{SOL_USDC}.jsonl"
    with path.open("a") as handle:
        handle.write('{"address": "torn')
    assert len(list(store.iter_pool(SOL_USDC))) == 1
    path.write_text("garbage\n" + path.read_text())
    with pytest.raises(StoreCorruptError):
        list(store.iter_pool(SOL_USDC))


def test_history_merge_is_idempotent_and_newer_fetch_wins(tmp_path: Path) -> None:
    store = MeteoraStore(tmp_path)
    candles = parse_candles(load("ohlcv_sol_usdc_1h.json"))
    assert store.merge_candles(SOL_USDC, "1h", candles) == len(candles)
    assert store.merge_candles(SOL_USDC, "1h", candles) == len(candles)
    assert store.read_candles(SOL_USDC, "1h") == candles
    buckets = parse_volume_buckets(load("volume_sol_usdc_24h.json"))
    store.merge_volume(SOL_USDC, "24h", buckets)
    assert store.read_volume(SOL_USDC, "24h") == buckets
    assert store.read_candles(SOL_USDC, "4h") == []  # nothing invented for an unrecorded series


def test_range_fetch_chunks_and_merges_without_duplicates() -> None:
    def page(t_start: int, count: int) -> dict[str, Any]:
        rows = [
            {"timestamp": t_start + 3600 * i, "open": Decimal(1), "high": Decimal(2),
             "low": Decimal(1), "close": Decimal(1), "volume": Decimal(5)}
            for i in range(count)
        ]  # fmt: skip
        return {"data": rows}

    start = datetime(2026, 10, 1, tzinfo=UTC)
    end = start + timedelta(hours=170)
    s0 = int(start.timestamp())
    # 170 h at 80 buckets/request => 3 requests; the second repeats the boundary candle.
    c, t = client(
        [
            (200, {}, page(s0, 81)),
            (200, {}, page(s0 + 3600 * 80, 81)),
            (200, {}, page(s0 + 3600 * 160, 11)),
        ]
    )
    candles = c.get_ohlcv_range(SOL_USDC, "1h", start, end)
    assert len(t.urls) == 3
    stamps = [x.timestamp for x in candles]
    assert stamps == sorted(set(stamps)) and len(stamps) == 171
    with pytest.raises(ValueError):
        c.get_ohlcv_range(SOL_USDC, "1h", end, start)


def test_transport_refuses_to_follow_redirects() -> None:
    import urllib.error
    import urllib.request

    from veltrex_meteora.client import _RefuseRedirect

    req = urllib.request.Request(BASE_URL + "/pools")
    with pytest.raises(urllib.error.HTTPError, match="redirect refused"):
        _RefuseRedirect().redirect_request(req, None, 302, "Found", {}, "https://evil.example/")
