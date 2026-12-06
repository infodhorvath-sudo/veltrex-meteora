"""On-chain reader: account parsing, the read-only transport, and the comparison with the API."""

from __future__ import annotations

import base64
import dataclasses
import struct
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from veltrex_meteora.addresses import base58_decode
from veltrex_meteora.bins import raw_bin_price
from veltrex_meteora.client import MeteoraClient
from veltrex_meteora.onchain import (
    BIN_ARRAY_DISCRIMINATOR,
    BIN_ARRAY_SIZE,
    LB_PAIR_DISCRIMINATOR,
    PROGRAM_ID,
    OnchainError,
    UrllibRpcTransport,
    base58_encode,
    compare_with_api,
    load_rpc_cassette,
    parse_bin_array,
    parse_lb_pair,
    read_pool,
)
from veltrex_meteora.replay import load_cassette

FIXTURES = Path(__file__).resolve().parents[1] / "examples" / "fixtures"
TOKEN = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
PAIR = "DQ9weJhfiU4iL5LUoeshDrm5KxDHCMiSbnnKJz7buMcf"
KEYS = {n: base58_encode(bytes([i + 1]) * 32) for i, n in enumerate(["mx", "my", "rx", "ry"])}


def _lb_pair(active_id: int = -124, bin_step: int = 100) -> bytes:
    data = bytearray(904)
    data[:8] = LB_PAIR_DISCRIMINATOR
    struct.pack_into("<iH", data, 76, active_id, bin_step)
    for offset, name in ((88, "mx"), (120, "my"), (152, "rx"), (184, "ry")):
        data[offset : offset + 32] = base58_decode(KEYS[name])
    return bytes(data)


def _bin_array(index: int, amounts: dict[int, tuple[int, int]], pair: str = PAIR) -> bytes:
    data = bytearray(BIN_ARRAY_SIZE)
    data[:8] = BIN_ARRAY_DISCRIMINATOR
    struct.pack_into("<q", data, 8, index)
    data[24:56] = base58_decode(pair)
    for slot, (x, y) in amounts.items():
        struct.pack_into("<QQ", data, 56 + slot * 144, x, y)
    return bytes(data)


def _token(amount: int) -> bytes:
    return bytes(64) + struct.pack("<Q", amount) + bytes(165 - 72)


def _mint(decimals: int) -> bytes:
    return bytes(44) + bytes([decimals]) + bytes(82 - 45)


def _acct(owner: str, data: bytes) -> dict[str, Any]:
    return {"owner": owner, "data": [base64.b64encode(data).decode(), "base64"]}


class FakeRpc:
    def __init__(self, arrays: list[bytes], reserves: tuple[int, int] = (10_000, 5_000)) -> None:
        self.arrays, self.reserves = arrays, reserves

    def call(self, method: str, params: Sequence[Any]) -> Any:
        if method == "getAccountInfo":
            return {"value": _acct(PROGRAM_ID, _lb_pair())}
        if method == "getMultipleAccounts":
            rx, ry = self.reserves
            return {
                "value": [
                    _acct(TOKEN, _token(rx)),
                    _acct(TOKEN, _token(ry)),
                    _acct(TOKEN, _mint(6)),
                    _acct(TOKEN, _mint(6)),
                ]
            }
        assert method == "getProgramAccounts"
        return {
            "context": {"slot": 42},
            "value": [{"pubkey": "x", "account": _acct(PROGRAM_ID, a)} for a in self.arrays],
        }


def test_base58_round_trip() -> None:
    for raw in (bytes(32), b"\x00\x01" + bytes(30), bytes(range(32))):
        assert base58_decode(base58_encode(raw)) == raw
    assert base58_encode(base58_decode(PROGRAM_ID)) == PROGRAM_ID


def test_parse_lb_pair_and_bin_array() -> None:
    pair = parse_lb_pair(PAIR, _lb_pair(-124, 100))
    assert (pair.active_id, pair.bin_step, pair.reserve_x) == (-124, 100, KEYS["rx"])
    arr = parse_bin_array(_bin_array(-2, {0: (5, 0), 69: (0, 7)}))
    assert arr.lb_pair == PAIR
    assert (arr.bins[0].bin_id, arr.bins[0].amount_x) == (-140, 5)
    assert (arr.bins[69].bin_id, arr.bins[69].amount_y) == (-71, 7)


def test_wrong_discriminator_or_size_is_rejected() -> None:
    with pytest.raises(OnchainError):
        parse_lb_pair(PAIR, _bin_array(0, {}))
    with pytest.raises(OnchainError):
        parse_bin_array(_lb_pair())
    with pytest.raises(OnchainError):
        parse_bin_array(_bin_array(0, {})[:-1])


def test_transport_sends_read_methods_only() -> None:
    rpc = UrllibRpcTransport()
    for method in ("sendTransaction", "requestAirdrop", "simulateTransaction"):
        with pytest.raises(OnchainError, match="read methods only"):
            rpc.call(method, [])
    with pytest.raises(OnchainError):
        UrllibRpcTransport("http://insecure.example")


def test_read_pool_sums_bins_and_keeps_raw_units() -> None:
    liq = read_pool(FakeRpc([_bin_array(-1, {3: (100, 0)}), _bin_array(-2, {1: (0, 40)})]), PAIR)
    assert [b.bin_id for b in liq.bins] == [-139, -67]
    assert (liq.bin_total_x, liq.bin_total_y) == (100, 40)
    assert (liq.reserve_amount_x, liq.decimals_x, liq.slot, liq.bin_arrays) == (10_000, 6, 42, 2)


def test_read_pool_rejects_a_foreign_bin_array() -> None:
    other = base58_encode(bytes([9]) * 32)
    with pytest.raises(OnchainError, match="another pair"):
        read_pool(FakeRpc([_bin_array(0, {}, pair=other)]), PAIR)


def _recorded() -> tuple[list[Any], Any]:
    recorded_at, replay = load_cassette(FIXTURES / "check_onchain.json")
    client = MeteoraClient(replay, now=lambda: recorded_at, sleep=lambda _s: None)
    pools = client.list_pools(page_size=5, sort_by="tvl:desc").pools
    return list(pools), load_rpc_cassette(FIXTURES / "check_onchain_rpc.json.gz")


def test_recorded_bin_prices_equal_the_documented_formula() -> None:
    """Layout check on real mainnet bytes: the stored Q64.64 price of every funded bin equals
    (1 + bin_step / 10_000) ** bin_id to 1e-12."""
    pools, rpc = _recorded()
    checked = 0
    for pool in pools:
        liq = read_pool(rpc, pool.address)
        for b in liq.bins:
            stored = Decimal(b.price_q64) / Decimal(2**64)
            expected = raw_bin_price(b.bin_id, liq.pair.bin_step)
            assert abs(stored / expected - 1) < Decimal("1e-12"), (pool.name, b.bin_id)
            checked += 1
    assert checked > 100


def test_recorded_pools_pass_the_comparison() -> None:
    pools, rpc = _recorded()
    for pool in pools:
        check = compare_with_api(read_pool(rpc, pool.address), pool)
        assert check.passed, (pool.name, check.checks)


def test_comparison_limits() -> None:
    pools, rpc = _recorded()
    pool = pools[0]
    liq = read_pool(rpc, pool.address)
    assert compare_with_api(liq, pool).passed
    # 1 % of the X reserve gone from the API's figure: far more than 0.5 % of TVL here.
    api = dataclasses.replace(pool, token_x_amount=pool.token_x_amount * Decimal("0.9"))  # type: ignore[operator]
    assert not compare_with_api(liq, api).checks["reserves match API"]
    # Bins can never hold more than the reserve.
    over = dataclasses.replace(liq, bin_total_x=liq.reserve_amount_x + 1)
    assert not compare_with_api(over, pool).checks["bins <= reserves"]
    # Active bin 3 bins (3 %) away at bin_step 100: outside 0.5 % / min. 1 bin.
    moved = dataclasses.replace(
        liq, pair=dataclasses.replace(liq.pair, active_id=liq.pair.active_id + 3)
    )
    assert not compare_with_api(moved, pool).checks["active bin matches API price"]
    with pytest.raises(ValueError):
        compare_with_api(liq, pools[1])


def test_cassette_recorded_time_is_utc() -> None:
    recorded_at, _ = load_cassette(FIXTURES / "check_onchain.json")
    assert recorded_at.tzinfo is not None
    assert recorded_at <= datetime.now(UTC)
