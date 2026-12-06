"""Read-only on-chain reader for Meteora DLMM pools through a public Solana JSON-RPC endpoint.

Reads a pool's ``LbPair`` account, every ``BinArray`` that belongs to it and the two reserve
token accounts, so bin liquidity, reserves and the active bin come from the chain itself and
not from one HTTP API. ``compare_with_api`` checks those values against a Data API snapshot.

Only three read methods are ever sent (``getAccountInfo``, ``getMultipleAccounts``,
``getProgramAccounts``); the transport refuses any other method. Nothing is signed, no key is
read or accepted. Stdlib only; amounts stay integers (raw token units) and Decimal.

Account layouts (byte offsets, little endian). Source: the program's public Anchor IDL in
https://github.com/MeteoraAg/dlmm-sdk (``idl``), and the SPL Token account layout. Every offset
below was checked on mainnet on 2026-12-06: the Anchor discriminators match
``sha256("account:<Name>")[:8]``, the active bin price matches the Data API price, and each
bin's Q64.64 price equals ``(1 + bin_step / 10_000) ** bin_id`` (see ``tests/test_onchain.py``).

    LbPair    0 discriminator | 76 active_id i32 | 80 bin_step u16 | 88 token_x_mint
              120 token_y_mint | 152 reserve_x | 184 reserve_y
    BinArray  0 discriminator | 8 index i64 | 24 lb_pair | 56 bins[70], 144 bytes each:
              +0 amount_x u64 | +8 amount_y u64 | +16 price u128 (Q64.64)
    Token     64 amount u64 (token account) | Mint 44 decimals u8
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import struct
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any, Protocol

from veltrex_meteora.addresses import _ALPHABET, base58_decode, validate_public_key
from veltrex_meteora.bins import MAX_BIN_PER_ARRAY, bin_id_from_price
from veltrex_meteora.models import PoolSnapshot

PROGRAM_ID = "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo"
DEFAULT_RPC_URL = "https://api.mainnet-beta.solana.com"
READ_METHODS = frozenset({"getAccountInfo", "getMultipleAccounts", "getProgramAccounts"})
TOKEN_PROGRAMS = frozenset(
    {"TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA", "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"}
)

BIN_SIZE = 144
BIN_ARRAY_SIZE = 56 + MAX_BIN_PER_ARRAY * BIN_SIZE  # 10_136
LB_PAIR_MIN_SIZE = 216

#: Politeness bound for the public endpoint (documented limit is per IP, roughly 10 req/s).
MIN_REQUEST_INTERVAL_MS = 250
MAX_ATTEMPTS = 3


def _discriminator(name: str) -> bytes:
    return hashlib.sha256(f"account:{name}".encode()).digest()[:8]


LB_PAIR_DISCRIMINATOR = _discriminator("LbPair")
BIN_ARRAY_DISCRIMINATOR = _discriminator("BinArray")


class OnchainError(RuntimeError):
    pass


def base58_encode(raw: bytes) -> str:
    number = int.from_bytes(raw, "big")
    out = ""
    while number:
        number, rem = divmod(number, 58)
        out = _ALPHABET[rem] + out
    return "1" * (len(raw) - len(raw.lstrip(b"\x00"))) + out


# -- transport -------------------------------------------------------------------------------


class RpcTransport(Protocol):
    def call(self, method: str, params: Sequence[Any]) -> Any: ...


def _request_key(method: str, params: Sequence[Any]) -> str:
    return method + " " + json.dumps(params, sort_keys=True, separators=(",", ":"))


class UrllibRpcTransport:
    """JSON-RPC over HTTPS POST. Sends only the read methods in ``READ_METHODS``; never follows a
    redirect; no credentials. Retries 429 and 5xx with backoff."""

    def __init__(
        self,
        url: str = DEFAULT_RPC_URL,
        *,
        timeout: int = 30,
        sleep: Callable[[float], None] = time.sleep,
        min_interval_ms: int = MIN_REQUEST_INTERVAL_MS,
    ) -> None:
        if not url.startswith("https://"):
            raise OnchainError("RPC url must be https")
        self.url = url
        self._timeout = timeout
        self._sleep = sleep
        self._min_interval_ms = min_interval_ms
        self._last_ns = 0
        self.raw: dict[str, str] = {}  # request key -> response body, for recording

    def call(self, method: str, params: Sequence[Any]) -> Any:
        if method not in READ_METHODS:
            raise OnchainError(f"refusing RPC method {method!r}: read methods only")
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": list(params)})
        last = "no attempt"
        for attempt in range(MAX_ATTEMPTS):
            wait_ms = self._min_interval_ms - (time.monotonic_ns() - self._last_ns) // 1_000_000
            if self._last_ns and wait_ms > 0:
                self._sleep(wait_ms / 1000)
            self._last_ns = time.monotonic_ns()
            status, text = self._post(body.encode())
            if status == 200:
                self.raw[_request_key(method, params)] = text
                return _result(text)
            last = f"HTTP {status}"
            if status != 429 and status < 500:
                break
            self._sleep(2 ** (attempt + 1))
        raise OnchainError(f"{method}: {last}")

    def _post(self, data: bytes) -> tuple[int, str]:
        request = urllib.request.Request(
            self.url,
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "veltrex-meteora/0.1"},
        )
        opener = urllib.request.build_opener(_NoRedirect)
        try:
            with opener.open(request, timeout=self._timeout) as response:
                return response.status, response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, ""
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OnchainError(f"network error: {exc}") from exc


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


def _result(text: str) -> Any:
    payload = json.loads(text, parse_float=Decimal)
    if not isinstance(payload, Mapping):
        raise OnchainError("RPC response is not an object")
    if "error" in payload:
        raise OnchainError(f"RPC error: {payload['error']}")
    return payload.get("result")


class ReplayRpcTransport:
    """Serves recorded RPC responses; never opens a socket. An unrecorded request is an error."""

    def __init__(self, responses: Mapping[str, str]) -> None:
        self._responses = responses

    def call(self, method: str, params: Sequence[Any]) -> Any:
        text = self._responses.get(_request_key(method, params))
        if text is None:
            raise OnchainError(f"not in the cassette (run online to re-record): {method}")
        return _result(text)


def save_rpc_cassette(transport: UrllibRpcTransport, path: Path) -> None:
    """Write the recorded responses, gzip-compressed (bin arrays are mostly zero bytes)."""
    text = json.dumps(transport.raw, indent=0, sort_keys=True) + "\n"
    path.write_bytes(gzip.compress(text.encode("utf-8"), compresslevel=9, mtime=0))


def load_rpc_cassette(path: Path) -> ReplayRpcTransport:
    return ReplayRpcTransport(json.loads(gzip.decompress(path.read_bytes()).decode("utf-8")))


# -- account parsing ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LbPairState:
    address: str
    active_id: int
    bin_step: int
    mint_x: str
    mint_y: str
    reserve_x: str
    reserve_y: str


@dataclass(frozen=True, slots=True)
class Bin:
    bin_id: int
    amount_x: int  # raw token units
    amount_y: int
    price_q64: int  # raw price (Y units per X unit) times 2**64, as stored by the program


@dataclass(frozen=True, slots=True)
class BinArray:
    index: int
    lb_pair: str
    bins: tuple[Bin, ...]


def _key(data: bytes, offset: int) -> str:
    return base58_encode(data[offset : offset + 32])


def parse_lb_pair(address: str, data: bytes) -> LbPairState:
    if len(data) < LB_PAIR_MIN_SIZE or data[:8] != LB_PAIR_DISCRIMINATOR:
        raise OnchainError(f"{address} is not a DLMM LbPair account")
    return LbPairState(
        address=address,
        active_id=struct.unpack_from("<i", data, 76)[0],
        bin_step=struct.unpack_from("<H", data, 80)[0],
        mint_x=_key(data, 88),
        mint_y=_key(data, 120),
        reserve_x=_key(data, 152),
        reserve_y=_key(data, 184),
    )


def parse_bin_array(data: bytes) -> BinArray:
    if len(data) != BIN_ARRAY_SIZE or data[:8] != BIN_ARRAY_DISCRIMINATOR:
        raise OnchainError("not a DLMM BinArray account")
    index = struct.unpack_from("<q", data, 8)[0]
    bins = []
    for i in range(MAX_BIN_PER_ARRAY):
        offset = 56 + i * BIN_SIZE
        amount_x, amount_y = struct.unpack_from("<QQ", data, offset)
        price = int.from_bytes(data[offset + 16 : offset + 32], "little")
        bins.append(Bin(index * MAX_BIN_PER_ARRAY + i, amount_x, amount_y, price))
    return BinArray(index, _key(data, 24), tuple(bins))


def _account_data(value: Mapping[str, Any] | None, what: str) -> tuple[str, bytes]:
    if not value:
        raise OnchainError(f"{what}: account not found")
    return str(value["owner"]), base64.b64decode(value["data"][0])


# -- reader ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PoolLiquidity:
    """One pool as read from chain (label ONCHAIN_OBSERVED). Amounts in raw token units."""

    pair: LbPairState
    slot: int
    bin_arrays: int
    bins: tuple[Bin, ...]  # bins holding any liquidity, ascending bin_id
    bin_total_x: int
    bin_total_y: int
    reserve_amount_x: int
    reserve_amount_y: int
    decimals_x: int
    decimals_y: int
    label: str = "ONCHAIN_OBSERVED"

    def ui(self, raw: int, decimals: int) -> Decimal:
        return Decimal(raw).scaleb(-decimals)


def read_pool(rpc: RpcTransport, address: str) -> PoolLiquidity:
    address = validate_public_key(address)
    info = rpc.call("getAccountInfo", [address, {"encoding": "base64"}])
    owner, data = _account_data(info and info.get("value"), address)
    if owner != PROGRAM_ID:
        raise OnchainError(f"{address} is not owned by the DLMM program")
    pair = parse_lb_pair(address, data)

    accounts = rpc.call(
        "getMultipleAccounts",
        [[pair.reserve_x, pair.reserve_y, pair.mint_x, pair.mint_y], {"encoding": "base64"}],
    )
    values = accounts["value"]
    parsed = [
        _account_data(v, w)
        for v, w in zip(values, ("reserve_x", "reserve_y", "mx", "my"), strict=True)
    ]
    for owner, _ in parsed:
        if owner not in TOKEN_PROGRAMS:
            raise OnchainError(f"{address}: reserve or mint not owned by a token program")
    reserve_x, reserve_y = (struct.unpack_from("<Q", d, 64)[0] for _, d in parsed[:2])
    decimals_x, decimals_y = (d[44] for _, d in parsed[2:])

    arrays_raw = rpc.call(
        "getProgramAccounts",
        [
            PROGRAM_ID,
            {
                "encoding": "base64",
                "withContext": True,
                "filters": [
                    {"dataSize": BIN_ARRAY_SIZE},
                    {"memcmp": {"offset": 24, "bytes": address}},
                ],
            },
        ],
    )
    arrays = [
        parse_bin_array(base64.b64decode(a["account"]["data"][0])) for a in arrays_raw["value"]
    ]
    if any(a.lb_pair != address for a in arrays):
        raise OnchainError(f"{address}: a bin array belongs to another pair")
    bins = tuple(
        sorted(
            (b for a in arrays for b in a.bins if b.amount_x or b.amount_y), key=lambda b: b.bin_id
        )
    )
    return PoolLiquidity(
        pair=pair,
        slot=int(arrays_raw["context"]["slot"]),
        bin_arrays=len(arrays),
        bins=bins,
        bin_total_x=sum(b.amount_x for b in bins),
        bin_total_y=sum(b.amount_y for b in bins),
        reserve_amount_x=reserve_x,
        reserve_amount_y=reserve_y,
        decimals_x=decimals_x,
        decimals_y=decimals_y,
    )


# -- comparison with the Data API --------------------------------------------------------------

#: Reserves on chain vs the API's ``token_x_amount``/``token_y_amount``. Both are the reserve
#: balance, but the API serves a cached snapshot, so swaps in between move one side up and the other
#: down, and a near-empty side turns a few dollars into a large percentage. The limit is therefore
#: on value: (|dX| * price_x + |dY| * price_y) / TVL, prices and TVL from the API.
RESERVE_TOLERANCE_PCT_OF_TVL = Decimal("0.5")
#: Active bin on chain vs the bin of the API's ``current_price``: at most this price move, and
#: never less than one bin (the floor of a 1 % bin can sit a whole bin away).
ACTIVE_PRICE_TOLERANCE_BPS = 50


@dataclass(frozen=True, slots=True)
class PoolCheck:
    address: str
    reserve_x_diff_pct: Decimal | None  # (chain - api) / api * 100, per token
    reserve_y_diff_pct: Decimal | None
    reserve_diff_pct_of_tvl: Decimal | None  # the checked figure, see RESERVE_TOLERANCE_PCT_OF_TVL
    bins_x_of_reserve_pct: Decimal | None  # bin liquidity as a share of the reserve
    bins_y_of_reserve_pct: Decimal | None
    active_id: int
    api_bin_id: int | None
    bin_tolerance: int
    checks: dict[str, bool]

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def _pct(part: Decimal, whole: Decimal | None) -> Decimal | None:
    if whole is None or whole == 0:
        return None
    return (part / whole * 100).quantize(Decimal("0.0001"))


def compare_with_api(liq: PoolLiquidity, api: PoolSnapshot) -> PoolCheck:
    if api.address != liq.pair.address:
        raise ValueError("snapshot and chain read are for different pools")
    rx = liq.ui(liq.reserve_amount_x, liq.decimals_x)
    ry = liq.ui(liq.reserve_amount_y, liq.decimals_y)
    diff_x = (
        None if api.token_x_amount is None else _pct(rx - api.token_x_amount, api.token_x_amount)
    )
    diff_y = (
        None if api.token_y_amount is None else _pct(ry - api.token_y_amount, api.token_y_amount)
    )
    api_bin = (
        None
        if not api.current_price
        else bin_id_from_price(
            api.current_price,
            liq.pair.bin_step,
            liq.decimals_x,
            liq.decimals_y,
            rounding=ROUND_FLOOR,
        )
    )

    of_tvl = None
    px, py = api.token_x.price, api.token_y.price
    if None not in (api.token_x_amount, api.token_y_amount, px, py) and api.tvl:
        moved = abs(rx - api.token_x_amount) * px + abs(ry - api.token_y_amount) * py  # type: ignore[operator]
        of_tvl = _pct(moved, api.tvl)
    bin_tolerance = max(1, -(-ACTIVE_PRICE_TOLERANCE_BPS // liq.pair.bin_step))
    checks = {
        "bin_step matches": liq.pair.bin_step == api.config.bin_step,
        "reserves match API": of_tvl is not None and of_tvl <= RESERVE_TOLERANCE_PCT_OF_TVL,
        "bins <= reserves": liq.bin_total_x <= liq.reserve_amount_x
        and liq.bin_total_y <= liq.reserve_amount_y,
        "active bin matches API price": api_bin is not None
        and abs(api_bin - liq.pair.active_id) <= bin_tolerance,
    }
    return PoolCheck(
        address=liq.pair.address,
        reserve_x_diff_pct=diff_x,
        reserve_y_diff_pct=diff_y,
        reserve_diff_pct_of_tvl=of_tvl,
        bins_x_of_reserve_pct=_pct(Decimal(liq.bin_total_x), Decimal(liq.reserve_amount_x)),
        bins_y_of_reserve_pct=_pct(Decimal(liq.bin_total_y), Decimal(liq.reserve_amount_y)),
        active_id=liq.pair.active_id,
        api_bin_id=api_bin,
        bin_tolerance=bin_tolerance,
        checks=checks,
    )


__all__ = [
    "ACTIVE_PRICE_TOLERANCE_BPS",
    "BIN_ARRAY_DISCRIMINATOR",
    "DEFAULT_RPC_URL",
    "LB_PAIR_DISCRIMINATOR",
    "PROGRAM_ID",
    "RESERVE_TOLERANCE_PCT_OF_TVL",
    "Bin",
    "BinArray",
    "LbPairState",
    "OnchainError",
    "PoolCheck",
    "PoolLiquidity",
    "ReplayRpcTransport",
    "UrllibRpcTransport",
    "base58_decode",
    "base58_encode",
    "compare_with_api",
    "load_rpc_cassette",
    "parse_bin_array",
    "parse_lb_pair",
    "read_pool",
    "save_rpc_cassette",
]
