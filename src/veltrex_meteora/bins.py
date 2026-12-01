"""DLMM bin math, from the official formulas page.

Source: https://docs.meteora.ag/core-products/dlmm/formulas.md (DOCUMENTED).

    P_i = (1 + bin_step / 10_000) ** i     price of bin ``i``, raw units (Y lamports per X lamport)
    UI price = P_i * 10 ** (decimals_x - decimals_y)

The program uses Q64.64 fixed point; here we use a 60-digit Decimal context, which is exact enough
that the round trip ``bin_id_from_price(bin_price(i)) == i`` holds for the whole program range
(verified in tests) -- but it is NOT bit-identical to the program's fixed-point result, so these
prices are DERIVED, never "the on-chain value".
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal

#: Bins per BinArray account (accounts.md).
MAX_BIN_PER_ARRAY = 70
BASIS_POINTS = Decimal(10_000)

_CTX = Context(prec=60)


def _base(bin_step: int) -> Decimal:
    if bin_step <= 0:
        raise ValueError(f"bin_step must be positive, got {bin_step}")
    return _CTX.add(Decimal(1), _CTX.divide(Decimal(bin_step), BASIS_POINTS))


def decimals_scale(decimals_x: int, decimals_y: int) -> Decimal:
    """Multiplier from raw price (Y lamports per X lamport) to UI price (Y per X)."""
    return Decimal(10) ** (decimals_x - decimals_y)


def raw_bin_price(bin_id: int, bin_step: int) -> Decimal:
    return _CTX.power(_base(bin_step), bin_id)


def bin_price(bin_id: int, bin_step: int, decimals_x: int, decimals_y: int) -> Decimal:
    """UI price (token Y per token X) of ``bin_id``."""
    return _CTX.multiply(raw_bin_price(bin_id, bin_step), decimals_scale(decimals_x, decimals_y))


def bin_id_from_price(
    price: Decimal,
    bin_step: int,
    decimals_x: int,
    decimals_y: int,
    *,
    rounding: str = ROUND_FLOOR,
) -> int:
    """Bin id at or below ``price`` (ROUND_FLOOR) or at or above it (ROUND_CEILING)."""
    if price <= 0:
        raise ValueError("price must be positive")
    if rounding not in (ROUND_FLOOR, ROUND_CEILING):
        raise ValueError("rounding must be ROUND_FLOOR or ROUND_CEILING")
    raw = _CTX.divide(price, decimals_scale(decimals_x, decimals_y))
    quotient = _CTX.divide(_CTX.ln(raw), _CTX.ln(_base(bin_step)))
    estimate = int(quotient.to_integral_value(ROUND_FLOOR))
    # Settle the boundary exactly: price(i) <= raw < price(i + 1) for the floor bin.
    bin_id = estimate
    while raw_bin_price(bin_id, bin_step) > raw:
        bin_id -= 1
    while raw_bin_price(bin_id + 1, bin_step) <= raw:
        bin_id += 1
    if rounding == ROUND_CEILING and raw_bin_price(bin_id, bin_step) < raw:
        bin_id += 1
    return bin_id


def bin_array_index(bin_id: int) -> int:
    """Index of the BinArray covering ``bin_id`` (floor division, also for negative ids)."""
    return bin_id // MAX_BIN_PER_ARRAY


def bins_in_range(lower_bin_id: int, upper_bin_id: int) -> int:
    if upper_bin_id < lower_bin_id:
        raise ValueError("upper_bin_id < lower_bin_id")
    return upper_bin_id - lower_bin_id + 1


def width_pct(lower_bin_id: int, upper_bin_id: int, bin_step: int) -> Decimal:
    """Price span of a bin range as a percentage of the lower bound (DERIVED)."""
    span = _CTX.divide(raw_bin_price(upper_bin_id, bin_step), raw_bin_price(lower_bin_id, bin_step))
    return _CTX.multiply(span - Decimal(1), Decimal(100))


@dataclass(frozen=True, slots=True)
class BinRange:
    lower_bin_id: int
    upper_bin_id: int

    def __post_init__(self) -> None:
        if self.upper_bin_id < self.lower_bin_id:
            raise ValueError("upper_bin_id < lower_bin_id")

    @property
    def count(self) -> int:
        return self.upper_bin_id - self.lower_bin_id + 1

    def contains(self, bin_id: int) -> bool:
        return self.lower_bin_id <= bin_id <= self.upper_bin_id


def range_from_prices(
    lower_price: Decimal, upper_price: Decimal, bin_step: int, decimals_x: int, decimals_y: int
) -> BinRange:
    """Smallest bin range whose prices cover [lower_price, upper_price] (UI prices)."""
    if upper_price < lower_price:
        raise ValueError("upper_price < lower_price")
    return BinRange(
        bin_id_from_price(lower_price, bin_step, decimals_x, decimals_y, rounding=ROUND_FLOOR),
        bin_id_from_price(upper_price, bin_step, decimals_x, decimals_y, rounding=ROUND_CEILING),
    )
