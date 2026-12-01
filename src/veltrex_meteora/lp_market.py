"""Turn recorded Meteora data into simulator inputs. Nothing is invented: a bar whose
previous day has no fee bucket carries ``lp_fee_rate=None``; the simulator then falls back to the
pool's configured base fee and counts such bars (``SimResult.fee_rate_fallback_bars``)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from decimal import Decimal

from veltrex_meteora.lp_sim import MarketBar, PoolSpec
from veltrex_meteora.models import Candle, PoolSnapshot, VolumeBucket

HUNDRED = Decimal(100)
USD_SYMBOLS = frozenset({"USDC", "USDT", "USDS", "PYUSD", "USD1", "FDUSD"})


def quote_is_usd(pool: PoolSnapshot) -> bool:
    """True when token Y is a verified USD stablecoin, so quote-token results are USD results."""
    y = pool.token_y
    return bool(y.is_verified) and (y.symbol or "").upper() in USD_SYMBOLS


def build_pool_spec(pool: PoolSnapshot) -> PoolSpec:
    if pool.tvl is None or pool.tvl <= 0:
        raise ValueError("pool TVL unavailable")
    base = pool.config.base_fee_pct if pool.config.base_fee_pct is not None else Decimal(0)
    dynamic = pool.dynamic_fee_pct if pool.dynamic_fee_pct is not None else Decimal(0)
    protocol = (
        pool.config.protocol_fee_pct if pool.config.protocol_fee_pct is not None else Decimal(0)
    )
    base_rate = base / HUNDRED
    return PoolSpec(
        bin_step=pool.config.bin_step,
        decimals_x=pool.token_x.decimals,
        decimals_y=pool.token_y.decimals,
        default_lp_fee_rate=base_rate * (1 - protocol / HUNDRED),
        total_fee_rate=(base + dynamic) / HUNDRED,
        tvl_usd=pool.tvl,
        symbol_x=pool.token_x.symbol or "X",
        symbol_y=pool.token_y.symbol or "Y",
    )


def build_bars(candles: Sequence[Candle], buckets: Sequence[VolumeBucket]) -> list[MarketBar]:
    """MarketBars from hourly candles. A bar's LP fee rate is (fees - protocol fees) / volume of
    the previous COMPLETE UTC day's bucket (API_HISTORICAL): known at the bar's time, no
    look-ahead, and the same rule as the forward paper accounts."""
    rate_by_day: dict[str, Decimal] = {}
    for bucket in buckets:
        if bucket.volume > 0:
            rate_by_day[bucket.timestamp.strftime("%Y-%m-%d")] = (
                bucket.fees - bucket.protocol_fees
            ) / bucket.volume
    return [
        MarketBar(
            c.timestamp, c.open, c.high, c.low, c.close, c.volume,
            rate_by_day.get((c.timestamp - timedelta(days=1)).strftime("%Y-%m-%d")),
        )
        for c in sorted(candles, key=lambda c: c.timestamp)
        if c.volume >= 0 and c.low > 0
    ]  # fmt: skip
