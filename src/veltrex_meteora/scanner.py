"""Liquidity opportunity scanner.

Ranks DLMM pools on observed, risk-adjusted fee yield -- NOT on the advertised APR/APY, which the
Data API computes from one trailing window and extrapolates (documented in Meteora's API docs).
Three kinds of figure are kept apart in every result:

- ``observed``  : what the API reported (snapshot, OHLCV, volume/fee buckets). Labels API_OBSERVED /
                  API_HISTORICAL. Facts about the past.
- ``estimates`` : derived with documented assumptions (current TVL as denominator for past
                  fees, rebalance counts from hourly closes, transaction costs). Label ESTIMATED.
- ``scenarios`` : prospective net yield if the observed yield persisted at 25 / 50 / 100 %. They are
                  arithmetic on assumptions, not forecasts, and say so.

Pools failing hard gates (blacklisted, too small, too young, unverified token with freeze
authority, unusable data)
are returned as EXCLUDED with reasons instead of being ranked.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Context, Decimal
from itertools import pairwise
from typing import Any

from veltrex_meteora.models import Candle, PoolSnapshot, VolumeBucket

_CTX = Context(prec=40)
HUNDRED = Decimal(100)
ZERO = Decimal(0)
QUANT = Decimal("0.0001")


@dataclass(frozen=True, slots=True)
class ScanConfig:
    """Documented assumptions. Changing one changes the ranking; all are echoed in the output."""

    min_tvl_usd: Decimal = Decimal(50_000)
    min_age_days: int = 14
    #: Holder count below which a token is flagged (flag, not exclusion).
    low_holders: int = 1_000
    #: 24 h volume / TVL above this is flagged as an anomaly (wash trading or stale TVL).
    max_volume_tvl_ratio: Decimal = Decimal(100)
    reference_position_usd: Decimal = Decimal(1_000)
    #: ASSUMPTION: all-in cost of one Solana transaction (base + priority fee) in USD.
    tx_cost_usd: Decimal = Decimal("0.01")
    #: ASSUMPTION: transactions per rebalance (remove liquidity + add liquidity).
    txs_per_rebalance: int = 2
    #: ASSUMPTION: extra bps lost swapping inventory back to balance on rebalance, on top of the
    #: pool's base fee.
    rebalance_slippage_bps: Decimal = Decimal(5)
    #: Reference half-width of a symmetric range used to count range exits (percent of price).
    range_halfwidth_pct: Decimal = Decimal(10)
    #: Minimum fraction of the history window that must be present to trust the yield stability.
    min_coverage: Decimal = Decimal("0.7")
    history_days: int = 14

    def to_dict(self) -> dict[str, str]:
        return {name: str(getattr(self, name)) for name in self.__dataclass_fields__}


DEFAULT_CONFIG = ScanConfig()


@dataclass(frozen=True, slots=True)
class PoolScan:
    address: str
    pair: str
    status: str  # "RANKED" | "EXCLUDED"
    exclusions: tuple[str, ...]
    flags: tuple[str, ...]
    observed: dict[str, Any]
    estimates: dict[str, Any]
    scenarios: dict[str, Any]
    score: Decimal | None
    score_components: dict[str, str]
    fetched_at: datetime
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "address": self.address, "pair": self.pair, "status": self.status,
            "exclusions": list(self.exclusions), "flags": list(self.flags),
            "observed": self.observed, "estimates": self.estimates, "scenarios": self.scenarios,
            "score": None if self.score is None else str(self.score),
            "score_components": self.score_components,
            "fetched_at": self.fetched_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "notes": list(self.notes),
        }  # fmt: skip


def _q(value: Decimal | None) -> str | None:
    return None if value is None else str(value.quantize(QUANT))


def _median(values: Sequence[Decimal]) -> Decimal | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return _CTX.divide(ordered[mid - 1] + ordered[mid], Decimal(2))


def realized_daily_volatility_pct(candles: Sequence[Candle]) -> Decimal | None:
    """Sample stdev of hourly log returns scaled by sqrt(24), in percent. DERIVED.

    Needs hourly candles with consecutive timestamps; a gap is not bridged (returns across a gap
    are skipped), so missing data lowers the sample instead of inventing returns."""
    returns: list[Decimal] = []
    for prev, cur in pairwise(candles):
        if (cur.timestamp - prev.timestamp).total_seconds() != 3600:
            continue
        if prev.close > 0 and cur.close > 0:
            returns.append(_CTX.ln(_CTX.divide(cur.close, prev.close)))
    if len(returns) < 24:
        return None
    mean = _CTX.divide(sum(returns, ZERO), Decimal(len(returns)))
    variance = _CTX.divide(
        sum((_CTX.power(r - mean, 2) for r in returns), ZERO), Decimal(len(returns) - 1)
    )
    return _CTX.multiply(_CTX.sqrt(variance) * _CTX.sqrt(Decimal(24)), HUNDRED)


def count_range_exits(candles: Sequence[Candle], halfwidth_pct: Decimal) -> int | None:
    """How many times an hourly close leaves a symmetric range that is re-centred after each exit.

    DERIVED from closes only: intra-hour excursions are invisible, so this UNDER-counts exits."""
    if len(candles) < 2:
        return None
    fraction = _CTX.divide(halfwidth_pct, HUNDRED)
    centre = candles[0].close
    exits = 0
    for candle in candles[1:]:
        if candle.close > centre * (1 + fraction) or candle.close < centre * (1 - fraction):
            exits += 1
            centre = candle.close
    return exits


def scan_pool(
    pool: PoolSnapshot,
    candles: Sequence[Candle],
    buckets: Sequence[VolumeBucket],
    *,
    config: ScanConfig = DEFAULT_CONFIG,
    now: datetime | None = None,
) -> PoolScan:
    moment = now or datetime.now(UTC)
    exclusions: list[str] = []
    flags: list[str] = []
    notes: list[str] = []

    # -- hard gates -----------------------------------------------------------------------------
    if pool.is_blacklisted:
        exclusions.append("pool is blacklisted by the provider")
    if pool.tvl is None or pool.tvl <= 0:
        exclusions.append("TVL unavailable")
    elif pool.tvl < config.min_tvl_usd:
        exclusions.append(f"TVL below {config.min_tvl_usd} USD")
    age_days = None if pool.created_at is None else (moment - pool.created_at).days
    if age_days is None:
        exclusions.append("pool age unknown")
    elif age_days < config.min_age_days:
        exclusions.append(f"pool younger than {config.min_age_days} days")
    for token in (pool.token_x, pool.token_y):
        if token.freeze_authority_disabled is False:
            # Stablecoins such as USDC legitimately keep a freeze authority: flag, do not exclude,
            # when the token is verified.
            if token.is_verified:
                flags.append(f"{token.symbol}: freeze authority enabled (verified token)")
            else:
                exclusions.append(f"{token.symbol}: unverified token with freeze authority enabled")
        if token.is_verified is False:
            flags.append(f"{token.symbol}: not verified")
        if token.holders is not None and token.holders < config.low_holders:
            flags.append(f"{token.symbol}: fewer than {config.low_holders} holders")
        if token.is_verified is None or token.holders is None:
            notes.append(f"{token.symbol}: token risk fields incomplete")

    # -- observed -------------------------------------------------------------------------------
    volume_24h = pool.volume.get("24h")
    fees_24h = pool.fees.get("24h")
    tvl = pool.tvl if pool.tvl and pool.tvl > 0 else None
    vol_tvl = None if volume_24h is None or tvl is None else _CTX.divide(volume_24h, tvl)
    fee_tvl_24h_pct = (
        None if fees_24h is None or tvl is None else _CTX.divide(fees_24h, tvl) * HUNDRED
    )
    if vol_tvl is not None and vol_tvl > config.max_volume_tvl_ratio:
        flags.append(f"24h volume/TVL above {config.max_volume_tvl_ratio} (anomaly)")
    bucket_fees = [b.fees for b in buckets]
    expected_days = config.history_days
    coverage = Decimal(min(len(bucket_fees), expected_days)) / Decimal(expected_days)
    median_fees = _median(bucket_fees)
    nonzero_days = sum(1 for b in buckets if b.volume > 0)
    cv = None
    if len(bucket_fees) >= 3 and median_fees and median_fees > 0:
        mean = _CTX.divide(sum(bucket_fees, ZERO), Decimal(len(bucket_fees)))
        var = _CTX.divide(
            sum((_CTX.power(f - mean, 2) for f in bucket_fees), ZERO), Decimal(len(bucket_fees) - 1)
        )
        cv = _CTX.divide(_CTX.sqrt(var), mean) if mean > 0 else None
    low, high = (
        (min(c.low for c in candles), max(c.high for c in candles)) if candles else (None, None)
    )
    range_pct = _CTX.divide(high - low, low) * HUNDRED if low and high and low > 0 else None
    volatility = realized_daily_volatility_pct(candles)
    exits = count_range_exits(candles, config.range_halfwidth_pct)

    observed = {
        "label": "API_OBSERVED",
        "tvl_usd": _q(pool.tvl),
        "volume_24h_usd": _q(volume_24h),
        "fees_24h_usd": _q(fees_24h),
        "volume_to_tvl_24h": _q(vol_tvl),
        "fee_tvl_24h_pct": _q(fee_tvl_24h_pct),
        "base_fee_pct": _q(pool.config.base_fee_pct),
        "dynamic_fee_pct": _q(pool.dynamic_fee_pct),
        "bin_step": pool.config.bin_step,
        "pool_age_days": age_days,
        "history": {
            "label": "API_HISTORICAL",
            "daily_buckets": len(bucket_fees),
            "coverage": _q(coverage),
            "median_daily_fees_usd": _q(median_fees),
            "days_with_volume": nonzero_days,
            "daily_fee_variation": _q(cv),
            "hourly_candles": len(candles),
            "price_range_pct": _q(range_pct),
        },
        "provider_apr_pct_NOT_USED_FOR_RANKING": _q(pool.provider_apr_pct),
        "provider_apy_pct_NOT_USED_FOR_RANKING": _q(pool.provider_apy_pct),
    }

    # -- estimates ------------------------------------------------------------------------------
    median_yield_pct = (
        None if median_fees is None or tvl is None else _CTX.divide(median_fees, tvl) * HUNDRED
    )
    candidates = [y for y in (fee_tvl_24h_pct, median_yield_pct) if y is not None]
    conservative_yield = min(candidates) if candidates else None
    rebalances_per_day = None
    if exits is not None and len(candles) > 1:
        hours = len(candles) - 1
        rebalances_per_day = _CTX.divide(Decimal(exits) * 24, Decimal(hours))
    rebalance_cost_usd = None
    if pool.config.base_fee_pct is not None:
        swap_cost = (
            config.reference_position_usd
            / 2
            * (pool.config.base_fee_pct + _CTX.divide(config.rebalance_slippage_bps, Decimal(100)))
            / HUNDRED
        )
        rebalance_cost_usd = config.tx_cost_usd * config.txs_per_rebalance + swap_cost
    cost_per_day_pct = None
    if rebalances_per_day is not None and rebalance_cost_usd is not None:
        cost_per_day_pct = (
            _CTX.divide(rebalances_per_day * rebalance_cost_usd, config.reference_position_usd)
            * HUNDRED
        )
    net_yield = (
        None
        if conservative_yield is None or cost_per_day_pct is None
        else conservative_yield - cost_per_day_pct
    )
    estimates = {
        "label": "ESTIMATED",
        "yield_basis": "pool-average fee/TVL; concentration uplift of a narrow range NOT modelled",
        "median_daily_fee_tvl_at_current_tvl_pct": _q(median_yield_pct),
        "conservative_daily_fee_yield_pct": _q(conservative_yield),
        "realized_daily_volatility_pct": _q(volatility),
        "range_exits_per_day": _q(rebalances_per_day),
        "range_exit_halfwidth_pct": str(config.range_halfwidth_pct),
        "cost_per_rebalance_usd": _q(rebalance_cost_usd),
        "rebalance_cost_per_day_pct": _q(cost_per_day_pct),
        "net_daily_yield_pct": _q(net_yield),
        "assumptions": config.to_dict(),
        "caveats": [
            "past fees are divided by the CURRENT TVL (no TVL history exists)",
            "range exits use hourly closes and under-count intra-hour excursions",
            "impermanent loss is not included in this yield; see the paper LP engine",
        ],
    }
    scenarios: dict[str, Any] = {
        "label": "SCENARIO_NOT_FORECAST",
        "note": "arithmetic on the conservative observed yield; future yield may be zero",
    }
    for persistence in (Decimal("0.25"), Decimal("0.5"), Decimal(1)):
        key = f"net_daily_yield_pct_if_{int(persistence * 100)}pct_persists"
        scenarios[key] = (
            None
            if conservative_yield is None or cost_per_day_pct is None
            else _q(conservative_yield * persistence - cost_per_day_pct)
        )

    # -- verdict --------------------------------------------------------------------------------
    if coverage < config.min_coverage:
        flags.append(f"history coverage {_q(coverage)} below {config.min_coverage}")
    if exclusions:
        return PoolScan(
            pool.address, pool.pair(), "EXCLUDED", tuple(exclusions), tuple(flags),
            observed, estimates, scenarios, None, {}, pool.fetched_at, tuple(notes),
        )  # fmt: skip
    if net_yield is None:
        return PoolScan(
            pool.address, pool.pair(), "EXCLUDED", ("insufficient data to estimate net yield",),
            tuple(flags), observed, estimates, scenarios, None, {}, pool.fetched_at, tuple(notes),
        )  # fmt: skip

    stability = Decimal(1) if cv is None else _CTX.divide(Decimal(1), Decimal(1) + cv)
    risk_factor = max(ZERO, Decimal(1) - Decimal("0.15") * Decimal(len(flags)))
    coverage_factor = min(Decimal(1), _CTX.divide(coverage, config.min_coverage))
    score = net_yield * stability * risk_factor * coverage_factor
    components = {
        "net_daily_yield_pct": _q(net_yield) or "",
        "stability_factor": _q(stability) or "",
        "risk_factor": _q(risk_factor) or "",
        "coverage_factor": _q(coverage_factor) or "",
    }
    return PoolScan(
        pool.address, pool.pair(), "RANKED", (), tuple(flags), observed, estimates, scenarios,
        score.quantize(QUANT), components, pool.fetched_at, tuple(notes),
    )  # fmt: skip


def rank(scans: Sequence[PoolScan]) -> list[PoolScan]:
    """RANKED pools by score descending, then EXCLUDED pools in input order."""
    ranked = sorted(
        (s for s in scans if s.status == "RANKED" and s.score is not None),
        key=lambda s: s.score or ZERO,
        reverse=True,
    )
    return ranked + [s for s in scans if s.status != "RANKED"]


def scan_all(
    pools: Sequence[PoolSnapshot],
    history: Callable[[str], tuple[Sequence[Candle], Sequence[VolumeBucket]]],
    *,
    config: ScanConfig = DEFAULT_CONFIG,
    now: datetime | None = None,
) -> list[PoolScan]:
    return rank([scan_pool(p, *history(p.address), config=config, now=now) for p in pools])
