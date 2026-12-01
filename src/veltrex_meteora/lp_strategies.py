"""Paper LP strategies compared in the study. Each is a small, deterministic rule over ``Context``.

Passive token holding is not a strategy here: ``SimResult.hold_*`` / ``benchmarks`` carry it for
every run, started with the same capital on the same bars.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from decimal import Context as DecimalContext
from itertools import pairwise

from veltrex_meteora import bins
from veltrex_meteora.lp_sim import Context, MarketBar, PoolSpec, RangeRequest, Strategy

_D = DecimalContext(prec=40)
HUNDRED = Decimal(100)


def range_around(spec: PoolSpec, price: Decimal, halfwidth_pct: Decimal) -> RangeRequest:
    """Smallest bin range covering ``price * (1 -/+ halfwidth)``; always contains ``price``."""
    frac = _D.divide(halfwidth_pct, HUNDRED)
    lower = bins.bin_id_from_price(
        price * (1 - frac), spec.bin_step, spec.decimals_x, spec.decimals_y, rounding=ROUND_FLOOR
    )
    upper = bins.bin_id_from_price(
        price * (1 + frac), spec.bin_step, spec.decimals_x, spec.decimals_y, rounding=ROUND_CEILING
    )
    return RangeRequest(lower, upper)


def trailing_daily_volatility_pct(
    history: Sequence[MarketBar], lookback: int = 72
) -> Decimal | None:
    """Sample stdev of hourly log returns of closes x sqrt(24), percent; None if < 24 returns."""
    closes = [b.close for b in history[-(lookback + 1) :]]
    returns = [_D.ln(_D.divide(b, a)) for a, b in pairwise(closes) if a > 0 and b > 0]
    if len(returns) < 24:
        return None
    mean = _D.divide(sum(returns, Decimal(0)), Decimal(len(returns)))
    var = _D.divide(
        sum((_D.power(r - mean, 2) for r in returns), Decimal(0)), Decimal(len(returns) - 1)
    )
    return _D.multiply(_D.sqrt(var) * _D.sqrt(Decimal(24)), HUNDRED)


@dataclass(frozen=True, slots=True)
class StaticRange:
    """Fixed half-width around the opening price; never rebalances."""

    name: str
    halfwidth_pct: Decimal

    def initial_range(
        self, spec: PoolSpec, history: Sequence[MarketBar], open_price: Decimal
    ) -> RangeRequest:
        return range_around(spec, open_price, self.halfwidth_pct)

    def on_bar(self, ctx: Context) -> RangeRequest | None:
        return None


@dataclass(frozen=True, slots=True)
class VolatilityRange:
    """Half-width = ``k`` x trailing daily volatility (clipped); re-set from fresh volatility when
    the price leaves the range."""

    name: str
    k: Decimal = Decimal(2)
    floor_pct: Decimal = Decimal(2)
    cap_pct: Decimal = Decimal(40)
    fallback_pct: Decimal = Decimal(5)

    def _halfwidth(self, history: Sequence[MarketBar]) -> Decimal:
        vol = trailing_daily_volatility_pct(history)
        raw = self.fallback_pct if vol is None else self.k * vol
        return min(self.cap_pct, max(self.floor_pct, raw))

    def initial_range(
        self, spec: PoolSpec, history: Sequence[MarketBar], open_price: Decimal
    ) -> RangeRequest:
        return range_around(spec, open_price, self._halfwidth(history))

    def on_bar(self, ctx: Context) -> RangeRequest | None:
        if ctx.in_range:
            return None
        return range_around(ctx.spec, ctx.bar.close, self._halfwidth(ctx.history))


@dataclass(frozen=True, slots=True)
class DynamicRebalance:
    """Fixed half-width; re-centre on the close that leaves the range, whatever it costs."""

    name: str
    halfwidth_pct: Decimal = Decimal(5)

    def initial_range(
        self, spec: PoolSpec, history: Sequence[MarketBar], open_price: Decimal
    ) -> RangeRequest:
        return range_around(spec, open_price, self.halfwidth_pct)

    def on_bar(self, ctx: Context) -> RangeRequest | None:
        if ctx.in_range:
            return None
        return range_around(ctx.spec, ctx.bar.close, self.halfwidth_pct)


@dataclass(frozen=True, slots=True)
class FeeAwareRebalance:
    """Like ``DynamicRebalance`` but only re-centres when the estimated fee income over the next
    ``horizon_bars`` exceeds ``margin`` x the estimated rebalance cost (both ESTIMATED)."""

    name: str
    halfwidth_pct: Decimal = Decimal(5)
    horizon_bars: int = 48
    margin: Decimal = Decimal("1.5")

    def initial_range(
        self, spec: PoolSpec, history: Sequence[MarketBar], open_price: Decimal
    ) -> RangeRequest:
        return range_around(spec, open_price, self.halfwidth_pct)

    def on_bar(self, ctx: Context) -> RangeRequest | None:
        if ctx.in_range:
            return None
        benefit = ctx.expected_fee_per_bar * self.horizon_bars
        if benefit > self.margin * ctx.rebalance_cost_estimate:
            return range_around(ctx.spec, ctx.bar.close, self.halfwidth_pct)
        return None


@dataclass(slots=True)
class Guarded:
    """Risk limits around any strategy (deterministic; build a fresh one per replay).

    Halts (no further rebalancing, position left as is) when the equity drawdown from its peak
    exceeds ``max_drawdown_pct``, and refuses a rebalance when ``max_rebalances_per_day`` is
    already used in the current UTC day. ``halt_reason`` is read by the simulator and journaled
    once.
    """

    inner: Strategy
    max_drawdown_pct: Decimal = Decimal(50)
    max_rebalances_per_day: int = 6
    peak: Decimal = Decimal(0)
    halt_reason: str | None = None
    _used: dict[str, int] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.inner.name

    def initial_range(
        self, spec: PoolSpec, history: Sequence[MarketBar], open_price: Decimal
    ) -> RangeRequest:
        return self.inner.initial_range(spec, history, open_price)

    def on_bar(self, ctx: Context) -> RangeRequest | None:
        self.peak = max(self.peak, ctx.equity)
        if self.halt_reason is None and self.peak > 0:
            drawdown = (self.peak - ctx.equity) * HUNDRED / self.peak
            if drawdown > self.max_drawdown_pct:
                self.halt_reason = (
                    f"drawdown {drawdown:.2f} % above limit {self.max_drawdown_pct} %"
                )
        if self.halt_reason is not None:
            return None
        request = self.inner.on_bar(ctx)
        if request is None:
            return None
        day = ctx.bar.timestamp.strftime("%Y-%m-%d")
        if self._used.get(day, 0) >= self.max_rebalances_per_day:
            return None
        self._used[day] = self._used.get(day, 0) + 1
        return request
