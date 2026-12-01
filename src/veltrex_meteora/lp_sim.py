"""Deterministic paper DLMM liquidity-provision engine. SIMULATED, never executes anything.

Model (every simplification is an explicit, labelled assumption, see ``Assumptions``):

* Bins: price ``P_i = c * r**i`` with ``r = 1 + bin_step/10000`` and ``c = 10**(dec_x - dec_y)``
  (docs.meteora.ag DLMM formulas, DOCUMENTED). A position holds an equal liquidity value ``L`` in
  each bin of ``[lower, upper]`` (the "Spot" shape). Inside a bin liquidity is constant-sum.
* Inventory is a pure function of the market price ``p``: bins below the bin ``a`` containing ``p``
  hold only quote token Y, bins above hold only base token X, bin ``a`` holds a fraction
  ``t = (p - P_a) / (P_{a+1} - P_a)`` in Y. Sums over bins use closed-form geometric series, so a
  1000-bin position costs O(1) per bar.
* Position value and equity are marked at the market close in quote-token units. The quote token is
  treated as the unit of account (USD for USDC/USDT pools; for other quote tokens results are in
  quote-token units and say so).
* Fees: only bins the candle's [low, high] traverses can earn. The candle's volume is spread
  evenly over the bins it traverses; the LP share of each fee is ``L / (L + O)`` with ``O`` the
  liquidity of other LPs per bin. ``O`` is NOT observable historically (no bin-level history
  exists); it is derived from the pool's TVL under ``Assumptions.others_share`` / ``band_pct``.
  Fee income is therefore ESTIMATED and the module never claims to reproduce real fees.
* Adverse selection: informed flow trades against stale bin prices. Hourly bars cannot show it, so
  ``toxic_flow_haircut`` removes a fixed fraction of fee income (ASSUMPTION), on top of the
  impermanent loss that the inventory function produces by construction.
* Costs: ``tx_cost_usd`` per transaction, plus swap fee and slippage on the notional swapped to
  reach the target inventory when opening or rebalancing.

Identity (tested): ``final_equity = hold_final + inventory_effect + fees_earned - costs``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from decimal import Context as DecimalContext
from functools import lru_cache
from itertools import pairwise
from typing import Any, Protocol

from veltrex_meteora import bins as binmath
from veltrex_meteora.bins import BinRange

_CTX = DecimalContext(prec=50)
ZERO = Decimal(0)
ONE = Decimal(1)
HUNDRED = Decimal(100)
MONEY_QUANTUM = Decimal("0.00000001")


def money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANTUM, rounding=ROUND_HALF_EVEN)


@lru_cache(maxsize=65536)
def _raw(bin_id: int, bin_step: int) -> Decimal:
    return binmath.raw_bin_price(bin_id, bin_step)


@lru_cache(maxsize=65536)
def _floor_bin(price: Decimal, bin_step: int, dec_x: int, dec_y: int) -> int:
    return binmath.bin_id_from_price(price, bin_step, dec_x, dec_y, rounding=ROUND_FLOOR)


@dataclass(frozen=True, slots=True)
class PoolSpec:
    bin_step: int
    decimals_x: int
    decimals_y: int
    #: LP fee rate used when a bar carries none (base fee less protocol share), as a fraction.
    default_lp_fee_rate: Decimal
    #: Total pool fee rate (base + variable) charged to swaps we make when rebalancing, fraction.
    total_fee_rate: Decimal
    tvl_usd: Decimal
    symbol_x: str = "X"
    symbol_y: str = "Y"

    @property
    def scale(self) -> Decimal:
        return binmath.decimals_scale(self.decimals_x, self.decimals_y)


@dataclass(frozen=True, slots=True)
class MarketBar:
    """One candle of the pool's UI price (Y per X) with the day's LP fee rate (fraction)."""

    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    lp_fee_rate: Decimal | None = None


@dataclass(frozen=True, slots=True)
class Assumptions:
    """Everything the fee model needs that the data cannot supply. All ESTIMATED."""

    #: Share of the pool's TVL assumed to sit in the band around the price (rest is far away).
    others_share: Decimal = Decimal("0.5")
    #: Half-width of that band, percent of price. ``None`` = derive it from the warm-up bars as the
    #: median 24-bar (high - low) / low, clipped to 1..50 % ("volatility-anchored": liquidity sits
    #: where trading happens), falling back to 10 % without enough warm-up. A fixed 10 % band
    #: spreads the competing liquidity of a low-bin-step pool over thousands of bins and so
    #: overstates the share a narrow position earns (found in the first study run).
    band_pct: Decimal | None = None
    #: Fraction of fee income removed for adverse selection / toxic flow.
    toxic_flow_haircut: Decimal = Decimal("0.2")
    tx_cost_usd: Decimal = Decimal("0.01")
    txs_per_open: int = 2
    txs_per_rebalance: int = 2
    txs_per_close: int = 1
    #: Extra bps lost to price impact when swapping inventory, on top of the pool's total fee.
    swap_slippage_bps: Decimal = Decimal(5)

    def to_dict(self) -> dict[str, str]:
        return {k: str(getattr(self, k)) for k in self.__dataclass_fields__}  # band None -> 'None'


LAMPORTS_PER_SOL = Decimal(1_000_000_000)
MICRO = Decimal(1_000_000)
SECONDS_PER_HOUR = Decimal(3600)


@dataclass(frozen=True, slots=True)
class ExecutionRealism:
    """Optional execution-realism cost model. ``None`` everywhere keeps the registered
    simulator behaviour exactly. Every number is an explicit ASSUMPTION or a documented protocol
    value, never an observed execution outcome.

    It changes only what is CHARGED. The cost estimate a strategy looks at (the fee-aware rule's
    rebalance-cost input) and every decision rule stay as registered.

    * Network fee of one transaction = (base fee per signature x signatures + compute unit limit x
      compute unit price) in lamports, converted with ``sol_usd``.
    * Failed attempts pay the fee and are retried: with failure probability ``p`` the expected
      number of attempts is ``1 / (1 - p)`` (a deterministic expected value, no random draws).
    * Non-refundable account rent per rebalance (``rent_sol_per_rebalance``), not retried.
    * Price movement while the transaction is in flight: the expected adverse excursion
      ``z * sigma_second * sqrt(delay)`` charged on the swapped notional, where ``sigma_second`` is
      the trailing realised volatility of the hourly bars before the decision scaled by
      ``1 / sqrt(3600)`` (Brownian scaling, an ASSUMPTION) and ``delay`` is the confirmation delay
      times the expected number of attempts.
    """

    name: str
    sol_usd: Decimal
    compute_unit_limit: int
    compute_unit_price_microlamports: Decimal
    confirmation_delay_seconds: Decimal
    failure_probability: Decimal
    adverse_move_z: Decimal
    swap_slippage_bps: Decimal
    txs_per_open: int = 2
    txs_per_rebalance: int = 2
    txs_per_close: int = 1
    signatures_per_tx: int = 1
    base_fee_lamports_per_signature: int = 5000
    rent_sol_per_rebalance: Decimal = Decimal(0)
    vol_lookback_bars: int = 24

    def __post_init__(self) -> None:
        if not Decimal(0) <= self.failure_probability < Decimal("0.95"):
            raise ValueError("failure_probability must be in [0, 0.95)")
        if self.sol_usd <= 0 or self.vol_lookback_bars < 4:
            raise ValueError("sol_usd must be positive and vol_lookback_bars at least 4")

    @property
    def attempts(self) -> Decimal:
        return _CTX.divide(ONE, ONE - self.failure_probability)

    def tx_cost_usd(self) -> Decimal:
        lamports = Decimal(
            self.base_fee_lamports_per_signature * self.signatures_per_tx
        ) + _CTX.divide(self.compute_unit_limit * self.compute_unit_price_microlamports, MICRO)
        return _CTX.divide(lamports, LAMPORTS_PER_SOL) * self.sol_usd

    def fixed_cost_usd(self, tx_count: int, *, rebalance: bool) -> Decimal:
        """Network fees of ``tx_count`` transactions incl. expected retries, plus rent."""
        cost = self.tx_cost_usd() * tx_count * self.attempts
        if rebalance:
            cost += self.rent_sol_per_rebalance * self.sol_usd
        return cost

    def adverse_rate(self, history: Sequence[MarketBar]) -> Decimal:
        """Expected adverse price excursion during execution as a fraction of the swapped value."""
        closes = [b.close for b in history[-(self.vol_lookback_bars + 1) :]]
        if len(closes) < 5 or self.adverse_move_z == 0 or self.confirmation_delay_seconds == 0:
            return ZERO
        returns = [_CTX.ln(_CTX.divide(b, a)) for a, b in pairwise(closes)]
        mean = _CTX.divide(sum(returns, ZERO), Decimal(len(returns)))
        var = _CTX.divide(sum(((r - mean) ** 2 for r in returns), ZERO), Decimal(len(returns) - 1))
        sigma_second = _CTX.divide(_CTX.sqrt(var), _CTX.sqrt(SECONDS_PER_HOUR))
        delay = self.confirmation_delay_seconds * self.attempts
        return self.adverse_move_z * sigma_second * _CTX.sqrt(delay)

    def to_dict(self) -> dict[str, str]:
        return {k: str(getattr(self, k)) for k in self.__dataclass_fields__}


LEDGER_PHASES = ("open", "rebalance", "close")
LEDGER_KINDS = ("network_fees", "swap_costs", "bin_array_funding", "position_rent_nonrecoverable")


@dataclass(frozen=True, slots=True)
class RentModel:
    """Optional rent-aware accounting; ``None`` keeps the registered simulator.

    Separates, for the same initial TOTAL capital:

    * **Position rent** is held while a position exists. When ``position_rent_recoverable`` is
      set, it is a recoverable LOCK: it leaves the available trading capital but stays in the
      account's total equity and comes back at close (and shrinks/grows with the range on a
      rebalance). Otherwise it is a nonrecoverable cost paid for growth beyond the largest size
      reached so far.
    * **Bin array funding** is paid for every array the range needs that is not in
      ``existing_array_indexes`` (``None`` = every array exists). It is a nonrecoverable cost unless
      ``bin_array_rent_recoverable`` is set, in which case it is locked like position rent.
    * Network fees, swap costs and everything else are the simulator's usual costs.

    Recoverability flags are evidence, not assumptions: build the model with
    ``rent_accounting.model_from_verification`` which sets them only from a verification record.
    The rent is held in SOL; here it is valued at the constant ``sol_usd`` (ASSUMPTION: no SOL/USD
    exposure of the locked amount is modelled).
    """

    name: str
    sol_usd: Decimal
    lamports_per_byte: int
    observed_at: str
    source: str
    position_rent_recoverable: bool
    position_rent_evidence: str
    bin_array_rent_recoverable: bool = False
    bin_array_rent_evidence: str = "not verified: treated as nonrecoverable"
    existing_array_indexes: frozenset[int] | None = None
    account_header_bytes: int = 128
    position_base_bytes: int = 8120
    position_bytes_per_extra_bin: int = 112
    default_bins_per_position: int = 70
    max_bins_per_position: int = 1400
    bin_array_bytes: int = 10136
    bins_per_array: int = 70

    def __post_init__(self) -> None:
        if self.sol_usd <= 0 or self.lamports_per_byte <= 0:
            raise ValueError("sol_usd and lamports_per_byte must be positive")

    def account_rent_usd(self, data_bytes: int) -> Decimal:
        lamports = (data_bytes + self.account_header_bytes) * self.lamports_per_byte
        return _CTX.divide(Decimal(lamports), LAMPORTS_PER_SOL) * self.sol_usd

    def position_chunks(self, bins: int) -> list[int]:
        """Bin counts of the positions a range needs (``max_bins_per_position`` at most each)."""
        full, rest = divmod(bins, self.max_bins_per_position)
        return [self.max_bins_per_position] * full + ([rest] if rest else [])

    def position_rent_usd(self, bins: int) -> Decimal:
        total = ZERO
        for n in self.position_chunks(bins):
            extra = max(0, n - self.default_bins_per_position)
            total += self.account_rent_usd(
                self.position_base_bytes + extra * self.position_bytes_per_extra_bin
            )
        return total

    def bin_array_rent_usd(self) -> Decimal:
        return self.account_rent_usd(self.bin_array_bytes)

    def arrays_for(self, lower_bin: int, upper_bin: int) -> range:
        return range(lower_bin // self.bins_per_array, upper_bin // self.bins_per_array + 1)

    def to_config(self) -> dict[str, Any]:
        """Lossless JSON-safe form (stored in a paper account's ``account.json``)."""
        out: dict[str, Any] = {
            k: getattr(self, k) for k in self.__dataclass_fields__ if k != "existing_array_indexes"
        }
        out["sol_usd"] = str(self.sol_usd)
        arrays = self.existing_array_indexes
        out["existing_array_indexes"] = None if arrays is None else sorted(arrays)
        return out

    @staticmethod
    def from_config(raw: Mapping[str, Any]) -> RentModel:
        fields = {k: v for k, v in raw.items() if k in RentModel.__dataclass_fields__}
        fields["sol_usd"] = Decimal(str(fields["sol_usd"]))
        arrays = fields.get("existing_array_indexes")
        fields["existing_array_indexes"] = None if arrays is None else frozenset(arrays)
        return RentModel(**fields)

    def to_dict(self) -> dict[str, str]:
        out = {
            k: str(getattr(self, k))
            for k in self.__dataclass_fields__
            if k != "existing_array_indexes"
        }
        arrays = self.existing_array_indexes
        out["existing_array_indexes"] = (
            "all assumed to exist" if arrays is None else str(len(arrays))
        )
        return out


def compose(
    spec: PoolSpec, rng: BinRange, liquidity: Decimal, price: Decimal
) -> tuple[Decimal, Decimal]:
    """Token amounts (X, Y) held by an equal-liquidity position at market ``price``."""
    r_step, c = spec.bin_step, spec.scale
    n = rng.count
    a = _floor_bin(price, r_step, spec.decimals_x, spec.decimals_y)
    if a < rng.lower_bin_id:
        return _CTX.divide(liquidity, c) * _inv_sum(
            rng.lower_bin_id, rng.upper_bin_id, r_step
        ), ZERO
    if a > rng.upper_bin_id:
        return ZERO, liquidity * n
    p_a = c * _raw(a, r_step)
    p_next = c * _raw(a + 1, r_step)
    t = _CTX.divide(price - p_a, p_next - p_a)
    y = liquidity * (a - rng.lower_bin_id) + t * liquidity
    x = _CTX.divide(liquidity, c) * _inv_sum(a + 1, rng.upper_bin_id, r_step) + _CTX.divide(
        (ONE - t) * liquidity, p_a
    )
    return x, y


def _inv_sum(first: int, last: int, bin_step: int) -> Decimal:
    """Sum_{i=first..last} r**-i (closed form); zero for an empty range."""
    if last < first:
        return ZERO
    inv_r = _CTX.divide(ONE, _raw(1, bin_step))
    num = _CTX.divide(ONE, _raw(first, bin_step)) - _CTX.divide(ONE, _raw(last + 1, bin_step))
    return _CTX.divide(num, ONE - inv_r)


def value_in_y(x: Decimal, y: Decimal, price: Decimal) -> Decimal:
    return y + x * price


@dataclass(slots=True)
class Position:
    range: BinRange
    liquidity: Decimal
    fees_unclaimed: Decimal = ZERO

    def holdings(self, spec: PoolSpec, price: Decimal) -> tuple[Decimal, Decimal]:
        return compose(spec, self.range, self.liquidity, price)


@dataclass(frozen=True, slots=True)
class RangeRequest:
    """A strategy's wish: hold this bin range (inclusive)."""

    lower_bin_id: int
    upper_bin_id: int

    def to_range(self) -> BinRange:
        return BinRange(self.lower_bin_id, self.upper_bin_id)


@dataclass(frozen=True, slots=True)
class Context:
    """What a strategy may look at on a bar close (no future data)."""

    spec: PoolSpec
    bar: MarketBar
    history: Sequence[MarketBar]  # bars up to and including ``bar``
    position: Position
    active_bin_id: int
    in_range: bool
    bars_out_of_range: int
    fees_last_24_bars: Decimal
    #: ESTIMATED fee income per bar if the current position were in range (trailing 24 bars).
    expected_fee_per_bar: Decimal
    rebalance_cost_estimate: Decimal
    equity: Decimal


class Strategy(Protocol):
    @property
    def name(self) -> str: ...

    def initial_range(
        self, spec: PoolSpec, history: Sequence[MarketBar], open_price: Decimal
    ) -> RangeRequest: ...

    def on_bar(self, ctx: Context) -> RangeRequest | None: ...


@dataclass(frozen=True, slots=True)
class SimResult:
    strategy: str
    label: str
    start: datetime
    end: datetime
    bars: int
    initial_capital: Decimal
    final_equity: Decimal
    final_equity_after_close: Decimal
    net_return_pct: Decimal
    hold_final: Decimal
    hold_return_pct: Decimal
    excess_vs_hold_pct: Decimal
    fees_earned: Decimal
    costs_total: Decimal
    #: Residual by definition: final - hold - fees + costs (path-independence is tested separately).
    inventory_effect: Decimal
    rebalances: int
    time_in_range_pct: Decimal
    max_drawdown_pct: Decimal
    token_x_share_pct_min: Decimal
    token_x_share_pct_max: Decimal
    token_x_share_pct_end: Decimal
    equity: tuple[Decimal, ...]
    hold_equity: tuple[Decimal, ...]
    events: tuple[dict[str, Any], ...]
    assumptions: dict[str, str] = field(default_factory=dict)
    #: Final value of the cost-free passive alternatives started with the same capital.
    benchmarks: dict[str, str] = field(default_factory=dict)
    #: Bars without an observed day fee rate, which used the pool's configured base LP fee.
    fee_rate_fallback_bars: int = 0
    #: Forward-paper accounting detail; deliberately NOT part of ``summary()``.
    execution: str = "same_close"
    fee_fallback: str = "config"
    start_price: Decimal = ZERO
    last_price: Decimal = ZERO
    final_x: Decimal = ZERO
    final_y: Decimal = ZERO
    network_fees: Decimal = ZERO  # ESTIMATED: txs x tx_cost_usd
    swap_costs: Decimal = ZERO  # swap fee + slippage on inventory swaps
    range_exits: int = 0
    fee_unobserved_bars: int = 0  # bars that earned no fee because no rate was observed
    pending_decision: bool = False  # a decision on the last bar, not yet fillable
    adverse_costs: Decimal = ZERO  # part of swap_costs: expected price movement in flight
    realism: dict[str, str] = field(default_factory=dict)  # {} = the registered cost model
    unaffordable_rebalances: int = 0  # decisions that cost more than the whole position
    #: Cost ledger by phase and kind. Its sum is ``costs_total`` plus the closing network fee
    #: (which ``final_equity_after_close`` deducts and ``costs_total`` leaves out).
    ledger: dict[str, dict[str, str]] = field(default_factory=dict)
    #: Rent-aware accounting (empty without a ``RentModel``).
    rent: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, str]:
        keys = (
            "strategy", "label", "bars", "initial_capital", "final_equity", "net_return_pct",
            "hold_return_pct", "excess_vs_hold_pct", "fees_earned", "costs_total",
            "inventory_effect", "rebalances", "time_in_range_pct", "max_drawdown_pct",
            "token_x_share_pct_min", "token_x_share_pct_max", "token_x_share_pct_end",
            "fee_rate_fallback_bars",
        )  # fmt: skip
        return {k: str(getattr(self, k)) for k in keys}


def _rent_summary(
    rent: RentModel,
    sim: LpSimulator,
    equity: Sequence[Decimal],
    locked: Sequence[Decimal],
    initial_capital: Decimal,
) -> dict[str, Any]:
    """Locked and deployable capital over the run, and what the model was built from."""
    n = Decimal(len(equity))
    deployed = [e - lk for e, lk in zip(equity, locked, strict=True)]
    locked_avg = _CTX.divide(sum(locked, ZERO), n)
    deployed_avg = _CTX.divide(sum(deployed, ZERO), n)
    return {
        "model": rent.to_dict(),
        "initial_total_capital": str(initial_capital),
        "locked_avg_usd": str(money(locked_avg)),
        "locked_peak_usd": str(money(max(locked))),
        "locked_final_usd": str(money(locked[-1])),
        "locked_avg_pct_of_initial": str(money(_CTX.divide(locked_avg, initial_capital) * HUNDRED)),
        "locked_peak_pct_of_initial": str(
            money(_CTX.divide(max(locked), initial_capital) * HUNDRED)
        ),
        "returned_at_close_usd": str(money(sim.rent_locked_total())),
        "deployed_avg_usd": str(money(deployed_avg)),
        "deployed_avg_pct_of_initial": str(
            money(_CTX.divide(deployed_avg, initial_capital) * HUNDRED)
        ),
        "bin_arrays_initialised": sim.arrays_initialised,
        "total_equity_includes_recoverable_rent": True,
    }


class SimulationError(ValueError):
    pass


class UnaffordableError(SimulationError):
    """The costs of an open or rebalance exceed the value being deployed."""


#: ``same_close``: a rebalance decided on a bar's close fills at that close (the registered
#: m12-lp-1 model; optimistic). ``next_open``: it fills at the next bar's open, the earliest
#: causally available price (forward paper bots).
FILL_MODES = ("same_close", "next_open")
#: ``config``: a bar without an observed fee rate uses the pool's configured base fee (study);
#: ``none``: it earns no fee (forward paper bots never credit unobserved fee income).
FEE_FALLBACKS = ("config", "none")


class LpSimulator:
    """Stateful engine; ``simulate`` is the pure entry point (same inputs, same outputs)."""

    def __init__(
        self,
        spec: PoolSpec,
        assumptions: Assumptions,
        strategy: Strategy,
        initial_capital: Decimal,
        warmup: Sequence[MarketBar] = (),
        *,
        fill: str = "same_close",
        fee_fallback: str = "config",
        realism: ExecutionRealism | None = None,
        rent: RentModel | None = None,
    ) -> None:
        if initial_capital <= 0:
            raise SimulationError("initial_capital must be positive")
        if fill not in FILL_MODES or fee_fallback not in FEE_FALLBACKS:
            raise SimulationError(f"fill must be one of {FILL_MODES}, fee_fallback {FEE_FALLBACKS}")
        self.fill = fill
        self.fee_fallback = fee_fallback
        self.realism = realism
        self.adverse_costs = ZERO
        self.unaffordable_rebalances = 0
        self.rent = rent
        self.rent_locked_position = ZERO
        self.rent_locked_arrays = ZERO
        self._position_rent_paid_high_water = ZERO
        self.arrays_initialised = 0
        self._existing_arrays: set[int] | None = (
            None
            if rent is None or rent.existing_array_indexes is None
            else set(rent.existing_array_indexes)
        )
        self.ledger: dict[str, dict[str, Decimal]] = {
            phase: dict.fromkeys(LEDGER_KINDS, ZERO) for phase in LEDGER_PHASES
        }
        self.network_fees = ZERO
        self.swap_costs = ZERO
        self.range_exits = 0
        self.fee_unobserved_bars = 0
        self._pending: tuple[RangeRequest, str, MarketBar] | None = None
        self.spec = spec
        self.a = assumptions
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.position: Position | None = None
        self.cash = initial_capital  # quote-token units not in a position
        self.fees_total = ZERO
        self.costs_total = ZERO
        self.events: list[dict[str, Any]] = []
        self.rebalances = 0
        self._hold_x = ZERO
        self._hold_y = ZERO
        self._history: list[MarketBar] = list(warmup)
        self._warmup: tuple[MarketBar, ...] = tuple(warmup)
        self._fees_by_bar: list[Decimal] = []
        self._bars_out = 0
        self._in_range_bars = 0
        self._others: Decimal | None = None
        self._halted = False

    # -- helpers -------------------------------------------------------------------------------

    def _swap_cost_rate(self) -> Decimal:
        return self.spec.total_fee_rate + _CTX.divide(self.a.swap_slippage_bps, Decimal(10_000))

    def _others_per_bin(self, price: Decimal) -> Decimal:
        if self._others is None:
            frac = _CTX.divide(self._band_pct(), HUNDRED)
            lo = _floor_bin(
                price * (ONE - frac), self.spec.bin_step, self.spec.decimals_x, self.spec.decimals_y
            )
            hi = _floor_bin(
                price * (ONE + frac), self.spec.bin_step, self.spec.decimals_x, self.spec.decimals_y
            )
            band_bins = max(1, hi - lo + 1)
            self._others = _CTX.divide(self.a.others_share * self.spec.tvl_usd, Decimal(band_bins))
        return self._others

    def _band_pct(self) -> Decimal:
        if self.a.band_pct is not None:
            return self.a.band_pct
        warm = self._warmup
        if len(warm) < 48:
            return Decimal(10)
        ranges = []
        for i in range(0, len(warm) - 23, 12):
            window = warm[i : i + 24]
            low = min(b.low for b in window)
            ranges.append(_CTX.divide(max(b.high for b in window) - low, low) * HUNDRED)
        ranges.sort()
        return min(Decimal(50), max(Decimal(1), ranges[len(ranges) // 2]))

    def _unit_composition(self, rng: BinRange, price: Decimal) -> tuple[Decimal, Decimal, Decimal]:
        x1, y1 = compose(self.spec, rng, ONE, price)
        return x1, y1, value_in_y(x1, y1, price)

    def _fund_position(
        self,
        rng: BinRange,
        price: Decimal,
        value: Decimal,
        x_have: Decimal,
        tx_count: int,
        *,
        rebalance: bool = False,
    ) -> Position:
        """Convert (value, x_have) into a position over ``rng``, paying tx and swap costs."""
        x1, _y1, v1 = self._unit_composition(rng, price)
        adverse_rate = ZERO
        if self.realism is None:
            rate = self._swap_cost_rate()
            fixed = self.a.tx_cost_usd * tx_count
        else:
            r = self.realism
            adverse_rate = r.adverse_rate(self._history)
            rate = (
                self.spec.total_fee_rate
                + _CTX.divide(r.swap_slippage_bps, Decimal(10_000))
                + adverse_rate
            )
            fixed = r.fixed_cost_usd(
                r.txs_per_rebalance if rebalance else r.txs_per_open, rebalance=rebalance
            )
        # Rent-aware extras; all zero without a RentModel.
        phase = "rebalance" if rebalance else "open"
        lock_target: Decimal | None = None
        new_arrays: list[int] = []
        array_funding = position_nonrecoverable = lock_delta = ZERO
        if self.rent is not None:
            rm = self.rent
            if self._existing_arrays is not None:
                new_arrays = [
                    i for i in rm.arrays_for(rng.lower_bin_id, rng.upper_bin_id)
                    if i not in self._existing_arrays
                ]  # fmt: skip
            array_funding = len(new_arrays) * rm.bin_array_rent_usd()
            position_rent = rm.position_rent_usd(rng.count)
            if rm.position_rent_recoverable:
                lock_target = position_rent
                lock_delta = position_rent - self.rent_locked_position
            else:
                position_nonrecoverable = max(
                    ZERO, position_rent - self._position_rent_paid_high_water
                )
        # Swap |x_have - L*x1| at price*rate: solve for L on both sign branches, keep the
        # consistent one.
        net = value - fixed - lock_delta - array_funding - position_nonrecoverable
        liq_buy_x = _CTX.divide(
            net - rate * price * x_have, v1 - rate * price * x1
        )  # x_have >= L*x1
        liq_sell_x = _CTX.divide(
            net + rate * price * x_have, v1 + rate * price * x1
        )  # x_have < L*x1
        liquidity = liq_buy_x if liq_buy_x * x1 <= x_have else liq_sell_x
        if liquidity <= 0:
            raise UnaffordableError("costs exceed the capital being deployed")
        swapped = abs(x_have - liquidity * x1) * price
        swap_cost = rate * swapped
        self.network_fees += fixed
        self.swap_costs += swap_cost
        self.adverse_costs += adverse_rate * swapped
        self.ledger[phase]["network_fees"] += fixed
        self.ledger[phase]["swap_costs"] += swap_cost
        cost = fixed + swap_cost
        if self.rent is not None:
            # state changes only after the funding succeeded (an unaffordable rebalance: none)
            if self._existing_arrays is not None:
                self._existing_arrays.update(new_arrays)
            self.arrays_initialised += len(new_arrays)
            if self.rent.bin_array_rent_recoverable:
                self.rent_locked_arrays += array_funding
            else:
                cost += array_funding
                self.ledger[phase]["bin_array_funding"] += array_funding
            if lock_target is not None:
                self.rent_locked_position = lock_target
            else:
                self._position_rent_paid_high_water += position_nonrecoverable
                cost += position_nonrecoverable
                self.ledger[phase]["position_rent_nonrecoverable"] += position_nonrecoverable
        self._pay(cost)
        return Position(rng, liquidity)

    def _pay(self, amount: Decimal) -> None:
        self.costs_total += amount

    def _equity(self, price: Decimal) -> tuple[Decimal, Decimal]:
        """(equity, token-X share of position value in percent)."""
        if self.position is None:
            return self.cash, ZERO
        x, y = self.position.holdings(self.spec, price)
        pos_value = value_in_y(x, y, price)
        share = ZERO if pos_value == 0 else _CTX.divide(x * price, pos_value) * HUNDRED
        locked = self.rent_locked_position + self.rent_locked_arrays
        return pos_value + self.position.fees_unclaimed + self.cash + locked, share

    def rent_locked_total(self) -> Decimal:
        return self.rent_locked_position + self.rent_locked_arrays

    def _event(self, kind: str, bar: MarketBar, **fields: Any) -> None:
        self.events.append({"kind": kind, "time": bar.timestamp.isoformat(), **fields})

    # -- lifecycle -----------------------------------------------------------------------------

    def open(self, bar: MarketBar, request: RangeRequest) -> None:
        rng = request.to_range()
        price = bar.open
        pos = self._fund_position(rng, price, self.cash, ZERO, self.a.txs_per_open)
        self.cash = ZERO
        self.position = pos
        x, y = pos.holdings(self.spec, price)
        self._event(
            "OPEN", bar, lower_bin=rng.lower_bin_id, upper_bin=rng.upper_bin_id,
            liquidity_per_bin=str(money(pos.liquidity)), price=str(price),
            x=str(x), y=str(money(y)), costs_total=str(money(self.costs_total)),
        )  # fmt: skip
        # Passive-holding benchmark: the SAME capital, 50 % X / 50 % Y at the opening price,
        # without any cost (which favours holding).
        half = self.initial_capital / 2
        self._hold_x = _CTX.divide(half, price)
        self._hold_y = half

    def _accrue_fees(self, bar: MarketBar) -> None:
        pos = self.position
        if pos is None or bar.volume <= 0:
            self._fees_by_bar.append(ZERO)
            return
        sp = self.spec
        low_bin = _floor_bin(bar.low, sp.bin_step, sp.decimals_x, sp.decimals_y)
        high_bin = _floor_bin(bar.high, sp.bin_step, sp.decimals_x, sp.decimals_y)
        lo = max(low_bin, pos.range.lower_bin_id)
        hi = min(high_bin, pos.range.upper_bin_id)
        if hi < lo:
            self._fees_by_bar.append(ZERO)
            return
        traversed = high_bin - low_bin + 1
        if bar.lp_fee_rate is None and self.fee_fallback == "none":
            # Forward paper: no observed fee rate for this bar, so no fee income is credited.
            self.fee_unobserved_bars += 1
            self._fees_by_bar.append(ZERO)
            return
        rate = bar.lp_fee_rate if bar.lp_fee_rate is not None else sp.default_lp_fee_rate
        per_bin_volume = _CTX.divide(bar.volume, Decimal(traversed))
        others = self._others_per_bin(bar.open)
        share = _CTX.divide(pos.liquidity, pos.liquidity + others)
        gross = (hi - lo + 1) * per_bin_volume * rate * share
        fees = gross * (ONE - self.a.toxic_flow_haircut)
        pos.fees_unclaimed += fees
        self.fees_total += fees
        self._fees_by_bar.append(fees)

    def rebalance(
        self,
        bar: MarketBar,
        request: RangeRequest,
        reason: str,
        *,
        at_open: bool = False,
        decided: MarketBar | None = None,
    ) -> None:
        """Re-centre at ``bar``'s close (``same_close``), or at its open when a decision taken on
        the previous bar's close is filled at the earliest causally available price."""
        pos = self.position
        if pos is None:
            raise SimulationError("no position to rebalance")
        price = bar.open if at_open else bar.close
        x, y = pos.holdings(self.spec, price)
        value = value_in_y(x, y, price) + pos.fees_unclaimed  # fees are claimed in the same txs
        rng = request.to_range()
        old = pos.range
        try:
            funded = self._fund_position(
                rng, price, value, x, self.a.txs_per_rebalance, rebalance=True
            )
        except UnaffordableError:
            # The rule asked for a rebalance that costs more than the whole position. It is not
            # executed (nothing is paid, the position stays) and the event is recorded.
            self.unaffordable_rebalances += 1
            self._event(
                "REBALANCE_UNAFFORDABLE", bar, reason=reason, price=str(price),
                value_before=str(money(value)),
            )  # fmt: skip
            return
        self.position = funded
        self.rebalances += 1
        self._bars_out = 0
        self._event(
            "REBALANCE", bar, reason=reason,
            from_lower=old.lower_bin_id, from_upper=old.upper_bin_id,
            lower_bin=rng.lower_bin_id, upper_bin=rng.upper_bin_id, price=str(price),
            value_before=str(money(value)), costs_total=str(money(self.costs_total)),
            **(
                {"fill": "next_open", "decided_at": decided.timestamp.isoformat(),
                 "decision_price": str(decided.close)}
                if decided is not None else {}
            ),
        )  # fmt: skip

    # -- main loop -----------------------------------------------------------------------------

    def step(self, bar: MarketBar) -> None:
        if bar.low > bar.high or not bar.low <= bar.close <= bar.high or bar.low <= 0:
            raise SimulationError(f"inconsistent bar at {bar.timestamp}")
        if self.position is None:
            # Opens at this bar's OPEN: the strategy sees only bars strictly before it.
            self.open(bar, self.strategy.initial_range(self.spec, self._history, bar.open))
        elif self._pending is not None:
            pending_request, pending_reason, decided = self._pending
            self._pending = None
            self.rebalance(bar, pending_request, pending_reason, at_open=True, decided=decided)
        self._history.append(bar)
        self._accrue_fees(bar)
        sp = self.spec
        active = _floor_bin(bar.close, sp.bin_step, sp.decimals_x, sp.decimals_y)
        assert self.position is not None
        was_in = self._bars_out == 0
        in_range = self.position.range.contains(active)
        self._bars_out = 0 if in_range else self._bars_out + 1
        self._in_range_bars += 1 if in_range else 0
        if was_in and not in_range:
            self.range_exits += 1
            self._event("RANGE_EXIT", bar, active_bin=active, price=str(bar.close))
        elif not was_in and in_range:
            self._event("RANGE_ENTER", bar, active_bin=active, price=str(bar.close))
        equity, _share = self._equity(bar.close)
        ctx = Context(
            spec=sp, bar=bar, history=self._history, position=self.position,
            active_bin_id=active, in_range=in_range, bars_out_of_range=self._bars_out,
            fees_last_24_bars=sum(self._fees_by_bar[-24:], ZERO),
            expected_fee_per_bar=self._expected_fee_per_bar(bar),
            rebalance_cost_estimate=self._rebalance_cost_estimate(equity, bar.close),
            equity=equity,
        )  # fmt: skip
        request = self.strategy.on_bar(ctx)
        reason = getattr(self.strategy, "halt_reason", None)
        if reason is not None and not self._halted:
            self._halted = True
            self._event("HALT", bar, reason=reason)
        if request is not None:
            if self.fill == "same_close":
                self.rebalance(bar, request, "STRATEGY")
            else:  # next_open: filled at the next bar's open, never at the decision price
                self._pending = (request, "STRATEGY", bar)

    def _expected_fee_per_bar(self, bar: MarketBar) -> Decimal:
        """Trailing-24-bar pool LP fees per bar times our liquidity share (uniform-bin model)."""
        assert self.position is not None
        recent = self._history[-24:]
        pool_fees = sum(
            (b.volume * (self.spec.default_lp_fee_rate if b.lp_fee_rate is None else b.lp_fee_rate)
             for b in recent),
            ZERO,
        )  # fmt: skip
        share = _CTX.divide(
            self.position.liquidity, self.position.liquidity + self._others_per_bin(bar.open)
        )
        return (
            _CTX.divide(pool_fees, Decimal(len(recent))) * share * (ONE - self.a.toxic_flow_haircut)
        )

    def _rebalance_cost_estimate(self, equity: Decimal, price: Decimal) -> Decimal:
        """Upper-bound estimate: fixed tx cost + swapping half of the position."""
        return self.a.tx_cost_usd * self.a.txs_per_rebalance + self._swap_cost_rate() * equity / 2


def simulate(
    spec: PoolSpec,
    bars: Sequence[MarketBar],
    strategy: Strategy,
    assumptions: Assumptions = Assumptions(),  # noqa: B008 - frozen dataclass of defaults
    initial_capital: Decimal = Decimal(1000),
    label: str = "SIMULATED",
    warmup: Sequence[MarketBar] = (),
    *,
    fill: str = "same_close",
    fee_fallback: str = "config",
    realism: ExecutionRealism | None = None,
    rent: RentModel | None = None,
) -> SimResult:
    """Run ``strategy`` over ``bars``. Pure and deterministic. ``warmup`` bars (strictly earlier)
    are visible to the strategy but are not simulated."""
    if len(bars) < 2:
        raise SimulationError("need at least two bars")
    for earlier, later in pairwise(bars):
        if later.timestamp <= earlier.timestamp:
            raise SimulationError("bars must be strictly increasing in time")
    if warmup and warmup[-1].timestamp >= bars[0].timestamp:
        raise SimulationError("warmup must end before the first simulated bar")
    sim = LpSimulator(
        spec, assumptions, strategy, initial_capital, warmup,
        fill=fill, fee_fallback=fee_fallback, realism=realism, rent=rent,
    )  # fmt: skip
    equity: list[Decimal] = []
    hold: list[Decimal] = []
    shares: list[Decimal] = []
    locked_series: list[Decimal] = []
    for bar in bars:
        sim.step(bar)
        eq, share = sim._equity(bar.close)
        locked_series.append(sim.rent_locked_total())
        equity.append(eq)
        shares.append(share)
        hold.append(sim._hold_y + sim._hold_x * bar.close)
    last = bars[-1]
    final = equity[-1]
    close_cost = (
        assumptions.tx_cost_usd * assumptions.txs_per_close
        if realism is None
        else realism.fixed_cost_usd(realism.txs_per_close, rebalance=False)
    )
    sim.ledger["close"]["network_fees"] += close_cost
    hold_final = hold[-1]
    peak = equity[0]
    max_dd = ZERO
    for value in equity:
        peak = max(peak, value)
        drawdown = _CTX.divide(peak - value, peak) * HUNDRED
        max_dd = max(max_dd, drawdown)
    net_return = _CTX.divide(final - initial_capital, initial_capital) * HUNDRED
    hold_return = _CTX.divide(hold_final - initial_capital, initial_capital) * HUNDRED
    inventory_effect = final - hold_final - sim.fees_total + sim.costs_total
    final_x, final_y = sim.position.holdings(spec, last.close) if sim.position else (ZERO, ZERO)
    return SimResult(
        strategy=strategy.name,
        label=label,
        start=bars[0].timestamp,
        end=last.timestamp,
        bars=len(bars),
        initial_capital=initial_capital,
        final_equity=money(final),
        final_equity_after_close=money(final - close_cost),
        net_return_pct=money(net_return),
        hold_final=money(hold_final),
        hold_return_pct=money(hold_return),
        excess_vs_hold_pct=money(net_return - hold_return),
        fees_earned=money(sim.fees_total),
        costs_total=money(sim.costs_total),
        inventory_effect=money(inventory_effect),
        rebalances=sim.rebalances,
        time_in_range_pct=money(
            _CTX.divide(Decimal(sim._in_range_bars), Decimal(len(bars))) * HUNDRED
        ),
        max_drawdown_pct=money(max_dd),
        token_x_share_pct_min=money(min(shares)),
        token_x_share_pct_max=money(max(shares)),
        token_x_share_pct_end=money(shares[-1]),
        equity=tuple(money(v) for v in equity),
        hold_equity=tuple(money(v) for v in hold),
        events=tuple(sim.events),
        assumptions={
            **assumptions.to_dict(),
            # recorded only when not the default, so the registered study outputs are unchanged
            **({"fill": fill} if fill != "same_close" else {}),
            **({"fee_fallback": fee_fallback} if fee_fallback != "config" else {}),
            **({"execution_realism": realism.name} if realism is not None else {}),
            **({"rent_model": rent.name} if rent is not None else {}),
        },
        benchmarks={
            "hold_50_50": str(money(hold_final)),
            "hold_all_x": str(money(_CTX.divide(initial_capital, bars[0].open) * last.close)),
            "hold_all_y": str(money(initial_capital)),
        },
        fee_rate_fallback_bars=(
            sum(1 for b in bars if b.lp_fee_rate is None) if fee_fallback == "config" else 0
        ),
        execution=fill,
        fee_fallback=fee_fallback,
        start_price=bars[0].open,
        last_price=last.close,
        final_x=final_x,
        final_y=money(final_y),
        network_fees=money(sim.network_fees),
        swap_costs=money(sim.swap_costs),
        range_exits=sim.range_exits,
        fee_unobserved_bars=sim.fee_unobserved_bars,
        pending_decision=sim._pending is not None,
        adverse_costs=money(sim.adverse_costs),
        realism={} if realism is None else realism.to_dict(),
        unaffordable_rebalances=sim.unaffordable_rebalances,
        ledger={
            phase: {kind: str(money(v)) for kind, v in kinds.items()}
            for phase, kinds in sim.ledger.items()
        },
        rent={}
        if rent is None
        else _rent_summary(rent, sim, equity, locked_series, initial_capital),
    )
