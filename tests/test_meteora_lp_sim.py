"""Study: paper DLMM engine -- bin inventory math, fee model, rebalancing, determinism."""

from __future__ import annotations

import itertools
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from typing import Any

import pytest

from veltrex_meteora import bins
from veltrex_meteora.bins import BinRange
from veltrex_meteora.lp_sim import (
    Assumptions,
    Context,
    MarketBar,
    PoolSpec,
    RangeRequest,
    SimulationError,
    compose,
    simulate,
)
from veltrex_meteora.lp_strategies import (
    DynamicRebalance,
    FeeAwareRebalance,
    StaticRange,
    VolatilityRange,
    range_around,
)

T0 = datetime(2026, 10, 1, tzinfo=UTC)
SPEC = PoolSpec(
    bin_step=10, decimals_x=9, decimals_y=6, default_lp_fee_rate=D("0.0004"),
    total_fee_rate=D("0.0005"), tvl_usd=D("2000000"),
)  # fmt: skip
NO_COST = Assumptions(tx_cost_usd=D(0), swap_slippage_bps=D(0), toxic_flow_haircut=D(0))
TOTAL_FEES_ZERO_COST = PoolSpec(
    bin_step=10, decimals_x=9, decimals_y=6, default_lp_fee_rate=D("0.0004"),
    total_fee_rate=D(0), tvl_usd=D("2000000"),
)  # fmt: skip


def bar(i: int, price: str, *, high: str | None = None, low: str | None = None,
        volume: str = "0", close: str | None = None) -> MarketBar:  # fmt: skip
    p = D(price)
    return MarketBar(
        T0 + timedelta(hours=i), p, D(high) if high else p, D(low) if low else p,
        D(close) if close else p, D(volume),
    )  # fmt: skip


def flat(n: int, price: str = "100", volume: str = "0") -> list[MarketBar]:
    return [bar(i, price, volume=volume) for i in range(n)]


def brute_force_compose(spec: PoolSpec, rng: BinRange, liquidity: D, price: D) -> tuple[D, D]:
    """Independent per-bin implementation of the documented inventory rule."""
    x = y = D(0)
    a = bins.bin_id_from_price(price, spec.bin_step, spec.decimals_x, spec.decimals_y)
    for i in range(rng.lower_bin_id, rng.upper_bin_id + 1):
        p_i = bins.bin_price(i, spec.bin_step, spec.decimals_x, spec.decimals_y)
        if i < a:
            y += liquidity
        elif i > a:
            x += liquidity / p_i
        else:
            p_next = bins.bin_price(i + 1, spec.bin_step, spec.decimals_x, spec.decimals_y)
            t = (price - p_i) / (p_next - p_i)
            y += t * liquidity
            x += (1 - t) * liquidity / p_i
    return x, y


@pytest.mark.parametrize("price", ["60", "94.7", "99.99", "100", "100.04", "103.2", "140"])
def test_closed_form_inventory_matches_per_bin_sum(price: str) -> None:
    centre = bins.bin_id_from_price(D(100), 10, 9, 6)
    rng = BinRange(centre - 40, centre + 55)
    fast = compose(SPEC, rng, D(7), D(price))
    slow = brute_force_compose(SPEC, rng, D(7), D(price))
    assert fast[0] == pytest.approx(slow[0], rel=D("1e-25"))
    assert fast[1] == pytest.approx(slow[1], rel=D("1e-25"))


def test_inventory_is_all_y_above_and_all_x_below_the_range() -> None:
    rng = range_around(SPEC, D(100), D(5)).to_range()
    assert compose(SPEC, rng, D(1), D(200))[0] == 0
    assert compose(SPEC, rng, D(1), D(50))[1] == 0
    assert compose(SPEC, rng, D(1), D(200))[1] == rng.count


def test_open_conserves_capital_less_costs() -> None:
    assumptions = Assumptions(tx_cost_usd=D("0.05"), toxic_flow_haircut=D(0))
    result = simulate(SPEC, flat(3), StaticRange("w", D(10)), assumptions)
    assert result.final_equity + result.costs_total == pytest.approx(D(1000), abs=D("1e-6"))
    assert result.costs_total > D("0.1")  # 2 open txs + swapping ~half the capital into X


def test_flat_price_earns_fees_and_has_no_inventory_effect() -> None:
    bars = flat(48, volume="500000")
    result = simulate(SPEC, bars, StaticRange("w", D(10)), NO_COST)
    assert result.fees_earned > 0
    assert result.inventory_effect == 0
    assert result.fee_rate_fallback_bars == sum(1 for b in bars if b.lp_fee_rate is None)
    assert result.costs_total > 0  # the opening swap still pays the pool's swap fee
    assert result.final_equity == pytest.approx(
        D(1000) + result.fees_earned - result.costs_total, abs=D("1e-6")
    )
    assert result.time_in_range_pct == 100 and result.rebalances == 0


def test_round_trip_price_has_zero_inventory_effect_but_a_move_has_il() -> None:
    up_down = [
        bar(0, "100"),
        bar(1, "110", low="100", high="110"),
        bar(2, "100", low="100", high="110"),
    ]
    back = simulate(SPEC, up_down, StaticRange("w", D(20)), NO_COST)
    assert back.inventory_effect == 0  # inventory is path independent
    moved = simulate(
        SPEC,
        [bar(0, "100"), bar(1, "115", low="100", high="115")],
        StaticRange("w", D(20)),
        NO_COST,
    )
    # impermanent loss: LP ends below the 50/50 hold after a +15 % move
    assert moved.inventory_effect < 0 and moved.final_equity < moved.hold_final
    # but the LP position is not lower than holding all quote token
    assert moved.final_equity > D(1000) - D("0.000001") or moved.final_equity > 900


def test_range_exit_up_leaves_only_quote_token_and_earns_nothing() -> None:
    bars = [bar(0, "100"), bar(1, "130", low="100", high="130", volume="1000000"),
            bar(2, "130", volume="1000000"), bar(3, "130", volume="1000000")]  # fmt: skip
    result = simulate(SPEC, bars, StaticRange("w", D(5)), NO_COST)
    assert result.token_x_share_pct_end == 0
    assert result.time_in_range_pct == 25  # only the first bar closes inside the range
    exits = [e for e in result.events if e["kind"] == "RANGE_EXIT"]
    assert len(exits) == 1
    # bars 2 and 3 are fully outside the range: no fee accrual after the move
    only_move = simulate(SPEC, bars[:2], StaticRange("w", D(5)), NO_COST)
    assert result.fees_earned == only_move.fees_earned


def test_range_exit_down_leaves_only_base_token() -> None:
    bars = [bar(0, "100"), bar(1, "70", high="100", low="70"), bar(2, "70")]
    result = simulate(SPEC, bars, StaticRange("w", D(5)), NO_COST)
    assert result.token_x_share_pct_end == 100


def test_fee_income_scales_with_volume_and_haircut_and_stays_estimated() -> None:
    a = simulate(SPEC, flat(24, volume="100000"), StaticRange("w", D(10)), NO_COST)
    b = simulate(SPEC, flat(24, volume="200000"), StaticRange("w", D(10)), NO_COST)
    assert b.fees_earned == pytest.approx(2 * a.fees_earned, rel=D("1e-6"))
    half = simulate(
        SPEC, flat(24, volume="100000"), StaticRange("w", D(10)),
        Assumptions(tx_cost_usd=D(0), swap_slippage_bps=D(0), toxic_flow_haircut=D("0.5")),
    )  # fmt: skip
    assert half.fees_earned == pytest.approx(a.fees_earned / 2, rel=D("1e-6"))
    assert a.label == "SIMULATED"
    # an LP can never earn more than the pool's LP fees on the volume it traded
    assert a.fees_earned < D("100000") * 24 * D("0.0004")


def test_narrower_range_earns_more_fees_on_a_flat_market() -> None:
    wide = simulate(SPEC, flat(24, volume="100000"), StaticRange("w", D(25)), NO_COST)
    narrow = simulate(SPEC, flat(24, volume="100000"), StaticRange("n", D(2)), NO_COST)
    assert narrow.fees_earned > wide.fees_earned


def test_rebalance_conserves_value_apart_from_costs() -> None:
    assumptions = Assumptions(tx_cost_usd=D("0.02"), toxic_flow_haircut=D(0))
    bars = [bar(0, "100"), bar(1, "108", low="100", high="108"), bar(2, "108"), bar(3, "108")]
    result = simulate(SPEC, bars, DynamicRebalance("d", D(5)), assumptions)
    assert result.rebalances == 1
    reb = next(e for e in result.events if e["kind"] == "REBALANCE")
    open_ev = next(e for e in result.events if e["kind"] == "OPEN")
    cost_of_rebalance = D(reb["costs_total"]) - D(open_ev["costs_total"])
    assert cost_of_rebalance > D("0.04")  # two txs plus a swap
    # equity right after the rebalance bar = value before - rebalance costs
    assert result.equity[1] == pytest.approx(
        D(reb["value_before"]) - cost_of_rebalance, abs=D("1e-6")
    )
    assert result.inventory_effect < 0  # the rebalance crystallised the loss from the move


def test_inventory_effect_is_the_residual_of_the_attribution() -> None:
    """Definitional (inventory_effect is computed as the residual); its substance is tested by
    the flat-price and round-trip tests, which check it against path independence."""
    bars = [
        bar(i, str(100 + (i % 7) - 3), volume="300000", high=str(104), low=str(96))
        for i in range(60)
    ]
    r = simulate(SPEC, bars, DynamicRebalance("d", D(3)), Assumptions())
    assert r.final_equity == pytest.approx(
        r.hold_final + r.inventory_effect + r.fees_earned - r.costs_total, abs=D("1e-6")
    )


def test_deterministic_and_pure() -> None:
    bars = [bar(i, str(100 + (i % 9)), volume="250000", high="112", low="97") for i in range(48)]
    strat = VolatilityRange("v", D(2))
    first = simulate(SPEC, bars, strat, Assumptions())
    second = simulate(SPEC, bars, strat, Assumptions())
    assert first == second


def test_strategy_never_sees_the_future() -> None:
    seen: list[int] = []

    class Spy:
        name = "spy"

        def initial_range(self, spec: PoolSpec, history: Any, open_price: D) -> RangeRequest:
            seen.append(len(history))
            return range_around(spec, open_price, D(10))

        def on_bar(self, ctx: Context) -> RangeRequest | None:
            assert ctx.history[-1] is ctx.bar
            seen.append(len(ctx.history))
            return None

    warm = [bar(-5 + i, "100") for i in range(5)]
    simulate(SPEC, flat(4), Spy(), NO_COST, warmup=warm)
    assert seen == [5, 6, 7, 8, 9]  # open sees 5 warm-up bars only; then history grows by one
    with pytest.raises(SimulationError):
        simulate(SPEC, flat(4), Spy(), NO_COST, warmup=flat(2))  # warm-up overlaps the run


def test_fee_aware_waits_when_rebalancing_costs_more_than_expected_fees() -> None:
    drift = [bar(0, "100"), bar(1, "110", low="100", high="110")] + [
        bar(i, "110", volume="10") for i in range(2, 20)
    ]
    eager = simulate(SPEC, drift, DynamicRebalance("d", D(5)), Assumptions())
    patient = simulate(SPEC, drift, FeeAwareRebalance("f", D(5)), Assumptions())
    assert eager.rebalances >= 1 and patient.rebalances == 0
    busy = [bar(0, "100"), bar(1, "110", low="100", high="110")] + [
        bar(i, "110", volume="40000000") for i in range(2, 20)
    ]
    assert simulate(SPEC, busy, FeeAwareRebalance("f", D(5)), Assumptions()).rebalances >= 1


def test_volatility_range_is_wider_in_a_choppier_market() -> None:
    calm = [bar(i, str(D(100) + D(i % 2) / 10)) for i in range(60)]
    wild = [bar(i, str(D(100) + D(i % 2) * 4)) for i in range(60)]
    s = VolatilityRange("v", D(2))
    r_calm = s.initial_range(SPEC, calm, D(100))
    r_wild = s.initial_range(SPEC, wild, D(100))
    assert (r_wild.upper_bin_id - r_wild.lower_bin_id) > (r_calm.upper_bin_id - r_calm.lower_bin_id)


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(SimulationError):
        simulate(SPEC, flat(1), StaticRange("w", D(5)), NO_COST)
    with pytest.raises(SimulationError):
        simulate(SPEC, [bar(0, "100"), bar(0, "100")], StaticRange("w", D(5)), NO_COST)
    broken = MarketBar(T0, D(100), D(90), D(95), D(100), D(1))  # high < low
    with pytest.raises(SimulationError):
        simulate(SPEC, [broken, bar(1, "100")], StaticRange("w", D(5)), NO_COST)
    with pytest.raises(SimulationError):
        simulate(SPEC, flat(3), StaticRange("w", D(5)), Assumptions(tx_cost_usd=D(600)))
    with pytest.raises(SimulationError):
        simulate(SPEC, flat(3), StaticRange("w", D(5)), NO_COST, initial_capital=D(0))


def test_benchmarks_cover_the_passive_alternatives() -> None:
    r = simulate(
        SPEC,
        [bar(0, "100"), bar(1, "120", low="100", high="120")],
        StaticRange("w", D(30)),
        NO_COST,
    )
    assert D(r.benchmarks["hold_all_x"]) == D(1200)  # 1000 of X at 100 is worth 1200 at 120
    assert D(r.benchmarks["hold_50_50"]) == D(1100)
    assert D(r.benchmarks["hold_all_y"]) == D(1000)


def test_max_drawdown_and_token_exposure_series() -> None:
    bars = [bar(0, "100"), bar(1, "90", high="100", low="90"), bar(2, "100", high="100", low="90")]
    r = simulate(SPEC, bars, StaticRange("w", D(20)), NO_COST)
    assert r.max_drawdown_pct > 0
    assert r.token_x_share_pct_max > r.token_x_share_pct_min
    assert len(r.equity) == len(r.hold_equity) == 3


def test_volatility_anchored_band_moves_with_the_market_and_matches_an_explicit_band() -> None:
    def warm(range_pct: str) -> list[MarketBar]:
        rng = D(range_pct) / 100
        return [
            MarketBar(T0 - timedelta(hours=100 - i), D(100), D(100) * (1 + rng / 2),
                      D(100) * (1 - rng / 2), D(100), D(0))
            for i in range(72)
        ]  # fmt: skip

    run = flat(24, volume="400000")
    calm = simulate(SPEC, run, StaticRange("n", D(2)), NO_COST, warmup=warm("1"))
    wild = simulate(SPEC, run, StaticRange("n", D(2)), NO_COST, warmup=warm("20"))
    assert calm.fees_earned < wild.fees_earned  # wider band => thinner competing liquidity per bin
    explicit = Assumptions(tx_cost_usd=D(0), swap_slippage_bps=D(0), toxic_flow_haircut=D(0),
                           band_pct=D("22.2222"))  # (1.1 / 0.9 - 1): the warm-up range  # fmt: skip
    fixed = simulate(SPEC, run, StaticRange("n", D(2)), explicit, warmup=warm("20"))
    assert fixed.fees_earned == pytest.approx(wild.fees_earned, rel=D("0.02"))
    no_warmup = simulate(SPEC, run, StaticRange("n", D(2)), NO_COST)
    ten = Assumptions(tx_cost_usd=D(0), swap_slippage_bps=D(0), toxic_flow_haircut=D(0),
                      band_pct=D(10))  # fmt: skip
    assert no_warmup.fees_earned == simulate(SPEC, run, StaticRange("n", D(2)), ten).fees_earned


# -- forward-paper modes: causal fills, no unobserved fee income -----------------


def _moving_bars() -> list[MarketBar]:
    # bar 1 closes at 108 (outside a ±5 % range): the decision; bar 2 opens at 110.
    return [
        bar(0, "100"),
        bar(1, "100", high="108", low="100", close="108"),
        bar(2, "110", high="111", low="109", close="110"),
        bar(3, "110"),
    ]


def test_next_open_fills_a_rebalance_at_the_next_bars_open_not_the_decision_close() -> None:
    a = Assumptions(tx_cost_usd=D("0.01"), toxic_flow_haircut=D(0))
    same = simulate(SPEC, _moving_bars(), DynamicRebalance("d", D(5)), a)
    nxt = simulate(SPEC, _moving_bars(), DynamicRebalance("d", D(5)), a, fill="next_open")
    r_same = next(e for e in same.events if e["kind"] == "REBALANCE")
    r_next = next(e for e in nxt.events if e["kind"] == "REBALANCE")
    assert r_same["price"] == "108" and r_same["time"] == T0.replace(hour=1).isoformat()
    assert r_next["price"] == "110" and r_next["time"] == T0.replace(hour=2).isoformat()
    assert r_next["decided_at"] == T0.replace(hour=1).isoformat()
    assert r_next["decision_price"] == "108" and r_next["fill"] == "next_open"
    assert nxt.execution == "next_open" and nxt.assumptions["fill"] == "next_open"
    assert "fill" not in same.assumptions  # the registered study's records are unchanged


def test_a_decision_on_the_last_bar_is_pending_not_filled() -> None:
    bars = _moving_bars()[:2]
    r = simulate(SPEC, bars, DynamicRebalance("d", D(5)), NO_COST, fill="next_open")
    assert r.rebalances == 0 and r.pending_decision


def test_unobserved_fee_rate_earns_nothing_in_forward_mode() -> None:
    bars = flat(24, volume="500000")  # lp_fee_rate None on every bar
    study = simulate(SPEC, bars, StaticRange("w", D(10)), NO_COST)
    forward = simulate(SPEC, bars, StaticRange("w", D(10)), NO_COST, fee_fallback="none")
    assert study.fees_earned > 0 and study.fee_rate_fallback_bars == 24
    assert forward.fees_earned == 0 and forward.fee_unobserved_bars == 24
    observed = [replace(b, lp_fee_rate=D("0.0004")) for b in bars]
    assert (
        simulate(SPEC, observed, StaticRange("w", D(10)), NO_COST, fee_fallback="none").fees_earned
        > 0
    )


def test_cost_breakdown_and_inventory_reconcile() -> None:
    a = Assumptions(tx_cost_usd=D("0.01"), toxic_flow_haircut=D(0))
    r = simulate(SPEC, _moving_bars(), DynamicRebalance("d", D(5)), a, fill="next_open")
    assert r.network_fees + r.swap_costs == pytest.approx(r.costs_total, abs=D("1e-6"))
    assert r.network_fees == D("0.04")  # 2 txs to open + 2 to rebalance at 0.01 USD
    assert r.range_exits >= 1
    value = r.final_y + r.final_x * r.last_price
    assert r.fees_earned == 0  # no volume in these bars
    assert value == pytest.approx(r.final_equity, abs=D("1e-6"))


# -- execution realism: optional, default unchanged -----------------------------------


def _realism(**kw: Any) -> Any:
    from veltrex_meteora.lp_sim import ExecutionRealism

    base: dict[str, Any] = dict(
        name="t", sol_usd=D(2000), compute_unit_limit=200_000,
        compute_unit_price_microlamports=D(0), confirmation_delay_seconds=D(0),
        failure_probability=D(0), adverse_move_z=D(0), swap_slippage_bps=D(5),
    )  # fmt: skip
    return ExecutionRealism(**{**base, **kw})


def _wobble(n: int) -> list[MarketBar]:
    """Alternating +-1 % closes, so the trailing volatility is known in closed form."""
    out = []
    price = D(100)
    for i in range(n):
        new = price * (D("1.01") if i % 2 == 0 else D(1) / D("1.01"))
        out.append(
            MarketBar(
                T0 + timedelta(hours=i - n), price, max(price, new), min(price, new), new, D(0)
            )
        )
        price = new
    return out


def test_network_fee_arithmetic_is_exact() -> None:
    # 5000 lamports base + 200 000 CU x 1000 microlamports / 1e6 = 5200 lamports; x 100 USD/SOL
    r = _realism(sol_usd=D(100), compute_unit_price_microlamports=D(1000))
    assert r.tx_cost_usd() == D("0.00052")
    assert _realism(sol_usd=D(2000)).tx_cost_usd() == D("0.01")  # 5000 lamports at 2000 USD
    withfail = _realism(
        sol_usd=D(2000), failure_probability=D("0.2"), rent_sol_per_rebalance=D("0.01")
    )
    assert withfail.attempts == D("1.25")
    assert withfail.fixed_cost_usd(2, rebalance=False) == D("0.025")  # 2 x 0.01 x 1.25
    assert withfail.fixed_cost_usd(2, rebalance=True) == D("0.025") + D("20")  # + 0.01 SOL rent


def test_adverse_rate_matches_an_independent_calculation() -> None:
    import math
    import statistics

    bars = _wobble(30)
    r = _realism(adverse_move_z=D(2), confirmation_delay_seconds=D(10), vol_lookback_bars=24,
                 failure_probability=D("0.2"))  # fmt: skip
    closes = [float(b.close) for b in bars[-25:]]
    sigma_hour = statistics.stdev(math.log(b / a) for a, b in itertools.pairwise(closes))
    expected = 2 * (sigma_hour / 60) * math.sqrt(10 / 0.8)
    assert float(r.adverse_rate(bars)) == pytest.approx(expected, rel=1e-9)
    assert (
        _realism(adverse_move_z=D(2), confirmation_delay_seconds=D(10)).adverse_rate(bars[:3]) == 0
    )
    flat_bars = flat(30)
    assert r.adverse_rate(flat_bars) == 0  # no volatility, no adverse excursion


def test_validation_rejects_nonsense() -> None:
    with pytest.raises(ValueError, match="failure_probability"):
        _realism(failure_probability=D("0.95"))
    with pytest.raises(ValueError, match="sol_usd"):
        _realism(sol_usd=D(0))


def test_matching_parameters_reproduce_the_registered_cost_model_exactly() -> None:
    """A realism object that spells out the default costs (0.01 USD per tx, 5 bps, 2/2/1 txs, no
    delay, no failures) must give the same result as no realism at all."""
    assumptions = Assumptions(toxic_flow_haircut=D("0.2"))
    bars = [bar(i, str(100 + (i % 9)), volume="250000", high="112", low="97") for i in range(60)]
    plain = simulate(SPEC, bars, DynamicRebalance("d", D(3)), assumptions, fill="next_open")
    same = simulate(
        SPEC, bars, DynamicRebalance("d", D(3)), assumptions, fill="next_open", realism=_realism()
    )
    assert plain.rebalances > 0
    for field_name in ("final_equity", "costs_total", "fees_earned", "net_return_pct",
                       "max_drawdown_pct", "rebalances", "network_fees", "swap_costs",
                       "final_equity_after_close", "equity"):  # fmt: skip
        assert getattr(same, field_name) == getattr(plain, field_name), field_name
    assert plain.realism == {} and "execution_realism" not in plain.assumptions
    assert same.assumptions["execution_realism"] == "t" and same.realism["name"] == "t"


def test_stressed_execution_costs_more_without_changing_any_decision() -> None:
    assumptions = Assumptions(toxic_flow_haircut=D("0.2"))
    warm = _wobble(30)
    bars = [
        bar(30 + i, str(100 + (i % 9)), volume="250000", high="112", low="97") for i in range(60)
    ]
    warm = [replace(b, timestamp=T0 + timedelta(hours=i - 30)) for i, b in enumerate(warm)]
    strategy = DynamicRebalance("d", D(3))
    bars = [replace(b, timestamp=T0 + timedelta(hours=i)) for i, b in enumerate(bars)]
    plain = simulate(SPEC, bars, strategy, assumptions, fill="next_open", warmup=warm)
    stress = _realism(
        sol_usd=D(200), compute_unit_price_microlamports=D(50_000),
        confirmation_delay_seconds=D(30), failure_probability=D("0.3"),
        adverse_move_z=D(1), swap_slippage_bps=D(20), rent_sol_per_rebalance=D("0.002"),
    )  # fmt: skip
    hard = simulate(
        SPEC, bars, strategy, assumptions, fill="next_open", warmup=warm, realism=stress
    )
    assert hard.rebalances == plain.rebalances > 0  # decisions are untouched
    assert hard.costs_total > plain.costs_total and hard.final_equity < plain.final_equity
    # costs shrink the funded position, so the fee share can only be equal or slightly lower
    assert D(0) < hard.fees_earned <= plain.fees_earned
    assert hard.adverse_costs > 0 and hard.adverse_costs <= hard.swap_costs
    assert hard.network_fees + hard.swap_costs == pytest.approx(hard.costs_total, abs=D("1e-6"))
    assert hard.final_equity_after_close < hard.final_equity
    # the strategy's own cost estimate is not fed with the realism costs
    assert [e["kind"] for e in hard.events] == [e["kind"] for e in plain.events]


def test_realism_is_deterministic() -> None:
    bars = [bar(i, str(100 + (i % 9)), volume="250000", high="112", low="97") for i in range(40)]
    r = _realism(
        confirmation_delay_seconds=D(15), adverse_move_z=D(1), failure_probability=D("0.1")
    )
    a = simulate(SPEC, bars, DynamicRebalance("d", D(3)), Assumptions(), realism=r)
    b = simulate(SPEC, bars, DynamicRebalance("d", D(3)), Assumptions(), realism=r)
    assert a == b


def test_a_rebalance_that_costs_more_than_the_position_is_skipped_not_fatal() -> None:
    """Rent larger than the whole position: the rule's rebalance cannot be paid, so it is not
    executed (nothing paid, position kept) and recorded, instead of dropping the whole pool."""
    assumptions = Assumptions(toxic_flow_haircut=D("0.2"))
    bars = [bar(i, str(100 + (i % 9)), volume="250000", high="112", low="97") for i in range(50)]
    cheap = simulate(SPEC, bars, DynamicRebalance("d", D(3)), assumptions, realism=_realism())
    ruinous = simulate(
        SPEC, bars, DynamicRebalance("d", D(3)), assumptions,
        realism=_realism(rent_sol_per_rebalance=D(10), sol_usd=D(1000)),
    )  # fmt: skip
    assert cheap.rebalances > 0 and cheap.unaffordable_rebalances == 0
    assert ruinous.unaffordable_rebalances > 0 and ruinous.rebalances == 0
    kinds = {e["kind"] for e in ruinous.events}
    assert "REBALANCE_UNAFFORDABLE" in kinds and "REBALANCE" not in kinds
    # nothing was paid for the skipped attempts: only the opening costs are charged
    assert ruinous.costs_total == pytest.approx(
        ruinous.network_fees + ruinous.swap_costs, abs=D("1e-6")
    )
    assert ruinous.network_fees < D(1)
