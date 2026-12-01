"""rent-aware PAPER accounting -- numerical, deterministic, hand-computed.

Zero-fee pool and zero costs wherever the arithmetic should be exact. Rent figures:
position (70 bins) = (8120 + 128) x 5080 lamports = 41 899 840 = 0.04189984 SOL;
bin array = (10136 + 128) x 5080 = 52 141 120 = 0.05214112 SOL.
At 100 USD per SOL these are 4.189984 and 5.214112 USD."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal as D
from typing import Any

import pytest
from test_meteora_lp_sim import NO_COST, SPEC, TOTAL_FEES_ZERO_COST, bar, flat

from veltrex_meteora import rent_accounting as ra
from veltrex_meteora.lp_sim import (
    LpSimulator,
    RangeRequest,
    RentModel,
    SimulationError,
    simulate,
)
from veltrex_meteora.lp_strategies import DynamicRebalance, StaticRange

POSITION_70 = D("4.189984")
ARRAY = D("5.214112")


def model(**kw: Any) -> RentModel:
    base: dict[str, Any] = dict(
        name="t", sol_usd=D(100), lamports_per_byte=5080, observed_at="2026-10-21T11:17:32Z",
        source="test", position_rent_recoverable=True, position_rent_evidence="test",
    )  # fmt: skip
    return RentModel(**{**base, **kw})


def test_rent_arithmetic_matches_the_program() -> None:
    m = model()
    assert m.position_rent_usd(70) == POSITION_70 and m.position_rent_usd(1) == POSITION_70
    assert m.bin_array_rent_usd() == ARRAY
    # each bin beyond 70 adds 112 bytes: 568 960 lamports = 0.00056896 SOL = 0.056896 USD
    assert m.position_rent_usd(71) - m.position_rent_usd(70) == D("0.056896")
    assert m.position_chunks(1400) == [1400] and m.position_chunks(1401) == [1400, 1]
    assert m.position_chunks(2800) == [1400, 1400] and m.position_chunks(1) == [1]
    # the measured simulation: 252 bins -> data 28 504 bytes -> 145 450 560 lamports
    assert m.position_rent_usd(252) == D("145450560") / D(10**9) * 100
    assert list(m.arrays_for(-71, 70)) == [-2, -1, 0, 1] and list(m.arrays_for(0, 69)) == [0]
    with pytest.raises(ValueError, match="positive"):
        model(sol_usd=D(0))


def test_total_equity_includes_recoverable_rent_while_deployable_capital_excludes_it() -> None:
    bars = flat(10)
    plain = simulate(TOTAL_FEES_ZERO_COST, bars, StaticRange("s", D(3)), NO_COST)
    rented = simulate(TOTAL_FEES_ZERO_COST, bars, StaticRange("s", D(3)), NO_COST, rent=model())
    assert plain.final_equity == D(1000) and rented.final_equity == D(1000)  # nothing is lost
    r = rented.rent
    assert r["locked_avg_usd"] == "4.18998400" and r["locked_peak_usd"] == "4.18998400"
    assert (
        r["returned_at_close_usd"] == "4.18998400" and r["total_equity_includes_recoverable_rent"]
    )
    assert D(r["deployed_avg_usd"]) == D(1000) - POSITION_70  # the working capital
    assert D(r["deployed_avg_pct_of_initial"]) == D("99.58100160")
    assert r["locked_avg_pct_of_initial"] == "0.41899840"
    assert rented.costs_total == 0 and rented.hold_final == plain.hold_final == D(1000)
    # every equity mark (drawdown, returns) is on the TOTAL, so a flat market shows no drawdown
    assert set(rented.equity) == {D(1000)} and rented.max_drawdown_pct == 0


def test_nonrecoverable_position_rent_is_a_cost_not_a_lock() -> None:
    bars = flat(10)
    r = simulate(
        TOTAL_FEES_ZERO_COST, bars, StaticRange("s", D(3)), NO_COST,
        rent=model(position_rent_recoverable=False, position_rent_evidence="not verified"),
    )  # fmt: skip
    assert r.final_equity == D(1000) - POSITION_70 and r.costs_total == POSITION_70
    assert D(r.ledger["open"]["position_rent_nonrecoverable"]) == POSITION_70
    assert D(r.rent["locked_peak_usd"]) == 0 and D(r.rent["returned_at_close_usd"]) == 0


def test_bin_array_funding_is_paid_once_per_array_and_is_a_cost() -> None:
    bars = flat(10)
    r = simulate(
        TOTAL_FEES_ZERO_COST, bars, StaticRange("s", D(3)), NO_COST,
        rent=model(existing_array_indexes=frozenset()),
    )  # fmt: skip
    # a +-3 % range at bin step 10 is 59 bins; its bin ids lie in some arrays, none exist yet
    arrays = r.rent["bin_arrays_initialised"]
    assert arrays >= 1
    assert D(r.ledger["open"]["bin_array_funding"]) == arrays * ARRAY
    assert (
        r.final_equity == D(1000) - arrays * ARRAY
    )  # the locked position rent comes back at close
    # all arrays exist -> no funding
    ok = simulate(
        TOTAL_FEES_ZERO_COST, bars, StaticRange("s", D(3)), NO_COST,
        rent=model(existing_array_indexes=None),
    )  # fmt: skip
    assert ok.rent["bin_arrays_initialised"] == 0
    assert D(ok.ledger["open"]["bin_array_funding"]) == 0
    # a recoverable array deposit is a lock, not a cost
    locked = simulate(
        TOTAL_FEES_ZERO_COST, bars, StaticRange("s", D(3)), NO_COST,
        rent=model(existing_array_indexes=frozenset(), bin_array_rent_recoverable=True),
    )  # fmt: skip
    assert locked.final_equity == D(1000) and locked.costs_total == 0
    assert D(locked.rent["locked_peak_usd"]) == POSITION_70 + arrays * ARRAY


def test_arrays_initialised_by_one_rebalance_are_reused_by_the_next() -> None:
    # price walks up through two ranges, then back: arrays initialised once stay initialised
    sim = LpSimulator(
        TOTAL_FEES_ZERO_COST, NO_COST, StaticRange("s", D(3)), D(1000), (),
        rent=model(existing_array_indexes=frozenset()),
    )  # fmt: skip
    sim.step(bar(0, "100"))
    first = sim.arrays_initialised
    assert first >= 1 and sim.ledger["open"]["bin_array_funding"] == first * ARRAY
    request = RangeRequest(
        sim.position.range.lower_bin_id + 140, sim.position.range.upper_bin_id + 140
    )  # type: ignore[union-attr]
    sim.rebalance(bar(1, "100"), request, "t")
    second = sim.arrays_initialised
    assert second > first  # two more arrays were new
    back = RangeRequest(request.lower_bin_id - 140, request.upper_bin_id - 140)
    sim.rebalance(bar(2, "100"), back, "t")
    assert sim.arrays_initialised == second  # the original arrays already exist: nothing to pay
    assert sim.ledger["rebalance"]["bin_array_funding"] == (second - first) * ARRAY


def test_rent_lock_follows_the_range_width_on_a_rebalance() -> None:
    sim = LpSimulator(
        TOTAL_FEES_ZERO_COST, NO_COST, StaticRange("s", D(3)), D(1000), (), rent=model(),
    )  # fmt: skip
    sim.step(bar(0, "100"))
    assert sim.rent_locked_total() == POSITION_70
    low = sim.position.range.lower_bin_id  # type: ignore[union-attr]
    wide = RangeRequest(low, low + 251)  # 252 bins: an extended position
    sim.rebalance(bar(1, "100"), wide, "t")
    assert sim.rent_locked_total() == model().position_rent_usd(252)
    total, _ = sim._equity(D(100))
    assert total == D(1000)  # the extra lock came out of deployable capital, not out of equity
    sim.rebalance(bar(2, "100"), RangeRequest(low, low + 9), "t")  # back to a small position
    assert sim.rent_locked_total() == POSITION_70  # the surplus lock is released
    assert sim._equity(D(100))[0] == D(1000)


def test_an_unaffordable_rebalance_changes_no_rent_state() -> None:
    opening = StaticRange("s", D(3)).initial_range(TOTAL_FEES_ZERO_COST, [], D(100))
    covering = frozenset(model().arrays_for(opening.lower_bin_id, opening.upper_bin_id))
    expensive = model(sol_usd=D(20000), existing_array_indexes=covering)  # opening is affordable
    sim = LpSimulator(
        TOTAL_FEES_ZERO_COST, NO_COST, StaticRange("s", D(3)), D(1000), (), rent=expensive,
    )  # fmt: skip
    sim.step(bar(0, "100"))
    assert sim.arrays_initialised == 0
    before = (sim.rent_locked_total(), sim.arrays_initialised, set(sim._existing_arrays or ()))
    low = sim.position.range.lower_bin_id  # type: ignore[union-attr]
    sim.rebalance(bar(1, "100"), RangeRequest(low, low + 3000), "t")  # 3 positions + many arrays
    assert sim.unaffordable_rebalances == 1 and sim.rebalances == 0
    assert (
        sim.rent_locked_total(),
        sim.arrays_initialised,
        set(sim._existing_arrays or ()),
    ) == before
    assert sim.events[-1]["kind"] == "REBALANCE_UNAFFORDABLE"
    with pytest.raises(SimulationError, match="exceed"):  # opening has no such fallback
        LpSimulator(
            TOTAL_FEES_ZERO_COST, NO_COST, StaticRange("s", D(3)), D(1000), (),
            rent=model(sol_usd=D(20000), existing_array_indexes=frozenset()),
        ).step(bar(0, "100"))  # fmt: skip


def test_ledger_separates_phases_and_adds_up() -> None:
    bars = [bar(i, str(100 + (i % 9)), volume="250000", high="112", low="97") for i in range(60)]
    assumptions = replace(NO_COST, tx_cost_usd=D("0.01"), swap_slippage_bps=D(5))
    r = simulate(SPEC, bars, DynamicRebalance("d", D(3)), assumptions, rent=model())
    assert r.rebalances > 0
    total = sum(D(v) for phase in r.ledger.values() for v in phase.values())
    close = D(r.ledger["close"]["network_fees"])
    assert close == D("0.01") and abs(total - (r.costs_total + close)) <= D("0.00001")
    assert D(r.ledger["open"]["network_fees"]) == D("0.02")  # 2 transactions to open
    assert D(r.ledger["rebalance"]["network_fees"]) == D("0.02") * r.rebalances
    assert D(r.ledger["open"]["swap_costs"]) > 0 and D(r.ledger["rebalance"]["swap_costs"]) > 0
    # the same ledger exists, with no rent, for the registered model
    plain = simulate(SPEC, bars, DynamicRebalance("d", D(3)), assumptions)
    assert plain.rent == {} and D(plain.ledger["open"]["position_rent_nonrecoverable"]) == 0
    assert r.final_equity_after_close == r.final_equity - close


def test_rent_aware_run_is_deterministic_and_leaves_decisions_alone() -> None:
    bars = [bar(i, str(100 + (i % 9)), volume="250000", high="112", low="97") for i in range(60)]
    a = simulate(SPEC, bars, DynamicRebalance("d", D(3)), NO_COST, rent=model())
    b = simulate(SPEC, bars, DynamicRebalance("d", D(3)), NO_COST, rent=model())
    plain = simulate(SPEC, bars, DynamicRebalance("d", D(3)), NO_COST)
    assert a == b and a.rebalances == plain.rebalances
    assert a.hold_final == plain.hold_final  # the hold benchmark is the same TOTAL capital
    assert a.assumptions["rent_model"] == "t" and "rent_model" not in plain.assumptions


# -- recoverability only from evidence --------------------------------------------------------


def _acc(pre: int | None, post: int | None) -> dict[str, Any]:
    return {"address": "A", "pre_lamports": pre, "post_lamports": post, "post_data_len": 8120}


def verification(
    *, closed: bool = True, payer_loss: int = 10_000, array_err: Any = None
) -> dict[str, Any]:
    runs = {
        "position_70_bins": {
            "err": None,
            "bins": 70,
            "accounts": [_acc(None, 41_899_840), _acc(10**9, 10**9 - 41_909_840)],
        },
        "create_then_close_position_same_tx": {
            "err": None,
            "bins": 70,
            "accounts": [_acc(None, 0 if closed else 41_899_840), _acc(10**9, 10**9 - payer_loss)],
        },
        "initialize_then_close_bin_array_same_signer": {
            "err": array_err,
            "accounts": [_acc(None, None), _acc(1, 1)],
        },
    }
    return {
        "observed_at": "2026-10-21T11:17:32.912Z",
        "slot": 459609399,
        "source": "https://rpc.example",
        "sdk_version": "1.9.14",
        "idl": {"name": "lb_clmm", "version": "0.12.0"},
        "rent_sysvar": {"lamports_per_byte_year": "5080", "exemption_threshold": 1.0},
        "C_simulation": {"runs": runs},
    }


def test_position_rent_is_recoverable_only_with_evidence() -> None:
    m = ra.model_from_verification(verification(), sol_usd=D(100), existing_array_indexes=None)
    assert m.position_rent_recoverable and "fees only" in m.position_rent_evidence
    assert m.lamports_per_byte == 5080 and m.observed_at == "2026-10-21T11:17:32.912Z"
    assert "slot 459609399" in m.source and "https://rpc.example" in m.source
    # the position stayed open: no recovery
    assert not ra.model_from_verification(
        verification(closed=False), sol_usd=D(100), existing_array_indexes=None
    ).position_rent_recoverable
    # the payer lost the rent as well as the fee: no recovery
    assert not ra.model_from_verification(
        verification(payer_loss=41_909_840), sol_usd=D(100), existing_array_indexes=None
    ).position_rent_recoverable
    # no record at all
    empty = {**verification(), "C_simulation": {"runs": {}}}
    m0 = ra.model_from_verification(empty, sol_usd=D(100), existing_array_indexes=None)
    assert (
        not m0.position_rent_recoverable
        and "treated as nonrecoverable" in m0.position_rent_evidence
    )


def test_bin_array_rent_verdict_from_the_admin_check() -> None:
    admin_only = {"InstructionError": [1, {"Custom": 6015}]}
    m = ra.model_from_verification(
        verification(array_err=admin_only), sol_usd=D(100), existing_array_indexes=None
    )
    assert not m.bin_array_rent_recoverable and "InvalidAdmin" in m.bin_array_rent_evidence
    other = {"InstructionError": [1, {"Custom": 1}]}
    assert not ra.model_from_verification(
        verification(array_err=other), sol_usd=D(100), existing_array_indexes=None
    ).bin_array_rent_recoverable
    ok = ra.model_from_verification(
        verification(array_err=None), sol_usd=D(100), existing_array_indexes=None
    )
    assert (
        ok.bin_array_rent_recoverable
    )  # only if the funder's close was accepted and the array is gone


def test_existing_arrays_come_from_the_snapshot_and_the_visited_span() -> None:
    pool = {"ranges": [
        {"lower": 0, "upper": 150, "missing_indexes": [2]},  # arrays 0, 1, 2; 2 is missing
        {"lower": -70, "upper": -1, "missing_indexes": []},  # array -1
    ]}  # fmt: skip
    assert ra.existing_arrays_from_snapshot(pool, (-140, -71)) == {-2, -1, 0, 1}


def test_model_roundtrips_through_a_paper_account_config() -> None:
    m = ra.model_from_verification(verification(), sol_usd=D(100), existing_array_indexes=[3, 1, 2])
    again = RentModel.from_config(m.to_config())
    assert again == m and again.existing_array_indexes == frozenset({1, 2, 3})
    none = ra.model_from_verification(verification(), sol_usd=D(100), existing_array_indexes=None)
    assert RentModel.from_config(none.to_config()).existing_array_indexes is None
