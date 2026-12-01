"""Study: forward paper LP accounts -- creation, intake, restart recovery, torn lines, divergence,
risk limits. A fake client serves hourly candles; no network."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest

from veltrex_meteora.addresses import InvalidAddressError
from veltrex_meteora.lp_paper import LpPaperError, LpPaperStore, make_strategy
from veltrex_meteora.lp_sim import Assumptions
from veltrex_meteora.models import Candle, PoolSnapshot, VolumeBucket, parse_iso, parse_pool

FIX = Path(__file__).resolve().parents[0] / "fixtures" / "meteora"
POOL = "5rCf1DM8LjKTw4YqhnoLcngyZYeNnQqztScTogYHAS6"
HOUR0 = datetime(2026, 10, 10, 0, tzinfo=UTC)


def price_at(i: int) -> D:
    """Deterministic zig-zag around 100 (hour index i from HOUR0)."""
    return D(100) + D((i * 7) % 13) / 4 - D(3)


class FakeClient:
    def __init__(self) -> None:
        raw = json.loads((FIX / "pool_sol_usdc.json").read_text(), parse_float=D)
        self.pool: PoolSnapshot = parse_pool(raw, fetched_at=HOUR0, source_url="u")
        self.down = False
        self.calls = 0

    def get_pool(self, address: str) -> PoolSnapshot:
        return self.pool

    def get_ohlcv_range(
        self, address: str, timeframe: str, start: datetime, end: datetime
    ) -> list[Candle]:
        self.calls += 1
        if end <= start:  # the real client refuses this too
            raise ValueError("end must be after start")
        if self.down:
            from veltrex_meteora.client import MeteoraApiError

            raise MeteoraApiError("down")
        out = []
        t = start.replace(minute=0, second=0, microsecond=0)
        while t <= end:
            i = int((t - HOUR0).total_seconds() // 3600)
            o, c = price_at(i), price_at(i + 1)
            out.append(Candle(t, o, max(o, c) + D("0.3"), min(o, c) - D("0.3"), c, D(300000)))
            t += timedelta(hours=1)
        return out

    def get_volume_range(
        self, address: str, timeframe: str, start: datetime, end: datetime
    ) -> list[VolumeBucket]:
        if end <= start:
            raise ValueError("end must be after start")
        days = (end - start).days + 1
        return [
            VolumeBucket(start + timedelta(days=i), D(7_000_000), D(2800), D(300))
            for i in range(days)
        ]


class Clock:
    def __init__(self, at: datetime) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at


def make(tmp_path: Path, at: datetime) -> tuple[LpPaperStore, Clock, Any]:
    clock = Clock(at)
    return LpPaperStore(tmp_path / "paper", now=clock), clock, FakeClient()


NOW0 = HOUR0 + timedelta(days=5, minutes=20)


def test_create_writes_config_warmup_and_empty_log(tmp_path: Path) -> None:
    store, _clock, client = make(tmp_path, NOW0)
    cfg = store.create(client, POOL, "static", {"halfwidth_pct": "10"})
    assert cfg.id == "lp-1" and cfg.status == "RUNNING" and cfg.quote_is_usd is True
    folder = tmp_path / "paper" / "lp-1"
    assert len((folder / "warmup.csv").read_text().splitlines()) == 1 + 72
    assert (folder / "bars.csv").read_text().strip().count("\n") == 0  # header only
    assert store.list_ids() == ["lp-1"]
    assert store.create(client, POOL, "dynamic").id == "lp-2"


def test_create_validates_inputs(tmp_path: Path) -> None:
    store, _c, client = make(tmp_path, NOW0)
    with pytest.raises(InvalidAddressError):
        store.create(client, "not-an-address", "static")
    with pytest.raises(LpPaperError):
        store.create(client, POOL, "martingale")
    with pytest.raises(LpPaperError):
        store.create(client, POOL, "static", {"halfwidth_pct": "5", "leverage": "10"})
    with pytest.raises(LpPaperError):
        store.create(client, POOL, "static", initial_capital=D(0))
    with pytest.raises(LpPaperError):
        make_strategy("static", {"nope": 1})
    with pytest.raises(LpPaperError, match="halfwidth_pct"):
        make_strategy("static", {"halfwidth_pct": "-5"})
    with pytest.raises(LpPaperError, match="horizon_bars"):
        make_strategy("fee_aware", {"horizon_bars": "100000"})
    with pytest.raises(LpPaperError, match="max_drawdown_pct"):
        store.create(client, POOL, "static", max_drawdown_pct=D(0))
    with pytest.raises(LpPaperError, match="max_rebalances_per_day"):
        store.create(client, POOL, "static", max_rebalances_per_day=0)
    assert store.list_ids() == []


def test_update_appends_only_closed_bars_and_journals_events(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "dynamic", {"halfwidth_pct": "2"})
    clock.at = NOW0 + timedelta(hours=10)
    added = store.update(client, "lp-1")
    assert added == 9  # the hour in progress at creation is never used
    snap = store.snapshot("lp-1")
    assert snap.bars_logged == 9 and snap.result is not None
    assert (
        snap.result.label == "SIMULATED_FORWARD_PAPER" and snap.label == "SIMULATED_FORWARD_PAPER"
    )
    last = snap.last_bar
    assert last is not None and last + timedelta(hours=1) <= clock.at  # the open hour is never used
    events = [
        json.loads(x) for x in (tmp_path / "paper/lp-1/events.jsonl").read_text().splitlines()
    ]
    assert events[0]["kind"] == "OPEN" and [e["seq"] for e in events] == list(
        range(1, len(events) + 1)
    )
    assert store.update(client, "lp-1") == 0  # nothing new within the same hour


def test_restart_recovers_identically_and_never_duplicates_events(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "dynamic", {"halfwidth_pct": "2"})
    clock.at = NOW0 + timedelta(hours=30)
    store.update(client, "lp-1")
    before = store.snapshot("lp-1")
    journal = (tmp_path / "paper/lp-1/events.jsonl").read_text()
    # a "restart": a brand-new store object over the same files
    reborn = LpPaperStore(tmp_path / "paper", now=clock)
    after = reborn.snapshot("lp-1")
    assert after.result == before.result and after.position == before.position
    reborn.replay_and_journal("lp-1")
    reborn.replay_and_journal("lp-1")
    assert (tmp_path / "paper/lp-1/events.jsonl").read_text() == journal
    # and it keeps going from where it was
    clock.at += timedelta(hours=5)
    assert reborn.update(client, "lp-1") == 5


def test_torn_last_lines_are_ignored_and_rederived(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "dynamic", {"halfwidth_pct": "2"})
    clock.at = NOW0 + timedelta(hours=12)
    store.update(client, "lp-1")
    good = store.snapshot("lp-1")
    folder = tmp_path / "paper/lp-1"
    with (folder / "bars.csv").open("a") as handle:
        handle.write("2026-10-1")  # crash mid-append
    with (folder / "events.jsonl").open("a") as handle:
        handle.write('{"seq": 99, "kind": "REB')
    again = store.snapshot("lp-1")
    assert again.result == good.result and again.bars_logged == good.bars_logged
    assert store.replay_and_journal("lp-1").status == "RUNNING"
    # resume: the fragments are truncated before the next append, never glued onto
    clock.at += timedelta(hours=4)
    assert store.update(client, "lp-1") == 4
    assert store.load_config("lp-1").status == "RUNNING"
    assert "2026-10-1\n" not in (folder / "bars.csv").read_text()
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    fresh = LpPaperStore(tmp_path / "paper", now=clock)
    assert fresh.snapshot("lp-1").result == store.snapshot("lp-1").result


def test_concurrent_updates_never_duplicate_rows(tmp_path: Path) -> None:
    import threading

    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "dynamic", {"halfwidth_pct": "2"})
    clock.at = NOW0 + timedelta(hours=12)
    added: list[int] = []
    threads = [
        threading.Thread(target=lambda: added.append(store.update(client, "lp-1")))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(added) == [0, 0, 0, 11]
    rows = (tmp_path / "paper/lp-1/bars.csv").read_text().splitlines()[1:]
    assert len(rows) == len({r.split(",")[0] for r in rows}) == 11
    assert store.load_config("lp-1").status == "RUNNING"


def test_non_usd_quote_pools_are_refused(tmp_path: Path) -> None:
    store, _clock, client = make(tmp_path, NOW0)
    client.pool = replace(client.pool, token_y=replace(client.pool.token_y, symbol="SOL"))
    with pytest.raises(LpPaperError, match="USD stablecoin"):
        store.create(client, POOL, "static", {})
    assert store.list_ids() == []


def test_divergence_between_journal_and_replay_is_a_hard_error(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "dynamic", {"halfwidth_pct": "2"})
    clock.at = NOW0 + timedelta(hours=12)
    store.update(client, "lp-1")
    path = tmp_path / "paper/lp-1/events.jsonl"
    forged = path.read_text().replace('"kind": "OPEN"', '"kind": "REBALANCE"', 1)
    path.write_text(forged)
    cfg = store.replay_and_journal("lp-1")
    assert cfg.status == "ERROR" and "diverged" in (cfg.error or "")
    clock.at += timedelta(hours=3)
    assert store.update(client, "lp-1") == 0  # an ERROR account takes no more data
    assert store.snapshot("lp-1").result is None


def test_interior_corruption_is_an_error_not_a_guess(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "static", {"halfwidth_pct": "5"})
    clock.at = NOW0 + timedelta(hours=6)
    store.update(client, "lp-1")
    bars = tmp_path / "paper/lp-1/bars.csv"
    lines = bars.read_text().splitlines()
    lines[2] = "garbage,line"
    bars.write_text("\n".join(lines) + "\n")
    assert store.replay_and_journal("lp-1").status == "ERROR"


def test_data_source_outage_appends_nothing(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "static", {"halfwidth_pct": "5"})
    clock.at = NOW0 + timedelta(hours=4)
    client.down = True
    assert store.update(client, "lp-1") == 0
    assert store.snapshot("lp-1").bars_logged == 0
    client.down = False
    assert store.update(client, "lp-1") == 3


def test_stop_freezes_the_account(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "static", {"halfwidth_pct": "5"})
    assert store.stop("lp-1").status == "STOPPED"
    clock.at = NOW0 + timedelta(hours=4)
    assert store.update(client, "lp-1") == 0


def test_drawdown_limit_halts_rebalancing_and_is_journaled_once(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(
        client, POOL, "dynamic", {"halfwidth_pct": "0.5"},
        assumptions=Assumptions(tx_cost_usd=D(40)), max_drawdown_pct=D(3),
    )  # fmt: skip
    clock.at = NOW0 + timedelta(hours=40)
    store.update(client, "lp-1")
    snap = store.snapshot("lp-1")
    assert snap.halted is not None and "drawdown" in snap.halted
    events = [
        json.loads(x) for x in (tmp_path / "paper/lp-1/events.jsonl").read_text().splitlines()
    ]
    assert [e["kind"] for e in events].count("HALT") == 1
    halt_index = next(i for i, e in enumerate(events) if e["kind"] == "HALT")
    assert all(e["kind"] != "REBALANCE" for e in events[halt_index + 1 :])


def test_rebalance_per_day_limit(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(
        client, POOL, "dynamic", {"halfwidth_pct": "0.3"},
        assumptions=Assumptions(tx_cost_usd=D("0.01")), max_rebalances_per_day=2,
    )  # fmt: skip
    clock.at = NOW0 + timedelta(hours=47)
    store.update(client, "lp-1")
    events = [
        json.loads(x) for x in (tmp_path / "paper/lp-1/events.jsonl").read_text().splitlines()
    ]
    per_day: dict[str, int] = {}
    for e in events:
        if e["kind"] == "REBALANCE":
            per_day[e["time"][:10]] = per_day.get(e["time"][:10], 0) + 1
    assert per_day and max(per_day.values()) <= 2


def test_new_accounts_fill_causally_and_wait_for_data(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    cfg = store.create(client, POOL, "dynamic", {"halfwidth_pct": "2"})
    assert (cfg.execution, cfg.fee_fallback) == ("next_open", "none")
    snap = store.snapshot("lp-1")
    assert snap.data_status == "WAITING_FOR_DATA" and snap.result is None  # nothing shown yet
    clock.at = NOW0 + timedelta(hours=12)
    store.update(client, "lp-1")
    snap = store.snapshot("lp-1")
    assert snap.data_status == "OBSERVING" and snap.result is not None
    assert snap.result.execution == "next_open"
    for e in snap.result.events:
        if e["kind"] == "REBALANCE":
            assert e["fill"] == "next_open" and e["decided_at"] < e["time"]


def test_waiting_for_data_when_no_fee_rate_was_observed(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    client.get_volume_range = lambda *a, **k: []  # type: ignore[method-assign]
    store.create(client, POOL, "static", {})
    clock.at = NOW0 + timedelta(hours=12)
    assert store.update(client, "lp-1") == 11
    snap = store.snapshot("lp-1")
    assert snap.bars_logged == 11 and snap.data_status == "WAITING_FOR_DATA"
    assert snap.result is None  # no fee income is invented


def test_accounts_from_before_the_recovery_release_replay_unchanged(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "dynamic", {"halfwidth_pct": "2"})
    path = tmp_path / "paper/lp-1/account.json"
    raw = json.loads(path.read_text())
    for key in ("execution", "fee_fallback"):
        raw.pop(key)
    path.write_text(json.dumps(raw))
    cfg = store.load_config("lp-1")
    assert (cfg.execution, cfg.fee_fallback) == ("same_close", "config")
    clock.at = NOW0 + timedelta(hours=12)
    store.update(client, "lp-1")
    assert store.snapshot("lp-1").result.execution == "same_close"  # type: ignore[union-attr]


def test_a_new_account_never_opens_before_it_existed(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)  # created 20 minutes into an hour
    cfg = store.create(client, POOL, "dynamic", {"halfwidth_pct": "2"})
    created, start = parse_iso(cfg.created_at), parse_iso(cfg.start_after)
    assert start >= created and start == created.replace(minute=0, second=0) + timedelta(hours=1)
    clock.at = NOW0 + timedelta(hours=6)
    store.update(client, "lp-1")
    snap = store.snapshot("lp-1")
    assert snap.result is not None
    assert snap.result.start >= created  # the first simulated bar opens after creation
    first_open = next(e for e in snap.result.events if e["kind"] == "OPEN")
    assert first_open["time"] >= cfg.start_after.replace("Z", "+00:00")


def test_hourly_steady_state_appends_one_bar_per_hour(tmp_path: Path) -> None:
    """The scheduler runs at :07 each hour, so normally exactly one new bar is closed."""
    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "static", {"halfwidth_pct": "25"})
    start = NOW0.replace(minute=7) + timedelta(hours=1)  # first run after creation: nothing closed
    clock.at = start
    assert store.update(client, "lp-1") == 0
    for hour in range(1, 6):
        clock.at = start + timedelta(hours=hour)
        assert store.update(client, "lp-1") == 1
    snap = store.snapshot("lp-1")
    assert snap.bars_logged == 5 and snap.data_status == "OBSERVING"
    assert snap.last_bar is not None and snap.last_bar + timedelta(hours=1) <= clock.at


# -- optional rent-aware accounting: off by default, old accounts untouched -----------


def _rent_model() -> Any:
    from veltrex_meteora.lp_sim import RentModel

    return RentModel(
        name="paper-rent", sol_usd=D(100), lamports_per_byte=5080,
        observed_at="2026-10-21T11:17:32Z", source="test", position_rent_recoverable=True,
        position_rent_evidence="test",
    )  # fmt: skip


def test_rent_accounting_is_opt_in_and_old_accounts_replay_unchanged(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    plain = store.create(client, POOL, "static", {"halfwidth_pct": "25"})
    rented = store.create(client, POOL, "static", {"halfwidth_pct": "25"}, rent=_rent_model())
    assert plain.rent is None and rented.rent is not None and rented.rent["name"] == "paper-rent"
    clock.at = NOW0 + timedelta(hours=12)
    for account in ("lp-1", "lp-2"):
        store.update(client, account)
    a, b = store.snapshot("lp-1"), store.snapshot("lp-2")
    assert a.result is not None and b.result is not None
    assert a.result.rent == {} and a.result.assumptions.get("rent_model") is None
    assert b.result.assumptions["rent_model"] == "paper-rent"
    assert D(b.result.rent["locked_avg_usd"]) > 0
    assert D(b.result.rent["initial_total_capital"]) == D(1000)
    # an account.json written before this feature has no 'rent' key at all
    path = tmp_path / "paper/lp-1/account.json"
    raw = json.loads(path.read_text())
    raw.pop("rent", None)
    path.write_text(json.dumps(raw))
    assert store.load_config("lp-1").rent is None
    assert store.snapshot("lp-1").result == a.result  # byte-for-byte the same replay


def test_rent_aware_account_survives_a_restart(tmp_path: Path) -> None:
    store, clock, client = make(tmp_path, NOW0)
    store.create(client, POOL, "dynamic", {"halfwidth_pct": "2"}, rent=_rent_model())
    clock.at = NOW0 + timedelta(hours=12)
    store.update(client, "lp-1")
    before = store.snapshot("lp-1")
    reborn = LpPaperStore(tmp_path / "paper", now=clock)
    after = reborn.snapshot("lp-1")
    assert after.result == before.result and reborn.replay_and_journal("lp-1").status == "RUNNING"
