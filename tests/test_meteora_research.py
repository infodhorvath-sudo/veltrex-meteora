"""Study: study plumbing -- structural pool selection, identical-bars runs, aggregation."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path

from veltrex_meteora.models import Candle, VolumeBucket, parse_pool
from veltrex_meteora.research import (
    StudyConfig,
    aggregate,
    preregistered_strategies,
    render_markdown,
    run_pool,
    run_study,
    select_pools,
)

FIX = Path(__file__).resolve().parents[0] / "fixtures" / "meteora"
NOW = datetime(2026, 10, 20, 23, tzinfo=UTC)


def base_pool(address: str = "5rCf1DM8LjKTw4YqhnoLcngyZYeNnQqztScTogYHAS6", **kw):  # type: ignore[no-untyped-def]
    raw = json.loads((FIX / "pool_sol_usdc.json").read_text(), parse_float=D)
    return replace(parse_pool(raw, fetched_at=NOW, source_url="u"), address=address, **kw)


def candles(hours: int, drift: str = "0.01") -> list[Candle]:
    start = NOW - timedelta(hours=hours)
    out = []
    price = D(100)
    for i in range(hours):
        new = price + D(drift) * (1 if (i // 12) % 2 == 0 else -1)
        hi, lo = max(price, new) + D("0.05"), min(price, new) - D("0.05")
        out.append(Candle(start + timedelta(hours=i), price, hi, lo, new, D(200000)))
        price = new
    return out


def buckets(days: int) -> list[VolumeBucket]:
    return [
        VolumeBucket(NOW - timedelta(days=days - i), D(4_800_000), D(1920), D(211))
        for i in range(days)
    ]


def test_selection_is_structural_and_ignores_fee_yield() -> None:
    cfg = StudyConfig(pool_count=3, max_pools_per_base=2)
    addr = [
        "5rCf1DM8LjKTw4YqhnoLcngyZYeNnQqztScTogYHAS6",
        "BGm1tav58oGcsQJehL9WXBFXF7D27vZsKefj4xJKD5Y",
        "6oQ9wVex4mKZti2GsGCfD8FWTMMC9PLQkztRU5cd6MK8",
        "3C5YE97HADPDxZehYq9Cis8AXr9aNyrUsczKzE1nDbW9",
        "EQEu6NyEq8nECAiem1YkTu3uDBiGTEA2tYBLBmr9YJ7Y",
    ]
    pools = [
        base_pool(addr[0], tvl=D(9_000_000), fees={"24h": D(1)}),
        base_pool(addr[1], tvl=D(8_000_000), fees={"24h": D(999_999)}),  # huge fees must not help
        base_pool(addr[2], tvl=D(7_000_000)),  # third SOL pool: base cap
        base_pool(addr[3], tvl=D(500_000)),  # TVL too small
        base_pool(addr[4], tvl=D(6_000_000), is_blacklisted=True),
    ]
    chosen, rejected = select_pools(pools, cfg, NOW)
    assert [p.address for p in chosen] == addr[:2]
    reasons = {r["address"]: r["reason"] for r in rejected}
    assert reasons[addr[2]] == "base token cap"
    assert "TVL" in reasons[addr[3]] and reasons[addr[4]] == "blacklisted"
    young = base_pool(created_at=NOW - timedelta(days=10))
    assert select_pools([young], cfg, NOW)[0] == []
    non_usd = base_pool()
    non_usd = replace(non_usd, token_y=replace(non_usd.token_y, symbol="SOL"))
    assert "stablecoin" in select_pools([non_usd], cfg, NOW)[1][0]["reason"]


def test_run_pool_uses_identical_bars_for_every_strategy() -> None:
    cfg = StudyConfig(days=10, warmup_bars=24, scenarios=((D("0.5"), D("0.2")),))
    pool = base_pool()
    res = run_pool(pool, candles(24 * 12), buckets(14), cfg, NOW)
    names = {r["strategy"] for r in res["runs"]}
    assert names == {s.name for s in preregistered_strategies()}
    full = [r for r in res["runs"] if r["window"] == "full"]
    assert len(full) == 5
    assert len({r["bars"] for r in full}) == 1 and len({r["initial_capital"] for r in full}) == 1
    assert len({json.dumps(r["benchmarks"], sort_keys=True) for r in full}) == 1  # same hold
    assert all(r["label"] == "SIMULATED" for r in full)


def test_study_is_deterministic_and_aggregates() -> None:
    cfg = StudyConfig(days=10, warmup_bars=24, scenarios=((D("0.5"), D("0.2")),))
    pools = [base_pool(), base_pool("BGm1tav58oGcsQJehL9WXBFXF7D27vZsKefj4xJKD5Y")]

    def load(_a: str) -> tuple[list[Candle], list[VolumeBucket]]:
        return candles(24 * 12), buckets(14)

    a = run_study(pools, load, cfg, NOW)
    b = run_study(pools, load, cfg, NOW)
    assert a == b and a["config_fingerprint"] == cfg.fingerprint()
    table = aggregate(a)
    assert set(table) == {s.name for s in preregistered_strategies()}
    assert all(row["pools"] == 2 for row in table.values())
    assert StudyConfig().fingerprint() != StudyConfig(days=30).fingerprint()


def test_pool_without_enough_history_is_skipped_not_filled() -> None:
    cfg = StudyConfig(days=10, warmup_bars=24, scenarios=((D("0.5"), D("0.2")),))
    study = run_study([base_pool()], lambda _a: ([], []), cfg, NOW)
    assert study["pools"][0]["runs"] == [] and study["pools"][0]["bars_available"] == 0


def test_markdown_report_mentions_label_and_every_strategy() -> None:
    cfg = StudyConfig(days=10, warmup_bars=24, scenarios=((D("0.5"), D("0.2")),))
    study = run_study([base_pool()], lambda _a: (candles(24 * 12), buckets(14)), cfg, NOW)
    text = render_markdown(study, "t")
    assert "SIMULATED" in text and "not a forecast" in text
    assert all(s.name in text for s in preregistered_strategies())


def test_bar_fee_rate_is_the_previous_complete_day_no_look_ahead() -> None:
    from veltrex_meteora.lp_market import build_bars

    day1 = datetime(2026, 10, 1, tzinfo=UTC)
    buckets = [
        VolumeBucket(day1, D(1000), D(3), D(1)),  # day 1: lp rate 0.002
        VolumeBucket(day1 + timedelta(days=1), D(1000), D(9), D(1)),  # day 2: 0.008
    ]
    candles = [
        Candle(day1 + timedelta(hours=h), D(1), D(1), D(1), D(1), D(10)) for h in (5, 29, 53)
    ]
    rates = [b.lp_fee_rate for b in build_bars(candles, buckets)]
    # a day-1 bar has no complete previous day; a day-2 bar uses day 1, never its own day
    assert rates == [None, D("0.002"), D("0.008")]
