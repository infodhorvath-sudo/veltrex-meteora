"""Study: pool scanner -- gates, observed vs estimated vs scenario, no APR ranking."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from typing import Any

from veltrex_meteora.models import Candle, PoolSnapshot, VolumeBucket, parse_pool
from veltrex_meteora.scanner import (
    ScanConfig,
    count_range_exits,
    realized_daily_volatility_pct,
    scan_all,
    scan_pool,
)

FIX = Path(__file__).resolve().parents[0] / "fixtures" / "meteora"
NOW = datetime(2026, 10, 20, 23, 0, tzinfo=UTC)


def pool(**changes: Any) -> PoolSnapshot:
    raw = json.loads((FIX / "pool_sol_usdc.json").read_text(), parse_float=D)
    base = parse_pool(raw, fetched_at=NOW, source_url="u")
    return replace(base, **changes)


def flat_candles(hours: int = 169, price: str = "100") -> list[Candle]:
    start = NOW - timedelta(hours=hours)
    return [
        Candle(start + timedelta(hours=i), D(price), D(price), D(price), D(price), D(1))
        for i in range(hours)
    ]


def buckets(days: int = 14, fees: str = "1000") -> list[VolumeBucket]:
    start = NOW - timedelta(days=days)
    return [
        VolumeBucket(start + timedelta(days=i), D("500000"), D(fees), D("100")) for i in range(days)
    ]


def test_ranked_pool_reports_observed_estimates_and_scenarios_separately() -> None:
    p = pool(tvl=D("1000000"), fees={"24h": D("2000")}, volume={"24h": D("5000000")})
    scan = scan_pool(p, flat_candles(), buckets(fees="1000"), now=NOW)
    assert scan.status == "RANKED" and scan.exclusions == ()
    assert scan.observed["label"] == "API_OBSERVED"
    assert scan.observed["history"]["label"] == "API_HISTORICAL"
    assert scan.estimates["label"] == "ESTIMATED"
    assert scan.scenarios["label"] == "SCENARIO_NOT_FORECAST"
    # 24h fee/TVL = 0.2 %, median daily fees 1000 / 1M = 0.1 %: the lower one is used.
    assert scan.estimates["conservative_daily_fee_yield_pct"] == "0.1000"
    # flat price => no range exits => no rebalance cost => net equals conservative yield
    assert scan.estimates["net_daily_yield_pct"] == "0.1000"
    assert scan.scenarios["net_daily_yield_pct_if_25pct_persists"] == "0.0250"
    assert scan.score is not None and scan.score > 0
    assert "impermanent loss is not included" in " ".join(scan.estimates["caveats"])


def test_rebalance_costs_reduce_the_net_yield() -> None:
    start = NOW - timedelta(hours=169)
    zigzag = [
        Candle(start + timedelta(hours=i), D(100), D(130), D(80),
               D("130") if i % 2 else D("80"), D(1))
        for i in range(169)
    ]  # fmt: skip
    p = pool(tvl=D("1000000"), fees={"24h": D("1000")}, volume={"24h": D("1000000")})
    scan = scan_pool(p, zigzag, buckets(), now=NOW)
    assert D(scan.estimates["range_exits_per_day"]) > 10
    assert D(scan.estimates["net_daily_yield_pct"]) < D(
        scan.estimates["conservative_daily_fee_yield_pct"]
    )


def test_advertised_apr_does_not_change_the_score() -> None:
    a = pool(provider_apr_pct=D("0.4"), provider_apy_pct=D("300"))
    b = replace(a, provider_apr_pct=D("90000"), provider_apy_pct=D("9999999"))
    sa = scan_pool(a, flat_candles(), buckets(), now=NOW)
    sb = scan_pool(b, flat_candles(), buckets(), now=NOW)
    assert sa.score == sb.score
    assert "NOT_USED_FOR_RANKING" in " ".join(sa.observed)


def test_hard_gates_exclude_with_reasons() -> None:
    cases = {
        "blacklisted": pool(is_blacklisted=True),
        "TVL below": pool(tvl=D("1000")),
        "younger than": pool(created_at=NOW - timedelta(days=3)),
        "pool age unknown": pool(created_at=None),
        "TVL unavailable": pool(tvl=None),
    }
    for expected, p in cases.items():
        scan = scan_pool(p, flat_candles(), buckets(), now=NOW)
        assert scan.status == "EXCLUDED" and scan.score is None
        assert any(expected in reason for reason in scan.exclusions), (expected, scan.exclusions)
    risky = pool()
    risky = replace(
        risky, token_x=replace(risky.token_x, is_verified=False, freeze_authority_disabled=False)
    )
    scan = scan_pool(risky, flat_candles(), buckets(), now=NOW)
    assert scan.status == "EXCLUDED"
    assert any("unverified token with freeze authority" in r for r in scan.exclusions)


def test_verified_stablecoin_freeze_authority_is_a_flag_not_an_exclusion() -> None:
    scan = scan_pool(pool(), flat_candles(), buckets(), now=NOW)  # USDC: verified, freeze enabled
    assert scan.status == "RANKED"
    assert any("freeze authority enabled (verified token)" in f for f in scan.flags)


def test_flags_lower_the_score_and_volume_anomaly_is_flagged() -> None:
    clean = scan_pool(pool(), flat_candles(), buckets(), now=NOW)
    wash = scan_pool(pool(volume={"24h": D("900000000")}), flat_candles(), buckets(), now=NOW)
    assert any("anomaly" in f for f in wash.flags)
    assert clean.score is not None and wash.score is not None and wash.score < clean.score


def test_missing_history_is_excluded_not_guessed() -> None:
    scan = scan_pool(pool(), [], [], now=NOW)
    assert scan.status == "EXCLUDED"
    assert scan.exclusions == ("insufficient data to estimate net yield",)
    assert scan.estimates["net_daily_yield_pct"] is None


def test_short_history_lowers_coverage_and_score() -> None:
    full = scan_pool(pool(), flat_candles(), buckets(14), now=NOW)
    short = scan_pool(pool(), flat_candles(), buckets(5), now=NOW)
    assert short.status == "RANKED" and any("coverage" in f for f in short.flags)
    assert full.score is not None and short.score is not None and short.score < full.score


def test_ranking_orders_by_score_and_puts_excluded_last() -> None:
    good = pool(tvl=D("1000000"), fees={"24h": D("3000")})
    weak = replace(
        good, address="BGm1tav58oGcsQJehL9WXBFXF7D27vZsKefj4xJKD5Y", fees={"24h": D("100")}
    )
    bad = replace(good, address="6oQ9wVex4mKZti2GsGCfD8FWTMMC9PLQkztRU5cd6MK8", is_blacklisted=True)
    out = scan_all(
        [bad, weak, good],
        lambda _a: (flat_candles(), buckets(fees="2000")),
        config=ScanConfig(),
        now=NOW,
    )
    assert [s.address for s in out] == [good.address, weak.address, bad.address]
    assert [s.status for s in out] == ["RANKED", "RANKED", "EXCLUDED"]


def test_volatility_and_exit_counters() -> None:
    assert realized_daily_volatility_pct(flat_candles()) == 0
    assert realized_daily_volatility_pct(flat_candles(10)) is None  # too few returns
    start = NOW - timedelta(hours=100)
    gapped = [
        Candle(start + timedelta(hours=2 * i), D(100), D(100), D(100), D(100 + i), D(1))
        for i in range(60)
    ]  # every step is a 2 h gap: no usable return, nothing bridged
    assert realized_daily_volatility_pct(gapped) is None
    path = [D(100), D(105), D(111), D(111), D(98), D(100)]
    candles = [Candle(NOW + timedelta(hours=i), c, c, c, c, D(1)) for i, c in enumerate(path)]
    # band 90..110 around 100: 111 exits (re-centre 111, band 99.9..122.1); 98 exits again
    assert count_range_exits(candles, D(10)) == 2
    assert count_range_exits(candles[:1], D(10)) is None
