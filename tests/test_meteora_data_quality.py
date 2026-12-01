"""data-quality audit -- coverage, gaps, reconciliation, gap classification."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal as D

import pytest

from veltrex_meteora import data_quality as dq
from veltrex_meteora.models import Candle, VolumeBucket

START = datetime(2026, 10, 1, 0, tzinfo=UTC)
H = timedelta(hours=1)


def candle(t: datetime, volume: str = "100", price: str = "10") -> Candle:
    return Candle(t, D(price), D(price), D(price), D(price), D(volume))


def hours(start: datetime, n: int, skip: set[int] = frozenset(), **kw: str) -> list[Candle]:  # type: ignore[assignment]
    return [candle(start + i * H, **kw) for i in range(n) if i not in skip]


def test_full_coverage_has_no_gaps() -> None:
    r = dq.audit_candles(hours(START, 48), START, START + 48 * H)
    assert (r.expected, r.present, r.missing, r.longest_gap_hours) == (48, 48, 0, 0)
    assert r.coverage_pct == 100 and r.gaps == [] and r.bars_after_gap_pct == 0


def test_gaps_are_found_merged_and_measured_not_filled() -> None:
    skip = {3, 10, 11, 12, 30}
    r = dq.audit_candles(hours(START, 48, skip=skip), START, START + 48 * H)
    assert r.missing == 5 and r.present == 43
    assert [g.hours for g in r.gaps] == [1, 3, 1] and r.longest_gap_hours == 3
    assert r.gaps[1].first_missing == START + 10 * H and r.gaps[1].last_missing == START + 12 * H
    assert r.coverage_pct == D(43) / D(48) * 100
    assert r.bars_after_gap_pct > 0  # bars within 24 h after a gap have a contaminated look-back


def test_alignment_duplicates_zero_volume_and_bad_prices_are_counted() -> None:
    bars = hours(START, 6, volume="0")
    bars.append(candle(START + 2 * H + timedelta(minutes=5)))  # misaligned
    bars.append(candle(START + 3 * H))  # duplicate timestamp
    bars.append(Candle(START + 7 * H, D(1), D(1), D(0), D(1), D(5)))  # non-positive low
    r = dq.audit_candles(bars, START, START + 8 * H)
    assert r.misaligned == 1 and r.duplicates == 1 and r.nonpositive_price_bars == 1
    assert r.zero_volume_bars == 6


def test_reconciliation_flags_a_missing_hour_that_carried_volume() -> None:
    day = datetime(2026, 10, 2, tzinfo=UTC)
    bars = hours(day, 24, skip={5}, volume="100")  # 23 x 100 = 2300
    bucket = VolumeBucket(day, D(2400), D(1), D(0))  # the provider saw 24 x 100
    [row] = dq.reconcile_volume(bars, [bucket], START, START + 3 * 24 * H)
    assert row.hourly_sum == 2300 and row.mismatch_pct == D(100) / D(2400) * 100
    # a day whose missing hour had no volume reconciles exactly
    quiet = hours(day, 24, skip={5}, volume="0")
    [row2] = dq.reconcile_volume(
        quiet, [VolumeBucket(day, D(0), D(0), D(0))], START, START + 72 * H
    )
    assert row2.mismatch_pct == 0


def test_incomplete_days_are_not_compared() -> None:
    first = VolumeBucket(START, D(10), D(0), D(0))
    assert dq.reconcile_volume(hours(START, 24), [first], START + 5 * H, START + 100 * H) == []
    last = VolumeBucket(START + 48 * H, D(10), D(0), D(0))
    assert dq.reconcile_volume(hours(START, 60), [last], START, START + 60 * H) == []


def _recon(mismatch: str, source: str = "100") -> list[dq.DayReconciliation]:
    return [dq.DayReconciliation("2026-10-02", D(source), D(source), D(mismatch))]


def test_gap_classification() -> None:
    gap = dq.Gap(datetime(2026, 10, 2, 5, tzinfo=UTC), datetime(2026, 10, 2, 7, tzinfo=UTC))
    tol = D("1.0")
    # the source HAS the hours: our collection lost them
    got = dq.classify_gap(gap, [gap.first_missing], _recon("0"), tol)
    assert got.label == dq.COLLECTION_FAILURE and got.source_candles_in_gap == 1
    # the source has none and nothing is missing from the day's volume: inactivity (inference)
    quiet = dq.classify_gap(gap, [], _recon("0.2"), tol)
    assert quiet.label == dq.SOURCE_NO_CANDLE_NO_VOLUME_LOST
    # the source has none but the day is short of volume: possible API limitation
    lossy = dq.classify_gap(gap, [], _recon("4.0"), tol)
    assert lossy.label == dq.SOURCE_NO_CANDLE_VOLUME_MISSING
    # a day that cannot be reconciled is never called harmless
    unknown = dq.classify_gap(gap, [], [], tol)
    assert unknown.label == dq.SOURCE_NO_CANDLE_VOLUME_MISSING
    # hours the source returns OUTSIDE the gap are irrelevant
    outside = dq.classify_gap(gap, [gap.last_missing + 5 * H], _recon("0"), tol)
    assert outside.label == dq.SOURCE_NO_CANDLE_NO_VOLUME_LOST


def test_activity_uses_complete_days_and_fee_yield_on_tvl() -> None:
    days = [
        VolumeBucket(START + timedelta(days=i), D(1000 * (i + 1)), D(i + 1), D(0)) for i in range(5)
    ]
    a = dq.measure_activity(days, D(1_000_000), START, START + timedelta(days=4, hours=22))
    assert a.days == 4 and a.median_daily_volume == D(2500)  # the last day ends after the window
    assert a.median_daily_fee_to_tvl_pct == D("2.5") / D(1_000_000) * 100
    assert dq.measure_activity([], D(5), START, START + 10 * H).days == 0


def _pool(**kw: object) -> dq.PoolAudit:
    end = START + timedelta(days=4)
    candles = kw.pop("candles", hours(START, 96, volume="400"))  # type: ignore[arg-type]
    buckets = kw.pop(
        "buckets",
        [  # type: ignore[arg-type]
            VolumeBucket(START + timedelta(days=i), D(9600), D(100), D(0)) for i in range(4)
        ],
    )
    return dq.evaluate("p", "AAA-USDC", 20, candles, buckets, D(1_000_000), START, end, **kw)  # type: ignore[arg-type]


def test_a_clean_active_pool_is_eligible() -> None:
    audit = _pool()
    assert audit.eligible and all(audit.checks.values())
    assert audit.to_dict()["eligible_for_confirmatory_use"] is True


def test_each_threshold_fails_independently() -> None:
    long_gap = _pool(candles=hours(START, 96, skip=set(range(10, 20)), volume="400"))
    assert not long_gap.checks["longest_gap"] and not long_gap.checks["coverage"]
    dead = _pool(
        buckets=[VolumeBucket(START + timedelta(days=i), D(5), D(0), D(0)) for i in range(4)]
    )
    assert not dead.checks["activity"] and dead.checks["coverage"] and not dead.eligible
    lost = _pool(
        candles=hours(START, 96, skip={30}, volume="400")
    )  # an hour of volume 100 vs 9600/day
    assert not lost.checks["volume_reconciliation"]
    failure = _pool(
        candles=hours(START, 96, skip={30}, volume="400"),
        source_gap_hours=lambda g: [g.first_missing],
    )
    assert not failure.checks["no_collection_failure"]


def test_the_thresholds_are_explicit_and_frozen() -> None:
    th = dq.DataQualityThresholds()
    assert (th.min_coverage_pct, th.max_gap_hours) == (D("99.0"), 6)
    assert th.max_day_volume_mismatch_pct == D("1.0")
    assert th.min_median_daily_fee_to_tvl_pct == D("0.005")
    with pytest.raises(AttributeError):
        th.max_gap_hours = 99  # type: ignore[misc]
