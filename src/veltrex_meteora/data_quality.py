"""Data-quality audit of recorded Meteora history.

Pure functions (no I/O): hourly coverage, consecutive gaps, timestamp alignment, zero-volume bars,
reconciliation of the hourly volume against the provider's own daily volume, pool activity, and an
explicit threshold set. A missing bar is NEVER filled: the audit only measures and classifies.

Gap classification (``classify_gap``) is a measured test, not a guess: it needs the answer of a live
GET for the gap window (``source_hours``) and the day reconciliation. The label for the most likely
cause when the source has no candle and no volume is lost is an INFERENCE: the provider does not
document when it omits an hourly candle.

The thresholds apply to NEW work from the study on. They were written after the data had been
audited, so they are not an independent test of earlier results and never change them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from statistics import median
from typing import Any

from veltrex_meteora.models import Candle, VolumeBucket

HOUR = timedelta(hours=1)
ZERO = Decimal(0)
HUNDRED = Decimal(100)

#: Gap labels.
COLLECTION_FAILURE = "COLLECTION_FAILURE"  # the source has the candle, the store does not
SOURCE_NO_CANDLE_NO_VOLUME_LOST = "SOURCE_NO_CANDLE_NO_VOLUME_LOST"
SOURCE_NO_CANDLE_VOLUME_MISSING = "SOURCE_NO_CANDLE_VOLUME_MISSING"  # possible API limitation


@dataclass(frozen=True, slots=True)
class DataQualityThresholds:
    """Explicit requirements for a pool to be eligible for a confirmatory study.

    Rationale of each number (the arithmetic is the reason, not the result of any strategy):
    - coverage and gap: a strategy looks back 24-72 bars; a hole of more than 6 hours inside a
      look-back distorts it, and 1 % missing bars is the most that a 60-day window can lose.
    - volume tolerance: the hourly sums differ from the provider's daily volume by 0.1-0.8 % even
      on days without a gap, so 1.0 % separates noise from a missing hour that carried volume.
    - activity: the registered studies open a 1 000 USD position for about 1 USD of costs; fees over
      60 days must be at least three times that, i.e. a median daily fee yield on TVL of 0.005 %
      (1 000 USD x 60 d x 0.005 % = 3 USD).
    """

    min_coverage_pct: Decimal = Decimal("99.0")
    max_gap_hours: int = 6
    max_day_volume_mismatch_pct: Decimal = Decimal("1.0")
    min_median_daily_fee_to_tvl_pct: Decimal = Decimal("0.005")
    max_misaligned: int = 0
    max_duplicates: int = 0

    def to_dict(self) -> dict[str, str]:
        return {k: str(getattr(self, k)) for k in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class Gap:
    first_missing: datetime
    last_missing: datetime

    @property
    def hours(self) -> int:
        return int((self.last_missing - self.first_missing) / HOUR) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "first_missing": self.first_missing.isoformat(),
            "last_missing": self.last_missing.isoformat(),
            "hours": self.hours,
        }


@dataclass(slots=True)
class CoverageReport:
    window_start: datetime
    window_end: datetime
    expected: int
    present: int
    missing: int
    coverage_pct: Decimal
    gaps: list[Gap]
    longest_gap_hours: int
    zero_volume_bars: int
    misaligned: int
    duplicates: int
    nonpositive_price_bars: int
    #: Share of expected bars that sit within 24 h after the end of a gap (look-back contaminated).
    bars_after_gap_pct: Decimal = ZERO

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "expected": self.expected,
            "present": self.present,
            "missing": self.missing,
            "coverage_pct": str(self.coverage_pct),
            "gaps": [g.to_dict() for g in self.gaps],
            "longest_gap_hours": self.longest_gap_hours,
            "zero_volume_bars": self.zero_volume_bars,
            "misaligned": self.misaligned,
            "duplicates": self.duplicates,
            "nonpositive_price_bars": self.nonpositive_price_bars,
            "bars_after_gap_pct": str(self.bars_after_gap_pct),
        }


def audit_candles(candles: Sequence[Candle], start: datetime, end: datetime) -> CoverageReport:
    """Coverage of hourly candles on the grid ``start, start+1h, ..., end-1h`` (``end`` exclusive,
    the window convention of the registered studies: the bar stamped ``end`` is still open)."""
    if end < start:
        raise ValueError("end before start")
    inside = [c for c in candles if start <= c.timestamp < end]
    stamps = [c.timestamp for c in inside]
    misaligned = sum(1 for t in stamps if t.minute or t.second or t.microsecond)
    duplicates = len(stamps) - len(set(stamps))
    present_set = set(stamps)
    expected = int((end - start) / HOUR)
    missing_stamps = [
        start + i * HOUR for i in range(expected) if start + i * HOUR not in present_set
    ]
    gaps: list[Gap] = []
    for t in missing_stamps:
        if gaps and t - gaps[-1].last_missing == HOUR:
            gaps[-1] = Gap(gaps[-1].first_missing, t)
        else:
            gaps.append(Gap(t, t))
    after_gap = {g.last_missing + HOUR * k for g in gaps for k in range(1, 25)}
    on_grid = {start + i * HOUR for i in range(expected)}
    contaminated = len(after_gap & on_grid & present_set)
    present_on_grid = len(present_set & on_grid)
    return CoverageReport(
        window_start=start,
        window_end=end,
        expected=expected,
        present=present_on_grid,
        missing=len(missing_stamps),
        coverage_pct=Decimal(present_on_grid) / Decimal(expected) * HUNDRED,
        gaps=gaps,
        longest_gap_hours=max((g.hours for g in gaps), default=0),
        zero_volume_bars=sum(1 for c in inside if c.volume == 0),
        misaligned=misaligned,
        duplicates=duplicates,
        nonpositive_price_bars=sum(1 for c in inside if c.low <= 0 or c.open <= 0 or c.close <= 0),
        bars_after_gap_pct=Decimal(contaminated) / Decimal(expected) * HUNDRED,
    )


@dataclass(frozen=True, slots=True)
class DayReconciliation:
    day: str
    hourly_sum: Decimal
    source_daily: Decimal
    mismatch_pct: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "day": self.day,
            "hourly_sum": str(self.hourly_sum),
            "source_daily": str(self.source_daily),
            "mismatch_pct": str(self.mismatch_pct),
        }


def reconcile_volume(
    candles: Sequence[Candle], buckets: Sequence[VolumeBucket], start: datetime, end: datetime
) -> list[DayReconciliation]:
    """Per UTC day that ENDS inside the window (an in-progress day is never compared): the stored
    hourly volume sum against the provider's own daily volume. A missing hour that carried volume
    shows up as a mismatch."""
    sums: dict[Any, Decimal] = {}
    for c in candles:
        if start <= c.timestamp < end:
            sums[c.timestamp.date()] = sums.get(c.timestamp.date(), ZERO) + c.volume
    out = []
    for b in sorted(buckets, key=lambda x: x.timestamp):
        day = b.timestamp.date()
        day_start = datetime(day.year, day.month, day.day, tzinfo=b.timestamp.tzinfo)
        if day_start < start or day_start + timedelta(hours=24) > end:
            continue  # incomplete day: not comparable
        hourly = sums.get(day, ZERO)
        if b.volume > 0:
            mismatch = abs(hourly - b.volume) / b.volume * HUNDRED
        else:
            mismatch = ZERO if hourly == 0 else HUNDRED
        out.append(DayReconciliation(day.isoformat(), hourly, b.volume, mismatch))
    return out


@dataclass(slots=True)
class GapFinding:
    gap: Gap
    label: str
    source_candles_in_gap: int
    days: list[str]
    max_day_mismatch_pct: Decimal
    source_daily_volume_zero_days: int
    basis: str

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.gap.to_dict(),
            "label": self.label,
            "source_candles_in_gap": self.source_candles_in_gap,
            "days": self.days,
            "max_day_mismatch_pct": str(self.max_day_mismatch_pct),
            "source_daily_volume_zero_days": self.source_daily_volume_zero_days,
            "basis": self.basis,
        }


def classify_gap(
    gap: Gap,
    source_hours: Sequence[datetime],
    reconciliation: Sequence[DayReconciliation],
    tolerance_pct: Decimal,
) -> GapFinding:
    """Classify one gap from what the SOURCE returns for it and from the volume reconciliation."""
    in_gap = [t for t in source_hours if gap.first_missing <= t <= gap.last_missing]
    days = sorted({(gap.first_missing + i * HOUR).date().isoformat() for i in range(gap.hours)})
    by_day = {r.day: r for r in reconciliation}
    touched = [by_day[d] for d in days if d in by_day]
    worst = max((r.mismatch_pct for r in touched), default=ZERO)
    zero_days = sum(1 for r in touched if r.source_daily == 0)
    if in_gap:
        return GapFinding(
            gap, COLLECTION_FAILURE, len(in_gap), days, worst, zero_days,
            "the source returns candles for hours the store lacks",
        )  # fmt: skip
    if not touched:
        return GapFinding(
            gap, SOURCE_NO_CANDLE_VOLUME_MISSING, 0, days, worst, zero_days,
            "the source has no candle and the day cannot be reconciled (incomplete day)",
        )  # fmt: skip
    if worst <= tolerance_pct:
        return GapFinding(
            gap, SOURCE_NO_CANDLE_NO_VOLUME_LOST, 0, days, worst, zero_days,
            "the source has no candle; the stored hourly volume equals the provider's daily "
            "volume within tolerance, so no volume is lost (most likely no trades: INFERENCE)",
        )  # fmt: skip
    return GapFinding(
        gap, SOURCE_NO_CANDLE_VOLUME_MISSING, 0, days, worst, zero_days,
        "the source has no candle and the day's stored volume is below the provider's daily volume",
    )  # fmt: skip


@dataclass(slots=True)
class Activity:
    days: int
    median_daily_volume: Decimal
    tvl: Decimal
    median_daily_volume_to_tvl: Decimal
    median_daily_fee_to_tvl_pct: Decimal
    zero_volume_days: int

    def to_dict(self) -> dict[str, str]:
        return {k: str(getattr(self, k)) for k in self.__dataclass_fields__}


def measure_activity(
    buckets: Sequence[VolumeBucket], tvl: Decimal, start: datetime, end: datetime
) -> Activity:
    """Pool activity from the provider's daily buckets on days that end inside the window."""
    days = [b for b in buckets if start <= b.timestamp and b.timestamp + timedelta(hours=24) <= end]
    if not days or tvl <= 0:
        return Activity(0, ZERO, tvl, ZERO, ZERO, 0)
    volume = median(b.volume for b in days)
    fees = median(b.fees for b in days)
    return Activity(
        days=len(days),
        median_daily_volume=volume,
        tvl=tvl,
        median_daily_volume_to_tvl=volume / tvl,
        median_daily_fee_to_tvl_pct=fees / tvl * HUNDRED,
        zero_volume_days=sum(1 for b in days if b.volume == 0),
    )


@dataclass(slots=True)
class PoolAudit:
    pool: str
    pair: str
    bin_step: int
    coverage: CoverageReport
    findings: list[GapFinding]
    reconciliation: list[DayReconciliation]
    activity: Activity
    thresholds: DataQualityThresholds = field(default_factory=DataQualityThresholds)
    checks: dict[str, bool] = field(default_factory=dict)
    eligible: bool = False

    def to_dict(self) -> dict[str, Any]:
        recon = [r.mismatch_pct for r in self.reconciliation]
        return {
            "pool": self.pool,
            "pair": self.pair,
            "bin_step": self.bin_step,
            "coverage": self.coverage.to_dict(),
            "gap_findings": [f.to_dict() for f in self.findings],
            "volume_reconciliation": {
                "days_compared": len(recon),
                "max_mismatch_pct": str(max(recon, default=ZERO)),
                "median_mismatch_pct": str(median(recon) if recon else ZERO),
                "days_over_tolerance": [
                    r.to_dict()
                    for r in self.reconciliation
                    if r.mismatch_pct > self.thresholds.max_day_volume_mismatch_pct
                ],
            },
            "activity": self.activity.to_dict(),
            "checks": self.checks,
            "thresholds": self.thresholds.to_dict(),
            "eligible_for_confirmatory_use": self.eligible,
        }


def evaluate(
    pool: str,
    pair: str,
    bin_step: int,
    candles: Sequence[Candle],
    buckets: Sequence[VolumeBucket],
    tvl: Decimal,
    start: datetime,
    end: datetime,
    source_gap_hours: Callable[[Gap], Sequence[datetime]] | None = None,
    thresholds: DataQualityThresholds = DataQualityThresholds(),  # noqa: B008 - frozen defaults
) -> PoolAudit:
    """Full audit of one pool. ``source_gap_hours`` asks the source which hours it has for a gap
    (a live GET in the CLI); without it gaps are classified as not checked against the source."""
    coverage = audit_candles(candles, start, end)
    recon = reconcile_volume(candles, buckets, start, end)
    findings = [
        classify_gap(
            g,
            source_gap_hours(g) if source_gap_hours is not None else [],
            recon,
            thresholds.max_day_volume_mismatch_pct,
        )
        for g in coverage.gaps
    ]
    activity = measure_activity(buckets, tvl, start, end)
    worst = max((r.mismatch_pct for r in recon), default=ZERO)
    checks = {
        "coverage": coverage.coverage_pct >= thresholds.min_coverage_pct,
        "longest_gap": coverage.longest_gap_hours <= thresholds.max_gap_hours,
        "volume_reconciliation": worst <= thresholds.max_day_volume_mismatch_pct,
        "alignment": coverage.misaligned <= thresholds.max_misaligned
        and coverage.duplicates <= thresholds.max_duplicates,
        "activity": activity.median_daily_fee_to_tvl_pct
        >= thresholds.min_median_daily_fee_to_tvl_pct,
        "no_collection_failure": all(f.label != COLLECTION_FAILURE for f in findings),
    }
    return PoolAudit(
        pool, pair, bin_step, coverage, findings, recon, activity, thresholds, checks,
        all(checks.values()),
    )  # fmt: skip
