"""Meteora DLMM read-only data model.

Everything here is a normalized, immutable view of what the official Meteora DLMM Data API
(https://docs.meteora.ag/developer-guides/dlmm/api-reference/overview.md) returned at a point in
time. Rules:

- money, prices and ratios are ``Decimal`` (JSON is parsed with ``parse_float=Decimal``);
- a field the API did not return is ``None`` -- never a default, never interpolated;
- every record carries ``fetched_at`` and ``source_url`` (provenance) and a provenance label per
  figure family (``Label``), so the UI can tell observed data from derived or estimated data.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

#: Provenance labels.
Label = Literal["API_OBSERVED", "API_HISTORICAL", "RECORDED", "DERIVED", "ESTIMATED", "SIMULATED"]

Freshness = Literal["FRESH", "STALE", "UNAVAILABLE"]

#: Trailing windows the Data API reports for volume / fees / fee-to-TVL.
WINDOWS: tuple[str, ...] = ("30m", "1h", "2h", "4h", "12h", "24h")

#: Default staleness bound for a live pool observation.
DEFAULT_MAX_AGE = timedelta(minutes=10)


class MeteoraDataError(ValueError):
    """The API answered with a payload that is not usable (shape, types)."""


def to_decimal(value: Any) -> Decimal | None:
    """Decimal from an API scalar; ``None`` stays ``None``. Floats are rejected."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float):
        raise MeteoraDataError("binary float in API payload (parse with parse_float=Decimal)")
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        try:
            parsed = Decimal(value)
        except InvalidOperation:
            return None
        return parsed if parsed.is_finite() else None
    return None


def _int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, Decimal) and value == value.to_integral_value():
        return int(value)
    return None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def freshness(fetched_at: datetime | None, now: datetime, max_age: timedelta) -> Freshness:
    if fetched_at is None:
        return "UNAVAILABLE"
    return "FRESH" if now - fetched_at <= max_age else "STALE"


def _opt_str(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


@dataclass(frozen=True, slots=True)
class TokenInfo:
    address: str
    symbol: str | None
    name: str | None
    decimals: int
    is_verified: bool | None
    holders: int | None
    freeze_authority_disabled: bool | None
    price: Decimal | None
    market_cap: Decimal | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "address": self.address,
            "symbol": self.symbol,
            "name": self.name,
            "decimals": self.decimals,
            "is_verified": self.is_verified,
            "holders": self.holders,
            "freeze_authority_disabled": self.freeze_authority_disabled,
            "price": _opt_str(self.price),
            "market_cap": _opt_str(self.market_cap),
        }

    @staticmethod
    def from_dict(raw: Mapping[str, Any]) -> TokenInfo:
        return TokenInfo(
            address=str(raw["address"]),
            symbol=_str(raw.get("symbol")),
            name=_str(raw.get("name")),
            decimals=int(raw["decimals"]),
            is_verified=_bool(raw.get("is_verified")),
            holders=_int(raw.get("holders")),
            freeze_authority_disabled=_bool(raw.get("freeze_authority_disabled")),
            price=to_decimal(raw.get("price")),
            market_cap=to_decimal(raw.get("market_cap")),
        )


def parse_token(raw: Any) -> TokenInfo:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("address"), str):
        raise MeteoraDataError("token without address")
    decimals = _int(raw.get("decimals"))
    if decimals is None or not 0 <= decimals <= 18:
        raise MeteoraDataError(f"token {raw['address']}: decimals missing or out of range")
    return TokenInfo(
        address=raw["address"],
        symbol=_str(raw.get("symbol")),
        name=_str(raw.get("name")),
        decimals=decimals,
        is_verified=_bool(raw.get("is_verified")),
        holders=_int(raw.get("holders")),
        freeze_authority_disabled=_bool(raw.get("freeze_authority_disabled")),
        price=to_decimal(raw.get("price")),
        market_cap=to_decimal(raw.get("market_cap")),
    )


@dataclass(frozen=True, slots=True)
class PoolConfig:
    bin_step: int
    base_fee_pct: Decimal | None
    max_fee_pct: Decimal | None
    protocol_fee_pct: Decimal | None
    collect_fee_mode: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_step": self.bin_step,
            "base_fee_pct": _opt_str(self.base_fee_pct),
            "max_fee_pct": _opt_str(self.max_fee_pct),
            "protocol_fee_pct": _opt_str(self.protocol_fee_pct),
            "collect_fee_mode": self.collect_fee_mode,
        }

    @staticmethod
    def from_dict(raw: Mapping[str, Any]) -> PoolConfig:
        return PoolConfig(
            bin_step=int(raw["bin_step"]),
            base_fee_pct=to_decimal(raw.get("base_fee_pct")),
            max_fee_pct=to_decimal(raw.get("max_fee_pct")),
            protocol_fee_pct=to_decimal(raw.get("protocol_fee_pct")),
            collect_fee_mode=_int(raw.get("collect_fee_mode")),
        )


def _windows(raw: Any) -> dict[str, Decimal]:
    out: dict[str, Decimal] = {}
    if isinstance(raw, Mapping):
        for window in WINDOWS:
            value = to_decimal(raw.get(window))
            if value is not None:
                out[window] = value
    return out


@dataclass(frozen=True, slots=True)
class PoolSnapshot:
    """One observation of one DLMM pool (``label`` API_OBSERVED, or RECORDED once stored)."""

    address: str
    name: str | None
    token_x: TokenInfo
    token_y: TokenInfo
    config: PoolConfig
    token_x_amount: Decimal | None
    token_y_amount: Decimal | None
    created_at: datetime | None
    tvl: Decimal | None
    current_price: Decimal | None
    dynamic_fee_pct: Decimal | None
    volume: Mapping[str, Decimal]
    fees: Mapping[str, Decimal]
    protocol_fees: Mapping[str, Decimal]
    #: fee / TVL over the window, in PERCENT as the API reports it (0.4 means 0.4 %).
    fee_tvl_ratio_pct: Mapping[str, Decimal]
    cumulative_volume: Decimal | None
    cumulative_fees: Decimal | None
    #: Provider-computed yield figures. One-window extrapolations, never used for ranking.
    provider_apr_pct: Decimal | None
    provider_apy_pct: Decimal | None
    is_blacklisted: bool | None
    has_farm: bool | None
    tags: tuple[str, ...]
    fetched_at: datetime
    source_url: str
    label: Label = "API_OBSERVED"
    reserve_x: str | None = field(default=None)
    reserve_y: str | None = field(default=None)

    def pair(self) -> str:
        return self.name or f"{self.token_x.symbol}-{self.token_y.symbol}"

    def to_dict(self) -> dict[str, Any]:
        def win(m: Mapping[str, Decimal]) -> dict[str, str]:
            return {k: str(v) for k, v in m.items()}

        return {
            "address": self.address,
            "name": self.name,
            "token_x": self.token_x.to_dict(),
            "token_y": self.token_y.to_dict(),
            "config": self.config.to_dict(),
            "token_x_amount": _opt_str(self.token_x_amount),
            "token_y_amount": _opt_str(self.token_y_amount),
            "created_at": None if self.created_at is None else _iso(self.created_at),
            "tvl": _opt_str(self.tvl),
            "current_price": _opt_str(self.current_price),
            "dynamic_fee_pct": _opt_str(self.dynamic_fee_pct),
            "volume": win(self.volume),
            "fees": win(self.fees),
            "protocol_fees": win(self.protocol_fees),
            "fee_tvl_ratio_pct": win(self.fee_tvl_ratio_pct),
            "cumulative_volume": _opt_str(self.cumulative_volume),
            "cumulative_fees": _opt_str(self.cumulative_fees),
            "provider_apr_pct": _opt_str(self.provider_apr_pct),
            "provider_apy_pct": _opt_str(self.provider_apy_pct),
            "is_blacklisted": self.is_blacklisted,
            "has_farm": self.has_farm,
            "tags": list(self.tags),
            "fetched_at": _iso(self.fetched_at),
            "source_url": self.source_url,
            "label": self.label,
            "reserve_x": self.reserve_x,
            "reserve_y": self.reserve_y,
        }

    @staticmethod
    def from_dict(raw: Mapping[str, Any]) -> PoolSnapshot:
        def win(m: Any) -> dict[str, Decimal]:
            return {k: Decimal(v) for k, v in (m or {}).items()}

        created = raw.get("created_at")
        return PoolSnapshot(
            address=str(raw["address"]),
            name=_str(raw.get("name")),
            token_x=TokenInfo.from_dict(raw["token_x"]),
            token_y=TokenInfo.from_dict(raw["token_y"]),
            config=PoolConfig.from_dict(raw["config"]),
            token_x_amount=to_decimal(raw.get("token_x_amount")),
            token_y_amount=to_decimal(raw.get("token_y_amount")),
            created_at=None if created is None else parse_iso(str(created)),
            tvl=to_decimal(raw.get("tvl")),
            current_price=to_decimal(raw.get("current_price")),
            dynamic_fee_pct=to_decimal(raw.get("dynamic_fee_pct")),
            volume=win(raw.get("volume")),
            fees=win(raw.get("fees")),
            protocol_fees=win(raw.get("protocol_fees")),
            fee_tvl_ratio_pct=win(raw.get("fee_tvl_ratio_pct")),
            cumulative_volume=to_decimal(raw.get("cumulative_volume")),
            cumulative_fees=to_decimal(raw.get("cumulative_fees")),
            provider_apr_pct=to_decimal(raw.get("provider_apr_pct")),
            provider_apy_pct=to_decimal(raw.get("provider_apy_pct")),
            is_blacklisted=_bool(raw.get("is_blacklisted")),
            has_farm=_bool(raw.get("has_farm")),
            tags=tuple(str(t) for t in raw.get("tags", [])),
            fetched_at=parse_iso(str(raw["fetched_at"])),
            source_url=str(raw["source_url"]),
            label=raw.get("label", "RECORDED"),
            reserve_x=_str(raw.get("reserve_x")),
            reserve_y=_str(raw.get("reserve_y")),
        )


def parse_pool(raw: Any, *, fetched_at: datetime, source_url: str) -> PoolSnapshot:
    """Normalize one ``PoolResponse``; ``MeteoraDataError`` when structurally unusable."""
    if not isinstance(raw, Mapping) or not isinstance(raw.get("address"), str):
        raise MeteoraDataError("pool without address")
    config_raw = raw.get("pool_config")
    if not isinstance(config_raw, Mapping):
        raise MeteoraDataError(f"pool {raw['address']}: missing pool_config")
    bin_step = _int(config_raw.get("bin_step"))
    if bin_step is None or bin_step <= 0:
        raise MeteoraDataError(f"pool {raw['address']}: bin_step missing or not positive")
    created_ms = _int(raw.get("created_at"))
    cumulative = raw.get("cumulative_metrics")
    cumulative = cumulative if isinstance(cumulative, Mapping) else {}
    tags = raw.get("tags")
    return PoolSnapshot(
        address=raw["address"],
        name=_str(raw.get("name")),
        token_x=parse_token(raw.get("token_x")),
        token_y=parse_token(raw.get("token_y")),
        config=PoolConfig(
            bin_step=bin_step,
            base_fee_pct=to_decimal(config_raw.get("base_fee_pct")),
            max_fee_pct=to_decimal(config_raw.get("max_fee_pct")),
            protocol_fee_pct=to_decimal(config_raw.get("protocol_fee_pct")),
            collect_fee_mode=_int(config_raw.get("collect_fee_mode")),
        ),
        token_x_amount=to_decimal(raw.get("token_x_amount")),
        token_y_amount=to_decimal(raw.get("token_y_amount")),
        created_at=(
            None
            if created_ms is None or created_ms <= 0
            else datetime.fromtimestamp(created_ms // 1000, tz=UTC)
        ),
        tvl=to_decimal(raw.get("tvl")),
        current_price=to_decimal(raw.get("current_price")),
        dynamic_fee_pct=to_decimal(raw.get("dynamic_fee_pct")),
        volume=_windows(raw.get("volume")),
        fees=_windows(raw.get("fees")),
        protocol_fees=_windows(raw.get("protocol_fees")),
        fee_tvl_ratio_pct=_windows(raw.get("fee_tvl_ratio")),
        cumulative_volume=to_decimal(cumulative.get("volume")),
        cumulative_fees=to_decimal(cumulative.get("fees")),
        provider_apr_pct=to_decimal(raw.get("apr")),
        provider_apy_pct=to_decimal(raw.get("apy")),
        is_blacklisted=_bool(raw.get("is_blacklisted")),
        has_farm=_bool(raw.get("has_farm")),
        tags=tuple(str(t) for t in tags) if isinstance(tags, list) else (),
        fetched_at=fetched_at,
        source_url=source_url,
        reserve_x=_str(raw.get("reserve_x")),
        reserve_y=_str(raw.get("reserve_y")),
    )


@dataclass(frozen=True, slots=True)
class Candle:
    """One OHLCV candle of a pool's UI price (token Y per token X). ``label`` API_HISTORICAL."""

    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal


@dataclass(frozen=True, slots=True)
class VolumeBucket:
    """Volume / fees / protocol fees in USD over one bucket (``label`` API_HISTORICAL)."""

    timestamp: datetime
    volume: Decimal
    fees: Decimal
    protocol_fees: Decimal


def _need(raw: Mapping[str, Any], key: str) -> Decimal:
    value = to_decimal(raw.get(key))
    if value is None:
        raise MeteoraDataError(f"history row missing {key}")
    return value


def _ts(raw: Mapping[str, Any]) -> datetime:
    seconds = _int(raw.get("timestamp"))
    if seconds is None:
        raise MeteoraDataError("history row missing timestamp")
    return datetime.fromtimestamp(seconds, tz=UTC)


def parse_candles(payload: Any) -> list[Candle]:
    rows = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(rows, list):
        raise MeteoraDataError("ohlcv payload without data list")
    out = [
        Candle(
            _ts(r),
            _need(r, "open"),
            _need(r, "high"),
            _need(r, "low"),
            _need(r, "close"),
            _need(r, "volume"),
        )
        for r in rows
    ]
    out.sort(key=lambda c: c.timestamp)
    return out


def parse_volume_buckets(payload: Any) -> list[VolumeBucket]:
    rows = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(rows, list):
        raise MeteoraDataError("volume history payload without data list")
    out = [
        VolumeBucket(_ts(r), _need(r, "volume"), _need(r, "fees"), _need(r, "protocol_fees"))
        for r in rows
    ]
    out.sort(key=lambda b: b.timestamp)
    return out
