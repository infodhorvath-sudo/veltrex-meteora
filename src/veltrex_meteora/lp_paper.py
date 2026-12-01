"""Forward PAPER liquidity-provision accounts. SIMULATED; nothing is ever sent anywhere.

An account is a pure function of three files, like the paper trading runtime:

    account.json   configuration (pool, strategy, assumptions, capital, limits, status)
    bars.csv       append-only closed hourly candles after ``start_after`` (+ the day's LP fee rate)
    warmup.csv     the bars before ``start_after`` that the strategy may look at
    events.jsonl   journal of simulator events (OPEN / REBALANCE / RANGE_* / HALT), numbered

State is rebuilt by replaying ``simulate`` over the logged bars. Recovery after a crash
recomputes it and compares with the journal: a different replay is a hard ERROR
(``replay diverged``), never silently repaired. A torn last journal/bars line (crash
mid-append) is ignored on read and truncated before the next append, then re-derived.
Only CLOSED candles are ever appended, so a restart cannot create or duplicate a fill.
Every mutation holds one store-wide lock (threads and processes), so two concurrent updates
cannot append the same rows.
"""

from __future__ import annotations

import csv
import fcntl
import functools
import io
import json
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Concatenate

from veltrex_meteora.addresses import validate_public_key
from veltrex_meteora.client import MeteoraApiError, MeteoraClient
from veltrex_meteora.lp_market import build_bars, build_pool_spec, quote_is_usd
from veltrex_meteora.lp_sim import (
    Assumptions,
    MarketBar,
    PoolSpec,
    RentModel,
    SimResult,
    Strategy,
    simulate,
)
from veltrex_meteora.lp_strategies import (
    DynamicRebalance,
    FeeAwareRebalance,
    Guarded,
    StaticRange,
    VolatilityRange,
)
from veltrex_meteora.models import PoolSnapshot, parse_iso

WARMUP_BARS = 72
FRESH_BARS = 3  # a last bar younger than this many hours is FRESH
STRATEGY_KINDS = ("static", "volatility", "dynamic", "fee_aware")
_PARAM_BOUNDS = {
    "halfwidth_pct": (Decimal("0.1"), Decimal(90)),
    "k": (Decimal("0.5"), Decimal(10)),
    "horizon_bars": (Decimal(1), Decimal(720)),
    "margin": (Decimal(0), Decimal(10)),
}


class LpPaperError(ValueError):
    pass


def _mutating[**P, R](
    method: Callable[Concatenate[LpPaperStore, P], R],
) -> Callable[Concatenate[LpPaperStore, P], R]:
    """Run a store method under the store-wide lock."""

    def wrapper(self: LpPaperStore, /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self._locked():
            return method(self, *args, **kwargs)

    functools.update_wrapper(wrapper, method)
    return wrapper


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_strategy(kind: str, params: Mapping[str, Any]) -> Strategy:
    """Strategy from a stored spec; unknown kinds/params raise instead of defaulting."""
    allowed = {
        "static": {"halfwidth_pct"},
        "volatility": {"k"},
        "dynamic": {"halfwidth_pct"},
        "fee_aware": {"halfwidth_pct", "horizon_bars", "margin"},
    }
    if kind not in allowed:
        raise LpPaperError(f"unknown strategy kind {kind!r}; use one of {STRATEGY_KINDS}")
    extra = set(params) - allowed[kind]
    if extra:
        raise LpPaperError(f"unknown parameters for {kind}: {sorted(extra)}")
    d = {k: Decimal(str(v)) for k, v in params.items()}
    for key, (lo, hi) in _PARAM_BOUNDS.items():
        if key in d and not lo <= d[key] <= hi:
            raise LpPaperError(f"{key} must be in [{lo}, {hi}]")
    if kind == "static":
        return StaticRange(
            f"static_{d.get('halfwidth_pct', Decimal(10))}pct", d.get("halfwidth_pct", Decimal(10))
        )
    if kind == "volatility":
        return VolatilityRange("volatility_range", d.get("k", Decimal(2)))
    if kind == "dynamic":
        return DynamicRebalance(
            f"dynamic_{d.get('halfwidth_pct', Decimal(5))}pct", d.get("halfwidth_pct", Decimal(5))
        )
    return FeeAwareRebalance(
        f"fee_aware_{d.get('halfwidth_pct', Decimal(5))}pct",
        d.get("halfwidth_pct", Decimal(5)),
        int(d.get("horizon_bars", Decimal(48))),
        d.get("margin", Decimal("1.5")),
    )


@dataclass(frozen=True, slots=True)
class LpAccountConfig:
    id: str
    pool_address: str
    pair: str
    spec: dict[str, str]
    strategy_kind: str
    strategy_params: dict[str, str]
    assumptions: dict[str, str]
    initial_capital: str
    max_drawdown_pct: str
    max_rebalances_per_day: int
    created_at: str
    start_after: str
    quote_is_usd: bool
    status: str = "RUNNING"  # RUNNING | STOPPED | ERROR
    error: str | None = None
    #: Accounts created before the recovery release replay with the registered study model.
    #: New accounts fill rebalances at the next bar's open and never credit unobserved fees.
    execution: str = "same_close"
    fee_fallback: str = "config"
    #: Optional rent-aware accounting (``RentModel.to_config()``); ``None`` = the registered
    #: accounting. Existing accounts have no such key and replay exactly as before.
    rent: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @staticmethod
    def from_dict(raw: Mapping[str, Any]) -> LpAccountConfig:
        return LpAccountConfig(
            **{k: raw[k] for k in LpAccountConfig.__dataclass_fields__ if k in raw}
        )

    def pool_spec(self) -> PoolSpec:
        s = self.spec
        return PoolSpec(
            bin_step=int(s["bin_step"]),
            decimals_x=int(s["decimals_x"]),
            decimals_y=int(s["decimals_y"]),
            default_lp_fee_rate=Decimal(s["default_lp_fee_rate"]),
            total_fee_rate=Decimal(s["total_fee_rate"]),
            tvl_usd=Decimal(s["tvl_usd"]),
            symbol_x=s.get("symbol_x", "X"),
            symbol_y=s.get("symbol_y", "Y"),
        )

    def rent_model(self) -> RentModel | None:
        return None if self.rent is None else RentModel.from_config(self.rent)

    def assumption_set(self) -> Assumptions:
        a = self.assumptions
        return Assumptions(
            others_share=Decimal(a["others_share"]),
            band_pct=None if a.get("band_pct") in (None, "None") else Decimal(a["band_pct"]),
            toxic_flow_haircut=Decimal(a["toxic_flow_haircut"]),
            tx_cost_usd=Decimal(a["tx_cost_usd"]),
            txs_per_open=int(a["txs_per_open"]),
            txs_per_rebalance=int(a["txs_per_rebalance"]),
            txs_per_close=int(a["txs_per_close"]),
            swap_slippage_bps=Decimal(a["swap_slippage_bps"]),
        )

    def strategy(self) -> Strategy:
        return Guarded(
            make_strategy(self.strategy_kind, self.strategy_params),
            max_drawdown_pct=Decimal(self.max_drawdown_pct),
            max_rebalances_per_day=self.max_rebalances_per_day,
        )


_BAR_HEADER = ["timestamp", "open", "high", "low", "close", "volume", "lp_fee_rate"]


def _bar_row(bar: MarketBar) -> list[str]:
    return [
        _iso(bar.timestamp), str(bar.open), str(bar.high), str(bar.low), str(bar.close),
        str(bar.volume), "" if bar.lp_fee_rate is None else str(bar.lp_fee_rate),
    ]  # fmt: skip


def _parse_bar(row: Sequence[str]) -> MarketBar:
    if len(row) != 7:
        raise ValueError("bad column count")
    return MarketBar(
        parse_iso(row[0]), Decimal(row[1]), Decimal(row[2]), Decimal(row[3]), Decimal(row[4]),
        Decimal(row[5]), Decimal(row[6]) if row[6] else None,
    )  # fmt: skip


@dataclass(frozen=True, slots=True)
class LpSnapshot:
    config: LpAccountConfig
    result: SimResult | None
    bars_logged: int
    last_bar: datetime | None
    freshness: str
    active_bin_id: int | None
    position: dict[str, Any] | None
    halted: str | None
    label: str = "SIMULATED_FORWARD_PAPER"
    #: WAITING_FOR_DATA until two closed bars with an observed previous-day fee rate exist;
    #: then OBSERVING. Nothing is earned or shown as earned before that.
    data_status: str = "WAITING_FOR_DATA"


class LpPaperStore:
    """Directory of forward paper LP accounts under ``root`` (``<data dir>/paper``)."""

    def __init__(self, root: Path, *, now: Callable[[], datetime] | None = None) -> None:
        self.root = root
        self._now = now or (lambda: datetime.now(UTC).replace(microsecond=0))
        self._thread_lock = threading.RLock()
        self._depth = 0
        self._lock_file: io.TextIOWrapper | None = None

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Re-entrant store-wide lock: an RLock for threads, ``flock`` for other processes."""
        with self._thread_lock:
            if self._depth == 0:
                self.root.mkdir(parents=True, exist_ok=True)
                self._lock_file = (self.root / ".lock").open("a", encoding="utf-8")
                fcntl.flock(self._lock_file, fcntl.LOCK_EX)
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0 and self._lock_file is not None:
                    fcntl.flock(self._lock_file, fcntl.LOCK_UN)
                    self._lock_file.close()
                    self._lock_file = None

    # -- files ---------------------------------------------------------------------------------

    def _dir(self, account_id: str) -> Path:
        if not account_id.startswith("lp-") or not account_id[3:].isdigit():
            raise LpPaperError(f"bad account id {account_id!r}")
        return self.root / account_id

    def _write_json(self, path: Path, body: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(body, sort_keys=True, indent=1))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    @staticmethod
    def _truncate_torn_tail(path: Path) -> None:
        """Drop an unterminated last line (a crash mid-append) so the next append starts clean."""
        if not path.is_file():
            return
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            with path.open("r+b") as handle:
                handle.truncate(data.rfind(b"\n") + 1)
                handle.flush()
                os.fsync(handle.fileno())

    def _append(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._truncate_torn_tail(path)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())

    def list_ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        ids = [p.name for p in self.root.iterdir() if p.is_dir() and p.name.startswith("lp-")]
        return sorted(ids, key=lambda i: int(i[3:]))

    def load_config(self, account_id: str) -> LpAccountConfig:
        path = self._dir(account_id) / "account.json"
        if not path.is_file():
            raise LpPaperError(f"not found: {account_id}")
        return LpAccountConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def _read_bars(self, path: Path) -> list[MarketBar]:
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()[1:]
        bars: list[MarketBar] = []
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                bars.append(_parse_bar(next(csv.reader([line]))))
            except (ValueError, ArithmeticError, StopIteration) as exc:
                if index == len(lines) - 1:
                    break  # torn last line
                raise LpPaperError(f"{path.name}: line {index + 2} unreadable: {exc}") from exc
        return bars

    def _read_events(self, account_id: str) -> list[dict[str, Any]]:
        path = self._dir(account_id) / "events.jsonl"
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        events: list[dict[str, Any]] = []
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except ValueError as exc:
                if index == len(lines) - 1:
                    break
                raise LpPaperError(f"events.jsonl: line {index + 1} unreadable") from exc
        return events

    # -- lifecycle -----------------------------------------------------------------------------

    @_mutating
    def create(
        self,
        client: MeteoraClient,
        pool_address: str,
        strategy_kind: str,
        strategy_params: Mapping[str, Any] | None = None,
        *,
        initial_capital: Decimal = Decimal(1000),
        assumptions: Assumptions = Assumptions(),  # noqa: B008
        max_drawdown_pct: Decimal = Decimal(50),
        max_rebalances_per_day: int = 6,
        rent: RentModel | None = None,
    ) -> LpAccountConfig:
        pool_address = validate_public_key(pool_address)
        params = dict(strategy_params or {})
        make_strategy(strategy_kind, params)  # validates
        if not 0 < initial_capital <= Decimal(1_000_000):
            raise LpPaperError("initial_capital must be in (0, 1 000 000] virtual USD")
        if not 0 < max_drawdown_pct <= 100 or not 1 <= max_rebalances_per_day <= 48:
            raise LpPaperError("max_drawdown_pct must be in (0, 100]; max_rebalances_per_day 1..48")
        pool: PoolSnapshot = client.get_pool(pool_address)
        if not quote_is_usd(pool):
            # Fees are estimated from USD volume and costs are in USD: a non-USD quote would mix
            # units, so such pools are refused rather than shown with a misleading "$".
            raise LpPaperError("paper LP accounts need a pool quoted in a verified USD stablecoin")
        spec = build_pool_spec(pool)
        now = self._now()
        hour = now.replace(minute=0, second=0)
        warm_candles = client.get_ohlcv_range(
            pool_address, "1h", hour - timedelta(hours=WARMUP_BARS + 24), hour
        )
        buckets = client.get_volume_range(pool_address, "24h", hour - timedelta(days=5), hour)
        warm = [b for b in build_bars(warm_candles, buckets) if b.timestamp < hour][-WARMUP_BARS:]
        # Causality: the account opens at the first hourly bar that OPENS at or after its
        # creation, never at the open of the hour already in progress.
        start = hour if now == hour else hour + timedelta(hours=1)
        if len(warm) < 24:
            raise LpPaperError("fewer than 24 closed hourly bars available: refusing to start")
        ids = self.list_ids()
        account_id = f"lp-{(int(ids[-1][3:]) + 1) if ids else 1}"
        cfg = LpAccountConfig(
            id=account_id, pool_address=pool_address, pair=pool.pair(),
            spec={
                "bin_step": str(spec.bin_step), "decimals_x": str(spec.decimals_x),
                "decimals_y": str(spec.decimals_y),
                "default_lp_fee_rate": str(spec.default_lp_fee_rate),
                "total_fee_rate": str(spec.total_fee_rate), "tvl_usd": str(spec.tvl_usd),
                "symbol_x": spec.symbol_x, "symbol_y": spec.symbol_y,
            },
            strategy_kind=strategy_kind,
            strategy_params={k: str(v) for k, v in params.items()},
            assumptions=assumptions.to_dict(), initial_capital=str(initial_capital),
            max_drawdown_pct=str(max_drawdown_pct),
            max_rebalances_per_day=max_rebalances_per_day, created_at=_iso(now),
            start_after=_iso(start), quote_is_usd=quote_is_usd(pool),
            execution="next_open", fee_fallback="none",
            rent=None if rent is None else rent.to_config(),
        )  # fmt: skip
        folder = self._dir(account_id)
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(_BAR_HEADER)
        for bar in warm:
            writer.writerow(_bar_row(bar))
        folder.mkdir(parents=True, exist_ok=False)
        self._append(folder / "warmup.csv", buf.getvalue())
        self._append(folder / "bars.csv", ",".join(_BAR_HEADER) + "\n")
        self._write_json(folder / "account.json", cfg.to_dict())
        return cfg

    @_mutating
    def stop(self, account_id: str) -> LpAccountConfig:
        cfg = self.load_config(account_id)
        if cfg.status == "RUNNING":
            cfg = LpAccountConfig.from_dict({**cfg.to_dict(), "status": "STOPPED"})
            self._write_json(self._dir(account_id) / "account.json", cfg.to_dict())
        return cfg

    def _fail(self, cfg: LpAccountConfig, message: str) -> LpAccountConfig:
        failed = LpAccountConfig.from_dict({**cfg.to_dict(), "status": "ERROR", "error": message})
        self._write_json(self._dir(cfg.id) / "account.json", failed.to_dict())
        return failed

    # -- data intake ---------------------------------------------------------------------------

    @_mutating
    def update(self, client: MeteoraClient, account_id: str) -> int:
        """Append new CLOSED hourly bars (never a partial candle) and replay. Returns bars added."""
        cfg = self.load_config(account_id)
        if cfg.status != "RUNNING":
            return 0
        folder = self._dir(account_id)
        bars = self._read_bars(folder / "bars.csv")
        warm = self._read_bars(folder / "warmup.csv")
        start = parse_iso(cfg.start_after)
        last = (
            bars[-1].timestamp
            if bars
            else (warm[-1].timestamp if warm else parse_iso(cfg.start_after))
        )
        now = self._now()
        newest_closed = now.replace(minute=0, second=0) - timedelta(hours=1)
        added = 0
        if newest_closed > last:
            try:
                # End one hour past the newest closed bar: with exactly one new bar (the normal
                # hourly case) start == newest_closed, and the API needs end > start. The
                # in-progress candle this may return is dropped below.
                candles = client.get_ohlcv_range(
                    cfg.pool_address, "1h", last + timedelta(hours=1),
                    newest_closed + timedelta(hours=1),
                )  # fmt: skip
                buckets = client.get_volume_range(
                    cfg.pool_address, "24h", now - timedelta(days=4), now
                )
            except MeteoraApiError:
                return 0  # the data source is down: nothing is appended, nothing is invented
            # A bar's fee rate is that of the last COMPLETE UTC day before it (known at the time).
            by_day = {
                b.timestamp.strftime("%Y-%m-%d"): (b.fees - b.protocol_fees) / b.volume
                for b in buckets
                if b.volume > 0
            }
            rows = io.StringIO()
            writer = csv.writer(rows, lineterminator="\n")
            for c in candles:
                if c.timestamp <= last or c.timestamp > newest_closed or c.timestamp < start:
                    continue
                prev_day = (c.timestamp - timedelta(days=1)).strftime("%Y-%m-%d")
                bar = MarketBar(
                    c.timestamp, c.open, c.high, c.low, c.close, c.volume, by_day.get(prev_day)
                )
                writer.writerow(_bar_row(bar))
                added += 1
            if added:
                self._append(folder / "bars.csv", rows.getvalue())
        self.replay_and_journal(account_id)
        return added

    # -- replay --------------------------------------------------------------------------------

    def _replay(self, cfg: LpAccountConfig) -> tuple[SimResult | None, Strategy, list[MarketBar]]:
        folder = self._dir(cfg.id)
        bars = self._read_bars(folder / "bars.csv")
        warm = self._read_bars(folder / "warmup.csv")
        strategy = cfg.strategy()
        if len(bars) < 2:
            return None, strategy, bars
        result = simulate(
            cfg.pool_spec(), bars, strategy, cfg.assumption_set(),
            Decimal(cfg.initial_capital), label="SIMULATED_FORWARD_PAPER", warmup=warm,
            fill=cfg.execution, fee_fallback=cfg.fee_fallback, rent=cfg.rent_model(),
        )  # fmt: skip
        return result, strategy, bars

    @_mutating
    def replay_and_journal(self, account_id: str) -> LpAccountConfig:
        """Replay, verify against the journal, append what is new. Divergence => ERROR."""
        cfg = self.load_config(account_id)
        if cfg.status == "ERROR":
            return cfg
        folder = self._dir(account_id)
        for name in ("bars.csv", "events.jsonl"):
            self._truncate_torn_tail(folder / name)
        try:
            result, _strategy, _bars = self._replay(cfg)
        except Exception as exc:  # unreadable logs, invalid data
            return self._fail(cfg, f"replay failed: {exc}")
        if result is None:
            return cfg
        journaled = self._read_events(account_id)
        derived = [dict(e) for e in result.events]
        keys = [{k: v for k, v in e.items() if k != "seq"} for e in journaled]
        if keys != derived[: len(keys)]:
            return self._fail(cfg, "replay diverged from the journal")
        fresh = derived[len(keys) :]
        if fresh:
            lines = "".join(
                json.dumps({"seq": len(keys) + i + 1, **e}, sort_keys=True) + "\n"
                for i, e in enumerate(fresh)
            )
            self._append(self._dir(account_id) / "events.jsonl", lines)
        return cfg

    def snapshot(self, account_id: str) -> LpSnapshot:
        cfg = self.load_config(account_id)
        if cfg.status == "ERROR":
            return LpSnapshot(cfg, None, 0, None, "UNAVAILABLE", None, None, None)
        result, strategy, bars = self._replay(cfg)
        observed = sum(1 for b in bars if b.lp_fee_rate is not None)
        data_status = "OBSERVING" if result is not None and observed >= 2 else "WAITING_FOR_DATA"
        if data_status == "WAITING_FOR_DATA":
            result = None  # no figures are shown before the coverage minimum is met
        last = bars[-1].timestamp if bars else None
        age = None if last is None else self._now() - last
        freshness = (
            "UNAVAILABLE" if age is None
            else "FRESH" if age <= timedelta(hours=FRESH_BARS) else "STALE"
        )  # fmt: skip
        position = None
        active = None
        if result is not None:
            events = result.events
            lower = upper = None
            for e in events:
                if e["kind"] in ("OPEN", "REBALANCE"):
                    lower, upper = e["lower_bin"], e["upper_bin"]
            from veltrex_meteora.lp_sim import _floor_bin  # active bin of the last close

            spec = cfg.pool_spec()
            active = _floor_bin(bars[-1].close, spec.bin_step, spec.decimals_x, spec.decimals_y)
            position = {
                "lower_bin_id": lower, "upper_bin_id": upper, "active_bin_id": active,
                "in_range": lower is not None and upper is not None and lower <= active <= upper,
                "last_price": str(bars[-1].close),
            }  # fmt: skip
        halted = getattr(strategy, "halt_reason", None)
        return LpSnapshot(
            cfg, result, len(bars), last, freshness, active, position, halted,
            data_status=data_status,
        )  # fmt: skip
