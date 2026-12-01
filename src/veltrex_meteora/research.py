"""LP strategy study: pool selection, identical-bars comparison, result tables.

Separation: this module reads ONLY Meteora data (``MeteoraStore``) -- never any unrelated data --
and its parameters are fixed in the study pre-registration before any result is produced.
Nothing is optimised: the study compares five pre-set rules with passive holding;
sensitivity runs vary the ASSUMPTIONS, not the strategies.

Everything produced is SIMULATED on ESTIMATED fee income and says so. It is descriptive: it shows
what these rules would have done on these pools under the stated assumptions, not what they will do.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from statistics import median
from typing import Any

from veltrex_meteora.lp_market import build_bars, build_pool_spec, quote_is_usd
from veltrex_meteora.lp_sim import (
    Assumptions,
    ExecutionRealism,
    MarketBar,
    RentModel,
    SimResult,
    Strategy,
    simulate,
)
from veltrex_meteora.lp_strategies import (
    DynamicRebalance,
    FeeAwareRebalance,
    StaticRange,
    VolatilityRange,
)
from veltrex_meteora.models import Candle, PoolSnapshot, VolumeBucket


@dataclass(frozen=True, slots=True)
class StudyConfig:
    days: int = 60
    pool_count: int = 8
    max_pools_per_base: int = 2
    min_tvl_usd: Decimal = Decimal(1_000_000)
    min_age_days: int = 75
    initial_capital: Decimal = Decimal(1000)
    warmup_bars: int = 72
    #: None = volatility-anchored competing-liquidity band (v2); Decimal(10) reproduces run v1.
    band_pct: Decimal | None = None
    #: (others_share, toxic_flow_haircut) scenarios; the first is the base case.
    scenarios: tuple[tuple[Decimal, Decimal], ...] = (
        (Decimal("0.5"), Decimal("0.2")),
        (Decimal("0.25"), Decimal("0.4")),  # pessimistic: more competing liquidity, more toxic flow
        (Decimal(1), Decimal(0)),  # optimistic bound: all TVL near price, no toxic flow
    )

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                k: (str(v) if not isinstance(v, tuple) else [[str(a) for a in s] for s in v])
                for k, v in ((f, getattr(self, f)) for f in self.__dataclass_fields__)
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


def preregistered_strategies() -> list[Strategy]:
    """The five rules compared (passive holding is a benchmark carried by every run)."""
    return [
        StaticRange("wide_static_25pct", Decimal(25)),
        StaticRange("narrow_static_5pct", Decimal(5)),
        VolatilityRange("volatility_range_k2", Decimal(2)),
        DynamicRebalance("dynamic_rebalance_5pct", Decimal(5)),
        FeeAwareRebalance("fee_aware_rebalance_5pct", Decimal(5)),
    ]


def select_pools(
    pools: Sequence[PoolSnapshot], cfg: StudyConfig, now: datetime
) -> tuple[list[PoolSnapshot], list[dict[str, str]]]:
    """Structural selection only -- NEVER by fee yield or any outcome of the study window.

    Eligible: not blacklisted, TVL >= min, age >= min, quote token a verified USD stablecoin, base
    token verified. Ranked by TVL (descending, address as tie-break), at most ``max_pools_per_base``
    per base token symbol. Returns (selected, rejected-with-reason)."""
    rejected: list[dict[str, str]] = []
    eligible: list[PoolSnapshot] = []
    for p in pools:
        reason = None
        if p.is_blacklisted:
            reason = "blacklisted"
        elif p.tvl is None or p.tvl < cfg.min_tvl_usd:
            reason = "TVL below minimum"
        elif p.created_at is None or (now - p.created_at).days < cfg.min_age_days:
            reason = "younger than minimum age or age unknown"
        elif not quote_is_usd(p):
            reason = "quote token is not a verified USD stablecoin"
        elif not p.token_x.is_verified:
            reason = "base token not verified"
        if reason:
            rejected.append({"address": p.address, "pair": p.pair(), "reason": reason})
        else:
            eligible.append(p)
    eligible.sort(key=lambda p: (-(p.tvl or Decimal(0)), p.address))
    chosen: list[PoolSnapshot] = []
    per_base: dict[str, int] = {}
    for p in eligible:
        base = p.token_x.symbol or p.token_x.address
        if per_base.get(base, 0) >= cfg.max_pools_per_base:
            rejected.append({"address": p.address, "pair": p.pair(), "reason": "base token cap"})
            continue
        if len(chosen) >= cfg.pool_count:
            rejected.append({"address": p.address, "pair": p.pair(), "reason": "beyond pool_count"})
            continue
        per_base[base] = per_base.get(base, 0) + 1
        chosen.append(p)
    return chosen, rejected


def _pct(value: Decimal) -> str:
    return str(value.quantize(Decimal("0.01")))


def _window(bars: Sequence[MarketBar], start: datetime, end: datetime) -> list[MarketBar]:
    return [b for b in bars if start <= b.timestamp < end]


def _run_detail(result: SimResult) -> dict[str, Any]:
    """Extra per-run figures for the execution-model comparison. Added only on
    request, so the registered m12-lp-1 outputs keep exactly their original keys."""
    gaps = [
        abs(Decimal(e["price"]) - Decimal(e["decision_price"])) / Decimal(e["decision_price"])
        for e in result.events
        if e["kind"] == "REBALANCE" and "decision_price" in e
    ]
    mean_gap = sum(gaps, Decimal(0)) / len(gaps) * 100 if gaps else Decimal(0)
    return {
        "swap_costs": str(result.swap_costs),
        "network_fees": str(result.network_fees),
        "range_exits": result.range_exits,
        "pending_decision_at_end": result.pending_decision,
        "rebalance_fill_gap_mean_abs_pct": str(mean_gap),
        "adverse_costs": str(result.adverse_costs),
        "unaffordable_rebalances": result.unaffordable_rebalances,
        **_ledger_detail(result),
    }


def _ledger_detail(result: SimResult) -> dict[str, Any]:
    """Phase costs and capital use for the rent-aware comparison."""
    phase = {
        name: sum((Decimal(v) for v in kinds.values()), Decimal(0))
        for name, kinds in result.ledger.items()
    }
    equity_avg = sum(result.equity, Decimal(0)) / len(result.equity)
    out: dict[str, Any] = {
        "cost_open": str(phase["open"]),
        "cost_rebalance": str(phase["rebalance"]),
        "cost_close": str(phase["close"]),
        "equity_avg": str(equity_avg),
    }
    if result.rent:
        out.update(
            {
                "locked_avg_pct": result.rent["locked_avg_pct_of_initial"],
                "locked_peak_pct": result.rent["locked_peak_pct_of_initial"],
                "deployed_avg_pct": result.rent["deployed_avg_pct_of_initial"],
                "bin_arrays_initialised": result.rent["bin_arrays_initialised"],
            }
        )
    else:  # the registered accounting locks nothing, so everything in the account is deployed
        out.update(
            {
                "locked_avg_pct": "0",
                "locked_peak_pct": "0",
                "deployed_avg_pct": str(equity_avg / result.initial_capital * 100),
                "bin_arrays_initialised": 0,
            }
        )
    return out


def run_pool(
    pool: PoolSnapshot,
    candles: Sequence[Candle],
    buckets: Sequence[VolumeBucket],
    cfg: StudyConfig,
    end: datetime,
    *,
    fill: str = "same_close",
    detail: bool = False,
    realism: ExecutionRealism | None = None,
    rent: RentModel | None = None,
) -> dict[str, Any]:
    """All strategies x scenarios x {full, first half, second half} on identical bars.

    ``fill`` selects the execution model (``same_close``: the registered m12-lp-1 model;
    ``next_open``: the study). ``detail`` adds the comparison figures. Both default to the
    registered behaviour."""
    spec = build_pool_spec(pool)
    bars = build_bars(candles, buckets)
    start = end - timedelta(days=cfg.days)
    mid = start + timedelta(days=cfg.days // 2)
    windows = {
        "full": (start, end),
        "first_half": (start, mid),
        "second_half": (mid, end),
    }
    out: dict[str, Any] = {
        "pool": pool.address,
        "pair": pool.pair(),
        "bin_step": pool.config.bin_step,
        "tvl_usd_at_registration": str(pool.tvl),
        "bars_available": len([b for b in bars if start <= b.timestamp < end]),
        "bars_expected": cfg.days * 24,
        "runs": [],
    }
    for label, (lo, hi) in windows.items():
        sim_bars = _window(bars, lo, hi)
        warm = [b for b in bars if b.timestamp < lo][-cfg.warmup_bars :]
        if len(sim_bars) < 48:
            continue
        for scen_index, (share, haircut) in enumerate(cfg.scenarios):
            assumptions = Assumptions(
                others_share=share, toxic_flow_haircut=haircut, band_pct=cfg.band_pct
            )
            for strategy in preregistered_strategies():
                result: SimResult = simulate(
                    spec,
                    sim_bars,
                    strategy,
                    assumptions,
                    cfg.initial_capital,
                    warmup=warm,
                    fill=fill,
                    realism=realism,
                    rent=rent,
                )
                out["runs"].append(
                    {
                        "window": label,
                        "scenario": scen_index,
                        "others_share": str(share),
                        "toxic_flow_haircut": str(haircut),
                        **result.summary(),
                        "benchmarks": result.benchmarks,
                        **(_run_detail(result) if detail else {}),
                    }
                )
    return out


def run_study(
    pools: Sequence[PoolSnapshot],
    load: Callable[[str], tuple[Sequence[Candle], Sequence[VolumeBucket]]],
    cfg: StudyConfig,
    end: datetime,
    *,
    fill: str = "same_close",
    detail: bool = False,
    realism: ExecutionRealism | None = None,
    rent_for: Callable[[str], RentModel | None] | None = None,
) -> dict[str, Any]:
    results = []
    skipped = []
    for pool in pools:
        candles, buckets = load(pool.address)
        try:
            results.append(
                run_pool(
                    pool,
                    candles,
                    buckets,
                    cfg,
                    end,
                    fill=fill,
                    detail=detail,
                    realism=realism,
                    rent=None if rent_for is None else rent_for(pool.address),
                )
            )
        except ValueError as exc:  # unusable pool data: report, never fill
            skipped.append({"pool": pool.address, "pair": pool.pair(), "reason": str(exc)})
    return {
        "label": "SIMULATED (fee income ESTIMATED; descriptive, not a forecast)",
        "config_fingerprint": cfg.fingerprint(),
        "period_end": end.isoformat(),
        "days": cfg.days,
        "pools": results,
        "skipped": skipped,
        **({"fill": fill} if fill != "same_close" else {}),
        **({"execution_realism": realism.to_dict()} if realism is not None else {}),
    }


def aggregate(study: Mapping[str, Any], window: str = "full", scenario: int = 0) -> dict[str, Any]:
    """Per strategy: median and range across pools of the headline metrics."""
    per_strategy: dict[str, list[Mapping[str, Any]]] = {}
    for pool in study["pools"]:
        for run in pool["runs"]:
            if run["window"] == window and run["scenario"] == scenario:
                per_strategy.setdefault(run["strategy"], []).append(run)
    table: dict[str, Any] = {}
    for name, runs in per_strategy.items():

        def col(key: str, runs: list[Mapping[str, Any]] = runs) -> list[Decimal]:
            return [Decimal(r[key]) for r in runs]

        excess = col("excess_vs_hold_pct")
        table[name] = {
            "pools": len(runs),
            "median_net_return_pct": _pct(median(col("net_return_pct"))),
            "median_excess_vs_hold_pct": _pct(median(excess)),
            "pools_beating_hold": sum(1 for v in excess if v > 0),
            "median_fees_earned": _pct(median(col("fees_earned"))),
            "median_costs": _pct(median(col("costs_total"))),
            "median_rebalances": str(median([int(r["rebalances"]) for r in runs])),
            "median_time_in_range_pct": _pct(median(col("time_in_range_pct"))),
            "median_max_drawdown_pct": _pct(median(col("max_drawdown_pct"))),
            "worst_excess_vs_hold_pct": _pct(min(excess)),
            "best_excess_vs_hold_pct": _pct(max(excess)),
        }
    return table


def render_markdown(study: Mapping[str, Any], title: str) -> str:
    """Compact, reproducible tables (median across pools; n = pools beating 50/50 holding)."""
    pools = len(study["pools"])
    lines = [
        f"### {title}",
        "",
        f"Label: {study['label']}. Config `{study['config_fingerprint'][:16]}`.",
        "",
    ]
    scenarios = sorted({r["scenario"] for p in study["pools"] for r in p["runs"]})
    head = " | ".join(f"scenario {s}" for s in scenarios)
    for window in ("full", "first_half", "second_half"):
        lines += [
            f"**{window}**: median excess vs 50/50 hold, % (pools beating hold, of {pools})",
            "",
            f"| strategy | {head} | net % (s0) | fees USD (s0) | costs USD (s0) | "
            "rebalances (s0) |",
            "|---|" + "---|" * (len(scenarios) + 4),
        ]
        tables = {s: aggregate(study, window, s) for s in scenarios}
        for name in tables[scenarios[0]]:
            cells = [
                f"{tables[s][name]['median_excess_vs_hold_pct']} "
                f"({tables[s][name]['pools_beating_hold']})"
                for s in scenarios
            ]
            b = tables[scenarios[0]][name]
            lines.append(
                f"| {name} | " + " | ".join(cells) + f" | {b['median_net_return_pct']} | "
                f"{b['median_fees_earned']} | {b['median_costs']} | {b['median_rebalances']} |"
            )
        lines.append("")
    return "\n".join(lines)
