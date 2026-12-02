"""Daily public snapshot of the top Meteora DLMM pools: advertised APY vs fee yield after costs.

    PYTHONPATH=src python tools/daily_snapshot.py [TOP] [OUT_DIR]

Writes OUT_DIR/data/pools-YYYY-MM-DD.json (one file per UTC day, the open dataset) and rewrites
OUT_DIR/pools.md (the page). Public data only, no key. Run once a day by
.github/workflows/daily.yml. Every figure is labelled: observed, estimated or scenario.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from veltrex_meteora.client import MeteoraApiError, MeteoraClient
from veltrex_meteora.data_quality import evaluate
from veltrex_meteora.scanner import DEFAULT_CONFIG, scan_pool

SCHEMA = 1


def snapshot(client: MeteoraClient, top: int, now: datetime) -> list[dict]:
    page = client.list_pools(
        page_size=top, sort_by="tvl:desc", filter_by="is_blacklisted=false && tvl>50000"
    )
    end = now.replace(minute=0, second=0, microsecond=0)
    rows = []
    for pool in page.pools:
        try:
            candles = client.get_ohlcv_range(pool.address, "1h", end - timedelta(days=7), end)
            buckets = client.get_volume_range(
                pool.address, "24h", end - timedelta(days=DEFAULT_CONFIG.history_days), end
            )
        except (MeteoraApiError, ValueError) as exc:
            rows.append({"address": pool.address, "pair": pool.pair(), "error": str(exc)})
            continue
        scan = scan_pool(pool, candles, buckets, now=now)
        audit = evaluate(
            pool.address, pool.pair(), pool.config.bin_step, candles, buckets,
            pool.tvl or Decimal(0), end - timedelta(days=7), end,
        )  # fmt: skip
        recon = [r.mismatch_pct for r in audit.reconciliation]
        rows.append(
            {
                "address": pool.address,
                "pair": pool.pair(),
                "scan": scan.to_dict(),
                "data_quality": {
                    "label": "MEASURED",
                    "window_days": 7,
                    "hourly_coverage_pct": str(
                        audit.coverage.coverage_pct.quantize(Decimal("0.01"))
                    ),
                    "longest_gap_hours": audit.coverage.longest_gap_hours,
                    "worst_day_volume_mismatch_pct": str(
                        max(recon, default=Decimal(0)).quantize(Decimal("0.01"))
                    ),
                    "days_compared": len(recon),
                    "checks": audit.checks,
                },
            }
        )
    return rows


def _f(value: str | None, digits: int = 2) -> str:
    return "-" if value in (None, "") else f"{Decimal(value):,.{digits}f}"


def _annual(daily_pct: str | None) -> str | None:
    return None if daily_pct in (None, "") else str(Decimal(daily_pct) * 365)


def render(rows: list[dict], day: str, days_recorded: int) -> str:
    lines = [
        "---",
        "title: Meteora DLMM pools, advertised APY vs after costs",
        "---",
        "",
        "# Meteora DLMM pools: advertised APY vs fee yield after costs",
        "",
        f"Snapshot {day} (UTC), top {len(rows)} pools by TVL. Updated daily. "
        f"Dataset: {days_recorded} daily file(s) in "
        "[`docs/data/`](https://github.com/infodhorvath-sudo/veltrex-meteora/tree/main/docs/data).",
        "",
        "| Pair | TVL, USD | Advertised APY, % per year | Fee yield, 14 d median, % per year | "
        "After rebalancing costs, % per year | Range exits / day | Hourly data, 7 d | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['pair']} | | | | | | | not fetched |")
            continue
        s, q = r["scan"], r["data_quality"]
        est = s["estimates"]
        status = (
            s["status"] if s["status"] == "RANKED" else "excluded: " + "; ".join(s["exclusions"])
        )
        link = f"[{s['pair']}](https://app.meteora.ag/dlmm/{r['address']})"
        lines.append(
            f"| {link} | {_f(s['observed']['tvl_usd'], 0)} "
            f"| {_f(s['observed']['provider_apy_pct_NOT_USED_FOR_RANKING'], 1)} "
            f"| {_f(_annual(est['median_daily_fee_tvl_at_current_tvl_pct']), 1)} "
            f"| {_f(_annual(est['net_daily_yield_pct']), 1)} "
            f"| {_f(est['range_exits_per_day'])} "
            f"| {q['hourly_coverage_pct']} % |"
            f" {status} |"
        )
    lines += [
        "",
        "## How to read it",
        "",
        "- **Advertised APY** is the `apy` the Meteora Data API reports, unchanged: the last "
        "24 h of fees divided by TVL, compounded over 365 days. "
        "One busy or quiet day moves it a lot.",
        "- **Fee yield** is the median of the last 14 daily fee totals divided by today's TVL, "
        "times 365. It is ESTIMATED: there is no TVL history, so past fees are divided by today's "
        "TVL.",
        "- **After rebalancing costs** subtracts the estimated cost of keeping a 1,000 USD "
        "position inside a ±10 % range: two transactions plus a swap at the pool's base fee "
        "and 5 bps slippage on each range exit. It uses the lower of the 24 h and 14-day "
        "fee yield. Impermanent loss is NOT included.",
        "- **Range exits / day** counts how often the hourly close left a ±10 % band in the "
        "last 7 days.",
        "- **Hourly data** is the share of the last 168 hourly candles the API returned.",
        "- **Status** shows the scanner's gates: blacklisted, TVL below 50,000 USD, pool younger "
        "than 14 days, or an unverified token with freeze authority.",
        "",
        "Annual figures are simple 365-day arithmetic on recent days (SCENARIO, not a forecast). "
        "Not financial advice. Produced by "
        "[veltrex-meteora](https://github.com/infodhorvath-sudo/veltrex-meteora) "
        "(`tools/daily_snapshot.py`); every number can be reproduced from the JSON file of the "
        "day.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    top = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs")
    now = datetime.now(UTC).replace(microsecond=0)
    day = now.strftime("%Y-%m-%d")
    rows = snapshot(MeteoraClient(), top, now)
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    payload = {"schema": SCHEMA, "taken_at": now.isoformat(), "source": "dlmm.datapi.meteora.ag",
               "assumptions": DEFAULT_CONFIG.to_dict(), "pools": rows}  # fmt: skip
    (data / f"pools-{day}.json").write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    days = len(list(data.glob("pools-*.json")))
    (out / "pools.md").write_text(render(rows, day, days))
    print(f"{day}: {len(rows)} pools, {sum('error' in r for r in rows)} errors, {days} days")


if __name__ == "__main__":
    main()
