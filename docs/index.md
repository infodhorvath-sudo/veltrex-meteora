# veltrex-meteora

Read-only Python tools for researching [Meteora](https://docs.meteora.ag/) DLMM liquidity pools on
Solana: fetch public pool data, check its quality, rank pools on fee yield after costs, and replay
a liquidity range strategy on recorded history before any money is involved.

- Standard library only, Python 3.13+, Apache-2.0.
- Read-only: no keys, no wallet, no transactions. It cannot sign or send anything.
- All money-like arithmetic uses `decimal.Decimal`.
- Every number says what it is: `API_OBSERVED`, `ESTIMATED`, `SIMULATED` or `SCENARIO_NOT_FORECAST`.

Source: <https://github.com/infodhorvath-sudo/veltrex-meteora> ·
Package: <https://pypi.org/project/veltrex-meteora/>

**Daily page: [Meteora DLMM pools, advertised APY vs fee yield after costs](pools.md)**. It
covers the top 50 pools and is updated every day, with an open dataset in [`data/`](https://github.com/infodhorvath-sudo/veltrex-meteora/tree/main/docs/data).

## Install

```
pip install veltrex-meteora
```

## Four worked examples

The scripts are in [`examples/`](https://github.com/infodhorvath-sudo/veltrex-meteora/tree/main/examples).
They read the public Meteora DLMM Data API (`https://dlmm.datapi.meteora.ag`, no key needed).

To try them without a network, add `--offline`: the script replays the API responses recorded in
`examples/fixtures/` (2026-12-05, default arguments) and prints the same output as that live run.
`--record` refreshes a recording.

### 1. Scan pools

```
python examples/scan_pools.py 10
```

Takes the 10 busiest pools by 24 h volume. First it excludes pools that fail hard gates:
blacklisted, TVL below 50,000 USD, younger than 14 days, or an unverified token whose freeze
authority is still enabled. It flags, but does not exclude, verified tokens with a freeze authority
(such as USDC), unverified tokens, tokens with few holders and an abnormal volume/TVL ratio. The
other pools are ranked on the median daily fee/TVL of the last 14 days minus the estimated cost of
rebalancing a 1,000 USD position with a ±10 % range, adjusted for stability, flags and data
coverage. The provider's APR is never used for ranking: it extrapolates one short window.

### 2. Audit a pool's history

```
python examples/audit_pool.py <POOL_ADDRESS> 14
```

Before you trust a backtest, check the data under it. The audit measures:

- hourly coverage and gaps;
- timestamp alignment and duplicates;
- whether the hourly volumes add up to the provider's own daily volume;
- whether the pool earns enough fees to be worth studying.

Each gap is asked from the source again, so a collection failure on your side is told apart from an
hour the source itself does not have. Missing bars are never filled in.

The thresholds are in `DataQualityThresholds`. On SOL-USDC, for example, 2026-12-01 showed full
hourly coverage. On 3 of 13 days, though, the hourly volumes added up to 4-11 % more than the
provider's daily figure. The audit reports this as a failed check instead of hiding it.

### 3. Simulate a range strategy

```
python examples/simulate_range.py <POOL_ADDRESS> 14
```

Replays three rules on the same hourly bars:

- a static ±10 % range;
- re-centre at ±5 % on every exit;
- a range twice the recent volatility.

Each result is compared with simply holding the starting tokens. The output shows net return,
fees, costs, rebalances and time in range.

### 4. Check the API against the chain

```
python examples/check_onchain.py 20
```

Reads each of the 20 largest pools directly from Solana through a public RPC
(`https://api.mainnet-beta.solana.com` by default; pass another URL as the second argument): the
pool account, every bin array and the two reserve token accounts. Only read methods are sent, and
no key is used. Three checks per pool:

- the reserves on chain against the API's token amounts, within 0.5 % of the pool's TVL;
- the active bin on chain against the API price, within 0.5 % in price (at least one bin);
- the liquidity in the bins never exceeds the reserves.

The bins hold a little less than the reserves; the difference is fees not yet claimed. On
2026-12-06 all 20 pools passed: [report](onchain_check_2026-12-06.md). With `--offline` the script
replays a recording of the 5 largest pools (the bin arrays of 20 pools are about 12 MB).

## Modules

| Module | What it does |
|---|---|
| `client` | `MeteoraClient`: pools, OHLCV, volume history, protocol metrics; rate-limited, redirects refused, addresses validated |
| `store`, `ingest` | append-only local JSONL/JSON store of observations; `record_pools`, `scan_live` |
| `bins` | DLMM bin id ↔ price, bin ranges, range width (formulas from the Meteora docs) |
| `onchain` | `read_pool`, `compare_with_api`: pool, bin arrays and reserves from a public Solana RPC, read methods only |
| `scanner` | `scan_pool`, `scan_all`, `ScanConfig`: gates, flags, observed vs estimated vs scenario yield |
| `data_quality` | `evaluate`, `audit_candles`, `reconcile_volume`, `DataQualityThresholds` |
| `lp_market` | turns recorded candles and volume into simulator bars and a pool spec |
| `lp_sim` | deterministic paper DLMM LP engine: `simulate`, `Assumptions`, `ExecutionRealism`, `RentModel` |
| `lp_strategies` | `StaticRange`, `DynamicRebalance`, `VolatilityRange`, `FeeAwareRebalance`, `Guarded` |
| `rent_accounting` | builds a rent model only from recorded on-chain verification, never from assumption |
| `lp_paper` | forward paper accounts from append-only files; a replay that diverges from the journal is a hard error |
| `research` | fixed-in-advance strategy study: pool selection, identical-bars comparison, Markdown tables |

## Using it as a library

```python
from datetime import UTC, datetime, timedelta
from veltrex_meteora.client import MeteoraClient
from veltrex_meteora.lp_market import build_bars, build_pool_spec
from veltrex_meteora.lp_sim import simulate
from veltrex_meteora.lp_strategies import StaticRange
from decimal import Decimal

client = MeteoraClient()
pool = client.get_pool("5rCf1DM8LjKTw4YqhnoLcngyZYeNnQqztScTogYHAS6")  # SOL-USDC
end = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
candles = client.get_ohlcv_range(pool.address, "1h", end - timedelta(days=14), end)
buckets = client.get_volume_range(pool.address, "24h", end - timedelta(days=15), end)
result = simulate(build_pool_spec(pool), build_bars(candles, buckets), StaticRange("static", Decimal(10)))
print(result.net_return_pct, result.hold_return_pct, result.fees_earned, result.rebalances)
```

## What the simulator assumes

All assumptions are named fields, echoed in every result, and can be changed:

- **Position shape.** Equal liquidity in each bin of the range (the "Spot" shape).
- **Bin prices.** Computed with Meteora's documented formula.
- **Fee income.** The pool's daily fee rate times your share of the liquidity in the active bin. This
  is an estimate, because the tool does not read real per-bin liquidity. Reading it from the chain
  is the next planned feature.
- **Costs.** Transaction cost, swap slippage when rebalancing, and optional rent for positions and
  bin arrays.

Results describe what a rule would have done on that history under those assumptions. They are
not a forecast and not financial advice.

## Development

```
git clone https://github.com/infodhorvath-sudo/veltrex-meteora && cd veltrex-meteora
uv run --group dev pytest        # offline, recorded fixtures
uv run --group dev ruff check .
```

Issues and pull requests are welcome.
