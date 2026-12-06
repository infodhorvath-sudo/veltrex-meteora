# veltrex-meteora

[![tests](https://github.com/infodhorvath-sudo/veltrex-meteora/actions/workflows/tests.yml/badge.svg)](https://github.com/infodhorvath-sudo/veltrex-meteora/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/veltrex-meteora)](https://pypi.org/project/veltrex-meteora/)

Read-only tooling for research on [Meteora](https://docs.meteora.ag/) DLMM (Solana) liquidity pools.
Pure Python standard library, no third-party runtime dependencies, Python 3.13+.

Daily page: [Meteora DLMM pools, advertised APY vs fee yield after costs](https://infodhorvath-sudo.github.io/veltrex-meteora/pools.html)
(top 50 pools, open dataset in `docs/data/`).

## Install

```
pip install veltrex-meteora
```

## What it does

- Fetches public pool, OHLCV and volume data from the official Meteora DLMM Data API
  (`https://dlmm.datapi.meteora.ag`, no key) and stores observations locally (append-only JSONL/JSON).
- DLMM bin math: bin id and price conversion, bin ranges.
- On-chain reader: a pool's bins, reserves and active bin read straight from Solana through a
  public RPC (read methods only, no key), and a check of the Data API against the chain.
- Pool scanner: gates and observed-vs-estimated-vs-scenario yield figures (no APR ranking).
- Data-quality audit of recorded history (coverage, gaps, reconciliation).
- Deterministic paper liquidity-provision simulator with rebalancing rules, fee model, optional
  execution-cost and rent-aware accounting, and forward paper accounts with replay-checked journals.
- All money-like arithmetic uses `decimal.Decimal`.

Everything simulated is labelled as simulated and estimated. Results are descriptive, not forecasts
and not financial advice.

## What it does not do

- It does not trade, sign, build or send transactions.
- It does not accept, store or read private keys, seed phrases or wallet connections. Address
  validation rejects seed phrases and secret-key-sized strings.
- It does not read any environment variables or secret files.
- The only network access is HTTPS GET requests to the public Meteora Data API in `client.py`.

## Layout

`src/veltrex_meteora/`: `addresses`, `bins`, `models`, `client`, `onchain`, `store`, `ingest`, `scanner`,
`data_quality`, `lp_market`, `lp_sim`, `lp_strategies`, `research`, `lp_paper`, `rent_accounting`.

## Examples

Four scripts in `examples/` read public data. Full guide: https://infodhorvath-sudo.github.io/veltrex-meteora/

No network? Add `--offline`: each script replays a recorded API response bundled in
`examples/fixtures/` (recorded 2026-12-05; `check_onchain` 2026-12-06, 5 pools). CI runs all four this way.

```
python examples/scan_pools.py 10            # rank the 10 busiest pools on fee yield after costs
python examples/audit_pool.py <POOL> 14     # check a pool's hourly history before trusting it
python examples/simulate_range.py <POOL> 14 # replay three range strategies vs holding
python examples/check_onchain.py 20         # check the API against the chain for the 20 largest pools
```

All figures are labelled observed, estimated, simulated or scenario.

## Tests

Tests are offline and use small recorded fixtures in `tests/fixtures/meteora`.

```
uv run --group dev pytest
uv run --group dev ruff check .
```

## Data terms

Check the Meteora API and docs terms before redistributing data obtained through the client.

## Licence

Apache-2.0, see `LICENSE`.
