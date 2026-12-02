# Daily snapshots of Meteora DLMM pools

One file per UTC day, `pools-YYYY-MM-DD.json`, written by `tools/daily_snapshot.py` (GitHub Actions,
06:17 UTC). Source: the public Meteora DLMM Data API. Licence: same as the repository (Apache-2.0).

Schema 1:

- `schema`, `taken_at`, `source`, `assumptions` (the `ScanConfig` used, as strings)
- `pools[]`, the top 50 non-blacklisted pools by TVL with TVL > 50,000 USD:
  - `address`, `pair`
  - `scan`: output of `scanner.scan_pool` with three blocks:
    - `observed` (API values, including the provider APR/APY, which are never used for ranking)
    - `estimates` (fee yield, costs, range exits; ESTIMATED)
    - `scenarios` (SCENARIO_NOT_FORECAST)
  - `data_quality`: 7-day hourly coverage, longest gap, worst day volume mismatch, and the
    `data_quality.evaluate` checks
  - `error` instead of the two blocks above when the pool's history could not be fetched

Decimals are strings. Missing values are `null`: they are never filled in.
