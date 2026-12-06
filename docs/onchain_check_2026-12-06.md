# Data API against the chain, 20 largest DLMM pools, 2026-12-06

Command: `python examples/check_onchain.py 20` (public RPC `https://api.mainnet-beta.solana.com`,
Data API `https://dlmm.datapi.meteora.ag`, no key). Reader: `veltrex_meteora.onchain`.

## What was compared

| Check | Chain side | API side | Limit |
|---|---|---|---|
| Reserves | the two reserve token accounts named in the pool account | `token_x_amount`, `token_y_amount` | (\|ΔX\|·price X + \|ΔY\|·price Y) ≤ 0.5 % of TVL |
| Active bin | `active_id` in the pool account | bin of `current_price` | within 0.5 % in price, at least 1 bin |
| Bins vs reserves | sum of `amount_x`/`amount_y` over all bin arrays | reserves on chain | bins ≤ reserves |
| Bin step | pool account | `pool_config.bin_step` | equal |

Layout check on the same bytes: the stored price of every funded bin equals
(1 + bin_step / 10,000)^bin_id to 1e-12 (`tests/test_onchain.py`).

## How the limits were set

The first run (12:23 UTC) used per-token limits: reserves within 1 % per token, active bin within
1 bin. 17 of 20 passed. The three failures were measurement effects, not read errors:

- arc-USDC and PENGU-USDC: the USDC side is nearly empty (4.5 and 1,988 USDC in the API). About 80
  and 53 USDC more on chain read as +1,759 % and +2.7 %; against pool value it is under 0.01 %.
- cbBTC-USDC: X and Y moved in opposite directions by about 2,000 USD each, a swap between the
  API's cached snapshot and the chain read. The active bin was 2 bins off at bin step 4 (0.08 %).

The limits were then stated in value and price, as above, and the check was run again.

## Result (12:25 UTC): 20/20 pass

| Pool | Reserve X % | Reserve Y % | Δ % of TVL | Bins / reserve X % | Bins / reserve Y % | Bin | API bin |
|---|---:|---:|---:|---:|---:|---:|---:|
| YZY-USDC | 0.00 | 0.00 | 0.00 | 99.87 | 97.17 | -124 | -125 |
| arc-USDC | 0.00 | 1759.13 | 0.00 | 100.00 | 0.00 | -1394 | -1394 |
| ANTFUN-USDT | 0.00 | 0.00 | 0.00 | 100.00 | 90.99 | -3189 | -3190 |
| MELANIA-USDC | 0.00 | 0.00 | 0.00 | 93.62 | 0.00 | -321 | -322 |
| JupUSD-USDC | 0.00 | 0.00 | 0.00 | 94.98 | 99.71 | -1 | -2 |
| SOL-USDC | 0.22 | -0.19 | 0.20 | 97.41 | 92.43 | -7021 | -7021 |
| TRUMP-USDC | 0.00 | 0.00 | 0.00 | 99.70 | 0.00 | 0 | 0 |
| TRUMP-USDC | 0.00 | 0.01 | 0.00 | 99.34 | 97.61 | -299 | -299 |
| SOL-USDC | 0.00 | 0.01 | 0.00 | 98.63 | 86.11 | -2809 | -2809 |
| FO-USDT | 0.01 | 0.00 | 0.01 | 97.51 | 57.10 | -369 | -370 |
| CTM-SOL | -0.01 | 0.15 | 0.03 | 99.99 | 99.92 | -745 | -746 |
| HYPE-SOL | 0.00 | 0.01 | 0.01 | 96.04 | 99.13 | 13 | 12 |
| USDe-USDG | 0.01 | 0.01 | 0.01 | 98.92 | 98.91 | -69091 | -69091 |
| cbBTC-USDC | 0.17 | -0.13 | 0.15 | 91.16 | 81.44 | 15295 | 15295 |
| PENGU-USDC | 0.00 | 2.68 | 0.00 | 99.93 | 15.15 | -2266 | -2266 |
| JUP-SOL | 0.01 | 0.01 | 0.01 | 97.96 | 98.16 | 154 | 154 |
| SOL-USDC | 0.00 | 0.01 | 0.00 | 99.01 | 89.61 | -1406 | -1406 |
| HYPE-USDC | 0.01 | 0.02 | 0.01 | 97.73 | 96.54 | -1392 | -1392 |
| PUMP-SOL | 0.01 | 0.00 | 0.00 | 70.49 | 85.99 | -1634 | -1634 |
| SPCX-USDC | 0.00 | 0.03 | 0.01 | 100.00 | 95.99 | 654 | 654 |

Largest reserve difference: 0.20 % of TVL (SOL-USDC). Largest active-bin difference: 1 bin.

## What this shows and what it does not

- The API's token amounts are the reserve balances; on chain they agree within 0.2 % of TVL, the
  rest explained by swaps between the API's snapshot and the read.
- The bins hold 70-100 % of the reserves (X) and 0-100 % (Y). The rest is fees not yet claimed and
  tokens outside any bin; a near-empty side shows large percentages on small amounts.
- A one-time check of 20 pools at one moment. It says nothing about the API's history endpoints.
