"""Check the Data API against the chain for the largest Meteora DLMM pools.

    python examples/check_onchain.py [N] [RPC_URL] [--offline]

Lists the N largest pools by TVL (default 20; 5 with ``--offline``) from the Data API, then reads
each pool's LbPair, bin arrays and reserve accounts through a public Solana RPC (default
mainnet-beta) and compares: reserves against the API's token amounts, the active bin against the
API price, and bin liquidity against the reserves (bins hold less: the rest is fees not yet
claimed). Read-only, no key.

Add ``--offline`` to replay the bundled recordings (5 pools, no network); ``--record 5`` refreshes
them. The bin arrays of 20 pools are ~12 MB, too much to bundle.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

from veltrex_meteora.onchain import (
    ACTIVE_PRICE_TOLERANCE_BPS,
    DEFAULT_RPC_URL,
    RESERVE_TOLERANCE_PCT_OF_TVL,
    OnchainError,
    UrllibRpcTransport,
    compare_with_api,
    load_rpc_cassette,
    read_pool,
    save_rpc_cassette,
)
from veltrex_meteora.replay import example_client

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CASSETTE = FIXTURES / "check_onchain.json"
RPC_CASSETTE = FIXTURES / "check_onchain_rpc.json.gz"


def main() -> None:
    live_now = datetime.now(UTC).replace(microsecond=0)
    client, now, args, recorder = example_client(sys.argv[1:], CASSETTE, live_now)
    offline = "--offline" in sys.argv
    count = int(args[0]) if args else (5 if offline else 20)
    rpc_url = args[1] if len(args) > 1 else DEFAULT_RPC_URL
    rpc = load_rpc_cassette(RPC_CASSETTE) if offline else UrllibRpcTransport(rpc_url)

    pools = client.list_pools(page_size=count, sort_by="tvl:desc").pools
    print(f"{len(pools)} largest DLMM pools by TVL, {now:%Y-%m-%d %H:%M} UTC, RPC {rpc_url}")
    print(
        f"limits: reserves differ from the API by at most {RESERVE_TOLERANCE_PCT_OF_TVL} % of TVL; "
        f"active bin within {ACTIVE_PRICE_TOLERANCE_BPS / 100} % (min. 1 bin) of the API price\n"
    )
    print(f"{'pool':<16} {'res X %':>8} {'res Y %':>8} {'% of TVL':>8} {'bins/res X':>10} "
          f"{'bins/res Y':>10} {'bin':>7} {'api bin':>7}  result")  # fmt: skip
    passed = 0
    for pool in pools:
        name = (pool.name or pool.address[:8])[:16]
        try:
            check = compare_with_api(read_pool(rpc, pool.address), pool)
        except OnchainError as exc:
            print(f"{name:<16} not read: {exc}")
            continue
        passed += check.passed
        failed = [k for k, ok in check.checks.items() if not ok]

        def fmt(v: object) -> str:
            return "-" if v is None else f"{v:.2f}"

        print(
            f"{name:<16} {fmt(check.reserve_x_diff_pct):>8} {fmt(check.reserve_y_diff_pct):>8} "
            f"{fmt(check.reserve_diff_pct_of_tvl):>8} "
            f"{fmt(check.bins_x_of_reserve_pct):>10} {fmt(check.bins_y_of_reserve_pct):>10} "
            f"{check.active_id:>7} {check.api_bin_id if check.api_bin_id is not None else '-':>7}  "
            f"{'PASS' if check.passed else 'FAIL: ' + ', '.join(failed)}"
        )
    print(f"\n{passed}/{len(pools)} pools match the chain within the limits.")
    if recorder:
        recorder.save(CASSETTE, now)
        assert isinstance(rpc, UrllibRpcTransport)
        save_rpc_cassette(rpc, RPC_CASSETTE)


if __name__ == "__main__":
    main()
