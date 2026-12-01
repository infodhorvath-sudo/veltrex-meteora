"""Build a ``RentModel`` from on-chain evidence.

Nothing is assumed about rent recovery: a flag is True only when the verification record shows it
(a simulated create-and-close of a position that returned the rent; a bin-array close that was
accepted for the funder). A missing or failed record means False, "not verified: treated as
nonrecoverable". Every model carries the time and source of the RPC observation it was built from.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from veltrex_meteora.lp_sim import RentModel

#: A simulated create-and-close may lose at most the transaction fee (2 signatures at 5 000 lamports
#: plus a generous priority allowance); anything beyond that means the rent was NOT returned.
MAX_FEE_LAMPORTS = 50_000
BINS_PER_ARRAY = 70


def _lamports_per_byte(verification: Mapping[str, Any]) -> int:
    sysvar = verification["rent_sysvar"]
    value = Decimal(str(sysvar["lamports_per_byte_year"])) * Decimal(
        str(sysvar["exemption_threshold"])
    )
    if value != value.to_integral_value():
        raise ValueError(f"non-integral lamports per byte: {value}")
    return int(value)


def position_rent_verdict(verification: Mapping[str, Any]) -> tuple[bool, str]:
    """(recoverable, evidence) for position rent, from the simulation and, if present, history."""
    runs = verification.get("C_simulation", {}).get("runs", {})
    sim = runs.get("create_then_close_position_same_tx")
    created = runs.get("position_70_bins")
    evidence: list[str] = []
    ok = False
    if sim and created and sim.get("err") is None and created.get("err") is None:
        position, payer = sim["accounts"]
        charged = created["accounts"][0]["post_lamports"]
        lost = payer["pre_lamports"] - payer["post_lamports"]
        ok = position["post_lamports"] == 0 and 0 <= lost <= MAX_FEE_LAMPORTS and charged > lost
        evidence.append(
            f"simulated create+close of a {created['bins']}-bin position in one unsigned "
            f"transaction: "
            f"rent charged {charged} lamports, payer net loss {lost} lamports (fees only), "
            f"position account closed: {position['post_lamports'] == 0}"
        )
    history = [
        e
        for e in verification.get("B_history", {}).get("evidence", [])
        if e["kind"].startswith("close_position") and e.get("position")
    ]
    returned = [
        e for e in history
        if e["position"]["post"] == 0 and e["position"]["pre"] > 0
        and e["rent_receiver_balance"] and e["rent_receiver_balance"]["delta"] > 0
    ]  # fmt: skip
    if history:
        evidence.append(
            f"{len(returned)} of {len(history)} real close transactions credited a receiver"
        )
    return ok, "; ".join(evidence) or "no verification record: treated as nonrecoverable"


def bin_array_rent_verdict(verification: Mapping[str, Any]) -> tuple[bool, str]:
    runs = verification.get("C_simulation", {}).get("runs", {})
    sim = runs.get("initialize_then_close_bin_array_same_signer")
    if not sim:
        return False, "no verification record: treated as nonrecoverable"
    err = sim.get("err")
    if err is None and sim["accounts"][0]["post_lamports"] in (0, None):
        return True, "simulated initialise+close of a bin array by the funder was accepted"
    code = err["InstructionError"][1].get("Custom") if isinstance(err, dict) else None
    if code == 6015:
        return False, (
            "close_bin_array rejected with InvalidAdmin (6015) for a non-admin signer "
            "(lb_access_control.rs): not recoverable by an ordinary LP"
        )
    return False, f"simulation inconclusive ({err}): treated as nonrecoverable"


def model_from_verification(
    verification: Mapping[str, Any],
    *,
    sol_usd: Decimal,
    existing_array_indexes: Sequence[int] | None,
    name: str = "rent-aware",
) -> RentModel:
    """Rent model whose rate, sizes and recoverability all come from the verification record."""
    recoverable, position_evidence = position_rent_verdict(verification)
    array_recoverable, array_evidence = bin_array_rent_verdict(verification)
    source = (
        f"{verification['source']} slot {verification['slot']} (Rent sysvar, unsigned simulations, "
        f"SDK {verification['sdk_version']}, IDL {verification['idl']['name']} "
        f"{verification['idl']['version']})"
    )
    return RentModel(
        name=name,
        sol_usd=sol_usd,
        lamports_per_byte=_lamports_per_byte(verification),
        observed_at=str(verification["observed_at"]),
        source=source,
        position_rent_recoverable=recoverable,
        position_rent_evidence=position_evidence,
        bin_array_rent_recoverable=array_recoverable,
        bin_array_rent_evidence=array_evidence,
        existing_array_indexes=None
        if existing_array_indexes is None
        else frozenset(existing_array_indexes),
    )


def existing_arrays_from_snapshot(pool: Mapping[str, Any], visited_span: Sequence[int]) -> set[int]:
    """Array indexes known to exist: every array of the inspected ranges that was not missing, plus
    the arrays covering the bins the price visited (a swap only crosses bins whose array exists)."""
    known: set[int] = set()
    missing: set[int] = set()
    for r in pool["ranges"]:
        known.update(range(r["lower"] // BINS_PER_ARRAY, r["upper"] // BINS_PER_ARRAY + 1))
        missing.update(int(i) for i in r["missing_indexes"])
    known.update(range(visited_span[0] // BINS_PER_ARRAY, visited_span[1] // BINS_PER_ARRAY + 1))
    return known - missing
