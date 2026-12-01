"""Solana public-key validation. Public addresses only: never a key, seed or signature.

A Solana address is the base58 encoding of exactly 32 bytes. Validating before a value is placed
in a URL path also keeps untrusted text out of requests.
"""

from __future__ import annotations

_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_INDEX = {c: i for i, c in enumerate(_ALPHABET)}


class InvalidAddressError(ValueError):
    pass


def base58_decode(text: str) -> bytes:
    number = 0
    for char in text:
        try:
            number = number * 58 + _INDEX[char]
        except KeyError:
            raise InvalidAddressError(f"character {char!r} is not base58") from None
    body = number.to_bytes((number.bit_length() + 7) // 8, "big")
    leading_zeros = len(text) - len(text.lstrip("1"))
    return b"\x00" * leading_zeros + body


def validate_public_key(text: str) -> str:
    """Return ``text`` if it is a well-formed Solana public key, else raise ``InvalidAddressError``.

    Seed phrases (words with spaces) and 64-byte secret keys (87-88 base58 characters) are rejected
    by construction: only a 32-byte value passes.
    """
    if not isinstance(text, str) or not 32 <= len(text) <= 44:
        raise InvalidAddressError("a Solana public key is 32-44 base58 characters")
    if len(base58_decode(text)) != 32:
        raise InvalidAddressError("not a 32-byte public key")
    return text
