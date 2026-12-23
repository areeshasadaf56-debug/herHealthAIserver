"""
field_crypto.py

Encrypts the health data columns in health_profiles.db (AES-256-GCM), so
a copied or leaked database or backup can't be read without the key.

The key is HEALTH_DATA_KEY, set in the WSGI file next to GROQ_API_KEY and
kept OUT of the database and its backups. Make one with:

    python field_crypto.py

Losing the key means losing the data: there is no way around it. Keep a
copy somewhere safe that isn't this server. See docs/ENCRYPTION.md.

How it behaves:
  * No key set: values are stored as plain text, as before, and a warning
    is logged. The server keeps working until the key is set up.
  * Key set: new values are encrypted, and the plain ones already there
    are encrypted when the server starts (health_profile_api.init_db).
    Plain values can always be read, so an old backup still restores.
  * Wrong or missing key while encrypted data exists: CryptoError, and
    the routes answer 503. Nothing is overwritten.
  * Changing the key: HEALTH_DATA_KEY="new,old". The first key encrypts;
    every key can decrypt.

Each value is tied to the account and column it belongs to, so a value
copied into another person's row doesn't decrypt.
"""

import base64
import binascii
import os

PREFIX = "enc:v1:"  # stored values are JSON objects, so never start like this
_NONCE_BYTES = 12


class CryptoError(Exception):
    """The value can't be encrypted or decrypted with the current setup."""


def is_encrypted(stored: str) -> bool:
    return stored.startswith(PREFIX)


def enabled() -> bool:
    return bool(os.environ.get("HEALTH_DATA_KEY", "").strip())


def _ciphers() -> list:
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as e:
        raise CryptoError("run: pip install cryptography") from e
    ciphers = []
    for text in os.environ["HEALTH_DATA_KEY"].split(","):
        try:
            key = base64.b64decode(text.strip(), altchars=b"-_", validate=True)
        except (binascii.Error, ValueError):
            key = b""
        if len(key) != 32:
            raise CryptoError("HEALTH_DATA_KEY is not a valid key; make one with: python field_crypto.py")
        ciphers.append(AESGCM(key))
    return ciphers


def _context(column: str, user_id: str) -> bytes:
    return f"{column}:{user_id}".encode("utf-8")


def encrypt(text: str, column: str, user_id: str) -> str:
    """The value to store for `text`: encrypted, or unchanged if no key
    is set."""
    if not enabled():
        return text
    nonce = os.urandom(_NONCE_BYTES)
    sealed = _ciphers()[0].encrypt(nonce, text.encode("utf-8"), _context(column, user_id))
    return PREFIX + base64.b64encode(nonce + sealed).decode("ascii")


def decrypt(stored: str, column: str, user_id: str) -> str:
    """The original text of a stored value, encrypted or plain."""
    if not is_encrypted(stored):
        return stored
    if not enabled():
        raise CryptoError("the data is encrypted but HEALTH_DATA_KEY is not set")
    ciphers = _ciphers()
    from cryptography.exceptions import InvalidTag

    try:
        raw = base64.b64decode(stored[len(PREFIX):], validate=True)
    except binascii.Error as e:
        raise CryptoError("a stored value is damaged") from e
    for cipher in ciphers:
        try:
            plain = cipher.decrypt(raw[:_NONCE_BYTES], raw[_NONCE_BYTES:], _context(column, user_id))
        except (InvalidTag, ValueError):
            continue
        return plain.decode("utf-8")
    raise CryptoError("HEALTH_DATA_KEY is not the key this data was encrypted with")


if __name__ == "__main__":
    print(base64.urlsafe_b64encode(os.urandom(32)).decode("ascii"))
