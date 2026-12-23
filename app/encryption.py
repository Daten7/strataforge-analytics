"""Encryption of saved runs (AES-256-GCM).

One server key protects every encrypted run. It is kept apart from the data it protects:
  STRATAFORGE_ENCRYPTION_KEY       the key itself, 64 hexadecimal characters
  STRATAFORGE_ENCRYPTION_KEY_FILE  or a file holding it (default <project>/keys/projects.key,
                                   created on first use)

This protects stolen disks, backups and copied data folders as long as the key was not
taken with them. It cannot hide data from whoever runs the server: the app needs the key
to open files for their owner. Losing the key means losing every encrypted run.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_KEY_FILE = os.path.join(BASE_DIR, "keys", "projects.key")
_NONCE = 12


class KeyUnavailable(Exception):
    """No usable key: missing, malformed or unreadable."""


class DecryptionError(Exception):
    """The data was changed, or was encrypted for another place or with another key."""


def _parse(text: str) -> bytes:
    try:
        key = bytes.fromhex(text.strip())
    except ValueError:
        key = b""
    if len(key) != 32:
        raise KeyUnavailable("The encryption key must be 64 hexadecimal characters.")
    return key


def load_key(create: bool, path: Optional[str] = None) -> bytes:
    """The server's key. ``create`` makes one if the key file does not exist yet."""
    from_env = os.environ.get("STRATAFORGE_ENCRYPTION_KEY")
    if from_env and path is None:
        return _parse(from_env)
    path = path or os.environ.get("STRATAFORGE_ENCRYPTION_KEY_FILE") or DEFAULT_KEY_FILE
    try:
        if create and not os.path.exists(path):
            os.makedirs(os.path.dirname(os.path.abspath(path)), mode=0o700, exist_ok=True)
            # Written in full first, then linked: another process never sees half a key,
            # and an existing key is never replaced
            draft = f"{path}.{secrets.token_hex(8)}"
            fd = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(secrets.token_hex(32) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.link(draft, path)
            except FileExistsError:
                pass
            finally:
                os.remove(draft)
        with open(path, encoding="ascii") as fh:
            return _parse(fh.read())
    except (OSError, UnicodeDecodeError) as exc:
        raise KeyUnavailable(f"The encryption key could not be read: {exc}") from exc


class Cipher:
    def __init__(self, key: bytes) -> None:
        self._aead = AESGCM(key)
        self._key = key
        # Identifies the key without revealing it
        self.key_id = self.fingerprint(b"key id")

    def fingerprint(self, data: bytes) -> str:
        """A keyed hash: equal data gives equal values, but only the key holder can compute them."""
        return hmac.new(self._key, b"strataforge:" + data, hashlib.sha256).hexdigest()

    def encrypt(self, data: bytes, context: str) -> bytes:
        """``context`` names where the data belongs; it only decrypts in that place."""
        nonce = secrets.token_bytes(_NONCE)
        return nonce + self._aead.encrypt(nonce, data, context.encode("utf-8"))

    def decrypt(self, data: bytes, context: str) -> bytes:
        try:
            return self._aead.decrypt(data[:_NONCE], data[_NONCE:], context.encode("utf-8"))
        except (InvalidTag, ValueError) as exc:
            raise DecryptionError("Could not decrypt.") from exc
