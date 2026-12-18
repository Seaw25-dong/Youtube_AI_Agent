"""Fernet symmetric encryption utilities for securing stored OAuth 2.0 tokens."""

from __future__ import annotations

import json
from typing import Any, Optional, Union

from cryptography.fernet import Fernet, InvalidToken

from src.config import get_settings


class SecurityConfigError(ValueError):
    """Raised when FERNET_MASTER_KEY is missing or invalid."""


class TokenDecryptionError(ValueError):
    """Raised when an encrypted OAuth token cannot be decrypted or parsed."""


def generate_master_key() -> str:
    """Generate a new 32-byte URL-safe base64-encoded Fernet key."""
    return Fernet.generate_key().decode("utf-8")


class TokenCipher:
    """Encrypts and decrypts OAuth 2.0 JSON credentials using Fernet."""

    def __init__(self, master_key: Optional[str] = None) -> None:
        raw_key = (
            master_key
            if master_key is not None
            else get_settings().fernet_master_key
        ).strip()
        if not raw_key:
            raise SecurityConfigError(
                "FERNET_MASTER_KEY is not configured. Generate one with:\n"
                '  python -c "from cryptography.fernet import Fernet; '
                'print(Fernet.generate_key().decode())"'
            )
        try:
            self._fernet = Fernet(raw_key.encode("utf-8"))
        except (ValueError, TypeError) as exc:
            raise SecurityConfigError(
                "FERNET_MASTER_KEY is invalid (must be 32 url-safe base64-encoded bytes)."
            ) from exc

    def encrypt_text(self, plaintext: str) -> str:
        """Encrypt a UTF-8 plaintext string and return a UTF-8 Fernet token."""
        if not plaintext:
            raise ValueError("Cannot encrypt empty plaintext.")
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")

    def decrypt_text(self, encrypted_token: str) -> str:
        """Decrypt a UTF-8 Fernet token string back to UTF-8 plaintext."""
        if not encrypted_token:
            raise TokenDecryptionError("Cannot decrypt an empty token string.")
        try:
            return self._fernet.decrypt(encrypted_token.encode("utf-8")).decode("utf-8")
        except InvalidToken as exc:
            raise TokenDecryptionError(
                "Failed to decrypt OAuth token: invalid signature or wrong FERNET_MASTER_KEY."
            ) from exc

    def encrypt_json(self, payload: Union[dict[str, Any], str]) -> str:
        """Encrypt a JSON string or dictionary into a Fernet token."""
        if isinstance(payload, str):
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError("Provided token string is not valid JSON.") from exc
            serialized = json.dumps(parsed, separators=(",", ":"))
        else:
            serialized = json.dumps(payload, separators=(",", ":"))
        return self.encrypt_text(serialized)

    def decrypt_json(self, encrypted_token: str) -> dict[str, Any]:
        """Decrypt a Fernet token and return the parsed OAuth JSON dictionary."""
        decrypted = self.decrypt_text(encrypted_token)
        try:
            data = json.loads(decrypted)
        except json.JSONDecodeError as exc:
            raise TokenDecryptionError(
                "Decrypted OAuth token payload is not valid JSON."
            ) from exc
        if not isinstance(data, dict):
            raise TokenDecryptionError(
                "Decrypted OAuth token payload must be a JSON object."
            )
        return data


def encrypt_oauth_token(
    token_data: Union[dict[str, Any], str],
    master_key: Optional[str] = None,
) -> str:
    """Encrypt an OAuth token JSON string or dict using FERNET_MASTER_KEY."""
    return TokenCipher(master_key=master_key).encrypt_json(token_data)


def decrypt_oauth_token(
    encrypted_token: str,
    master_key: Optional[str] = None,
) -> dict[str, Any]:
    """Decrypt an encrypted OAuth token string into a dictionary."""
    return TokenCipher(master_key=master_key).decrypt_json(encrypted_token)
