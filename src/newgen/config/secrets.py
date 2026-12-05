"""API keys in Windows Credential Manager (via `keyring`), never in a plain file.

Keys are stored under the service name "NewGen". Environment variables (and a developer's
.env file) still take priority, so a source checkout keeps working as before.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

SERVICE = "NewGen"

# Names used in the credential store
CLOUD_API_KEY = "cloud_api_key"
JEV_API_KEY = "typesafe_api_key"
JEV_API_KEY_FALLBACK = "typesafe_api_key_fallback"


def _keyring() -> object | None:
    if os.environ.get("NEWGEN_NO_KEYRING"):  # tests: never read the real credential store
        return None
    try:
        import keyring

        return keyring
    except Exception as e:  # not installed, or no usable backend
        logger.debug("keyring unavailable: %s", e)
        return None


def get_secret(name: str) -> str:
    kr = _keyring()
    if kr is None:
        return ""
    try:
        return str(kr.get_password(SERVICE, name) or "")  # type: ignore[attr-defined]
    except Exception as e:
        logger.warning("Could not read %s from the credential store: %s", name, e)
        return ""


def set_secret(name: str, value: str) -> bool:
    """Store (or, with an empty value, remove) a secret. Returns False if it couldn't be saved."""
    kr = _keyring()
    if kr is None:
        return False
    try:
        if value:
            kr.set_password(SERVICE, name, value)  # type: ignore[attr-defined]
        else:
            delete_secret(name)
        return True
    except Exception as e:
        logger.error("Could not save %s to the credential store: %s", name, e)
        return False


def delete_secret(name: str) -> None:
    kr = _keyring()
    if kr is None:
        return
    try:
        kr.delete_password(SERVICE, name)  # type: ignore[attr-defined]
    except Exception:
        pass  # nothing stored
