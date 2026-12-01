"""Langfuse tracing; a silent no-op until LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set."""

import logging
import os

from langfuse import get_client, observe

from docint.config import Settings

__all__ = ["configure", "flush", "observe", "update_generation", "update_span"]

_enabled = False


def configure(settings: Settings) -> bool:
    """Export Langfuse settings to the environment the SDK reads; must run before first use."""
    global _enabled
    _enabled = bool(settings.langfuse_public_key and settings.langfuse_secret_key)
    if _enabled:
        os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
        os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
        os.environ["LANGFUSE_HOST"] = settings.langfuse_host
        os.environ.pop("LANGFUSE_TRACING_ENABLED", None)
        logging.getLogger("langfuse").setLevel(logging.NOTSET)
    else:
        os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
        # without keys the SDK warns on every decorated call
        logging.getLogger("langfuse").setLevel(logging.CRITICAL)
    return _enabled


def update_span(**fields) -> None:
    if _enabled:
        get_client().update_current_span(**fields)


def update_generation(**fields) -> None:
    if _enabled:
        get_client().update_current_generation(**fields)


def flush() -> None:
    if _enabled:
        get_client().flush()