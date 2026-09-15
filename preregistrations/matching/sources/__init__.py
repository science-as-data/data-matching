"""Source adapter registry.

Each adapter exposes (informally, no base class):
- NAME: str
- SUPPORTS_FULLTEXT_ID_SEARCH: bool   # short ID searched as title/abstract text
- DEFAULT_RATE: float
- async search_by_identifier(session, scheme, value, *, rate_limiter, retry_budget=3)
- async search_by_title_author(session, title, authors, from_year, *, rate_limiter, retry_budget=3)

Optional, opted into via attribute presence:
- SUPPORTS_BODY_FULLTEXT_ID_SEARCH: bool   # ID found in indexed body text
- async search_by_identifier_fulltext(session, scheme, value, *, rate_limiter, retry_budget=3)

`get(name)` returns the module. New sources just drop a file here and add it
to `_MODULES`.
"""

from __future__ import annotations

import importlib
from types import ModuleType

ALL_SOURCES = ("openalex", "core", "scholar", "scopus", "google", "duckduckgo")
DEFAULT_SOURCES = ("openalex", "core", "scholar")

_MODULES: dict[str, ModuleType] = {}


def get(name: str) -> ModuleType:
    if name not in ALL_SOURCES:
        raise ValueError(f"Unknown source {name!r} (expected one of {ALL_SOURCES})")
    mod = _MODULES.get(name)
    if mod is None:
        mod = importlib.import_module(f"sources.{name}")
        _MODULES[name] = mod
    return mod
