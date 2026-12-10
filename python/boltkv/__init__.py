"""boltkv: Predictive SSD-backed KV cache for LLMs."""

from __future__ import annotations

try:
    from ._boltkv import BoltKVEngine, PrefetchStats, StorageBackend, StorageConfig
    from .connector import BoltKVConnector
except ImportError:  # Native extension not built yet
    BoltKVEngine = None  # type: ignore[assignment]
    PrefetchStats = None  # type: ignore[assignment]
    StorageBackend = None  # type: ignore[assignment]
    StorageConfig = None  # type: ignore[assignment]
    BoltKVConnector = None  # type: ignore[assignment]

__version__ = "0.1.0"
__all__ = [
    "BoltKVConnector",
    "BoltKVEngine",
    "PrefetchStats",
    "StorageBackend",
    "StorageConfig",
    "__version__",
]
