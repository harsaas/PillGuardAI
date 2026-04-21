from __future__ import annotations

"""Compatibility re-export.

Primary implementation lives in `scripts/reranker_hybrid.py`.
"""

from .reranker_hybrid import (  # noqa: F401
    PillRAGManager,
    build_reranker,
    build_retrievers,
    pillRAGmanager,
    retrieve_nodes,
)

__all__ = [
    "PillRAGManager",
    "build_reranker",
    "build_retrievers",
    "pillRAGmanager",
    "retrieve_nodes",
]
