from __future__ import annotations

"""Convenience re-export.

Allows:
  from reranker import PillRAGManager

Primary implementation lives in `scripts/reranker_hybrid.py`.
"""

from scripts.reranker_hybrid import (  # noqa: F401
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
