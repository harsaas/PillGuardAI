from __future__ import annotations

import json
import os
import warnings
from typing import Dict, List, Optional

from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever


class SimpleFusionRetriever:
    """Minimal hybrid retriever that fuses results from multiple retrievers.

    Avoids LLM dependencies that `QueryFusionRetriever` can introduce.
    """

    def __init__(
        self,
        *,
        retrievers: List[object],
        similarity_top_k: int,
        retriever_weights: Optional[List[float]] = None,
    ):
        self._retrievers = retrievers
        self._top_k = similarity_top_k
        self._weights = retriever_weights or [1.0] * len(retrievers)

    @staticmethod
    def _node_key(item: NodeWithScore) -> str:
        node = getattr(item, "node", None)
        return (
            getattr(node, "node_id", None)
            or getattr(node, "id_", None)
            or getattr(node, "id", None)
            or repr(node)
        )

    def retrieve(self, query_str: str) -> List[NodeWithScore]:
        merged: Dict[str, NodeWithScore] = {}
        scores: Dict[str, float] = {}

        for retriever, weight in zip(self._retrievers, self._weights):
            items = list(retriever.retrieve(query_str))  # type: ignore[attr-defined]
            for item in items:
                key = self._node_key(item)
                base_score = getattr(item, "score", None)
                weighted = (float(base_score) if base_score is not None else 0.0) * float(weight)

                if key not in merged:
                    merged[key] = item
                    scores[key] = weighted
                else:
                    scores[key] += weighted

        ranked = sorted(merged.items(), key=lambda kv: scores.get(kv[0], 0.0), reverse=True)
        return [item for _, item in ranked[: self._top_k]]


def _read_local_deeplake_embedding_dim(dataset_path: str) -> Optional[int]:
    try:
        meta_path = os.path.join(dataset_path, "embedding", "tensor_meta.json")
        if not os.path.exists(meta_path):
            return None
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        max_shape = meta.get("max_shape")
        if isinstance(max_shape, list) and max_shape and isinstance(max_shape[0], int):
            return int(max_shape[0])
    except Exception:
        return None
    return None


def _expected_openai_embedding_dim() -> Optional[int]:
    model = (os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small").strip()
    known = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }
    return known.get(model)


def build_retrievers(*, nodes=None, index=None, top_k: int = 5):
    """Build BM25 / vector / fusion retrievers.

    Primary retrieval wiring used by the app + evaluation.
    """

    if nodes is None and index is None:
        raise ValueError("Provide either `nodes` or `index` (or both).")

    # BM25 needs raw text nodes (can't be built from a vector-store-only index).
    # For hub datasets, do not auto-download all nodes.
    if nodes is None and index is not None:
        try:
            vector_store = getattr(index, "vector_store", None)
            dataset_path = getattr(vector_store, "dataset_path", None) if vector_store is not None else None
            is_hub = isinstance(dataset_path, str) and dataset_path.startswith("hub://")
            if (
                not is_hub
                and vector_store is not None
                and getattr(vector_store, "stores_text", False)
            ):
                nodes = vector_store.get_nodes()
        except Exception:
            nodes = None

    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k) if nodes else None

    vector = index.as_retriever(similarity_top_k=top_k) if index is not None else None

    # Guard against local embedding-dim mismatches (common when a local dataset
    # was ingested with a different embedding model than the current config).
    if index is not None and vector is not None:
        try:
            vector_store = getattr(index, "vector_store", None)
            dataset_path = getattr(vector_store, "dataset_path", None) if vector_store is not None else None
            if isinstance(dataset_path, str) and dataset_path and not dataset_path.startswith("hub://"):
                stored_dim = _read_local_deeplake_embedding_dim(dataset_path)
                expected_dim = _expected_openai_embedding_dim()
                if stored_dim is not None and expected_dim is not None and stored_dim != expected_dim:
                    warnings.warn(
                        f"Vector retrieval disabled due to embedding dim mismatch: dataset has {stored_dim}, "
                        f"but OPENAI_EMBEDDING_MODEL is expected to produce {expected_dim}.",
                        RuntimeWarning,
                    )
                    vector = None
        except Exception:
            pass

    fusion = None
    if bm25 is not None and vector is not None:
        # LLM-powered query fusion (generates sub-queries); requires Settings.llm
        try:
            fusion = QueryFusionRetriever(
                retrievers=[bm25, vector],
                similarity_top_k=top_k,
                num_queries=int(os.getenv("FUSION_NUM_QUERIES", "4")),
                use_async=False,
                mode="simple",
            )
        except Exception:
            # Fallback: deterministic fusion without LLM
            fusion = SimpleFusionRetriever(retrievers=[bm25, vector], similarity_top_k=top_k)

    out: Dict[str, object] = {}
    if bm25 is not None:
        out["bm25"] = bm25
    if vector is not None:
        out["vector"] = vector
    if fusion is not None:
        out["fusion"] = fusion
    return out


def build_reranker(*, top_n: int = 3, model: str = "BAAI/bge-reranker-base") -> SentenceTransformerRerank:
    return SentenceTransformerRerank(model=model, top_n=top_n)


def retrieve_nodes(
    retrievers: Dict[str, object],
    *,
    strategy: str,
    query: str,
    k: int,
    reranker: Optional[SentenceTransformerRerank] = None,
) -> List[NodeWithScore]:
    """Retrieve nodes for a strategy.

    Strategy can be `bm25`, `vector`, `fusion`, and any of those with `+rerank`.
    """

    base, _, suffix = (strategy or "").partition("+")
    base = base.strip().lower()
    wants_rerank = suffix.strip().lower() == "rerank"

    if base not in retrievers:
        raise ValueError(
            f"Unknown strategy: {strategy}. Choose from {', '.join(sorted(retrievers.keys()))} (+ optional +rerank)."
        )

    nodes = list(retrievers[base].retrieve(query))  # type: ignore[attr-defined]
    nodes = nodes[:k]

    if wants_rerank:
        if reranker is None:
            raise ValueError("Strategy requests +rerank but no reranker is configured")
        nodes = list(reranker.postprocess_nodes(nodes, query_str=query))
        nodes = nodes[:k]

    return nodes


class PillRAGManager:
    """Higher-level manager used by the Streamlit UI."""

    def __init__(
        self,
        *,
        nodes=None,
        index=None,
        top_k: int = 5,
        rerank_top_n: int = 3,
        rerank_model: str = "BAAI/bge-reranker-base",
    ):
        self.nodes = nodes
        self.index = index
        self.top_k = top_k
        self.rerank_top_n = rerank_top_n
        self.rerank_model = rerank_model

        self.retrievers = build_retrievers(nodes=self.nodes, index=self.index, top_k=self.top_k)
        self.reranker = build_reranker(top_n=self.rerank_top_n, model=self.rerank_model)

    def get_classic_bm25_pipeline(self):
        retriever = self.retrievers.get("bm25") or self.retrievers.get("vector")
        if retriever is None:
            raise ValueError("No retriever available (bm25/vector)")
        return RetrieverQueryEngine.from_args(retriever=retriever, node_postprocessors=[self.reranker])

    def get_advanced_hybrid_pipeline(self):
        retriever = (
            self.retrievers.get("fusion")
            or self.retrievers.get("vector")
            or self.retrievers.get("bm25")
        )
        if retriever is None:
            raise ValueError("No retriever available (fusion/vector/bm25)")
        return RetrieverQueryEngine.from_args(retriever=retriever, node_postprocessors=[self.reranker])


class pillRAGmanager:
    """Backwards-compatible manager used by older callers/CLI."""

    def __init__(
        self,
        nodes=None,
        index=None,
        top_n: int = 3,
        rerank_model: str = "BAAI/bge-reranker-base",
    ):
        self.nodes = nodes
        self.index = index
        self.top_n = top_n
        self.rerank_model = rerank_model

        self.retrievers = build_retrievers(nodes=self.nodes, index=self.index, top_k=self.top_n)
        self.rerank_postprocessor = build_reranker(top_n=self.top_n, model=self.rerank_model)

        default_retriever = (
            self.retrievers.get("fusion")
            or self.retrievers.get("vector")
            or self.retrievers.get("bm25")
        )
        if default_retriever is None:
            raise ValueError("No retriever available (fusion/vector/bm25)")

        self.query_engine = RetrieverQueryEngine.from_args(
            retriever=default_retriever,
            node_postprocessors=[self.rerank_postprocessor],
        )

    def query(self, query_str: str):
        return self.query_engine.query(query_str)


__all__ = [
    "PillRAGManager",
    "build_reranker",
    "build_retrievers",
    "pillRAGmanager",
    "retrieve_nodes",
]


