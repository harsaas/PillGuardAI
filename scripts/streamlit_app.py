from __future__ import annotations

import os
import time
from typing import List, TypedDict

import streamlit as st
from dotenv import load_dotenv

from ingestion.pill_ingestion import (
    _resolve_dataset_path,
    _resolve_token,
    configure_openai_llm,
    open_deeplake_index,
)
from reranker import PillRAGManager, retrieve_nodes


class _ChatMessage(TypedDict):
    role: str  # "user" | "assistant"
    content: str


def _score_stats(source_nodes) -> dict:
    scores = [getattr(n, "score", None) for n in (source_nodes or [])]
    scores_f = [float(s) for s in scores if s is not None]
    if not scores_f:
        return {"min": None, "mean": None, "max": None}
    return {
        "min": min(scores_f),
        "mean": sum(scores_f) / len(scores_f),
        "max": max(scores_f),
    }


def _hit_mrr(*, source_nodes, expected_keyword: str, k: int = 5) -> dict:
    kw = (expected_keyword or "").strip().lower()
    if not kw:
        return {"hit_at_k": None, "mrr": None, "first_rank": None}

    def _node_text(n) -> str:
        node = getattr(n, "node", None)
        text = getattr(node, "text", "") or ""
        md = getattr(node, "metadata", None) or {}
        # helpful field from ingestion
        name = str(md.get("medicine_name", "") or "")
        header = str(md.get("header", "") or "")
        return f"{name}\n{header}\n{text}"

    first_rank = None
    for idx, n in enumerate((source_nodes or [])[:k], start=1):
        if kw in _node_text(n).lower():
            first_rank = idx
            break

    hit = 1.0 if first_rank is not None else 0.0
    mrr = 1.0 / float(first_rank) if first_rank is not None else 0.0
    return {"hit_at_k": hit, "mrr": mrr, "first_rank": first_rank}


def _run_query(engine, query: str):
    start = time.perf_counter()
    resp = engine.query(query)
    elapsed = time.perf_counter() - start
    answer = getattr(resp, "response", None) or str(resp)
    source_nodes = getattr(resp, "source_nodes", None) or []
    return answer, source_nodes, elapsed


def _run_retrieval_only_metrics(
    *,
    manager: PillRAGManager,
    strategy_key: str,
    query: str,
    k: int,
    expected_keyword: str,
):
    # Uses the same underlying retrievers/reranker as the engines, but avoids
    # the LLM synthesis cost so the timing reflects retrieval + rerank.
    t0 = time.perf_counter()
    nodes = retrieve_nodes(
        manager.retrievers,
        strategy=f"{strategy_key}+rerank",
        query=query,
        k=k,
        reranker=manager.reranker,
    )
    dt_total = time.perf_counter() - t0

    stats = _score_stats(nodes)
    hm = _hit_mrr(source_nodes=nodes, expected_keyword=expected_keyword, k=k)

    return {
        "sources": len(nodes),
        "rank_time_s": round(dt_total, 3),
        "score_min": None if stats["min"] is None else round(stats["min"], 4),
        "score_mean": None if stats["mean"] is None else round(stats["mean"], 4),
        "score_max": None if stats["max"] is None else round(stats["max"], 4),
        "hit@5": hm["hit_at_k"],
        "mrr@5": None if hm["mrr"] is None else round(float(hm["mrr"]), 4),
        "first_rank": hm["first_rank"],
    }


@st.cache_resource
def _get_manager(*, dataset_path: str, token: str | None) -> PillRAGManager:
    index = open_deeplake_index(dataset_path=dataset_path, token=token)
    return PillRAGManager(index=index)


def main() -> None:
    load_dotenv()

    try:
        configure_openai_llm()
    except Exception as e:
        st.error(f"LLM configuration failed: {e}")
        st.stop()

    st.title("💊 Advanced Healthcare RAG")

    mode = st.radio(
        "Select Retrieval Strategy",
        ["Classic BM25 + Rerank", "Advanced Hybrid Fusion"],
    )

    compare_both = st.checkbox("Compare both strategies for this question", value=True)
    expected_kw = st.text_input(
        "Expected keyword (optional, for Hit@5 / MRR)",
        help="Example: a medicine name like 'paracetamol' or 'dolo'.",
    )

    dataset_path = _resolve_dataset_path(os.getenv("DEEPLAKE_DATASET_PATH") or os.getenv("ACTIVELOOP_DATASET_PATH"))
    token = _resolve_token()

    st.caption(f"Dataset: {dataset_path}")

    try:
        manager = _get_manager(dataset_path=dataset_path, token=token)
    except Exception as e:
        st.error(f"Failed to open dataset/index: {e}")
        st.stop()

    st.caption(f"Retrievers available: {', '.join(sorted(manager.retrievers.keys())) or '(none)'}")

    classic_engine = manager.get_classic_bm25_pipeline()
    hybrid_engine = manager.get_advanced_hybrid_pipeline()

    classic_key = "bm25" if "bm25" in manager.retrievers else "vector"
    hybrid_key = "fusion" if "fusion" in manager.retrievers else ("vector" if "vector" in manager.retrievers else "bm25")
    if classic_key == hybrid_key:
        st.warning(
            "Both strategies are using the same retriever on this dataset "
            f"({classic_key}). On hub datasets we typically only have vector retrieval; "
            "BM25/fusion needs local text nodes."
        )

    engine = classic_engine if mode == "Classic BM25 + Rerank" else hybrid_engine

    if "messages" not in st.session_state:
        st.session_state.messages = []

    messages: List[_ChatMessage] = st.session_state.messages

    for msg in messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    prompt = st.chat_input("Ask a question about medicines")
    if prompt:
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # Minimal multi-turn behavior: include recent turns as context.
        recent = messages[-8:]
        history = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in recent[:-1]
        ).strip()
        query = (
            f"Conversation so far:\n{history}\n\nCurrent question: {prompt}"
            if history
            else prompt
        )

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    answer, _, _ = _run_query(engine, query)
                st.write(answer)
                messages.append({"role": "assistant", "content": answer})

                if compare_both:
                    st.divider()
                    st.subheader("Retrieval & Ranking Metrics")

                    if not (expected_kw or "").strip():
                        st.info("Set 'Expected keyword' to compute Hit@5 and MRR.")

                    rows = []
                    for name, key in [
                        ("Classic", classic_key),
                        ("Hybrid", hybrid_key),
                    ]:
                        m = _run_retrieval_only_metrics(
                            manager=manager,
                            strategy_key=key,
                            query=query,
                            k=5,
                            expected_keyword=expected_kw,
                        )
                        rows.append({"strategy": name, "retriever_used": key, **m})

                    st.dataframe(rows, width="stretch")
            except Exception as e:
                st.error(f"Query failed: {e}")


if __name__ == "__main__":
    main()
