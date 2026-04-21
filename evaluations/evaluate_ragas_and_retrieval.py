from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from dotenv import load_dotenv

from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever

from ingestion.pill_ingestion import _resolve_dataset_path, _resolve_token, open_deeplake_index
from scripts.evaluate_retrieval import LabeledQuery, hit_and_rr, load_eval_csv, mean


def _node_text(node: NodeWithScore) -> str:
    n = node.node
    if hasattr(n, "get_content"):
        try:
            return str(n.get_content())
        except Exception:
            pass
    return str(getattr(n, "text", "")) or str(n)


def _trim_contexts(contexts: Sequence[str], *, max_total_chars: int) -> List[str]:
    out: List[str] = []
    remaining = max_total_chars
    for c in contexts:
        if remaining <= 0:
            break
        c = (c or "").strip()
        if not c:
            continue
        # Keep some headroom per-context so we don't send huge blobs.
        keep = min(len(c), min(1200, remaining))
        out.append(c[:keep])
        remaining -= keep
    return out


def _strategy_name(base: str, *, rerank: bool) -> str:
    return f"{base}+rerank" if rerank else base


def _build_retrievers(index, *, k: int):
    bm25 = BM25Retriever.from_defaults(index=index, similarity_top_k=k)
    vector = index.as_retriever(similarity_top_k=k)
    fusion = QueryFusionRetriever(
        retrievers=[bm25, vector],
        similarity_top_k=k,
        num_queries=1,
        use_async=False,
    )
    return {"bm25": bm25, "vector": vector, "fusion": fusion}


def _retrieve(
    retrievers: Dict[str, object],
    *,
    strategy: str,
    query: str,
    k: int,
    reranker: Optional[SentenceTransformerRerank],
) -> List[NodeWithScore]:
    base, _, suffix = strategy.partition("+")
    wants_rerank = suffix.strip().lower() == "rerank"

    if base not in retrievers:
        raise ValueError(f"Unknown strategy: {strategy}. Choose from bm25, vector, fusion (+ optional +rerank).")

    nodes = list(retrievers[base].retrieve(query))  # type: ignore[attr-defined]
    nodes = nodes[:k]

    if wants_rerank:
        if reranker is None:
            raise ValueError("Strategy requests +rerank but no reranker is configured")
        nodes = list(reranker.postprocess_nodes(nodes, query_str=query))
        nodes = nodes[:k]

    return nodes


def _ensure_openai_client():
    try:
        from openai import OpenAI  # type: ignore

        return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "OpenAI client could not be initialized. Ensure `openai` is installed and OPENAI_API_KEY is set."
        ) from e


def _generate_answer(*, client, model: str, question: str, contexts: Sequence[str]) -> str:
    context_block = "\n\n---\n\n".join(c for c in contexts if c)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant answering questions about medicines. "
                "Use ONLY the provided context. "
                "If the context does not contain the answer, say you don't know based on the provided context."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context_block}\n\nQuestion: {question}\n\nAnswer:",
        },
    ]

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
    )

    try:
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        return str(resp)


def _ragas_setup(*, client, llm_model: str, embed_model: str):
    from ragas.llms.base import llm_factory
    from ragas.embeddings.openai_provider import OpenAIEmbeddings

    ragas_llm = llm_factory(llm_model, client=client)
    ragas_embeddings = OpenAIEmbeddings(client=client, model=embed_model)
    return ragas_llm, ragas_embeddings


def _avg(values: Iterable[float]) -> float:
    return mean(values)


def evaluate_all(
    labeled_queries: Sequence[LabeledQuery],
    *,
    dataset_path: str,
    token: Optional[str],
    k: int,
    rerank_model: str,
    with_ragas: bool,
    ragas_strategies: Sequence[str],
    openai_model: str,
    openai_embedding_model: str,
    max_context_chars: int,
) -> None:
    index = open_deeplake_index(dataset_path=dataset_path, token=token)

    retrievers = _build_retrievers(index, k=k)
    reranker = SentenceTransformerRerank(top_n=k, model=rerank_model)

    strategy_list: List[str] = [
        "bm25",
        "vector",
        "fusion",
        "bm25+rerank",
        "vector+rerank",
        "fusion+rerank",
    ]

    retrieval_summary: Dict[str, Tuple[float, float]] = {}

    for strategy in strategy_list:
        hits: List[float] = []
        rrs: List[float] = []
        for label in labeled_queries:
            nodes = _retrieve(
                retrievers,
                strategy=strategy,
                query=label.query,
                k=k,
                reranker=reranker,
            )
            hit, rr = hit_and_rr(nodes, label, k=k)
            hits.append(float(hit))
            rrs.append(rr)
        retrieval_summary[strategy] = (_avg(hits), _avg(rrs))

    print(f"\nEvaluated {len(labeled_queries)} queries on: {dataset_path}")
    print(f"Metrics at k={k}")

    print("\nStrategy            Hit@k     MRR")
    print("------------------  -------   -------")
    for name in strategy_list:
        hitk, mrr = retrieval_summary[name]
        print(f"{name:<18}  {hitk:0.4f}   {mrr:0.4f}")

    if not with_ragas:
        return

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not set (required for RAGAS)")

    # Silence ragas deprecation warnings for now (ragas 0.4.x is mid-migration).
    warnings.filterwarnings(
        "ignore",
        message=r"Importing .* from 'ragas\.metrics' is deprecated.*",
        category=DeprecationWarning,
    )

    from datasets import Dataset
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    client = _ensure_openai_client()
    ragas_llm, ragas_embeddings = _ragas_setup(
        client=client,
        llm_model=openai_model,
        embed_model=openai_embedding_model,
    )

    print("\nRAGAS (Faithfulness, Answer Relevancy)")
    print("Strategy            Hit@k     MRR      Faithfulness  AnswerRel")
    print("------------------  -------   -------  -----------   -----------")

    for strategy in ragas_strategies:
        rows: List[Dict[str, object]] = []

        for label in labeled_queries:
            nodes = _retrieve(
                retrievers,
                strategy=strategy,
                query=label.query,
                k=k,
                reranker=reranker,
            )
            contexts = _trim_contexts([_node_text(n) for n in nodes], max_total_chars=max_context_chars)
            answer = _generate_answer(
                client=client,
                model=openai_model,
                question=label.query,
                contexts=contexts,
            )
            rows.append(
                {
                    "user_input": label.query,
                    "response": answer,
                    "retrieved_contexts": contexts,
                }
            )

        ds = Dataset.from_list(rows)

        result = ragas_evaluate(
            ds,
            metrics=[faithfulness, answer_relevancy],
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            raise_exceptions=True,
        )

        df = result.to_pandas()
        # ragas can sometimes emit None/NaN when a metric fails for a row.
        faith = float(df.get("faithfulness").dropna().mean()) if "faithfulness" in df else 0.0
        ans_rel = float(df.get("answer_relevancy").dropna().mean()) if "answer_relevancy" in df else 0.0

        hitk, mrr = retrieval_summary.get(strategy, (0.0, 0.0))
        print(f"{strategy:<18}  {hitk:0.4f}   {mrr:0.4f}   {faith:0.4f}       {ans_rel:0.4f}")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Evaluate retrieval (Hit@k/MRR) and RAGAS (Faithfulness, Answer Relevancy)",
    )
    parser.add_argument(
        "--eval-file",
        required=True,
        help="CSV with columns: query, expected_medicine_name (or expected_row_index).",
    )
    parser.add_argument(
        "--dataset-path",
        default=os.getenv("DEEPLAKE_DATASET_PATH") or os.getenv("ACTIVELOOP_DATASET_PATH") or None,
        help="Deep Lake dataset path (hub://... or local path).",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("ACTIVELOOP_TOKEN") or os.getenv("DEEPLAKE_API_KEY") or None,
        help="Deep Lake token for hub:// datasets (or set ACTIVELOOP_TOKEN / DEEPLAKE_API_KEY).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Compute metrics at k (default: 5)",
    )
    parser.add_argument(
        "--rerank-model",
        default=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base"),
        help="SentenceTransformerRerank cross-encoder model",
    )
    parser.add_argument(
        "--with-ragas",
        action="store_true",
        help="Also compute RAGAS metrics (requires OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--ragas-strategies",
        default=os.getenv("RAGAS_STRATEGIES", "fusion+rerank"),
        help="Comma-separated strategies to score with RAGAS (default: fusion+rerank).",
    )
    parser.add_argument(
        "--openai-model",
        default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        help="OpenAI chat model used for answer generation and RAGAS LLM.",
    )
    parser.add_argument(
        "--openai-embedding-model",
        default=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        help="OpenAI embedding model used by RAGAS Answer Relevancy.",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=int(os.getenv("RAG_MAX_CONTEXT_CHARS", "6000")),
        help="Max total characters of retrieved contexts passed to the LLM per query.",
    )

    args = parser.parse_args()

    dataset_path = _resolve_dataset_path(args.dataset_path)
    token = args.token if args.token is not None else _resolve_token()

    eval_path = Path(args.eval_file).expanduser().resolve()
    labeled = load_eval_csv(eval_path)

    ragas_strategies = [s.strip() for s in str(args.ragas_strategies).split(",") if s.strip()]

    evaluate_all(
        labeled,
        dataset_path=dataset_path,
        token=token,
        k=args.k,
        rerank_model=args.rerank_model,
        with_ragas=bool(args.with_ragas),
        ragas_strategies=ragas_strategies,
        openai_model=args.openai_model,
        openai_embedding_model=args.openai_embedding_model,
        max_context_chars=args.max_context_chars,
    )


if __name__ == "__main__":
    main()
