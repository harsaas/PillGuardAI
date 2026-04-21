from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from dotenv import load_dotenv

from llama_index.core.schema import NodeWithScore

from ingestion.pill_ingestion import _resolve_dataset_path, _resolve_token, open_deeplake_index
from scripts.reranker_hybrid import build_reranker, build_retrievers, retrieve_nodes


@dataclass(frozen=True)
class LabeledQuery:
    query: str
    expected_medicine_names: Tuple[str, ...]
    expected_row_indices: Tuple[int, ...]


def _norm(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _parse_int_list(value: str) -> Tuple[int, ...]:
    value = (value or "").strip()
    if not value:
        return ()
    parts = [p.strip() for p in value.split("|") if p.strip()]
    out: List[int] = []
    for p in parts:
        try:
            out.append(int(p))
        except ValueError:
            continue
    return tuple(out)


def _parse_name_list(value: str) -> Tuple[str, ...]:
    value = (value or "").strip()
    if not value:
        return ()
    return tuple(_norm(p) for p in value.split("|") if p.strip())


def load_eval_csv(path: Path) -> List[LabeledQuery]:
    """Load evaluation queries.

    CSV columns (case-insensitive):
      - query (required)
      - expected_medicine_name (optional, supports '|' for multiple)
      - expected_row_index (optional, supports '|' for multiple)

    At least one of expected_medicine_name / expected_row_index must be provided.
    """

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("Eval CSV must have a header row")

        # normalize keys
        rows: List[Dict[str, str]] = []
        for r in reader:
            rows.append({(k or "").strip().lower(): (v or "") for k, v in r.items()})

    labeled: List[LabeledQuery] = []
    for r in rows:
        query = (r.get("query") or "").strip()
        if not query:
            continue

        expected_names = _parse_name_list(
            r.get("expected_medicine_name")
            or r.get("expected_medicine_names")
            or r.get("expected")
            or ""
        )
        expected_rows = _parse_int_list(
            r.get("expected_row_index")
            or r.get("expected_row_indices")
            or r.get("row_index")
            or ""
        )

        if not expected_names and not expected_rows:
            raise ValueError(
                f"Row for query '{query}' must include expected_medicine_name or expected_row_index"
            )

        labeled.append(
            LabeledQuery(
                query=query,
                expected_medicine_names=expected_names,
                expected_row_indices=expected_rows,
            )
        )

    if not labeled:
        raise ValueError("No labeled queries found in eval CSV")

    return labeled


def _is_relevant(node: NodeWithScore, label: LabeledQuery) -> bool:
    n = node.node
    md = getattr(n, "metadata", None) or {}

    med = _norm(str(md.get("medicine_name") or md.get("Medicine Name") or ""))
    row_index = md.get("row_index")
    try:
        row_index_int = int(row_index) if row_index is not None and row_index != "" else None
    except Exception:
        row_index_int = None

    if label.expected_medicine_names and med:
        if med in set(label.expected_medicine_names):
            return True

    if label.expected_row_indices and row_index_int is not None:
        if row_index_int in set(label.expected_row_indices):
            return True

    return False


def hit_and_rr(results: Sequence[NodeWithScore], label: LabeledQuery, *, k: int) -> Tuple[int, float]:
    top = list(results)[:k]
    for rank, node in enumerate(top, start=1):
        if _is_relevant(node, label):
            return 1, 1.0 / rank
    return 0, 0.0


def mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)


def evaluate(
    labeled_queries: Sequence[LabeledQuery],
    *,
    dataset_path: str,
    token: Optional[str],
    k: int,
    rerank_model: str,
) -> None:
    index = open_deeplake_index(dataset_path=dataset_path, token=token)

    retrievers = build_retrievers(index=index, top_k=k)
    reranker = build_reranker(top_n=k, model=rerank_model)

    base_strategies = [s for s in ["bm25", "vector", "fusion"] if s in retrievers]

    rows: List[Tuple[str, float, float, int]] = []

    for name in base_strategies:
        hits: List[float] = []
        rrs: List[float] = []

        for label in labeled_queries:
            retrieved = retrieve_nodes(retrievers, strategy=name, query=label.query, k=k, reranker=reranker)
            hit, rr = hit_and_rr(retrieved, label, k=k)
            hits.append(float(hit))
            rrs.append(rr)

        rows.append((name, mean(hits), mean(rrs), len(labeled_queries)))

    for name in base_strategies:
        hits: List[float] = []
        rrs: List[float] = []

        for label in labeled_queries:
            retrieved = retrieve_nodes(
                retrievers,
                strategy=f"{name}+rerank",
                query=label.query,
                k=k,
                reranker=reranker,
            )
            hit, rr = hit_and_rr(retrieved, label, k=k)
            hits.append(float(hit))
            rrs.append(rr)

        rows.append((f"{name}+rerank", mean(hits), mean(rrs), len(labeled_queries)))

    print(f"\nEvaluated {len(labeled_queries)} queries on: {dataset_path}")
    print(f"Metrics at k={k}")
    print("\nStrategy            Hit@k     MRR")
    print("------------------  -------   -------")
    for name, hitk, mrr, _n in rows:
        print(f"{name:<18}  {hitk:0.4f}   {mrr:0.4f}")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Evaluate retrieval strategies with Hit@k and MRR",
    )
    parser.add_argument(
        "--eval-file",
        required=True,
        help="CSV with columns: query, expected_medicine_name (or expected_row_index).",
    )
    parser.add_argument(
        "--dataset-path",
        default=os.getenv("DEEPLAKE_DATASET_PATH")
        or os.getenv("ACTIVELOOP_DATASET_PATH")
        or None,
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

    args = parser.parse_args()

    dataset_path = _resolve_dataset_path(args.dataset_path)
    token = args.token if args.token is not None else _resolve_token()

    eval_path = Path(args.eval_file).expanduser().resolve()
    labeled = load_eval_csv(eval_path)

    evaluate(
        labeled,
        dataset_path=dataset_path,
        token=token,
        k=args.k,
        rerank_model=args.rerank_model,
    )


if __name__ == "__main__":
    main()
