from __future__ import annotations

import argparse
import os
from typing import Optional

from dotenv import load_dotenv

from ingestion.pill_ingestion import _resolve_dataset_path, _resolve_token, configure_openai_llm, open_deeplake_index
from scripts.reranker_hybrid import pillRAGmanager


def _print_sources(response, *, max_sources: int = 3) -> None:
    source_nodes = getattr(response, "source_nodes", None)
    if not source_nodes:
        return

    print("\nSources:")
    for i, sn in enumerate(source_nodes[:max_sources], start=1):
        node = getattr(sn, "node", None) or sn
        metadata = getattr(node, "metadata", {}) or {}
        med = metadata.get("medicine_name") or metadata.get("Medicine Name") or ""
        src = metadata.get("source") or ""
        row = metadata.get("row_index")
        tag = " - ".join([p for p in [med, src] if p])
        row_txt = f" (row {row})" if row is not None else ""
        print(f"  {i}. {tag}{row_txt}")


def chat(
    *,
    dataset_path: Optional[str],
    token: Optional[str],
    top_n: int,
) -> None:
    resolved_path = _resolve_dataset_path(dataset_path)
    resolved_token = token if token is not None else _resolve_token()

    # Enable LLM-based response synthesis (and query fusion when available).
    configure_openai_llm()

    print(f"Using dataset: {resolved_path}")

    index = open_deeplake_index(dataset_path=resolved_path, token=resolved_token)
    rag = pillRAGmanager(index=index, top_n=top_n)

    print("\nChat ready. Type your question and press Enter.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            user_text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            return

        try:
            response = rag.query(user_text)
            print("\nAnswer:")
            print(str(response))
            _print_sources(response)
            print("\n")
        except Exception as e:
            print(f"\nError: {e}\n")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Chat with Deep Lake-ingested medicine data using LlamaIndex + reranker",
    )
    parser.add_argument(
        "--dataset-path",
        default=os.getenv("DEEPLAKE_DATASET_PATH")
        or os.getenv("ACTIVELOOP_DATASET_PATH")
        or None,
        help="Deep Lake dataset path (e.g., hub://hariprasad86/pillguardai or a local folder).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=int(os.getenv("RAG_TOP_N", "3")),
        help="How many nodes to retrieve and rerank.",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("ACTIVELOOP_TOKEN") or os.getenv("DEEPLAKE_API_KEY") or None,
        help="Deep Lake token for hub:// datasets (or set ACTIVELOOP_TOKEN / DEEPLAKE_API_KEY).",
    )

    args = parser.parse_args()

    chat(dataset_path=args.dataset_path, token=args.token, top_n=args.top_n)


if __name__ == "__main__":
    main()




