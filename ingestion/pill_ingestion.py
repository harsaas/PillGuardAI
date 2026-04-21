from __future__ import annotations

import csv
import argparse
import os
import re
import shutil
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nest_asyncio
from dotenv import load_dotenv

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.vector_stores.deeplake import DeepLakeVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import RetrieverQueryEngine

nest_asyncio.apply()


def _load_env() -> None:
    """Load environment variables from the repo-root .env (and fallback to CWD)."""

    try:
        repo_root = Path(__file__).resolve().parents[1]
        load_dotenv(dotenv_path=repo_root / ".env", override=False)
    except Exception:
        pass
    load_dotenv(override=False)


_load_env()


DEFAULT_CSV_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "Medicine_Details.csv"
)
DEFAULT_LOCAL_DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "deeplake" / "medicine_details"
)

# If you don't pass --dataset-path and DEEPLAKE_DATASET_PATH isn't set,
# we default to this hub dataset.
DEFAULT_HUB_DATASET_PATH = "hub://hariprasad86/pillguardai"


@dataclass(frozen=True)
class IngestionConfig:
    csv_path: Path
    dataset_path: str
    token: Optional[str]
    overwrite: bool
    limit: Optional[int]
    chunk_size: int
    chunk_overlap: int


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    # Handle NaN from pandas
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value)
    return re.sub(r"\s+", " ", text).strip()
# input: converts None/NaN to ""

def _to_int(value: Any) -> Optional[int]:
    text = _safe_str(value)
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _slug(text: str) -> str:
    text = _safe_str(text).lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-") or "unknown"
#"Paracetamol 500mg (Tablet)" → "paracetamol-500mg-tablet-"

def _build_header(row: Dict[str, Any]) -> str:
    med = _safe_str(row.get("Medicine Name"))
    composition = _safe_str(row.get("Composition"))
    manufacturer = _safe_str(row.get("Manufacturer"))
    return "\n".join(
        [
            f"Medicine Name: {med}",
            f"Composition: {composition}",
            f"Manufacturer: {manufacturer}",
        ]
    ).strip()


def _build_body(row: Dict[str, Any]) -> str:
    uses = _safe_str(row.get("Uses"))
    side_effects = _safe_str(row.get("Side_effects"))
    image_url = _safe_str(row.get("Image URL"))

    parts: List[str] = []
    if uses:
        parts.append(f"Uses: {uses}")
    if side_effects:
        parts.append(f"Side effects: {side_effects}")
    if image_url:
        parts.append(f"Image URL: {image_url}")
    return "\n\n".join(parts).strip()


def _row_metadata(row: Dict[str, Any], *, source_file: str, row_index: int) -> Dict[str, Any]:
    return {
        "source": source_file,
        "row_index": row_index,
        "medicine_name": _safe_str(row.get("Medicine Name")),
        "composition": _safe_str(row.get("Composition")),
        "uses": _safe_str(row.get("Uses")),
        "side_effects": _safe_str(row.get("Side_effects")),
        "image_url": _safe_str(row.get("Image URL")),
        "manufacturer": _safe_str(row.get("Manufacturer")),
        "excellent_review_pct": _to_int(row.get("Excellent Review %")),
        "average_review_pct": _to_int(row.get("Average Review %")),
        "poor_review_pct": _to_int(row.get("Poor Review %")),
    }


def _split_body_text(body: str, *, chunk_size: int, chunk_overlap: int) -> List[str]:
    body = _safe_str(body)
    if not body:
        return []

    if SentenceSplitter is not None:
        splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        return [c.strip() for c in splitter.split_text(body) if c and c.strip()]

    # Fallback: naive character-based splitting.
    chunks: List[str] = []
    start = 0
    while start < len(body):
        end = min(len(body), start + chunk_size)
        chunk = body[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(body):
            break
        start = max(0, end - chunk_overlap)
    return chunks


def build_nodes_from_csv(config: IngestionConfig) -> List[TextNode]:
    """Create TextNodes from CSV.

    Uses pandas (preferred) for robust parsing, while still producing:
    - one (or more) chunked node(s) per medicine row
    - a stable header prefix repeated on every chunk for better tagging
    - rich per-row metadata attached to every chunk
    """

    source_file = str(config.csv_path)
    nodes: List[TextNode] = []

    # Preferred: pandas row-wise load
    try:
        import pandas as pd  # type: ignore

        df = pd.read_csv(
            config.csv_path,
            dtype=str,
            keep_default_na=False,
        )

        for idx, row in enumerate(df.to_dict(orient="records")):
            if config.limit is not None and idx >= config.limit:
                break

            header = _build_header(row)
            body = _build_body(row)
            body_chunks = _split_body_text(
                body,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )

            if not body_chunks:
                body_chunks = [body] if body else ["(no details)"]

            base_id = f"med:{_slug(_safe_str(row.get('Medicine Name')))}:row:{idx}"
            metadata = _row_metadata(row, source_file=source_file, row_index=idx)
            metadata["header"] = header

            for chunk_i, chunk in enumerate(body_chunks):
                text = f"{header}\n\n{chunk}".strip()
                node_id = f"{base_id}:chunk:{chunk_i}"
                nodes.append(TextNode(id_=node_id, text=text, metadata=dict(metadata)))

        return nodes
    except Exception:
        pass

    # Fallback: built-in csv module
    with config.csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV appears to have no header row")

        for idx, row in enumerate(reader):
            if config.limit is not None and idx >= config.limit:
                break

            header = _build_header(row)
            body = _build_body(row)
            body_chunks = _split_body_text(
                body,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )

            if not body_chunks:
                body_chunks = [body] if body else ["(no details)"]

            base_id = f"med:{_slug(_safe_str(row.get('Medicine Name')))}:row:{idx}"
            metadata = _row_metadata(row, source_file=source_file, row_index=idx)
            metadata["header"] = header

            for chunk_i, chunk in enumerate(body_chunks):
                text = f"{header}\n\n{chunk}".strip()
                node_id = f"{base_id}:chunk:{chunk_i}"
                nodes.append(TextNode(id_=node_id, text=text, metadata=dict(metadata)))

    return nodes


def _resolve_dataset_path(dataset_path: Optional[str]) -> str:
    if dataset_path:
        return dataset_path
    env_path = os.getenv("DEEPLAKE_DATASET_PATH") or os.getenv("ACTIVELOOP_DATASET_PATH")
    if env_path:
        return env_path
    return DEFAULT_HUB_DATASET_PATH


def _resolve_token() -> Optional[str]:
    token = os.getenv("ACTIVELOOP_TOKEN") or os.getenv("DEEPLAKE_API_KEY")
    # Some client libs look specifically for ACTIVELOOP_TOKEN.
    if token and not os.getenv("ACTIVELOOP_TOKEN"):
        os.environ["ACTIVELOOP_TOKEN"] = token
    return token


def _configure_embeddings() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not set (required for OpenAI embeddings)")
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    Settings.embed_model = OpenAIEmbedding(model=model)


def configure_openai_llm(*, model: Optional[str] = None) -> None:
    """Configure the default LLM used by LlamaIndex (for synthesis, fusion, etc.)."""

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not set (required for OpenAI LLM)")

    # Import lazily so llama-index-llms-openai is only required when LLM is needed.
    from llama_index.llms.openai import OpenAI  # type: ignore

    llm_model = model or os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")
    Settings.llm = OpenAI(model=llm_model)


def ingest(config: IngestionConfig) -> Tuple[int, str]:
    dataset_path = config.dataset_path
    token = config.token

    if dataset_path.startswith("hub://") and not token:
        raise ValueError(
            "Dataset path is a Deep Lake hub URL but no token is set. "
            "Set ACTIVELOOP_TOKEN (recommended) or DEEPLAKE_API_KEY in .env."
        )

    _configure_embeddings()
    nodes = build_nodes_from_csv(config)
    if not nodes:
        raise ValueError("No nodes were created from the CSV")

    # If we're writing to a local folder dataset and overwriting, remove it first.
    # This avoids edge-cases where a previous failed ingestion left a partially-written dataset.
    if config.overwrite and not dataset_path.startswith("hub://"):
        ds_dir = Path(dataset_path)
        if ds_dir.exists() and ds_dir.is_dir():
            shutil.rmtree(ds_dir)

    vector_store = DeepLakeVectorStore(
        dataset_path=dataset_path,
        token=token,
        overwrite=config.overwrite,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    VectorStoreIndex(nodes=nodes, storage_context=storage_context)
    return len(nodes), dataset_path


def open_deeplake_index(
    *,
    dataset_path: Optional[str] = None,
    token: Optional[str] = None,
) -> VectorStoreIndex:
    """Open an existing Deep Lake dataset and return a VectorStoreIndex."""

    resolved_path = _resolve_dataset_path(dataset_path)
    resolved_token = token if token is not None else _resolve_token()

    if resolved_path.startswith("hub://") and not resolved_token:
        raise ValueError(
            "Dataset path is a Deep Lake hub URL but no token is set. "
            "Set ACTIVELOOP_TOKEN (recommended) or DEEPLAKE_API_KEY in .env."
        )

    _configure_embeddings()
    # For hub datasets we open read-only to avoid permission issues.
    read_only = resolved_path.startswith("hub://")
    vector_store = DeepLakeVectorStore(
        dataset_path=resolved_path,
        token=resolved_token,
        read_only=read_only,
        overwrite=False,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_vector_store(vector_store=vector_store, storage_context=storage_context)


def query_deeplake(
    query_str: str,
    *,
    dataset_path: Optional[str] = None,
    token: Optional[str] = None,
    top_k: int = 5,
    rerank_top_n: int = 3,
    rerank_model: str = "BAAI/bge-reranker-base",
) -> Any:
    """Query an existing Deep Lake dataset, optionally applying a cross-encoder reranker."""

    index = open_deeplake_index(dataset_path=dataset_path, token=token)
    retriever = index.as_retriever(similarity_top_k=top_k)
    reranker = SentenceTransformerRerank(top_n=rerank_top_n, model=rerank_model)
    engine = RetrieverQueryEngine.from_args(retriever=retriever, node_postprocessors=[reranker])
    return engine.query(query_str)



def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest medicine CSV into Deep Lake for RAG")
    parser.add_argument(
        "--csv-path",
        default=str(DEFAULT_CSV_PATH),
        help="Path to the source CSV (default: data/Medicine_Details.csv)",
    )
    parser.add_argument(
        "--dataset-path",
        default=_resolve_dataset_path(dataset_path=None),
        help="Deep Lake dataset path (hub://... or local folder)",
    )
    parser.add_argument(
        "--token",
        default=_resolve_token(),
        help="Deep Lake hub token (or set ACTIVELOOP_TOKEN / DEEPLAKE_API_KEY)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the dataset at the target path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of CSV rows to ingest",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="Chunk size for splitting text",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=120,
        help="Chunk overlap for splitting text",
    )

    args = parser.parse_args()

    csv_path = Path(args.csv_path).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    config = IngestionConfig(
        csv_path=csv_path,
        dataset_path=args.dataset_path,
        token=args.token,
        overwrite=bool(args.overwrite),
        limit=args.limit,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    count, ds_path = ingest(config)
    print(f"Ingested {count} chunks into Deep Lake dataset: {ds_path}")


if __name__ == "__main__":
    main()