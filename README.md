This project is a small RAG (Retrieval-Augmented Generation) demo for “PillGuard AI”: it ingests a medicine dataset into a Deep Lake vector store, queries it with LlamaIndex retrievers, re-ranks results with a cross-encoder reranker, and exposes both an interactive chatbot UI and evaluation scripts to compare retrieval quality.

What it does

Builds/opens a Deep Lake dataset (hub + local) and uses it as a vector store for semantic search over medicine info.
Supports retrieval strategies (vector, BM25 when nodes are available, and fusion when both exist) and applies a reranker to improve ranking quality.

<img width="470" height="140" alt="image" src="https://github.com/user-attachments/assets/1597b5c3-277f-4aad-9772-91a6e5dda1da" />


# deeplake_llamaindex

Minimal example of building a DeepLake-backed vector store using LlamaIndex.

## Setup

```powershell
cd deeplake_llamaindex
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

(Optional) copy `.env.example` to `.env` and set:

## Run

```powershell
.\.venv\Scripts\python.exe -u .\scripts\create_deeplake_vectorstore.py
```
