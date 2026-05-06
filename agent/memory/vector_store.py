from __future__ import annotations
import json
import httpx
import chromadb
from chromadb.api.types import EmbeddingFunction, Embeddings
from rank_bm25 import BM25Okapi
from langchain_core.tools import tool
from agent.config import cfg


class LlamaCppEmbeddings(EmbeddingFunction):
    def __call__(self, input: list[str]) -> Embeddings:
        resp = httpx.post(
            f"{cfg.embed_base_url}/embeddings",
            json={"model": cfg.embed_model, "input": input},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        return [d["embedding"] for d in sorted(data, key=lambda x: x["index"])]


_client: chromadb.ClientAPI | None = None
_collection = None


def get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=cfg.chroma_path)
        _collection = _client.get_or_create_collection(
            name=cfg.collection_name,
            embedding_function=LlamaCppEmbeddings(),
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _rrf(semantic: list[str], keyword: list[str], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion — merge two ranked lists."""
    scores: dict[str, float] = {}
    for rank, doc_id in enumerate(semantic):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
    for rank, doc_id in enumerate(keyword):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=lambda x: scores[x], reverse=True)


@tool
def rag_add(text: str, doc_id: str, metadata: dict | None = None) -> str:
    """Add a document chunk to the RAG vector store."""
    col = get_collection()
    col.upsert(
        ids=[doc_id],
        documents=[text],
        metadatas=[metadata or {}],
    )
    return f"Added '{doc_id}' to vector store."


@tool
def rag_query(query: str, n_results: int = 5, hybrid: bool = True) -> str:
    """Hybrid semantic + BM25 search over the RAG vector store.

    Args:
        query: search query
        n_results: number of results to return
        hybrid: use BM25 + semantic fusion (default True)
    """
    col = get_collection()
    count = col.count()
    if count == 0:
        return "Vector store is empty. Add documents first with rag_add."

    n = min(n_results, count)
    fetch_n = min(n * 3, count)

    # Semantic search
    sem_results = col.query(query_texts=[query], n_results=fetch_n)
    sem_ids = sem_results["ids"][0]
    sem_docs = sem_results["documents"][0]

    if not hybrid or count < 5:
        ranked_ids = sem_ids[:n]
        id_to_doc = dict(zip(sem_ids, sem_docs))
    else:
        # BM25 over semantic candidates
        tokenized = [doc.lower().split() for doc in sem_docs]
        bm25 = BM25Okapi(tokenized)
        scores = bm25.get_scores(query.lower().split())
        bm25_ranked = [sem_ids[i] for i in sorted(range(len(scores)), key=lambda x: scores[x], reverse=True)]
        ranked_ids = _rrf(sem_ids, bm25_ranked)[:n]
        id_to_doc = dict(zip(sem_ids, sem_docs))

    lines = []
    for i, doc_id in enumerate(ranked_ids):
        doc = id_to_doc.get(doc_id, "")
        meta = sem_results["metadatas"][0][sem_ids.index(doc_id)] if doc_id in sem_ids else {}
        source = meta.get("source", doc_id)
        lines.append(f"[{i+1}] source={source}\n{doc}")

    return "\n\n---\n\n".join(lines)


@tool
def rag_list(limit: int = 20) -> str:
    """List documents currently in the vector store."""
    col = get_collection()
    count = col.count()
    if count == 0:
        return "Vector store is empty."
    result = col.get(limit=limit, include=["metadatas"])
    ids = result["ids"]
    metas = result["metadatas"]
    lines = [f"{ids[i]} — {metas[i]}" for i in range(len(ids))]
    suffix = f"\n... and {count - limit} more" if count > limit else ""
    return f"Total: {count}\n" + "\n".join(lines) + suffix


@tool
def rag_delete(doc_id: str) -> str:
    """Delete a document from the vector store by ID."""
    col = get_collection()
    col.delete(ids=[doc_id])
    return f"Deleted '{doc_id}'."
