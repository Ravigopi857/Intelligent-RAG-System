"""
Search module: Vector search (Qdrant Cloud), BM25 keyword search,
Reciprocal Rank Fusion (RRF), and Jina AI Reranker (v3.5).
Includes query embedding caching, connection pooling, and concurrent hybrid retrieval.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from src.config import (
    JINA_API_KEY,
    JINA_RERANKER_ENDPOINT,
    JINA_RERANKER_MODEL,
    QDRANT_COLLECTION,
    RRF_K,
)
from src.vector_store import embed_query, get_qdrant_client

logger = logging.getLogger(__name__)

# Global cache of documents by chunk_id
_BY_ID: Dict[str, Document] = {}
_ALL_CHUNKS: List[Document] = []
_BM25_CACHE: Dict[Tuple[Any, Any], BM25Retriever] = {}
_QDRANT_CLIENT: Optional[QdrantClient] = None
_HTTP_SESSION: Optional[requests.Session] = None

UPLOADS_DIR = Path("data/uploads")


def get_client() -> QdrantClient:
    """Singleton getter for Qdrant client."""
    global _QDRANT_CLIENT
    if _QDRANT_CLIENT is None:
        _QDRANT_CLIENT = get_qdrant_client()
    return _QDRANT_CLIENT


def _get_http_session() -> requests.Session:
    """Reusable HTTP session for Jina API connection pooling."""
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        _HTTP_SESSION = requests.Session()
    return _HTTP_SESSION


@lru_cache(maxsize=512)
def _cached_embed_query(query: str) -> Tuple[float, ...]:
    """Cache query embeddings in-memory to avoid redundant Gemini embedding calls."""
    return tuple(embed_query(query))


def init_chunk_cache(chunks: Optional[List[Document]] = None) -> None:
    """
    Initialize or reload in-memory chunk cache and reset BM25 indexes.
    Loads data/raw, any local data/uploads, and hydrates missing uploaded chunks
    from Qdrant Cloud payloads so BM25 works across ephemeral restarts.
    """
    global _BY_ID, _ALL_CHUNKS, _BM25_CACHE
    if chunks is None:
        from src.document_loader import load_documents
        from src.chunker import chunk_documents
        pages = load_documents("data/raw")
        chunks = chunk_documents(pages)
        by_id: Dict[str, Document] = {
            c.metadata["chunk_id"]: c for c in chunks if "chunk_id" in c.metadata
        }

        if UPLOADS_DIR.exists():
            try:
                import json
                from src.document_loader import load_file
                for meta_file in sorted(UPLOADS_DIR.glob("*.meta.json")):
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    src_file = UPLOADS_DIR / meta.get("stored_filename", "")
                    if src_file.exists():
                        up_pages = load_file(src_file)
                        up_chunks = chunk_documents(up_pages)
                        doc_id = meta["doc_id"]
                        for idx, c in enumerate(up_chunks):
                            page = c.metadata.get("page", 1)
                            cid = f"{doc_id}-p{page}-c{idx}"
                            if cid in by_id:
                                continue
                            c.metadata["doc_id"] = doc_id
                            c.metadata["source"] = meta.get("display_name", src_file.name)
                            c.metadata["owner_id"] = meta.get("owner_id", "")
                            c.metadata["visibility"] = meta.get("visibility", "private")
                            c.metadata["chunk_id"] = cid
                            by_id[cid] = c
                            chunks.append(c)
            except Exception as exc:
                logger.warning("Could not load local uploaded documents into cache: %s", exc)

        # Hydrate any remaining chunks (e.g., uploaded docs on ephemeral servers) from Qdrant Cloud
        try:
            from src.vector_store import scroll_all_chunks
            qdrant_docs = scroll_all_chunks(get_client(), QDRANT_COLLECTION)
            missing_docs = [
                d for d in qdrant_docs
                if d.metadata.get("chunk_id") and d.metadata["chunk_id"] not in by_id
            ]
            if missing_docs:
                # Enrich ownership/visibility from MongoDB document_metadata when available
                meta_by_doc_id: Dict[str, Dict[str, Any]] = {}
                try:
                    from src.auth.database import get_document_metadata_col
                    doc_ids = list({d.metadata.get("doc_id") for d in missing_docs if d.metadata.get("doc_id")})
                    if doc_ids:
                        for m in get_document_metadata_col().find(
                            {"doc_id": {"$in": doc_ids}},
                            {"doc_id": 1, "owner_id": 1, "visibility": 1, "display_name": 1},
                        ):
                            meta_by_doc_id[m["doc_id"]] = m
                except Exception as meta_exc:
                    logger.debug("Skipping MongoDB metadata enrichment during cache hydration: %s", meta_exc)

                for d in missing_docs:
                    cid = d.metadata["chunk_id"]
                    did = d.metadata.get("doc_id", "")
                    if did in meta_by_doc_id:
                        d.metadata["owner_id"] = meta_by_doc_id[did].get("owner_id", "")
                        d.metadata["visibility"] = meta_by_doc_id[did].get("visibility", "private")
                        if meta_by_doc_id[did].get("display_name"):
                            d.metadata["source"] = meta_by_doc_id[did]["display_name"]
                    by_id[cid] = d
                    chunks.append(d)
                logger.info("Hydrated %d uploaded chunk(s) from Qdrant Cloud.", len(missing_docs))
        except Exception as exc:
            logger.warning("Qdrant chunk cache hydration skipped: %s", exc)

    _ALL_CHUNKS = chunks
    _BY_ID = {c.metadata["chunk_id"]: c for c in chunks if "chunk_id" in c.metadata}
    _BM25_CACHE.clear()
    logger.info("Initialized chunk cache with %d chunks.", len(_ALL_CHUNKS))


def register_chunks_in_cache(new_chunks: List[Document]) -> None:
    """Add newly ingested chunks to the in-memory cache and reset BM25 cache."""
    global _ALL_CHUNKS, _BY_ID, _BM25_CACHE
    if not _ALL_CHUNKS:
        init_chunk_cache()
    new_ids = {c.metadata["chunk_id"] for c in new_chunks if "chunk_id" in c.metadata}
    _ALL_CHUNKS = [c for c in _ALL_CHUNKS if c.metadata.get("chunk_id") not in new_ids]
    _ALL_CHUNKS.extend(new_chunks)
    for c in new_chunks:
        cid = c.metadata.get("chunk_id")
        if cid:
            _BY_ID[cid] = c
    _BM25_CACHE.clear()


def remove_doc_from_cache(doc_id: str) -> None:
    """Remove all chunks belonging to doc_id from the in-memory cache and reset BM25."""
    global _ALL_CHUNKS, _BY_ID, _BM25_CACHE
    _ALL_CHUNKS = [c for c in _ALL_CHUNKS if c.metadata.get("doc_id") != doc_id]
    _BY_ID = {cid: c for cid, c in _BY_ID.items() if c.metadata.get("doc_id") != doc_id}
    _BM25_CACHE.clear()


def clear_search_caches() -> None:
    """Clear embedding and BM25 caches and reload chunks from disk + uploads."""
    _cached_embed_query.cache_clear()
    _BM25_CACHE.clear()
    init_chunk_cache()


def get_chunk(chunk_id: str) -> Optional[Document]:
    """Retrieve Document chunk by chunk_id, falling back to Qdrant payload if missing."""
    if not _BY_ID:
        init_chunk_cache()
    doc = _BY_ID.get(chunk_id)
    if doc is not None:
        return doc

    # Fallback: fetch directly from Qdrant payload (e.g., uploaded doc not yet in cache)
    try:
        client = get_client()
        points, _ = client.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=Filter(
                must=[FieldCondition(key="chunk_id", match=MatchValue(value=chunk_id))]
            ),
            limit=1,
            with_payload=True,
        )
        if points:
            payload = points[0].payload or {}
            text = payload.get("text", "")
            meta = {k: v for k, v in payload.items() if k != "text"}
            doc = Document(page_content=text, metadata=meta)
            _BY_ID[chunk_id] = doc
            return doc
    except Exception as exc:
        logger.debug("Qdrant chunk fallback failed for %s: %s", chunk_id, exc)
    return None


def get_all_chunks() -> List[Document]:
    """Retrieve all cached Document chunks."""
    if not _ALL_CHUNKS:
        init_chunk_cache()
    return _ALL_CHUNKS


# ---------------------------------------------------------------------------
# 1. Vector Search
# ---------------------------------------------------------------------------

def _build_qdrant_filter(
    filter_spec: Optional[Tuple[str, Any]] = None,
    accessible_doc_ids: Optional[List[str]] = None,
) -> Optional[Filter]:
    """Convert (key, value) tuple filter and accessible_doc_ids into Qdrant Filter."""
    conditions = []
    if filter_spec:
        key, val = filter_spec
        conditions.append(FieldCondition(key=key, match=MatchValue(value=val)))
    if accessible_doc_ids is not None:
        if len(accessible_doc_ids) == 1:
            conditions.append(FieldCondition(key="doc_id", match=MatchValue(value=accessible_doc_ids[0])))
        elif len(accessible_doc_ids) > 1:
            conditions.append(FieldCondition(key="doc_id", match=MatchAny(any=accessible_doc_ids)))

    if not conditions:
        return None
    return Filter(must=conditions)


def vector_search(
    query: str,
    k: int = 4,
    filter_spec: Optional[Tuple[str, Any]] = None,
    collection_name: str = QDRANT_COLLECTION,
    client: Optional[QdrantClient] = None,
    accessible_doc_ids: Optional[List[str]] = None,
) -> List[str]:
    """
    Vector search in Qdrant Cloud using cached Gemini query embedding (RETRIEVAL_QUERY).
    Returns list of chunk_ids sorted by cosine similarity.
    """
    if accessible_doc_ids is not None and len(accessible_doc_ids) == 0:
        return []

    if client is None:
        client = get_client()

    query_vector = list(_cached_embed_query(query))
    qdrant_filter = _build_qdrant_filter(filter_spec, accessible_doc_ids=accessible_doc_ids)

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=k,
        with_payload=True,
    )

    chunk_ids = []
    points = getattr(response, "points", response)
    for hit in points:
        payload = hit.payload or {}
        cid = payload.get("chunk_id")
        if cid:
            chunk_ids.append(cid)
            # Populate cache opportunistically from payload if missing
            if cid not in _BY_ID and payload.get("text"):
                meta = {k_p: v_p for k_p, v_p in payload.items() if k_p != "text"}
                _BY_ID[cid] = Document(page_content=payload["text"], metadata=meta)
    return chunk_ids


# ---------------------------------------------------------------------------
# 2. BM25 Search
# ---------------------------------------------------------------------------

def tokenize(text: str) -> List[str]:
    """Regex tokenizer matching original notebook: r'[a-z0-9]+(?:-[a-z0-9]+)*'."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def _passes_filter(chunk: Document, filter_spec: Optional[Tuple[str, Any]]) -> bool:
    """Check if a Document chunk passes the (key, value) metadata filter."""
    if filter_spec is None:
        return True
    key, val = filter_spec
    return chunk.metadata.get(key) == val


def get_bm25_retriever(
    filter_spec: Optional[Tuple[str, Any]] = None,
    accessible_doc_ids: Optional[List[str]] = None,
) -> Optional[BM25Retriever]:
    """Get or construct a BM25Retriever with the specified filter and doc access."""
    cache_key = (filter_spec, tuple(sorted(accessible_doc_ids)) if accessible_doc_ids is not None else None)
    if cache_key in _BM25_CACHE:
        return _BM25_CACHE[cache_key]

    chunks = get_all_chunks()
    if accessible_doc_ids is not None:
        allowed = set(accessible_doc_ids)
        chunks = [c for c in chunks if c.metadata.get("doc_id") in allowed]

    filtered = [c for c in chunks if _passes_filter(c, filter_spec)]
    if not filtered:
        if not chunks:
            return None
        filtered = chunks

    retriever = BM25Retriever.from_documents(filtered, preprocess_func=tokenize)
    _BM25_CACHE[cache_key] = retriever
    return retriever


def bm25_search(
    query: str,
    k: int = 4,
    filter_spec: Optional[Tuple[str, Any]] = None,
    accessible_doc_ids: Optional[List[str]] = None,
) -> List[str]:
    """
    BM25 keyword search over cached document chunks.
    Returns list of chunk_ids.
    """
    if accessible_doc_ids is not None and len(accessible_doc_ids) == 0:
        return []

    retriever = get_bm25_retriever(filter_spec, accessible_doc_ids=accessible_doc_ids)
    if retriever is None:
        return []
    retriever.k = k
    docs = retriever.invoke(query)
    return [d.metadata["chunk_id"] for d in docs if "chunk_id" in d.metadata]


# ---------------------------------------------------------------------------
# 3. Reciprocal Rank Fusion (RRF) & Hybrid Search
# ---------------------------------------------------------------------------

def fuse(lists: List[List[str]], k: int = 4, rrf_k: int = RRF_K) -> List[str]:
    """
    Combine multiple ranked lists of chunk IDs using Reciprocal Rank Fusion (RRF).
    score = sum(1 / (rrf_k + rank))
    Deduplicates chunk IDs while preserving highest combined rankings.
    """
    scores: Dict[str, float] = {}
    for ids in lists:
        for rank, cid in enumerate(ids, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return sorted_ids[:k]


def union(lists: List[List[str]]) -> List[str]:
    """Deduplicated union of chunk ID lists preserving order."""
    seen = set()
    result = []
    for ids in lists:
        for cid in ids:
            if cid not in seen:
                seen.add(cid)
                result.append(cid)
    return result


def search(
    query: str,
    retriever: str,
    k: int,
    filter_spec: Optional[Tuple[str, Any]] = None,
    accessible_doc_ids: Optional[List[str]] = None,
) -> List[str]:
    """
    Unified search entry point:
    - 'vector': vector_search only
    - 'bm25': bm25_search only
    - 'hybrid': concurrent vector_search + bm25_search fused via RRF
    """
    if retriever == "vector":
        return vector_search(query, k, filter_spec, accessible_doc_ids=accessible_doc_ids)
    if retriever == "bm25":
        return bm25_search(query, k, filter_spec, accessible_doc_ids=accessible_doc_ids)

    # Concurrent hybrid search with deeper per-retriever pool for multi-document recall
    fetch_k = max(k * 2, 8)
    with ThreadPoolExecutor(max_workers=2) as pool:
        vec_fut = pool.submit(vector_search, query, fetch_k, filter_spec, QDRANT_COLLECTION, None, accessible_doc_ids)
        bm_fut = pool.submit(bm25_search, query, fetch_k, filter_spec, accessible_doc_ids)
        vec_ids = vec_fut.result()
        bm_ids = bm_fut.result()
    return fuse([vec_ids, bm_ids], k)


# ---------------------------------------------------------------------------
# 4. Jina AI Reranker (v3.5)
# ---------------------------------------------------------------------------

def rerank(
    query: str,
    candidate_ids: List[str],
    k: int = 4,
    model: str = JINA_RERANKER_MODEL,
    api_key: Optional[str] = None,
    timeout: float = 15.0,
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Rerank candidate chunks using Jina AI Reranker API.
    """
    if not candidate_ids:
        return [], {"latency_seconds": 0.0, "total_tokens": 0, "scores": {}}

    key = api_key if api_key is not None else (os.getenv("JINA_API_KEY") or JINA_API_KEY)
    if not key:
        logger.warning("JINA_API_KEY is not set. Falling back to unranked candidates.")
        return candidate_ids[:k], {"latency_seconds": 0.0, "total_tokens": 0, "error": "missing_api_key"}

    valid_candidates = []
    documents = []
    for cid in candidate_ids:
        doc = get_chunk(cid)
        if doc and doc.page_content.strip():
            valid_candidates.append(cid)
            documents.append(doc.page_content)

    if not documents:
        return candidate_ids[:k], {"latency_seconds": 0.0, "total_tokens": 0}

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": min(k, len(documents)),
    }

    start_time = time.perf_counter()
    tokens_used = 0
    scores: Dict[str, float] = {}
    reranked_ids: List[str] = []

    for attempt in range(2):
        try:
            response = requests.post(
                JINA_RERANKER_ENDPOINT,
                headers=headers,
                json=payload,
                timeout=timeout,
            )

            if response.status_code == 200:
                data = response.json()
                usage = data.get("usage", {})
                tokens_used = usage.get("total_tokens", 0)

                for item in data.get("results", []):
                    idx = item.get("index")
                    score = item.get("relevance_score", 0.0)
                    if idx is not None and idx < len(valid_candidates):
                        cid = valid_candidates[idx]
                        reranked_ids.append(cid)
                        scores[cid] = score
                break

            elif response.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(1.0)
                continue
            else:
                logger.warning(
                    "Jina Reranker HTTP %d: %s. Falling back to initial candidates.",
                    response.status_code,
                    response.text[:120],
                )
                return candidate_ids[:k], {
                    "latency_seconds": round(time.perf_counter() - start_time, 3),
                    "total_tokens": 0,
                    "error": f"http_{response.status_code}",
                }

        except (requests.Timeout, requests.RequestException) as exc:
            if attempt == 0:
                time.sleep(1.0)
                continue
            logger.warning("Jina Reranker request failed: %s. Falling back.", exc)
            return candidate_ids[:k], {
                "latency_seconds": round(time.perf_counter() - start_time, 3),
                "total_tokens": 0,
                "error": str(exc),
            }

    latency = round(time.perf_counter() - start_time, 3)
    if not reranked_ids:
        reranked_ids = candidate_ids[:k]

    return reranked_ids[:k], {
        "latency_seconds": latency,
        "total_tokens": tokens_used,
        "scores": scores,
    }
