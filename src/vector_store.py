"""Qdrant Cloud vector store: collection management, embedding, upsert, and retrieval."""

import hashlib
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
    PayloadSchemaType,
)

from src.config import (
    EMBEDDING_DIM,
    GEMINI_EMBEDDING_MODEL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Client helpers
# ---------------------------------------------------------------------------

def get_qdrant_client() -> QdrantClient:
    """
    Create a Qdrant Cloud client using credentials from environment variables.
    Always uses Qdrant Cloud — never falls back to local storage.
    """
    if not QDRANT_URL:
        raise EnvironmentError(
            "QDRANT_URL is not set in .env. "
            "Set it to your Qdrant Cloud cluster URL."
        )
    if not QDRANT_API_KEY:
        raise EnvironmentError(
            "QDRANT_API_KEY is not set in .env. "
            "Set it to your Qdrant Cloud API key."
        )

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        check_compatibility=False,  # suppresses version-mismatch warnings
        timeout=60,
    )
    logger.info("Qdrant Cloud client initialised (URL: %s***)", QDRANT_URL[:30])
    return client


def _get_genai_client() -> genai.Client:
    """Create a Google GenAI client using the GEMINI_API_KEY from the environment."""
    import os
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY is not set in .env.")
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# Collection management
# ---------------------------------------------------------------------------

def ensure_collection(
    client: QdrantClient,
    collection_name: str = QDRANT_COLLECTION,
    dim: int = EMBEDDING_DIM,
) -> None:
    """
    Create the Qdrant collection if it does not already exist.
    Uses cosine distance and the configured embedding dimension (3072).
    Does NOT delete an existing collection.
    """
    existing = [c.name for c in client.get_collections().collections]
    if collection_name in existing:
        logger.info("Collection '%s' already exists — skipping creation.", collection_name)
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    logger.info(
        "Created collection '%s' with dim=%d, distance=COSINE.",
        collection_name,
        dim,
    )


def create_payload_indexes(
    client: QdrantClient,
    collection_name: str = QDRANT_COLLECTION,
) -> None:
    """
    Add payload indexes on doc_id, year, and latest for fast filtered search.
    Safe to call multiple times — Qdrant ignores duplicate index requests.
    """
    indexes: List[Tuple[str, Any]] = [
        ("doc_id", PayloadSchemaType.KEYWORD),
        ("year", PayloadSchemaType.INTEGER),
        ("latest", PayloadSchemaType.BOOL),
        ("chunk_id", PayloadSchemaType.KEYWORD),
    ]
    for field, schema in indexes:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=schema,
            )
            logger.debug("Index ensured on field '%s'.", field)
        except Exception as e:
            logger.warning("Could not create index for '%s': %s", field, e)


def get_collection_info(
    client: QdrantClient,
    collection_name: str = QDRANT_COLLECTION,
) -> Dict[str, Any]:
    """Return a dict with point count and collection configuration."""
    info = client.get_collection(collection_name)
    count = client.count(collection_name).count
    return {
        "collection": collection_name,
        "count": count,
        "status": info.status,
        "vector_size": info.config.params.vectors.size,
        "distance": str(info.config.params.vectors.distance),
    }


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def _chunk_id_to_point_id(chunk_id: str) -> str:
    """
    Convert a stable string chunk_id into a UUID for Qdrant.
    Uses uuid5 (deterministic) so the same chunk always maps to the same point ID.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def embed_texts(
    texts: List[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 50,
    max_retries: int = 5,
) -> List[List[float]]:
    """
    Embed a list of texts using models/gemini-embedding-001.

    Args:
        texts:      Raw text strings to embed.
        task_type:  "RETRIEVAL_DOCUMENT" for indexing, "RETRIEVAL_QUERY" for querying.
        batch_size: Maximum texts per API call (Gemini limit ~100).
        max_retries: Retry count on 429 / transient errors.

    Returns:
        List of float vectors, each of length EMBEDDING_DIM (3072).
    """
    genai_client = _get_genai_client()
    all_vectors: List[List[float]] = []

    for batch_start in range(0, len(texts), batch_size):
        batch = texts[batch_start: batch_start + batch_size]
        attempt = 0
        while attempt < max_retries:
            try:
                result = genai_client.models.embed_content(
                    model=GEMINI_EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                vectors = [list(emb.values) for emb in result.embeddings]

                # Validate dimension
                for i, vec in enumerate(vectors):
                    if len(vec) != EMBEDDING_DIM:
                        raise ValueError(
                            f"Embedding dim mismatch: expected {EMBEDDING_DIM}, "
                            f"got {len(vec)} for text index {batch_start + i}."
                        )

                all_vectors.extend(vectors)
                logger.debug(
                    "Embedded batch %d-%d (%d texts).",
                    batch_start,
                    batch_start + len(batch) - 1,
                    len(batch),
                )
                break  # success

            except Exception as exc:
                attempt += 1
                err_str = str(exc).lower()
                if "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str:
                    wait = 2 ** attempt
                    logger.warning(
                        "Rate limit hit on batch %d. Retrying in %ds (attempt %d/%d).",
                        batch_start,
                        wait,
                        attempt,
                        max_retries,
                    )
                    time.sleep(wait)
                elif attempt >= max_retries:
                    raise RuntimeError(
                        f"Embedding failed after {max_retries} retries: {exc}"
                    ) from exc
                else:
                    raise

    return all_vectors


def embed_chunks(chunks: List[Document]) -> List[List[float]]:
    """Embed a list of Document chunks (uses RETRIEVAL_DOCUMENT task type)."""
    texts = [c.page_content for c in chunks]
    return embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")


def embed_query(query: str) -> List[float]:
    """Embed a single query string (uses RETRIEVAL_QUERY task type)."""
    vectors = embed_texts([query], task_type="RETRIEVAL_QUERY")
    return vectors[0]


# ---------------------------------------------------------------------------
# Upsert / Delete
# ---------------------------------------------------------------------------

def upsert_chunks(
    client: QdrantClient,
    chunks: List[Document],
    vectors: List[List[float]],
    collection_name: str = QDRANT_COLLECTION,
    batch_size: int = 100,
) -> int:
    """
    Upsert chunks with their vectors into Qdrant.

    Returns:
        Total number of points upserted.
    """
    if len(chunks) != len(vectors):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks but {len(vectors)} vectors."
        )

    points: List[PointStruct] = []
    for chunk, vector in zip(chunks, vectors):
        chunk_id: str = chunk.metadata.get("chunk_id", chunk.id or "unknown")
        point_id = _chunk_id_to_point_id(chunk_id)

        payload = {
            "chunk_id": chunk_id,
            "doc_id": chunk.metadata.get("doc_id", ""),
            "source": chunk.metadata.get("source", ""),
            "page": chunk.metadata.get("page", 1),
            "chunk_index": chunk.metadata.get("chunk_index", 0),
            "n_tokens": chunk.metadata.get("n_tokens", 0),
            "year": chunk.metadata.get("year", 2026),
            "version": chunk.metadata.get("version", "1.0"),
            "latest": chunk.metadata.get("latest", True),
            "file_type": chunk.metadata.get("file_type", ""),
            "text": chunk.page_content,  # stored for retrieval without re-fetch
        }
        points.append(PointStruct(id=point_id, vector=vector, payload=payload))

    # Upsert in batches
    total = 0
    for i in range(0, len(points), batch_size):
        batch = points[i: i + batch_size]
        client.upsert(collection_name=collection_name, points=batch)
        total += len(batch)
        logger.info(
            "Upserted %d/%d points into '%s'.",
            total,
            len(points),
            collection_name,
        )

    return total


def delete_document(
    client: QdrantClient,
    doc_id: str,
    collection_name: str = QDRANT_COLLECTION,
) -> int:
    """
    Delete all Qdrant points belonging to a specific doc_id.

    Returns:
        Number of points deleted (approximate — Qdrant count after filter).
    """
    before = client.count(
        collection_name,
        count_filter=Filter(
            must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
        ),
    ).count

    client.delete(
        collection_name=collection_name,
        points_selector=Filter(
            must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
        ),
    )
    logger.info("Deleted %d points for doc_id='%s'.", before, doc_id)
    return before


def replace_document(
    client: QdrantClient,
    doc_id: str,
    new_chunks: List[Document],
    collection_name: str = QDRANT_COLLECTION,
) -> int:
    """
    Replace all chunks of an existing document with fresh chunks.
    Steps: delete old points → embed new chunks → upsert new points.

    Returns:
        Number of new points inserted.
    """
    logger.info("Replacing document '%s' in '%s'.", doc_id, collection_name)
    deleted = delete_document(client, doc_id, collection_name)
    logger.info("Deleted %d old points for '%s'.", deleted, doc_id)

    vectors = embed_chunks(new_chunks)
    inserted = upsert_chunks(client, new_chunks, vectors, collection_name)
    logger.info("Inserted %d new points for '%s'.", inserted, doc_id)
    return inserted


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_ingestion(
    client: QdrantClient,
    expected_chunk_ids: List[str],
    collection_name: str = QDRANT_COLLECTION,
) -> Dict[str, Any]:
    """
    Spot-check that specific chunk_ids are present in Qdrant.

    Returns:
        Dict with 'found', 'missing', and 'pass' keys.
    """
    missing = []
    for chunk_id in expected_chunk_ids:
        point_id = _chunk_id_to_point_id(chunk_id)
        results = client.retrieve(
            collection_name=collection_name,
            ids=[point_id],
            with_payload=True,
        )
        if not results:
            missing.append(chunk_id)

    return {
        "checked": len(expected_chunk_ids),
        "found": len(expected_chunk_ids) - len(missing),
        "missing": missing,
        "pass": len(missing) == 0,
    }


def scroll_all_chunks(
    client: QdrantClient,
    collection_name: str = QDRANT_COLLECTION,
    batch_size: int = 200,
) -> List[Document]:
    """
    Scroll all stored chunk payloads from Qdrant Cloud as LangChain Documents.
    Used to hydrate BM25 and citation caches on ephemeral filesystems (e.g., Render).
    """
    docs: List[Document] = []
    offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for pt in points:
            payload = pt.payload or {}
            text = payload.get("text", "")
            cid = payload.get("chunk_id")
            if text and cid:
                meta = {k: v for k, v in payload.items() if k != "text"}
                docs.append(Document(page_content=text, metadata=meta, id=cid))
        if next_offset is None or not points:
            break
        offset = next_offset

    return docs


def save_manifest(
    chunks: List[Document],
    collection_name: str = QDRANT_COLLECTION,
    output_path: Path = Path("data/processed/ingestion_manifest.json"),
) -> Path:
    """
    Save an ingestion manifest with collection metadata, chunk IDs, and counts.
    """
    chunks_per_doc: Dict[str, int] = {}
    chunk_ids: List[str] = []

    for chunk in chunks:
        doc_id = chunk.metadata.get("doc_id", "unknown")
        chunk_id = chunk.metadata.get("chunk_id", "")
        chunks_per_doc[doc_id] = chunks_per_doc.get(doc_id, 0) + 1
        chunk_ids.append(chunk_id)

    manifest = {
        "collection": collection_name,
        "embedding_model": GEMINI_EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "total_chunks": len(chunks),
        "chunks_per_doc": chunks_per_doc,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "chunk_ids": chunk_ids,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Manifest saved to '%s'.", output_path)
    return output_path

