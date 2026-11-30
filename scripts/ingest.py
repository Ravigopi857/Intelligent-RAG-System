r"""
Standalone ingestion script for Phase 2.

Usage:
    .\.venv\Scripts\python.exe scripts/ingest.py

Loads all source documents from data/raw/, chunks them, embeds with Gemini,
upserts into Qdrant Cloud, and saves a manifest to data/processed/.
"""

import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import QDRANT_COLLECTION
from src.document_loader import load_documents
from src.chunker import chunk_documents
from src.vector_store import (
    get_qdrant_client,
    ensure_collection,
    create_payload_indexes,
    embed_chunks,
    upsert_chunks,
    get_collection_info,
    verify_ingestion,
    save_manifest,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ingest")


def run_ingestion(collection_name: str = QDRANT_COLLECTION) -> None:
    print("\n" + "=" * 60)
    print("  Advanced-RAG-Gemini  —  Phase 2 Ingestion")
    print("=" * 60)

    # Step 1: Load documents
    print("\n[1/6] Loading source documents …")
    pages = load_documents("data/raw")
    print(f"      Loaded {len(pages)} pages from {len({p.metadata['doc_id'] for p in pages})} documents.")

    # Step 2: Chunk
    print("\n[2/6] Chunking documents …")
    chunks = chunk_documents(pages)
    print(f"      Generated {len(chunks)} chunks.")
    for doc_id, count in sorted(
        {c.metadata["doc_id"]: 0 for c in chunks}.items()
    ):
        n = sum(1 for c in chunks if c.metadata["doc_id"] == doc_id)
        print(f"        • {doc_id}: {n} chunks")

    # Step 3: Qdrant collection
    print("\n[3/6] Ensuring Qdrant Cloud collection …")
    client = get_qdrant_client()
    ensure_collection(client, collection_name)
    create_payload_indexes(client, collection_name)
    info_before = get_collection_info(client, collection_name)
    print(f"      Collection '{collection_name}': {info_before['count']} points before ingestion.")

    # Step 4: Embed
    print(f"\n[4/6] Embedding {len(chunks)} chunks with Gemini (this may take a minute) …")
    vectors = embed_chunks(chunks)
    print(f"      Embedding complete. Sample dim: {len(vectors[0])}")

    # Step 5: Upsert
    print("\n[5/6] Upserting chunks into Qdrant Cloud …")
    total = upsert_chunks(client, chunks, vectors, collection_name)
    print(f"      Upserted {total} points.")

    # Step 6: Verify
    print("\n[6/6] Verifying ingestion …")
    info_after = get_collection_info(client, collection_name)
    print(f"      Collection now has {info_after['count']} points.")

    # Spot-check one chunk per document type
    spot_ids = [
        chunks[0].metadata["chunk_id"],   # first chunk of first doc
        chunks[-1].metadata["chunk_id"],  # last chunk of last doc
    ]
    # Add one mid-point chunk if available
    if len(chunks) > 2:
        spot_ids.append(chunks[len(chunks) // 2].metadata["chunk_id"])

    verify_result = verify_ingestion(client, spot_ids, collection_name)
    status = "✓ PASS" if verify_result["pass"] else "✗ FAIL"
    print(f"      Spot-check ({len(spot_ids)} chunk IDs): {status}")
    if not verify_result["pass"]:
        print(f"      Missing: {verify_result['missing']}")

    # Save manifest
    manifest_path = save_manifest(chunks, collection_name)
    print(f"\n      Manifest saved → {manifest_path}")

    print("\n" + "=" * 60)
    print(f"  Phase 2 Ingestion COMPLETE — {len(chunks)} chunks in Qdrant Cloud")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_ingestion()

