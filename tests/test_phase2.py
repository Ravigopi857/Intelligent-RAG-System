r"""
Phase 2 test suite: document loading, chunking, embedding, and Qdrant operations.

Uses Google/Gemini tokenization and embedding models.
IMPORTANT: Destructive Qdrant tests use a temporary collection ('test_phase2_temp')
and never touch the production 'advanced_rag_documents' collection.

Run:
    .\.venv\Scripts\python.exe -m pytest tests/test_phase2.py -v
"""

import os
import sys
import uuid
from pathlib import Path

import pytest

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import EDITIONS, EMBEDDING_DIM, GEMINI_EMBEDDING_MODEL, QDRANT_COLLECTION
from src.document_loader import load_documents, load_pdf, load_txt, normalize_doc_id
from src.chunker import chunk_documents, count_tokens

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR = Path("data/raw")
PDF_PATH = DATA_DIR / "pdfs" / "RAG Architect.pdf"
TXT_PATH = DATA_DIR / "text" / "company_hr_policy.txt"
TEST_COLLECTION = "test_phase2_temp"


# ---------------------------------------------------------------------------
# 1. PDF extraction
# ---------------------------------------------------------------------------

class TestPDFExtraction:
    def test_pdf_loads_expected_pages(self):
        pages = load_pdf(PDF_PATH)
        assert len(pages) == 8, f"Expected 8 PDF pages, got {len(pages)}"

    def test_pdf_page1_is_blank_or_sparse(self):
        pages = load_pdf(PDF_PATH)
        assert pages[0].metadata["page"] == 1
        assert len(pages[0].page_content.strip()) < 50, "Page 1 should be blank or near-blank"

    def test_pdf_doc_id_correct(self):
        pages = load_pdf(PDF_PATH)
        for page in pages:
            assert page.metadata["doc_id"] == "rag-architect-pdf"

    def test_pdf_metadata_fields(self):
        pages = load_pdf(PDF_PATH)
        required = {"doc_id", "source", "page", "year", "version", "latest", "file_type"}
        for page in pages:
            assert required.issubset(page.metadata.keys()), f"Missing keys in: {page.metadata}"

    def test_pdf_file_type(self):
        pages = load_pdf(PDF_PATH)
        for page in pages:
            assert page.metadata["file_type"] == "pdf"


# ---------------------------------------------------------------------------
# 2. TXT extraction
# ---------------------------------------------------------------------------

class TestTXTExtraction:
    def test_txt_loads_single_page(self):
        docs = load_txt(TXT_PATH)
        assert len(docs) == 1

    def test_txt_doc_id_matches_edition(self):
        docs = load_txt(TXT_PATH)
        assert docs[0].metadata["doc_id"] == "company-hr-policy"

    def test_txt_metadata_fields(self):
        docs = load_txt(TXT_PATH)
        required = {"doc_id", "source", "page", "year", "version", "latest", "file_type"}
        assert required.issubset(docs[0].metadata.keys())

    def test_txt_content_not_empty(self):
        docs = load_txt(TXT_PATH)
        assert len(docs[0].page_content.strip()) > 0

    def test_txt_year_and_version_from_editions(self):
        docs = load_txt(TXT_PATH)
        meta = docs[0].metadata
        expected = EDITIONS["company-hr-policy"]
        assert meta["year"] == expected["year"]
        assert meta["version"] == expected["version"]
        assert meta["latest"] == expected["latest"]


# ---------------------------------------------------------------------------
# 3. Full document load
# ---------------------------------------------------------------------------

class TestLoadDocuments:
    def test_all_six_documents_loaded(self):
        pages = load_documents(DATA_DIR)
        doc_ids = {p.metadata["doc_id"] for p in pages}
        expected = set(EDITIONS.keys())
        assert expected == doc_ids, f"Doc ID mismatch: {expected ^ doc_ids}"

    def test_total_pages_correct(self):
        pages = load_documents(DATA_DIR)
        assert len(pages) == 13, f"Expected 13 pages, got {len(pages)}"


# ---------------------------------------------------------------------------
# 4. Chunking configuration (Google/Gemini token counting)
# ---------------------------------------------------------------------------

class TestChunkingConfig:
    @pytest.fixture(scope="class")
    def chunks(self):
        pages = load_documents(DATA_DIR)
        return chunk_documents(pages)

    def test_total_chunks(self, chunks):
        # 27 chunks generated with Google Gemma/Gemini 500-token tokenizer
        assert len(chunks) == 27, f"Expected 27 chunks, got {len(chunks)}"

    def test_max_token_limit(self, chunks):
        over = [c for c in chunks if count_tokens(c.page_content) > 500]
        assert len(over) == 0, f"{len(over)} chunks exceed 500-token limit"

    def test_chunk_ids_assigned(self, chunks):
        for c in chunks:
            assert "chunk_id" in c.metadata
            assert c.metadata["chunk_id"] != ""

    def test_chunk_id_format(self, chunks):
        import re
        pattern = re.compile(r"^[\w-]+-p\d+-c\d+$")
        for c in chunks:
            cid = c.metadata["chunk_id"]
            assert pattern.match(cid), f"Invalid chunk_id format: '{cid}'"

    def test_chunk_ids_unique(self, chunks):
        ids = [c.metadata["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids)), "Duplicate chunk IDs detected"

    def test_n_tokens_recorded(self, chunks):
        for c in chunks:
            assert "n_tokens" in c.metadata
            assert c.metadata["n_tokens"] > 0

    def test_all_metadata_fields_present(self, chunks):
        required = {"doc_id", "source", "page", "year", "version", "latest",
                    "chunk_id", "chunk_index", "n_tokens", "file_type"}
        for c in chunks:
            assert required.issubset(c.metadata.keys()), (
                f"Missing metadata keys in chunk '{c.metadata.get('chunk_id')}': "
                f"{required - set(c.metadata.keys())}"
            )


# ---------------------------------------------------------------------------
# 5. Metadata correctness
# ---------------------------------------------------------------------------

class TestMetadataCorrectness:
    @pytest.fixture(scope="class")
    def chunks(self):
        pages = load_documents(DATA_DIR)
        return chunk_documents(pages)

    def test_editions_match_config(self, chunks):
        for c in chunks:
            doc_id = c.metadata["doc_id"]
            if doc_id in EDITIONS:
                expected = EDITIONS[doc_id]
                assert c.metadata["year"] == expected["year"], (
                    f"{doc_id}: year mismatch"
                )
                assert c.metadata["version"] == expected["version"], (
                    f"{doc_id}: version mismatch"
                )
                assert c.metadata["latest"] == expected["latest"], (
                    f"{doc_id}: latest mismatch"
                )

    def test_no_unknown_doc_ids(self, chunks):
        known = set(EDITIONS.keys())
        for c in chunks:
            assert c.metadata["doc_id"] in known, (
                f"Unknown doc_id: '{c.metadata['doc_id']}'"
            )


# ---------------------------------------------------------------------------
# 6. Embedding dimensions (Gemini 3072 dims)
# ---------------------------------------------------------------------------

class TestEmbeddingDimensions:
    def test_single_embed_returns_correct_dim(self):
        from src.vector_store import embed_texts
        vecs = embed_texts(["Test embedding for dimension validation."], task_type="RETRIEVAL_QUERY")
        assert len(vecs) == 1
        assert len(vecs[0]) == EMBEDDING_DIM, (
            f"Expected {EMBEDDING_DIM} dims, got {len(vecs[0])}"
        )

    def test_batch_embed_returns_correct_count(self):
        from src.vector_store import embed_texts
        texts = ["First test sentence.", "Second test sentence.", "Third test sentence."]
        vecs = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
        assert len(vecs) == len(texts)
        for v in vecs:
            assert len(v) == EMBEDDING_DIM


# ---------------------------------------------------------------------------
# 7. Qdrant insert / retrieve / delete (temp collection)
# ---------------------------------------------------------------------------

class TestQdrantOperations:
    @pytest.fixture(scope="class")
    def qdrant_client(self):
        from src.vector_store import get_qdrant_client
        return get_qdrant_client()

    @pytest.fixture(scope="class", autouse=True)
    def temp_collection(self, qdrant_client):
        """Create temp collection before tests; delete it after."""
        from src.vector_store import ensure_collection, create_payload_indexes
        from qdrant_client.models import VectorParams, Distance

        existing = [c.name for c in qdrant_client.get_collections().collections]
        if TEST_COLLECTION in existing:
            qdrant_client.delete_collection(TEST_COLLECTION)
        qdrant_client.create_collection(
            collection_name=TEST_COLLECTION,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        create_payload_indexes(qdrant_client, TEST_COLLECTION)
        yield
        try:
            qdrant_client.delete_collection(TEST_COLLECTION)
        except Exception:
            pass

    def test_upsert_and_retrieve(self, qdrant_client):
        from src.vector_store import embed_texts, upsert_chunks, verify_ingestion
        from langchain_core.documents import Document

        chunk = Document(
            page_content="Qdrant upsert test chunk for Phase 2 verification.",
            metadata={
                "chunk_id": "test-doc-p1-c0",
                "doc_id": "test-doc",
                "source": "test.txt",
                "page": 1,
                "chunk_index": 0,
                "n_tokens": 10,
                "year": 2026,
                "version": "1.0",
                "latest": True,
                "file_type": "txt",
            },
            id="test-doc-p1-c0",
        )
        vecs = embed_texts([chunk.page_content], task_type="RETRIEVAL_DOCUMENT")
        upsert_chunks(qdrant_client, [chunk], vecs, collection_name=TEST_COLLECTION)

        result = verify_ingestion(qdrant_client, ["test-doc-p1-c0"], collection_name=TEST_COLLECTION)
        assert result["pass"], f"Chunk not found after upsert: {result}"

    def test_delete_document(self, qdrant_client):
        from src.vector_store import delete_document
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        count_before = qdrant_client.count(
            TEST_COLLECTION,
            count_filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value="test-doc"))]
            ),
        ).count
        assert count_before >= 1

        delete_document(qdrant_client, "test-doc", collection_name=TEST_COLLECTION)

        count_after = qdrant_client.count(
            TEST_COLLECTION,
            count_filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value="test-doc"))]
            ),
        ).count
        assert count_after == 0, "Points not deleted"

    def test_no_production_collection_touched(self, qdrant_client):
        assert TEST_COLLECTION != QDRANT_COLLECTION


# ---------------------------------------------------------------------------
# 8. Idempotency (no duplicates on re-upsert)
# ---------------------------------------------------------------------------

class TestIdempotency:
    def test_upsert_same_chunk_twice_no_duplicates(self):
        from src.vector_store import get_qdrant_client, embed_texts, upsert_chunks
        from langchain_core.documents import Document
        from qdrant_client.models import VectorParams, Distance

        client = get_qdrant_client()
        idem_col = "test_phase2_idempotency"

        try:
            existing = [c.name for c in client.get_collections().collections]
            if idem_col in existing:
                client.delete_collection(idem_col)
            client.create_collection(
                collection_name=idem_col,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            )

            chunk = Document(
                page_content="Idempotency test chunk.",
                metadata={
                    "chunk_id": "idem-doc-p1-c0",
                    "doc_id": "idem-doc",
                    "source": "idem.txt",
                    "page": 1,
                    "chunk_index": 0,
                    "n_tokens": 4,
                    "year": 2026,
                    "version": "1.0",
                    "latest": True,
                    "file_type": "txt",
                },
                id="idem-doc-p1-c0",
            )
            vec = embed_texts([chunk.page_content], task_type="RETRIEVAL_DOCUMENT")

            upsert_chunks(client, [chunk], vec, collection_name=idem_col)
            upsert_chunks(client, [chunk], vec, collection_name=idem_col)

            count = client.count(idem_col).count
            assert count == 1, f"Expected 1 point after double upsert, got {count}"
        finally:
            try:
                client.delete_collection(idem_col)
            except Exception:
                pass
