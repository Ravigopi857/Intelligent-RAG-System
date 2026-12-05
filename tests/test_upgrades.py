"""
Focused tests for Groq LLM migration, document ingestion/cache, MongoDB retry logic,
and conversational/synonym retrieval behavior.
"""

from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from langchain_groq import ChatGroq
from pymongo.errors import AutoReconnect, DuplicateKeyError

import src.pipeline_steps as ps
from src.auth.database import run_with_mongo_retry
from src.chunker import chunk_documents
from src.document_loader import load_file
from src.search import get_chunk, register_chunks_in_cache, remove_doc_from_cache
from src.ui.views_docs import _sanitize_doc_id


def test_get_chat_model_uses_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_key")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    ps._CHAT_MODEL = None
    try:
        model = ps.get_chat_model()
        assert isinstance(model, ChatGroq)
        assert model.model_name == "llama-3.3-70b-versatile"
    finally:
        ps._CHAT_MODEL = None


def test_get_chat_model_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    ps._CHAT_MODEL = None
    with pytest.raises(EnvironmentError, match="GROQ_API_KEY"):
        ps.get_chat_model()


def test_mongo_retry_recovers_from_transient_error():
    attempts = {"count": 0}

    def flaky_op():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise AutoReconnect("connection closed")
        return "ok"

    with patch("src.auth.database.reset_client") as mock_reset:
        res = run_with_mongo_retry(flaky_op, max_retries=2)
    assert res == "ok"
    assert attempts["count"] == 2
    mock_reset.assert_called_once()


def test_mongo_retry_sanitizes_persistent_failure():
    def broken_op():
        raise AutoReconnect("mongodb+srv://secret:pass@cluster.mongodb.net connection closed")

    with patch("src.auth.database.reset_client"):
        with pytest.raises(ConnectionError) as exc_info:
            run_with_mongo_retry(broken_op, max_retries=1)
    assert "mongodb+srv" not in str(exc_info.value)
    assert "temporarily unavailable" in str(exc_info.value).lower()


def test_mongo_retry_does_not_retry_value_or_duplicate_errors():
    attempts = {"count": 0}

    def dup_op():
        attempts["count"] += 1
        raise DuplicateKeyError("dup")

    with pytest.raises(DuplicateKeyError):
        run_with_mongo_retry(dup_op, max_retries=2)
    assert attempts["count"] == 1


def test_txt_and_pdf_ingestion_and_cache_roundtrip(tmp_path: Path):
    # 1. TXT ingestion
    txt_file = tmp_path / "custom_notes.txt"
    txt_file.write_text("Project Apollo launches on 15 October 2026 with a 99.9% SLA.", encoding="utf-8")
    txt_pages = load_file(txt_file)
    assert len(txt_pages) == 1
    txt_chunks = chunk_documents(txt_pages)
    doc_id = _sanitize_doc_id(txt_file.name, "user123456")
    for idx, c in enumerate(txt_chunks):
        c.metadata["doc_id"] = doc_id
        c.metadata["source"] = txt_file.name
        c.metadata["chunk_id"] = f"{doc_id}-p1-c{idx}"

    register_chunks_in_cache(txt_chunks)
    fetched = get_chunk(txt_chunks[0].metadata["chunk_id"])
    assert fetched is not None
    assert "Project Apollo" in fetched.page_content
    remove_doc_from_cache(doc_id)

    # 2. PDF ingestion
    pdf_file = tmp_path / "custom_guide.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Custom PDF Policy: Employees receive 5 wellness days annually.")
    pdf.save(str(pdf_file))
    pdf.close()

    pdf_pages = load_file(pdf_file)
    assert len(pdf_pages) == 1
    assert "wellness days" in pdf_pages[0].page_content


def test_chunker_uses_offline_tiktoken_without_hf_cache():
    import src.chunker as chunker

    chunker.count_tokens.cache_clear()
    with patch("src.chunker._get_tokenizer", return_value=None):
        tokens = chunker.count_tokens("Render cloud deployment readiness check without local HF cache.")
    assert tokens > 0
    chunker.count_tokens.cache_clear()


def test_qdrant_bm25_cache_recovery_and_rbac_isolation(tmp_path):
    from unittest.mock import MagicMock
    from langchain_core.documents import Document
    import src.search as search

    # Simulate ephemeral filesystem where data/uploads does not exist
    empty_uploads = tmp_path / "missing_uploads"
    base_doc = Document(
        page_content="Standard company HR policy covers 24 annual leave days.",
        metadata={"doc_id": "company-hr-policy", "chunk_id": "company-hr-policy-p1-c0", "page": 1},
    )
    qdrant_uploaded_private = Document(
        page_content="Confidential Project Orion budget is $500k managed by Alice.",
        metadata={"doc_id": "orion-user1", "chunk_id": "orion-user1-p1-c0", "page": 1, "source": "orion.pdf"},
    )
    qdrant_duplicate_base = Document(
        page_content="Duplicate base chunk should be skipped.",
        metadata={"doc_id": "company-hr-policy", "chunk_id": "company-hr-policy-p1-c0", "page": 1},
    )

    mock_col = MagicMock()
    mock_col.find.return_value = [
        {"doc_id": "orion-user1", "owner_id": "user1", "visibility": "private", "display_name": "orion.pdf"}
    ]

    with patch.object(search, "UPLOADS_DIR", empty_uploads), \
         patch("src.document_loader.load_documents", return_value=[base_doc]), \
         patch("src.chunker.chunk_documents", return_value=[base_doc]), \
         patch("src.search.get_client", return_value=MagicMock()), \
         patch("src.vector_store.scroll_all_chunks", return_value=[qdrant_uploaded_private, qdrant_duplicate_base]), \
         patch("src.auth.database.get_document_metadata_col", return_value=mock_col):
        search.init_chunk_cache()

    all_chunks = search.get_all_chunks()
    chunk_ids = [c.metadata["chunk_id"] for c in all_chunks]

    # No duplicate base chunk; uploaded Qdrant chunk recovered with metadata
    assert chunk_ids.count("company-hr-policy-p1-c0") == 1
    assert "orion-user1-p1-c0" in chunk_ids
    recovered = search.get_chunk("orion-user1-p1-c0")
    assert recovered is not None
    assert recovered.metadata["owner_id"] == "user1"
    assert recovered.metadata["visibility"] == "private"

    # RBAC isolation on BM25 search:
    # Admin (None) and owner (accessible includes orion-user1) can retrieve it; Viewer cannot
    admin_hits = search.bm25_search("Project Orion budget", k=4, accessible_doc_ids=None)
    viewer_hits = search.bm25_search("Project Orion budget", k=4, accessible_doc_ids=["company-hr-policy"])
    assert "orion-user1-p1-c0" in admin_hits
    assert "orion-user1-p1-c0" not in viewer_hits


