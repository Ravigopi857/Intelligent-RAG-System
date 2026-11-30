r"""
Phase 3 test suite: Retrieval, BM25, RRF, Self-Query, Query Transformations,
Jina Reranker v3.5, and all 6 Ladder Pipeline Configurations.

Run:
    .\.venv\Scripts\python.exe -m pytest tests/test_phase3.py -v
"""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    BASELINE,
    DECOMPOSITION,
    EVERYTHING,
    HYBRID,
    LADDER,
    REFUSAL,
    RERANKER,
    SELF_QUERY,
    Config,
)
from src.pipeline import ask, retrieve
from src.pipeline_steps import (
    SearchPlan,
    decompose,
    generate,
    hyde,
    multi_query,
    plan_year,
    rewrite,
    to_filter,
)
from src.search import (
    bm25_search,
    fuse,
    get_chunk,
    init_chunk_cache,
    rerank,
    search,
    tokenize,
    union,
)


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=True)
def setup_mock_chunks():
    """Seed test chunks into in-memory cache for fast unit tests."""
    test_chunks = [
        Document(
            page_content="Employees receive 20 annual leave days and 10 sick leave days annually.",
            metadata={
                "chunk_id": "company-hr-policy-p1-c0",
                "doc_id": "company-hr-policy",
                "page": 1,
                "year": 2026,
                "latest": True,
            },
        ),
        Document(
            page_content="Pull requests must have at least one approval from a codeowner.",
            metadata={
                "chunk_id": "engineering-standards-p1-c0",
                "doc_id": "engineering-standards",
                "page": 1,
                "year": 2026,
                "latest": True,
            },
        ),
        Document(
            page_content="Mandatory 2FA requires Google Authenticator or YubiKey, SMS is strictly prohibited.",
            metadata={
                "chunk_id": "security-policy-p1-c0",
                "doc_id": "security-policy",
                "page": 1,
                "year": 2026,
                "latest": True,
            },
        ),
        Document(
            page_content="Older archived policy from 2024 with 15 days leave.",
            metadata={
                "chunk_id": "company-hr-policy-p1-c99",
                "doc_id": "company-hr-policy",
                "page": 1,
                "year": 2024,
                "latest": False,
            },
        ),
    ]
    init_chunk_cache(test_chunks)
    return test_chunks


# ---------------------------------------------------------------------------
# 1. Tokenizer and BM25 Tests
# ---------------------------------------------------------------------------

class TestBM25:
    def test_tokenize_regex_preserves_hyphenated_terms(self):
        text = "NovaTech-Solutions uses JWT-based auth and 2FA in 2026."
        tokens = tokenize(text)
        assert "novatech-solutions" in tokens
        assert "jwt-based" in tokens
        assert "2fa" in tokens
        assert "2026" in tokens

    def test_bm25_search_retrieves_matching_chunk(self):
        results = bm25_search("leave days", k=2)
        assert len(results) > 0
        assert any("company-hr-policy" in r for r in results)

    def test_bm25_search_with_filter(self):
        # Filter for latest=True only
        results = bm25_search("leave days", k=5, filter_spec=("latest", True))
        assert "company-hr-policy-p1-c0" in results
        assert "company-hr-policy-p1-c99" not in results


# ---------------------------------------------------------------------------
# 2. RRF and Fusion Tests
# ---------------------------------------------------------------------------

class TestRRF:
    def test_fuse_combines_ranks_correctly(self):
        list1 = ["doc-A", "doc-B", "doc-C"]
        list2 = ["doc-B", "doc-A", "doc-D"]

        # doc-B is rank 2 in list1 (score 1/62) and rank 1 in list2 (score 1/61)
        # doc-A is rank 1 in list1 (score 1/61) and rank 2 in list2 (score 1/62)
        # Sums are equal, so both A and B will be at top
        fused = fuse([list1, list2], k=2)
        assert len(fused) == 2
        assert set(fused) == {"doc-A", "doc-B"}

    def test_fuse_preserves_single_item(self):
        fused = fuse([["doc-X"]], k=1)
        assert fused == ["doc-X"]

    def test_union_deduplicates_and_preserves_order(self):
        lists = [["A", "B"], ["B", "C"], ["A", "D"]]
        result = union(lists)
        assert result == ["A", "B", "C", "D"]


# ---------------------------------------------------------------------------
# 3. Self-Query Metadata Filter Tests
# ---------------------------------------------------------------------------

class TestSelfQuery:
    def test_to_filter_no_year_returns_latest(self):
        assert to_filter(None) == ("latest", True)

    def test_to_filter_valid_year_returns_year_tuple(self):
        assert to_filter(2026) == ("year", 2026)

    def test_to_filter_unknown_year_returns_none(self):
        assert to_filter(1995) is None

    def test_plan_year_fallback_regex(self):
        # Test fallback regex when LLM structured output is not invoked
        year = plan_year("What was the leave policy in 2026?")
        assert year == 2026


# ---------------------------------------------------------------------------
# 4. Query Transformations Tests (Mocked LLM)
# ---------------------------------------------------------------------------

class TestQueryTransformations:
    def test_decompose_returns_lines(self):
        mock_chat = MagicMock()
        mock_chat.invoke.return_value = MagicMock(
            content="1. What is the leave policy?\n2. What is the PR review rule?"
        )
        parts = decompose("What is the leave policy and PR review rule?", chat=mock_chat)
        assert len(parts) == 2
        assert "What is the leave policy?" in parts[0]
        assert "What is the PR review rule?" in parts[1]

    def test_rewrite_returns_concise_query(self):
        mock_chat = MagicMock()
        mock_chat.invoke.return_value = MagicMock(content="leave policy days")
        res = rewrite("Could you please tell me how many days of leave I can take?", chat=mock_chat)
        assert res == "leave policy days"

    def test_multi_query_returns_exactly_three(self):
        mock_chat = MagicMock()
        mock_chat.invoke.return_value = MagicMock(
            content="1. annual leave entitlement\n2. employee vacation days\n3. time off policy"
        )
        res = multi_query("How many vacation days do I get?", chat=mock_chat)
        assert len(res) == 3
        assert "annual leave entitlement" in res[0]

    def test_hyde_generates_hypo_passage(self):
        mock_chat = MagicMock()
        mock_chat.invoke.return_value = MagicMock(
            content="NovaTech employees are granted 20 paid vacation days each calendar year."
        )
        passage = hyde("How many leave days do employees get?", chat=mock_chat)
        assert "20 paid vacation days" in passage


# ---------------------------------------------------------------------------
# 5. Jina Reranker Tests (v3.5)
# ---------------------------------------------------------------------------

class TestJinaReranker:
    def test_rerank_missing_api_key_falls_back_safely(self):
        candidates = ["company-hr-policy-p1-c0", "security-policy-p1-c0"]
        top_ids, metrics = rerank("leave days", candidates, k=1, api_key="")
        assert top_ids == ["company-hr-policy-p1-c0"]
        assert metrics.get("error") == "missing_api_key"

    @patch("requests.post")
    def test_rerank_maps_indexes_correctly(self, mock_post):
        # Mock Jina API returning index 1 as highest relevance
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "model": "jina-reranker-v3.5",
            "usage": {"total_tokens": 120},
            "results": [
                {"index": 1, "relevance_score": 0.95},
                {"index": 0, "relevance_score": 0.20},
            ],
        }
        mock_post.return_value = mock_response

        candidates = ["company-hr-policy-p1-c0", "engineering-standards-p1-c0"]
        reranked, metrics = rerank(
            "PR review rules",
            candidates,
            k=2,
            api_key="mock-key",
        )

        assert reranked[0] == "engineering-standards-p1-c0"
        assert reranked[1] == "company-hr-policy-p1-c0"
        assert metrics["total_tokens"] == 120
        assert metrics["scores"]["engineering-standards-p1-c0"] == 0.95

    @patch("requests.post")
    def test_rerank_handles_http_errors_gracefully(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_post.return_value = mock_response

        candidates = ["company-hr-policy-p1-c0", "security-policy-p1-c0"]
        reranked, metrics = rerank("query", candidates, k=1, api_key="test-key")
        # Graceful fallback to initial candidates
        assert reranked == ["company-hr-policy-p1-c0"]
        assert "error" in metrics


# ---------------------------------------------------------------------------
# 6. Six Ladder Configurations Tests
# ---------------------------------------------------------------------------

class TestLadderConfigurations:
    def test_all_six_configurations_defined(self):
        assert len(LADDER) == 6
        names = [c.name for c in LADDER]
        assert names == ["baseline", "+hybrid", "+self-query", "+decomposition", "+reranker", "everything"]

    def test_reranker_only_on_levels_5_and_6(self):
        assert BASELINE.rerank is None
        assert HYBRID.rerank is None
        assert SELF_QUERY.rerank is None
        assert DECOMPOSITION.rerank is None
        assert RERANKER.rerank == "jina"
        assert EVERYTHING.rerank == "jina"

    @patch("src.pipeline.search")
    @patch("src.pipeline.rerank")
    def test_retrieve_does_not_call_rerank_on_baseline(self, mock_rerank, mock_search):
        mock_search.return_value = ["company-hr-policy-p1-c0"]
        ids, trace = retrieve("leave days", BASELINE)
        mock_rerank.assert_not_called()
        assert ids == ["company-hr-policy-p1-c0"]

    @patch("src.pipeline.search")
    @patch("src.pipeline.rerank")
    @patch("src.pipeline.decompose")
    @patch("src.pipeline.plan_year")
    def test_retrieve_calls_rerank_on_level_5(self, mock_plan, mock_decompose, mock_rerank, mock_search):
        mock_decompose.return_value = ["security 2FA"]
        mock_plan.return_value = 2026
        mock_search.return_value = ["company-hr-policy-p1-c0", "security-policy-p1-c0"]
        mock_rerank.return_value = (["security-policy-p1-c0"], {"total_tokens": 50})

        ids, trace = retrieve("security 2FA", RERANKER)
        mock_rerank.assert_called_once()
        assert ids == ["security-policy-p1-c0"]


# ---------------------------------------------------------------------------
# 7. Answer Generation Tests
# ---------------------------------------------------------------------------

class TestAnswerGeneration:
    def test_generate_empty_ids_returns_refusal(self):
        assert generate("unknown question", []) == REFUSAL

    def test_generate_formats_sources_and_citations(self):
        mock_chat = MagicMock()
        mock_chat.invoke.return_value = MagicMock(
            content="Employees receive 20 days annual leave [1]."
        )
        ans = generate(
            "How many leave days do employees get?",
            ["company-hr-policy-p1-c0"],
            chat=mock_chat,
        )
        assert "[1]" in ans
        assert "20 days annual leave" in ans
