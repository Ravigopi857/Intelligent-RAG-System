r"""
Phase 4 test suite: Evaluator (Ranx & Refusals), Benchmark Runner,
and Document Management helpers.

Run:
    .\.venv\Scripts\python.exe -m pytest tests/test_phase4.py -v
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_ladder import get_config_by_name
from src.config import BASELINE, LADDER, REFUSAL, Config
from src.evaluator import (
    build_qrels,
    build_run,
    compute_fast_quality_metrics,
    evaluate_refusals,
    evaluate_retrieval,
    found_all,
    get_pieces,
    holds,
    load_golden_dataset,
    run_configuration_evaluation,
)
from src.search import init_chunk_cache


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=True)
def setup_eval_chunks():
    test_chunks = [
        Document(
            page_content="Full-time employees are entitled to 24 days of paid annual leave per calendar year.",
            metadata={
                "chunk_id": "company-hr-policy-p1-c0",
                "doc_id": "company-hr-policy",
                "page": 1,
                "year": 2026,
                "latest": True,
            },
        ),
        Document(
            page_content="Tier-1 cities (Mumbai, Delhi, Bangalore) meal reimbursement is up to Rs 1,500 per day.",
            metadata={
                "chunk_id": "company-hr-policy-p1-c1",
                "doc_id": "company-hr-policy",
                "page": 1,
                "year": 2026,
                "latest": True,
            },
        ),
    ]
    init_chunk_cache(test_chunks)
    return test_chunks


# ---------------------------------------------------------------------------
# 1. Dataset & Relevance Matching Tests
# ---------------------------------------------------------------------------

class TestRelevanceMatching:
    def test_load_golden_dataset_structure(self):
        df = load_golden_dataset()
        assert len(df) == 40
        assert "id" in df.columns
        assert "question" in df.columns
        assert "evidence" in df.columns
        assert "should_refuse" in df.columns
        assert df["should_refuse"].dtype == bool

    def test_get_pieces_extracts_evidence_and_needs(self):
        row = pd.Series({
            "evidence": "24 days of paid annual leave||Tier-1 cities Rs 1500",
            "needs": "company-hr-policy||company-hr-policy",
        })
        pieces = get_pieces(row)
        assert len(pieces) == 2
        assert pieces[0] == ("24 days of paid annual leave", "company-hr-policy")
        assert pieces[1] == ("Tier-1 cities Rs 1500", "company-hr-policy")

    def test_holds_matches_normalized_content(self):
        chunk = Document(
            page_content="Employees receive 24 days of paid annual leave each year.",
            metadata={"doc_id": "company-hr-policy", "year": 2026, "latest": True},
        )
        piece = ("24 days of paid annual leave", "company-hr-policy")
        assert holds(piece, chunk) is True

    def test_holds_rejects_mismatched_doc_id(self):
        chunk = Document(
            page_content="Employees receive 24 days of paid annual leave each year.",
            metadata={"doc_id": "security-policy", "year": 2026, "latest": True},
        )
        piece = ("24 days of paid annual leave", "company-hr-policy")
        assert holds(piece, chunk) is False

    def test_found_all_checks_completeness(self):
        row = pd.Series({
            "evidence": "24 days of paid annual leave",
            "needs": "company-hr-policy",
        })
        assert found_all(row, ["company-hr-policy-p1-c0"]) is True
        assert found_all(row, ["non-existent-chunk"]) is False


# ---------------------------------------------------------------------------
# 2. Ranx Evaluation Tests
# ---------------------------------------------------------------------------

class TestRanxEvaluation:
    def test_build_qrels_and_run(self):
        df_sample = pd.DataFrame([
            {
                "id": "q1",
                "question": "leave days",
                "evidence": "24 days of paid annual leave",
                "needs": "company-hr-policy",
                "should_refuse": False,
            }
        ])
        qrels = build_qrels(df_sample)
        assert "q1" in qrels.qrels
        assert "e0" in qrels.qrels["q1"]

        run = build_run(df_sample, {"q1": ["company-hr-policy-p1-c0"]})
        assert "q1" in run.run
        assert "e0" in run.run["q1"]

    def test_evaluate_retrieval_returns_metrics(self):
        df_sample = pd.DataFrame([
            {
                "id": "q1",
                "question": "leave days",
                "evidence": "24 days of paid annual leave",
                "needs": "company-hr-policy",
                "should_refuse": False,
            }
        ])
        metrics = evaluate_retrieval(df_sample, {"q1": ["company-hr-policy-p1-c0"]})
        assert "hit_rate" in metrics
        assert "recall" in metrics
        assert "mrr" in metrics
        assert "ndcg" in metrics
        assert "complete" in metrics
        assert metrics["hit_rate"] == 1.0
        assert metrics["complete"] == 1.0


# ---------------------------------------------------------------------------
# 3. Refusal & Quality Evaluation Tests
# ---------------------------------------------------------------------------

class TestRefusalsAndQuality:
    def test_evaluate_refusals_correct_refusal(self):
        df_sample = pd.DataFrame([
            {"id": "u1", "should_refuse": True},
            {"id": "u2", "should_refuse": True},
        ])
        answers = {
            "u1": REFUSAL,
            "u2": "I don't know based on the documents.",
        }
        res = evaluate_refusals(df_sample, answers)
        assert res["refusal_accuracy"] == 1.0

    def test_evaluate_refusals_incorrect_hallucination(self):
        df_sample = pd.DataFrame([
            {"id": "u1", "should_refuse": True},
        ])
        answers = {
            "u1": "NovaTech was founded in 1980 by John Doe.",
        }
        res = evaluate_refusals(df_sample, answers)
        assert res["refusal_accuracy"] == 0.0

    def test_compute_fast_quality_metrics(self):
        df_sample = pd.DataFrame([
            {
                "id": "q1",
                "evidence": "24 days of paid annual leave",
                "needs": "company-hr-policy",
                "should_refuse": False,
            }
        ])
        res = compute_fast_quality_metrics(
            df_sample,
            {"q1": "Employees get 24 days [1]."},
            {"q1": ["company-hr-policy-p1-c0"]},
        )
        assert res["context_precision"] == 1.0
        assert res["context_recall"] == 1.0


# ---------------------------------------------------------------------------
# 4. Ladder Runner Tests
# ---------------------------------------------------------------------------

class TestLadderRunner:
    def test_get_config_by_name(self):
        cfg = get_config_by_name("baseline")
        assert cfg is not None
        assert cfg.name == "baseline"

        cfg2 = get_config_by_name("+reranker")
        assert cfg2 is not None
        assert cfg2.name == "+reranker"

        cfg_none = get_config_by_name("non-existent-config")
        assert cfg_none is None

    @patch("src.evaluator.ask")
    def test_run_configuration_evaluation_mocked(self, mock_ask):
        mock_ask.return_value = {
            "question": "test question",
            "answer": "Answer [1].",
            "ids": ["company-hr-policy-p1-c0"],
            "seconds": 0.5,
            "trace": [],
        }
        df_sample = pd.DataFrame([
            {
                "id": "q1",
                "type": "factual",
                "question": "How many days leave?",
                "evidence": "24 days of paid annual leave",
                "needs": "company-hr-policy",
                "should_refuse": False,
            }
        ])
        summary = run_configuration_evaluation(
            config=BASELINE,
            df=df_sample,
            limit=1,
            save_output=False,
        )
        assert summary["config"] == "baseline"
        assert summary["questions_count"] == 1
        assert summary["hit_rate"] == 1.0
        assert summary["complete"] == 1.0
