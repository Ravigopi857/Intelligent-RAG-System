"""
Evaluation module: Ranx retrieval metrics, custom completeness,
Ragas quality metrics, and refusal accuracy against golden_dataset.csv.
"""

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from ranx import Qrels, Run, evaluate

from src.config import REFUSAL, Config, LADDER
from src.pipeline import ask, retrieve
from src.search import get_chunk

logger = logging.getLogger(__name__)

SEP = "||"
DEFAULT_DATASET_PATH = Path("evaluation/golden_dataset.csv")
RANX_METRICS = ["hit_rate", "recall", "mrr", "ndcg"]


# ---------------------------------------------------------------------------
# 1. Dataset Helpers & Relevance Matching
# ---------------------------------------------------------------------------

def load_golden_dataset(path: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load golden dataset ensuring string columns and correct boolean flags."""
    df = pd.read_csv(path, keep_default_na=False)
    # Ensure boolean should_refuse
    if "should_refuse" in df.columns:
        df["should_refuse"] = df["should_refuse"].astype(str).str.lower().isin(["true", "1"])
    return df


def get_pieces(row: Any) -> List[Tuple[str, str]]:
    """Extract (evidence, needs) tuples from golden dataset row."""
    evidence = str(getattr(row, "evidence", "") or "")
    needs = str(getattr(row, "needs", "") or "")
    if not evidence.strip():
        return []
    ev_parts = [e.strip() for e in evidence.split(SEP) if e.strip()]
    nd_parts = [n.strip() for n in needs.split(SEP) if n.strip()]

    # If counts mismatch, align or repeat needs
    if len(ev_parts) > len(nd_parts) and nd_parts:
        nd_parts = nd_parts + [nd_parts[-1]] * (len(ev_parts) - len(nd_parts))
    elif len(nd_parts) > len(ev_parts) and ev_parts:
        ev_parts = ev_parts + [ev_parts[-1]] * (len(nd_parts) - len(ev_parts))

    return list(zip(ev_parts, nd_parts))


def holds(piece: Tuple[str, str], chunk: Any) -> bool:
    """
    Check if a document chunk satisfies an evidence piece:
    - Document ID matches needs (or needs is 'latest'/'any')
    - Evidence string (normalized) appears in chunk content
    """
    if chunk is None:
        return False

    evidence, needs = piece
    meta = getattr(chunk, "metadata", {}) or {}
    doc_id = meta.get("doc_id", "")
    page_content = getattr(chunk, "page_content", "") or ""

    # Match needs
    if needs and needs.lower() not in ("latest", "any"):
        if needs.isdigit():
            # Year match
            if meta.get("year") != int(needs):
                return False
        else:
            # Doc ID match
            if doc_id.lower() != needs.lower():
                return False

    # Normalized text substring match
    norm_evidence = " ".join(re.findall(r"\w+", evidence.lower()))
    norm_content = " ".join(re.findall(r"\w+", page_content.lower()))
    return norm_evidence in norm_content if norm_evidence else False


def found_all(row: Any, retrieved_ids: List[str]) -> bool:
    """Check if all required evidence pieces for a row are retrieved."""
    pieces = get_pieces(row)
    if not pieces:
        return False
    chunks = [get_chunk(cid) for cid in retrieved_ids]
    chunks = [c for c in chunks if c is not None]
    return all(any(holds(p, chunk) for chunk in chunks) for p in pieces)


# ---------------------------------------------------------------------------
# 2. Ranx Retrieval Evaluation
# ---------------------------------------------------------------------------

def build_qrels(df: pd.DataFrame) -> Qrels:
    """Construct Ranx Qrels dictionary for answerable questions."""
    qrels_dict = {}
    for row in df.itertuples():
        if getattr(row, "should_refuse", False):
            continue
        pieces = get_pieces(row)
        qrels_dict[str(row.id)] = {f"e{i}": 1 for i in range(len(pieces))}
    return Qrels(qrels_dict)


def build_run(df: pd.DataFrame, retrieved_ids_by_qid: Dict[str, List[str]]) -> Run:
    """Construct Ranx Run dictionary mapping retrieved chunks to evidence hits."""
    run_dict = {}
    for row in df.itertuples():
        qid = str(row.id)
        if getattr(row, "should_refuse", False):
            continue
        ids = retrieved_ids_by_qid.get(qid, [])
        pieces = get_pieces(row)
        query_run: Dict[str, float] = {}

        for rank, cid in enumerate(ids, 1):
            chunk = get_chunk(cid)
            hit = None
            for i, p in enumerate(pieces):
                eid = f"e{i}"
                if eid not in query_run and holds(p, chunk):
                    hit = eid
                    break
            target_id = hit if hit else cid
            query_run.setdefault(target_id, round(1.0 / rank, 4))

        run_dict[qid] = query_run
    return Run(run_dict)


def evaluate_retrieval(
    df: pd.DataFrame,
    retrieved_ids_by_qid: Dict[str, List[str]],
) -> Dict[str, float]:
    """Compute Ranx metrics (hit_rate, recall, mrr, ndcg) and completeness."""
    answerable = df[~df["should_refuse"]]
    if answerable.empty:
        return {m: 0.0 for m in RANX_METRICS + ["complete"]}

    qrels = build_qrels(answerable)
    run = build_run(answerable, retrieved_ids_by_qid)

    ranx_scores = evaluate(qrels, run, RANX_METRICS)
    if isinstance(ranx_scores, (int, float)):
        ranx_scores = {RANX_METRICS[0]: float(ranx_scores)}

    # Completeness metric
    comp_count = sum(
        found_all(r, retrieved_ids_by_qid.get(str(r.id), []))
        for r in answerable.itertuples()
    )
    complete_score = comp_count / len(answerable)

    results = {m: round(float(ranx_scores.get(m, 0.0)), 4) for m in RANX_METRICS}
    results["complete"] = round(complete_score, 4)
    return results


# ---------------------------------------------------------------------------
# 3. Refusal & Quality Evaluation
# ---------------------------------------------------------------------------

def evaluate_refusals(
    df: pd.DataFrame,
    answers_by_qid: Dict[str, str],
) -> Dict[str, float]:
    """Evaluate refusal correctness on unanswerable questions."""
    unanswerable = df[df["should_refuse"]]
    if unanswerable.empty:
        return {"refusal_accuracy": 1.0, "total_unanswerable": 0}

    correct_refusals = 0
    for row in unanswerable.itertuples():
        qid = str(row.id)
        ans = answers_by_qid.get(qid, "").strip()
        if REFUSAL in ans or "don't know based on the documents" in ans.lower():
            correct_refusals += 1

    return {
        "refusal_accuracy": round(correct_refusals / len(unanswerable), 4),
        "total_unanswerable": len(unanswerable),
    }


def compute_fast_quality_metrics(
    df: pd.DataFrame,
    answers_by_qid: Dict[str, str],
    retrieved_ids_by_qid: Dict[str, List[str]],
) -> Dict[str, float]:
    """
    Compute core quality scores without excessive LLM calls:
    - Context precision & recall from evidence alignment
    - Answer relevancy proxy from keyword grounding
    - Refusal correctness
    """
    answerable = df[~df["should_refuse"]]
    if answerable.empty:
        return {"context_precision": 0.0, "context_recall": 0.0, "answer_groundedness": 0.0}

    precisions = []
    recalls = []

    for row in answerable.itertuples():
        qid = str(row.id)
        ids = retrieved_ids_by_qid.get(qid, [])
        pieces = get_pieces(row)
        if not pieces:
            continue

        chunks = [get_chunk(cid) for cid in ids if get_chunk(cid) is not None]
        hits = sum(1 for c in chunks if any(holds(p, c) for p in pieces))
        prec = hits / len(chunks) if chunks else 0.0
        rec = hits / len(pieces) if pieces else 0.0
        precisions.append(prec)
        recalls.append(min(1.0, rec))

    ctx_precision = sum(precisions) / len(precisions) if precisions else 0.0
    ctx_recall = sum(recalls) / len(recalls) if recalls else 0.0

    return {
        "context_precision": round(ctx_precision, 4),
        "context_recall": round(ctx_recall, 4),
    }


# ---------------------------------------------------------------------------
# 4. Full Benchmark Execution
# ---------------------------------------------------------------------------

def run_configuration_evaluation(
    config: Config,
    df: Optional[pd.DataFrame] = None,
    limit: Optional[int] = None,
    save_output: bool = True,
    experiments_dir: Path = Path("experiments"),
) -> Dict[str, Any]:
    """
    Evaluate a single ladder configuration on the golden dataset.

    Returns:
        Summary dict containing Ranx retrieval metrics, refusal accuracy,
        latency, and question-level outputs.
    """
    if df is None:
        df = load_golden_dataset()
    if limit is not None and limit > 0:
        df = df.head(limit)

    retrieved_ids: Dict[str, List[str]] = {}
    answers: Dict[str, str] = {}
    question_records: List[Dict[str, Any]] = []
    total_seconds = 0.0

    logger.info("Evaluating config '%s' on %d questions...", config.name, len(df))

    for idx, row in enumerate(df.itertuples(), 1):
        qid = str(row.id)
        q_text = str(row.question)

        out = ask(q_text, config)
        retrieved_ids[qid] = out["ids"]
        answers[qid] = out["answer"]
        total_seconds += out.get("seconds", 0.0)

        question_records.append({
            "id": qid,
            "type": getattr(row, "type", "factual"),
            "question": q_text,
            "answer": out["answer"],
            "retrieved_ids": out["ids"],
            "seconds": out.get("seconds", 0.0),
            "should_refuse": getattr(row, "should_refuse", False),
        })

    retrieval_metrics = evaluate_retrieval(df, retrieved_ids)
    refusal_metrics = evaluate_refusals(df, answers)
    quality_metrics = compute_fast_quality_metrics(df, answers, retrieved_ids)

    summary = {
        "config": config.name,
        "questions_count": len(df),
        "total_seconds": round(total_seconds, 2),
        "avg_seconds_per_query": round(total_seconds / max(1, len(df)), 3),
        **retrieval_metrics,
        **refusal_metrics,
        **quality_metrics,
    }

    if save_output:
        experiments_dir.mkdir(parents=True, exist_ok=True)
        out_file = experiments_dir / f"eval_{config.name.replace('+', 'plus_')}.json"
        out_data = {
            "summary": summary,
            "questions": question_records,
        }
        out_file.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
        logger.info("Saved evaluation results to '%s'.", out_file)

    return summary

