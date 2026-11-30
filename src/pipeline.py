"""
Full RAG Pipeline orchestrating the 6 ladder configurations:
1. baseline
2. +hybrid
3. +self-query
4. +decomposition
5. +reranker (Jina AI API)
6. everything
Optimized with concurrent query transformations, multi-document diversity, and stage callbacks.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from langsmith import traceable

from src.config import (
    BASELINE,
    Config,
)
from src.pipeline_steps import (
    decompose,
    generate,
    hyde,
    multi_query,
    plan_year,
    rewrite,
    to_filter,
)
from src.search import fuse, get_chunk, rerank, search, union

logger = logging.getLogger(__name__)

STEPS_LOG_PATH = Path("experiments/steps.json")


def _record_step_metrics(step_record: Dict[str, Any]) -> None:
    """Append step execution metrics to experiments/steps.json."""
    try:
        STEPS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        records = []
        if STEPS_LOG_PATH.exists():
            try:
                records = json.loads(STEPS_LOG_PATH.read_text(encoding="utf-8"))
            except Exception:
                records = []
        records.append(step_record)
        STEPS_LOG_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.debug("Could not record step metrics: %s", exc)


def _diversify_by_doc(candidate_ids: List[str], k: int) -> List[str]:
    """
    Select top k chunks while ensuring distinct documents in the top pool
    are represented first (in RRF order), then filling remaining slots by rank.
    """
    if len(candidate_ids) <= k:
        return candidate_ids

    selected: List[str] = []
    seen_docs = set()
    remainder: List[str] = []

    for cid in candidate_ids:
        chunk = get_chunk(cid)
        doc_id = chunk.metadata.get("doc_id") if chunk else None
        if doc_id and doc_id not in seen_docs and len(selected) < k:
            seen_docs.add(doc_id)
            selected.append(cid)
        else:
            remainder.append(cid)

    for cid in remainder:
        if len(selected) >= k:
            break
        selected.append(cid)
    return selected


def _process_part(
    part: str,
    config: Config,
    accessible_doc_ids: Optional[List[str]] = None,
    on_stage: Optional[Callable[[str, str], None]] = None,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Process a single question part: self-query, transformations, search/fuse, rerank."""
    part_trace: List[Dict[str, Any]] = []

    if on_stage:
        on_stage("query_processing", "Analyzing query and planning filters...")

    # 2. Self-Query Planning
    filter_spec = None
    if config.self_query:
        t0 = time.perf_counter()
        year = plan_year(part)
        filter_spec = to_filter(year)
        part_trace.append({
            "step": "plan_year",
            "part": part,
            "seconds": round(time.perf_counter() - t0, 3),
            "planned_year": year,
            "filter": filter_spec,
        })

    # 3. Query Rewriting
    query = part
    if "rewrite" in config.query_steps:
        t0 = time.perf_counter()
        query = rewrite(part)
        part_trace.append({
            "step": "rewrite",
            "seconds": round(time.perf_counter() - t0, 3),
            "query": query,
        })

    queries = [query]
    if part != query and part not in queries:
        queries.append(part)

    # 4 & 5. Multi-Query Expansion & HyDE (run concurrently when both enabled)
    want_mq = "multi_query" in config.query_steps
    want_hyde = "hyde" in config.query_steps

    if want_mq and want_hyde:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            mq_fut = pool.submit(multi_query, query)
            hyde_fut = pool.submit(hyde, query)
            extra_variants = mq_fut.result()
            hypo_doc = hyde_fut.result()
        elapsed = round(time.perf_counter() - t0, 3)
        queries.extend(extra_variants)
        queries.append(hypo_doc)
        part_trace.append({
            "step": "multi_query",
            "seconds": elapsed,
            "variants": extra_variants,
        })
        part_trace.append({
            "step": "hyde",
            "seconds": elapsed,
            "hypo_doc_len": len(hypo_doc),
        })
    elif want_mq:
        t0 = time.perf_counter()
        extra_variants = multi_query(query)
        queries.extend(extra_variants)
        part_trace.append({
            "step": "multi_query",
            "seconds": round(time.perf_counter() - t0, 3),
            "variants": extra_variants,
        })
    elif want_hyde:
        t0 = time.perf_counter()
        hypo_doc = hyde(query)
        queries.append(hypo_doc)
        part_trace.append({
            "step": "hyde",
            "seconds": round(time.perf_counter() - t0, 3),
            "hypo_doc_len": len(hypo_doc),
        })

    queries = list(dict.fromkeys(q for q in queries if q and q.strip()))

    if on_stage:
        on_stage("retrieval", "Retrieving relevant document passages...")

    # 6. Retrieval & Fusion (concurrent across query variants)
    depth = config.rerank_depth if config.rerank else max(config.k * 2, 8)
    t0 = time.perf_counter()
    if len(queries) > 1:
        with ThreadPoolExecutor(max_workers=min(6, len(queries))) as pool:
            query_results = list(
                pool.map(
                    lambda q: search(q, config.retriever, depth, filter_spec, accessible_doc_ids=accessible_doc_ids),
                    queries,
                )
            )
    else:
        query_results = [
            search(queries[0], config.retriever, depth, filter_spec, accessible_doc_ids=accessible_doc_ids)
        ]

    candidates = fuse(query_results, depth)
    part_trace.append({
        "step": "search_and_fuse",
        "retriever": config.retriever,
        "queries_count": len(queries),
        "depth": depth,
        "seconds": round(time.perf_counter() - t0, 3),
        "candidates_count": len(candidates),
    })

    # 7. Reranking (Configurations 5 & 6 only)
    if config.rerank == "jina" and candidates:
        if on_stage:
            on_stage("reranking", "Reranking candidate passages...")
        t0 = time.perf_counter()
        reranked_ids, jina_metrics = rerank(part, candidates, k=config.k)
        part_trace.append({
            "step": "jina_rerank",
            "model": "jina-reranker-v3.5",
            "input_candidates": len(candidates),
            "output_count": len(reranked_ids),
            "seconds": jina_metrics.get("latency_seconds", round(time.perf_counter() - t0, 3)),
            "total_tokens": jina_metrics.get("total_tokens", 0),
            "metrics": jina_metrics,
        })
        return reranked_ids, part_trace

    return _diversify_by_doc(candidates, config.k), part_trace


def retrieve(
    question: str,
    config: Config,
    accessible_doc_ids: Optional[List[str]] = None,
    on_stage: Optional[Callable[[str, str], None]] = None,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Retrieve document chunk IDs for a question following the specified Config.
    """
    trace: List[Dict[str, Any]] = []

    if "decompose" in config.query_steps:
        if on_stage:
            on_stage("query_processing", "Decomposing question...")
        t0 = time.perf_counter()
        parts = decompose(question)
        trace.append({
            "step": "decompose",
            "seconds": round(time.perf_counter() - t0, 3),
            "parts": parts,
        })
    else:
        parts = [question]

    found: List[List[str]] = []
    if len(parts) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(parts))) as pool:
            part_outputs = list(pool.map(lambda p: _process_part(p, config, accessible_doc_ids, on_stage), parts))
        for part_ids, part_trace in part_outputs:
            found.append(part_ids)
            trace.extend(part_trace)
    else:
        for part in parts:
            part_ids, part_trace = _process_part(part, config, accessible_doc_ids, on_stage)
            found.append(part_ids)
            trace.extend(part_trace)

    final_ids = union(found)
    return final_ids, trace


@traceable(name="ask")
def ask(
    question: str,
    config: Config = BASELINE,
    accessible_doc_ids: Optional[List[str]] = None,
    on_stage: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    """
    Execute end-to-end RAG pipeline for a question using the specified Config.
    """
    start_time = time.perf_counter()
    ids, trace = retrieve(question, config, accessible_doc_ids=accessible_doc_ids, on_stage=on_stage)

    if on_stage:
        on_stage("generation", "Generating grounded answer with citations...")

    t0 = time.perf_counter()
    answer = generate(question, ids)
    gen_time = round(time.perf_counter() - t0, 3)

    trace.append({
        "step": "generate",
        "seconds": gen_time,
        "chunks_used": len(ids),
    })

    total_time = round(time.perf_counter() - start_time, 3)

    result = {
        "question": question,
        "answer": answer,
        "ids": ids,
        "trace": trace,
        "seconds": total_time,
        "config": config.name,
    }

    _record_step_metrics({
        "config": config.name,
        "question": question,
        "total_seconds": total_time,
        "retrieved_ids": ids,
        "trace": trace,
    })

    return result
