"""
Pipeline steps: Self-query planner, Query transformations
(decompose, rewrite, multi_query, hyde), and Answer generation using Groq LLM.
"""

import logging
import os
import re
import time
from typing import Any, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from src.config import (
    DOCUMENT_CATALOG,
    EDITIONS,
    GROQ_MODEL,
    REFUSAL,
)
from src.search import get_chunk

load_dotenv()
logger = logging.getLogger(__name__)

EDITION_YEARS = {info["year"] for info in EDITIONS.values()}
_CHAT_MODEL: Optional[ChatGroq] = None


def get_chat_model() -> ChatGroq:
    """Singleton getter for Groq chat model."""
    global _CHAT_MODEL
    if _CHAT_MODEL is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY is not set in .env.")
        model = os.getenv("GROQ_MODEL") or GROQ_MODEL
        _CHAT_MODEL = ChatGroq(
            model=model,
            temperature=0.0,
            api_key=api_key,
            timeout=30.0,
            max_retries=2,
        )
    return _CHAT_MODEL


def _extract_text(response: Any) -> str:
    """Robustly extract string content from LangChain / Groq Chat output."""
    if hasattr(response, "content"):
        content = response.content
    else:
        content = response

    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))
        return "".join(parts).strip()
    return str(content).strip()


def _parse_lines(text: str) -> List[str]:
    """Parse output into lines, removing list bullets/numbers."""
    lines = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


# ---------------------------------------------------------------------------
# 1. Self-Query Metadata Filtering
# ---------------------------------------------------------------------------

class SearchPlan(BaseModel):
    year: Optional[int] = Field(
        None,
        description=(
            "The edition year, the year in a document's title. Set it only when "
            "the question asks about a specific edition, version or year. Otherwise null."
        ),
    )


planner_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You plan searches over a document store. It holds these documents:\n{catalog}\n\n"
        "Fill in the search plan with the year if the user explicitly asks about a specific edition, "
        "version, or year. If no year is specified or it is about general/current information, set year to null.",
    ),
    ("human", "{question}"),
])


def plan_year(question: str, chat: Optional[Any] = None) -> Optional[int]:
    """
    Plan metadata filter for the query.
    Returns year integer if specific year/edition is requested, else None.
    """
    # Fast path: if no 4-digit year or edition/version keyword appears, skip LLM call
    if not re.search(r"\b(20\d\d|edition|version|v\d+)\b", question, re.IGNORECASE):
        return None

    if chat is None:
        chat = get_chat_model()

    try:
        structured_planner = planner_prompt | chat.with_structured_output(SearchPlan)
        plan = structured_planner.invoke({"catalog": DOCUMENT_CATALOG, "question": question})
        if isinstance(plan, SearchPlan):
            return plan.year
        if isinstance(plan, dict):
            return plan.get("year")
    except Exception as exc:
        logger.debug("Structured planner error (%s); falling back to regex heuristic.", exc)

    years = re.findall(r"\b(20\d\d)\b", question)
    if years:
        return int(years[0])
    return None


def to_filter(year: Optional[int]) -> Optional[Tuple[str, Any]]:
    """
    Convert planned year into Qdrant/BM25 metadata filter:
    - None (no year specified) -> ('latest', True)
    - year in EDITION_YEARS -> ('year', year)
    - unknown year -> None
    """
    if year is None:
        return ("latest", True)
    if year in EDITION_YEARS:
        return ("year", year)
    return None


# ---------------------------------------------------------------------------
# 2. Query Transformations
# ---------------------------------------------------------------------------

def _instruction(instruction_text: str):
    return ChatPromptTemplate.from_messages([
        ("system", instruction_text),
        ("human", "{question}"),
    ])


decomposer_prompt = _instruction(
    "Split this question into separate standalone questions, one per line. If it asks only one thing, "
    "return it unchanged. Reply with the questions only."
)

rewriter_prompt = _instruction(
    "Rewrite this question as one concise search query for an enterprise document search engine. "
    "Include formal policy synonyms for conversational terms (for example: 'holidays' or 'PTO' -> "
    "'annual leave paid leave public holidays', 'WFH' -> 'work from home remote work', "
    "'sick' -> 'sick leave medical leave'). Reply with the query only."
)

multi_query_prompt = _instruction(
    "Write 3 different search query versions of this question for a document search engine, one per line. "
    "Use formal terminology, synonyms, and related concepts (e.g., annual leave, paid time off, public holidays, "
    "reimbursement, SLA, authentication) so relevant sections are found even with different wording. "
    "Reply with the 3 queries only."
)

hyde_prompt = _instruction(
    "Write a short, factual passage, as it might appear in an enterprise policy or technical document, "
    "that answers this question. Use formal terminology. Reply with the passage only."
)


def _invoke_chat(prompt: ChatPromptTemplate, chat: Any, inputs: dict) -> Any:
    """Invoke chat model directly or through runnable pipeline with bounded retry."""
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            if hasattr(chat, "invoke"):
                messages = prompt.format_messages(**inputs)
                return chat.invoke(messages)
            return (prompt | chat).invoke(inputs)
        except Exception as exc:
            last_exc = exc
            err = str(exc).lower()
            if attempt == 0 and any(tok in err for tok in ("429", "rate", "timeout", "503", "502", "connection")):
                time.sleep(0.8)
                continue
            raise
    raise last_exc  # pragma: no cover


def decompose(question: str, chat: Optional[Any] = None) -> List[str]:
    """Split compound question into standalone questions, or [question] if single."""
    if chat is None:
        chat = get_chat_model()
    resp = _invoke_chat(decomposer_prompt, chat, {"question": question})
    parts = _parse_lines(_extract_text(resp))
    return parts if parts else [question]


def rewrite(question: str, chat: Optional[Any] = None) -> str:
    """Rewrite question as a concise, synonym-aware search query."""
    if chat is None:
        chat = get_chat_model()
    resp = _invoke_chat(rewriter_prompt, chat, {"question": question})
    text = _extract_text(resp)
    return text if text else question


def multi_query(question: str, chat: Optional[Any] = None) -> List[str]:
    """Generate exactly 3 diverse query variants for hybrid search."""
    if chat is None:
        chat = get_chat_model()
    resp = _invoke_chat(multi_query_prompt, chat, {"question": question})
    variants = _parse_lines(_extract_text(resp))
    return variants[:3] if len(variants) >= 3 else (variants + [question, question])[:3]


def hyde(question: str, chat: Optional[Any] = None) -> str:
    """Generate hypothetical answer passage for dense retrieval."""
    if chat is None:
        chat = get_chat_model()
    resp = _invoke_chat(hyde_prompt, chat, {"question": question})
    return _extract_text(resp)


# ---------------------------------------------------------------------------
# 3. Answer Generation
# ---------------------------------------------------------------------------

answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer the question using ONLY the numbered sources below. "
        "Recognize clear synonyms and paraphrases (for example, 'holidays' or 'time off' may refer to "
        "annual leave, paid leave, or public holidays in the sources). "
        "After each sentence, cite the sources it uses, like [1] or [2][3]. "
        "Do not invent facts or extrapolate beyond the sources. "
        "If the sources genuinely do not contain the answer, reply exactly: " + REFUSAL,
    ),
    ("human", "Sources:\n\n{context}\n\nQuestion: {question}"),
])


def generate(
    question: str,
    chunk_ids: List[str],
    chat: Optional[Any] = None,
) -> str:
    """
    Generate grounded answer with numbered bracket citations [1], [2].
    Replies with REFUSAL if documents do not contain the answer.
    """
    if chat is None:
        chat = get_chat_model()

    if not chunk_ids:
        return REFUSAL

    source_blocks = []
    for i, cid in enumerate(chunk_ids, 1):
        doc = get_chunk(cid)
        if doc:
            meta = doc.metadata
            doc_id = meta.get("doc_id", "unknown")
            year = meta.get("year", 2026)
            page = meta.get("page", 1)
            source_blocks.append(
                f"[{i}] {doc_id} ({year} edition), page {page}\n{doc.page_content}"
            )

    if not source_blocks:
        return REFUSAL

    context = "\n\n".join(source_blocks)
    resp = _invoke_chat(answer_prompt, chat, {"context": context, "question": question})
    answer = _extract_text(resp)

    # Enforce strict refusal if LLM answers with ungrounded hedge
    if not answer or "cannot answer" in answer.lower() or "not mentioned in the" in answer.lower():
        if REFUSAL not in answer:
            return REFUSAL
    return answer
