"""Configuration dataclasses, ladder definitions, and system constants."""

from dataclasses import dataclass, replace
from pathlib import Path
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Configure local caches to avoid sandbox permission errors
os.environ.setdefault("IR_DATASETS_HOME", str(Path("data/.ir_datasets").resolve()))
os.environ.setdefault("MPLCONFIGDIR", str(Path("data/.matplotlib").resolve()))
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# System constants
REFUSAL = "I don't know based on the documents."
RRF_K = 60  # Reciprocal Rank Fusion constant

# Models & Vector Store configuration
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("GEMINI_EMBEDDING_DIM", "3072"))
GEMINI_LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-3.1-flash-lite")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "advanced_rag_documents")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

# Jina Reranker configuration
JINA_API_KEY = os.getenv("JINA_API_KEY")
JINA_RERANKER_MODEL = os.getenv("JINA_RERANKER_MODEL", "jina-reranker-v3.5")
JINA_RERANKER_ENDPOINT = os.getenv("JINA_RERANKER_ENDPOINT", "https://api.jina.ai/v1/rerank")

# Document catalog for self-query planner
DOCUMENT_CATALOG = """
- company-hr-policy: NovaTech Solutions Employee Handbook & HR Policy (Version 3.2, 2026). Covers leave policies (annual, sick, casual, maternity, paternity), work from home (WFH), travel & meal expense reimbursements, probation rules, performance reviews, and code of conduct.
- engineering-standards: NovaTech Solutions Engineering Standards & Practices (Version 2.0, 2026). Covers Git Flow, PR rules, commit conventions, code reviews, coding standards (Python, TypeScript), REST API design, JWT auth, and database practices.
- onboarding-guide: NovaTech Solutions New Employee Onboarding Guide (2026). Covers Day 1 schedule, equipment issuance (MacBook Pro/Air), tools setup (Slack, Jira, GitHub, AWS), buddy system, cafeteria food, and 30-60-90 day expectations.
- product-knowledge-base: CloudDesk Pro Product Knowledge Base (Version 2.1, 2026). Covers platform overview, subscription pricing tiers (Starter, Business, Enterprise), user roles, billing and refunds, failed payments grace period, technical support SLAs (P1-P4), AWS hosting regions, backups, and troubleshooting.
- security-policy: NovaTech Solutions Information Security Policy (Version 4.1, 2026). Covers password requirements, mandatory 2FA apps (no SMS), data classifications (Public, Internal, Confidential, Restricted), device encryption (FileVault, BitLocker), WireGuard VPN, and incident reporting.
- rag-architect-pdf: RAG Architecture Slides and System Design Schematics (2026). Covers enterprise RAG problem statement, indexing vs query pipelines, chunking metadata, vector databases (ChromaDB, Weaviate, Pinecone, FAISS), cosine similarity, and embedding models.
""".strip()

EDITIONS = {
    "company-hr-policy": {"version": "3.2", "year": 2026, "latest": True},
    "engineering-standards": {"version": "2.0", "year": 2026, "latest": True},
    "onboarding-guide": {"version": "1.0", "year": 2026, "latest": True},
    "product-knowledge-base": {"version": "2.1", "year": 2026, "latest": True},
    "security-policy": {"version": "4.1", "year": 2026, "latest": True},
    "rag-architect-pdf": {"version": "1.0", "year": 2026, "latest": True},
}


@dataclass(frozen=True)
class Config:
    """RAG pipeline configuration with frozen flags."""

    name: str
    retriever: str = "vector"  # "vector" | "bm25" | "hybrid"
    self_query: bool = False  # plan metadata filters per part
    query_steps: tuple[str, ...] = ()  # decompose, rewrite, multi_query, hyde
    rerank: str | None = None  # None | "jina"
    rerank_depth: int = 20  # candidates the reranker reads
    k: int = 4  # chunks per part sent to the LLM


# The 6 ladder configurations
BASELINE = Config("baseline")
HYBRID = replace(BASELINE, name="+hybrid", retriever="hybrid")
SELF_QUERY = replace(HYBRID, name="+self-query", self_query=True)
DECOMPOSITION = replace(SELF_QUERY, name="+decomposition", query_steps=("decompose",))
RERANKER = replace(DECOMPOSITION, name="+reranker", rerank="jina")
EVERYTHING = replace(
    RERANKER,
    name="everything",
    query_steps=("decompose", "rewrite", "multi_query", "hyde"),
)

LADDER = [BASELINE, HYBRID, SELF_QUERY, DECOMPOSITION, RERANKER, EVERYTHING]

