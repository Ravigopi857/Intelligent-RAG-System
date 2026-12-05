"""Token-aware document chunker using Google/Gemini tokenizer (500 tokens, 100 overlap)."""

import logging
import os
from functools import lru_cache
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
logger = logging.getLogger(__name__)

_gemma_tokenizer = None


def _get_tokenizer():
    """Load the local Google Gemma/Gemini tokenizer without network dependency."""
    global _gemma_tokenizer
    if _gemma_tokenizer is None:
        try:
            from transformers import AutoTokenizer
            _gemma_tokenizer = AutoTokenizer.from_pretrained(
                "alpindale/gemma-7b",
                local_files_only=True,
            )
            logger.info("Loaded local Google Gemma/Gemini tokenizer successfully.")
        except Exception as e:
            logger.warning("Could not load local Gemma tokenizer: %s. Will fallback to API or heuristic.", e)
            _gemma_tokenizer = False
    return _gemma_tokenizer if _gemma_tokenizer is not False else None


_tiktoken_enc = None


def _get_tiktoken_encoder():
    """Load offline tiktoken encoder for clean Linux environments without HF cache."""
    global _tiktoken_enc
    if _tiktoken_enc is None:
        try:
            import tiktoken
            _tiktoken_enc = tiktoken.get_encoding("cl100k_base")
        except Exception as exc:
            logger.debug("Could not load tiktoken encoder: %s", exc)
            _tiktoken_enc = False
    return _tiktoken_enc if _tiktoken_enc is not False else None


@lru_cache(maxsize=20000)
def count_tokens(text: str) -> int:
    """
    Count tokens using the local Google Gemma/Gemini tokenizer if cached,
    otherwise offline tiktoken (cl100k_base), or character heuristic.
    """
    if not text or not text.strip():
        return 0

    tok = _get_tokenizer()
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False))

    enc = _get_tiktoken_encoder()
    if enc is not None:
        return len(enc.encode(text))

    # Heuristic fallback: ~4 characters per token for English text
    return max(1, len(text) // 4)


# Splitter configured with 500-token chunks, 100-token overlap, and Google tokenizer
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=count_tokens,
    separators=["\n\n", ". ", "\n", " ", ""],
    keep_separator="end",
)


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split pages into 500-token chunks with 100-token overlap using Google tokenizer.
    Assigns stable chunk IDs: {doc_id}-p{page}-c{chunk_index}.
    Preserves and enriches metadata per chunk.
    """
    valid_docs = [d for d in documents if d.page_content and d.page_content.strip()]
    if not valid_docs:
        return []

    raw_chunks = splitter.split_documents(valid_docs)
    chunks: List[Document] = []
    seen_indices = {}

    for c in raw_chunks:
        content = c.page_content.strip()
        if not content:
            continue

        meta = dict(c.metadata)
        doc_id = meta.get("doc_id", "unknown")
        page = meta.get("page", 1)

        # Track per-document chunk index
        chunk_index = seen_indices.get(doc_id, -1) + 1
        seen_indices[doc_id] = chunk_index

        n_tokens = count_tokens(content)
        chunk_id = f"{doc_id}-p{page}-c{chunk_index}"

        meta["chunk_index"] = chunk_index
        meta["n_tokens"] = n_tokens
        meta["chunk_id"] = chunk_id

        # Attach ID and enriched metadata
        chunk_doc = Document(
            page_content=content,
            metadata=meta,
            id=chunk_id,
        )
        chunks.append(chunk_doc)

    logger.info("Generated %d chunks across %d documents using Google/Gemini tokenizer.", len(chunks), len(seen_indices))
    return chunks
