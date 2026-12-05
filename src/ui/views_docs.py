"""
Document management view — upload (Admin/User), browse, delete with confirmation,
and reliable multi-stage vector + metadata ingestion.
"""

import json
from pathlib import Path
import re

import streamlit as st

from src.auth.service import (
    delete_document_metadata,
    get_all_document_metadata,
    register_document_metadata,
)
from src.chunker import chunk_documents
from src.config import QDRANT_COLLECTION
from src.document_loader import load_file
from src.search import (
    UPLOADS_DIR,
    register_chunks_in_cache,
    remove_doc_from_cache,
)
from src.ui.styles import visibility_badge
from src.vector_store import (
    delete_document,
    embed_chunks,
    get_qdrant_client,
    upsert_chunks,
)


def _sanitize_doc_id(filename: str, user_id: str) -> str:
    """Create a stable, collision-free doc_id scoped to the uploader."""
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-") or "document"
    user_tag = re.sub(r"[^a-z0-9]", "", user_id.lower())[:6] or "user"
    return f"{slug}-{user_tag}"


def render_docs_view(user: dict) -> None:
    """Render the Knowledge Base document management page."""
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Knowledge Base</h1>
            <div class="page-subtitle">Browse indexed documents, manage access, and upload PDF or TXT files.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    role = user["role"]
    user_id = user["user_id"]

    # ── Document list ────────────────────────────────────────────
    st.markdown("### Indexed Documents")
    try:
        docs = get_all_document_metadata(role, user_id)
    except ConnectionError as exc:
        st.error(str(exc))
        docs = []
    except Exception:
        st.error("Unable to load document list at the moment.")
        docs = []

    if not docs:
        st.info("No documents available.")
    else:
        for doc in docs:
            doc_id = doc.get("doc_id", "")
            vis_badge = visibility_badge(doc.get("visibility", "shared"))
            owner_label = "Shared System" if doc.get("owner_id") == "system" else "Uploaded"
            col1, col2 = st.columns([5, 1])
            with col1:
                st.markdown(
                    f"""
                    <div class="doc-row-card">
                        <div class="doc-title">{doc.get('display_name', doc_id)} &nbsp;{vis_badge}</div>
                        <div class="doc-meta">ID: {doc_id} · Chunks: {doc.get('chunk_count', 0)} · Origin: {owner_label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col2:
                # Admin can delete ANY document (including older/shared ones).
                # User can delete ONLY their own private documents.
                can_delete = (
                    role == "Admin"
                    or (
                        role == "User"
                        and doc.get("owner_id") == user_id
                        and doc.get("visibility") == "private"
                    )
                )
                if can_delete:
                    if st.button("Delete", key=f"del_{doc_id}", type="secondary"):
                        st.session_state[f"confirm_del_{doc_id}"] = True

            if st.session_state.get(f"confirm_del_{doc_id}"):
                st.warning(
                    f"Confirm deletion of **{doc.get('display_name', doc_id)}**? "
                    "This removes its metadata and vector embeddings."
                )
                ccol1, ccol2, _ = st.columns([1.2, 1, 4])
                with ccol1:
                    if st.button("Confirm Delete", key=f"yes_del_{doc_id}"):
                        _handle_delete_document(doc_id, user_id, role)
                with ccol2:
                    if st.button("Cancel", key=f"cancel_del_{doc_id}", type="secondary"):
                        st.session_state.pop(f"confirm_del_{doc_id}", None)
                        st.rerun()

            st.markdown("---")

    # ── Upload section ───────────────────────────────────────────
    if role == "Viewer":
        st.info("Viewer accounts have read-only access to shared documents.")
        return

    st.markdown("### Upload Documents")
    st.caption(
        "Upload one or more PDF or TXT files. Uploading a file with the same name updates and re-indexes your copy."
    )

    uploaded_files = st.file_uploader(
        "Select PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT",
    )
    vis_choice = "private"
    if role == "Admin":
        vis_choice = st.selectbox("Visibility", ["private", "shared"], index=0)

    if uploaded_files and st.button("Upload & Index Selected Files", type="primary"):
        for uf in uploaded_files:
            _ingest_uploaded_file(uf, user_id, role, vis_choice)
        st.rerun()


def _handle_delete_document(doc_id: str, user_id: str, role: str) -> None:
    """Enforce backend permissions, then remove metadata, vectors, file, and cache."""
    try:
        # 1. Server-side permission check & metadata deletion
        delete_document_metadata(doc_id, user_id, role)

        # 2. Remove Qdrant vectors for this doc_id only
        client = get_qdrant_client()
        delete_document(client, doc_id, QDRANT_COLLECTION)

        # 3. Remove from in-memory search & BM25 cache
        remove_doc_from_cache(doc_id)

        # 4. Clean up uploaded file artifacts if present
        meta_path = UPLOADS_DIR / f"{doc_id}.meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                stored_file = UPLOADS_DIR / meta.get("stored_filename", "")
                if stored_file.exists():
                    stored_file.unlink()
                meta_path.unlink()
            except Exception:
                pass

        st.session_state.pop(f"confirm_del_{doc_id}", None)
        st.success(f"Deleted '{doc_id}' and its vectors.")
        st.rerun()
    except PermissionError as exc:
        st.error(str(exc))
    except ConnectionError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Deletion failed: {exc}")


def _ingest_uploaded_file(uploaded_file, user_id: str, role: str, visibility: str) -> None:
    """
    Complete ingestion workflow with live progress and rollback on partial failure:
    1. Save file & extract text/metadata
    2. Split into chunks
    3. Generate 3072-dim Gemini embeddings
    4. Upsert vectors & metadata into Qdrant
    5. Store ownership/visibility in MongoDB
    6. Register in live search cache (immediately searchable)
    """
    doc_id = _sanitize_doc_id(uploaded_file.name, user_id)
    suffix = Path(uploaded_file.name).suffix.lower()
    stored_filename = f"{doc_id}{suffix}"
    stored_path = UPLOADS_DIR / stored_filename
    meta_path = UPLOADS_DIR / f"{doc_id}.meta.json"

    with st.status(f"Ingesting {uploaded_file.name}...", expanded=True) as status:
        try:
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            raw_bytes = uploaded_file.getvalue()
            if not raw_bytes:
                status.update(label=f"Failed: {uploaded_file.name} is empty.", state="error")
                st.error(f"'{uploaded_file.name}' is empty.")
                return

            status.write("1/5 Extracting text and page metadata...")
            stored_path.write_bytes(raw_bytes)
            pages = load_file(stored_path)
            if not pages or all(not p.page_content.strip() for p in pages):
                stored_path.unlink(missing_ok=True)
                status.update(label=f"Failed: No text in {uploaded_file.name}.", state="error")
                st.error(f"No extractable text found in '{uploaded_file.name}'.")
                return

            status.write(f"2/5 Splitting {len(pages)} page(s) into chunks...")
            chunks = chunk_documents(pages)
            if not chunks:
                stored_path.unlink(missing_ok=True)
                status.update(label=f"Failed: Could not chunk {uploaded_file.name}.", state="error")
                st.error(f"'{uploaded_file.name}' produced zero searchable chunks.")
                return

            for idx, chunk in enumerate(chunks):
                page = chunk.metadata.get("page", 1)
                chunk.metadata["doc_id"] = doc_id
                chunk.metadata["source"] = uploaded_file.name
                chunk.metadata["owner_id"] = user_id
                chunk.metadata["visibility"] = visibility
                chunk.metadata["latest"] = True
                chunk.metadata["chunk_id"] = f"{doc_id}-p{page}-c{idx}"

            status.write(f"3/5 Generating 3072-dim embeddings for {len(chunks)} chunk(s)...")
            vectors = embed_chunks(chunks)
            if len(vectors) != len(chunks):
                raise RuntimeError("Embedding count mismatch; aborting ingestion.")

            status.write(f"4/5 Indexing {len(vectors)} vector(s) and storing permissions...")
            client = get_qdrant_client()
            # Prevent duplicates if same user re-uploads the same filename
            delete_document(client, doc_id, QDRANT_COLLECTION)
            upserted = upsert_chunks(client, chunks, vectors, QDRANT_COLLECTION)
            if upserted != len(chunks):
                raise RuntimeError(f"Partial vector upsert ({upserted}/{len(chunks)}). Rolled back.")

            register_document_metadata(
                doc_id=doc_id,
                owner_id=user_id,
                display_name=uploaded_file.name,
                chunk_count=len(chunks),
                visibility=visibility,
            )

            meta_path.write_text(
                json.dumps(
                    {
                        "doc_id": doc_id,
                        "display_name": uploaded_file.name,
                        "stored_filename": stored_filename,
                        "owner_id": user_id,
                        "visibility": visibility,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            status.write("5/5 Updating live keyword and citation index...")
            register_chunks_in_cache(chunks)

            status.update(
                label=f"Indexed {uploaded_file.name} ({len(chunks)} chunks, {upserted} vectors)",
                state="complete",
                expanded=False,
            )
            st.success(
                f"Ready: **{uploaded_file.name}** — {len(chunks)} chunks / {upserted} vectors (`{doc_id}`)."
            )
        except Exception as exc:
            # Clean up partial state on any failure
            stored_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            status.update(label=f"Ingestion failed for {uploaded_file.name}", state="error")
            st.error(f"Ingestion failed for '{uploaded_file.name}': {exc}")
