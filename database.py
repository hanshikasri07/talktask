"""
database.py
-----------
Handles all persistence concerns for the Voice-to-Workflow suite:
  • SQLite  - audit_logs + cache tables
  • ChromaDB - vector store for PDF-based RAG
  • Huggingface Embeddings - used to embed PDF chunks before upsert
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import textwrap
import time
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Optional heavy imports – caught gracefully so the rest of the app still
# loads even if the user hasn't installed every dependency yet.
# ---------------------------------------------------------------------------
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SQLITE_PATH = DATA_DIR / "workflow.db"
CHROMA_DIR  = DATA_DIR / "chroma_store"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

COLLECTION_NAME = "pdf_documents"


# ===========================================================================
# SQLite helper – audit logs + key/value cache
# ===========================================================================

class LocalDB:
    """
    Thin wrapper around a SQLite database that provides:
      1. An `audit_logs` table for full execution history.
      2. A `cache` table used as a deterministic LLM-call cache.
    """

    def __init__(self, db_path: str | Path = SQLITE_PATH) -> None:
        self.db_path = str(db_path)
        self._init_schema()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Create tables if they don't exist yet."""
        ddl = """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            input_query TEXT    NOT NULL,
            agent_steps TEXT,
            output_data TEXT,
            status      TEXT    NOT NULL DEFAULT 'pending'
        );

        CREATE TABLE IF NOT EXISTS cache (
            key   TEXT UNIQUE NOT NULL,
            value TEXT        NOT NULL
        );
        """
        with self._connect() as conn:
            conn.executescript(ddl)

    # ------------------------------------------------------------------
    # Audit log API
    # ------------------------------------------------------------------

    def log_run(
        self,
        input_query: str,
        agent_steps: str | dict,
        output_data: str | dict,
        status: str = "success",
    ) -> int:
        """Insert a new audit log row; returns the new row id."""
        if isinstance(agent_steps, (dict, list)):
            agent_steps = json.dumps(agent_steps, indent=2)
        if isinstance(output_data, (dict, list)):
            output_data = json.dumps(output_data, indent=2)

        sql = """
        INSERT INTO audit_logs (timestamp, input_query, agent_steps, output_data, status)
        VALUES (datetime('now'), ?, ?, ?, ?)
        """
        with self._connect() as conn:
            cur = conn.execute(sql, (input_query, agent_steps, output_data, status))
            return cur.lastrowid  # type: ignore[return-value]

    def get_history(self, limit: int = 20) -> list[dict]:
        """Return the N most recent audit log entries."""
        sql = """
        SELECT id, timestamp, input_query, status, output_data
        FROM   audit_logs
        ORDER  BY id DESC
        LIMIT  ?
        """
        with self._connect() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get_run_by_id(self, run_id: int) -> Optional[dict]:
        """Fetch a full audit log row by primary key."""
        sql = "SELECT * FROM audit_logs WHERE id = ?"
        with self._connect() as conn:
            row = conn.execute(sql, (run_id,)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Cache API
    # ------------------------------------------------------------------

    @staticmethod
    def _make_cache_key(text: str) -> str:
        """Stable SHA-256 key from arbitrary string input."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def cache_set(self, raw_key: str, value: Any) -> None:
        """Persist a value (JSON-serialised) under a hashed key."""
        key = self._make_cache_key(raw_key)
        serialised = json.dumps(value) if not isinstance(value, str) else value
        sql = "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)"
        with self._connect() as conn:
            conn.execute(sql, (key, serialised))

    def cache_get(self, raw_key: str) -> Optional[Any]:
        """Retrieve and JSON-deserialise a cached value, or None."""
        key = self._make_cache_key(raw_key)
        sql = "SELECT value FROM cache WHERE key = ?"
        with self._connect() as conn:
            row = conn.execute(sql, (key,)).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return row["value"]

    def cache_clear(self) -> None:
        """Wipe all cached entries (useful during development)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM cache")


# ===========================================================================
# ChromaDB / RAG layer
# ===========================================================================

def _get_chroma_client() -> "chromadb.Client":
    """Return a persistent ChromaDB client pointed at CHROMA_DIR."""
    if not CHROMA_AVAILABLE:
        raise ImportError("chromadb is not installed. Run: pip install chromadb")
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def _get_collection() -> "chromadb.Collection":
    """Return (or create) the PDF documents collection."""
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split *text* into overlapping chunks of roughly *chunk_size* characters.
    Simple character-based splitter – good enough for business PDFs.
    """
    chunks: list[str] = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
    return chunks


def _embed_texts(texts: list[str], api_key: str) -> list[list[float]]:
    """
    Embed a list of strings using OpenAI text-embedding-3-small.
    Returns a list of float vectors matching len(texts).
    """
    if not EMBEDDINGS_AVAILABLE:
        raise ImportError("langchain-openai is not installed.")
    embedder = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=api_key,
    )
    return embedder.embed_documents(texts)


def upsert_pdf(file_path: str | Path, api_key: str, source_name: str = "") -> int:
    """
    Read a PDF, chunk its text, embed each chunk, and upsert into ChromaDB.

    Parameters
    ----------
    file_path   : Path to the PDF file on disk.
    api_key     : OpenAI API key for embeddings.
    source_name : Human-readable label stored in chunk metadata.

    Returns
    -------
    Number of chunks upserted.
    """
    if not PYPDF_AVAILABLE:
        raise ImportError("pypdf is not installed. Run: pip install pypdf")

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    # ---- Extract text ----
    reader = PdfReader(str(file_path))
    raw_text = "\n".join(
        page.extract_text() or "" for page in reader.pages
    )
    if not raw_text.strip():
        raise ValueError("Could not extract any text from the PDF.")

    # ---- Chunk ----
    chunks = _chunk_text(raw_text)
    if not chunks:
        raise ValueError("Chunking produced zero chunks.")

    # ---- Embed ----
    vectors = _embed_texts(chunks, api_key)

    # ---- Upsert into Chroma ----
    collection = _get_collection()
    label = source_name or file_path.name
    ids = [f"{label}__chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": label, "chunk_index": i} for i in range(len(chunks))]

    collection.upsert(
        ids=ids,
        embeddings=vectors,
        documents=chunks,
        metadatas=metadatas,
    )
    return len(chunks)


def query_context(query_text: str, api_key: str, top_k: int = 3) -> list[dict]:
    """
    Embed *query_text* and return the *top_k* most similar PDF chunks.

    Returns
    -------
    List of dicts with keys: 'text', 'source', 'score'.
    """
    collection = _get_collection()

    # Guard: collection might be empty
    count = collection.count()
    if count == 0:
        return []

    embedder = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=api_key,
    )
    query_vector = embedder.embed_query(query_text)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )

    passages: list[dict] = []
    docs      = results.get("documents", [[]])[0]
    metas     = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, distances):
        passages.append(
            {
                "text":   doc,
                "source": meta.get("source", "unknown"),
                "score":  round(1 - dist, 4),   # cosine similarity
            }
        )
    return passages


def list_indexed_sources() -> list[str]:
    """Return the unique source names currently stored in ChromaDB."""
    try:
        collection = _get_collection()
        if collection.count() == 0:
            return []
        result = collection.get(include=["metadatas"])
        sources = {m.get("source", "unknown") for m in result["metadatas"]}
        return sorted(sources)
    except Exception:
        return []


def delete_source(source_name: str) -> int:
    """Remove all chunks belonging to *source_name*. Returns chunks deleted."""
    collection = _get_collection()
    result = collection.get(
        where={"source": source_name},
        include=["metadatas"],
    )
    ids = result.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    return len(ids)
