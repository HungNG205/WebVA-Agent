"""Offline Hybrid RAG indexer: SQLite metadata, CWE->CAPEC->ATT&CK graph, BM25 & FAISS/NumPy."""

from __future__ import annotations

import json
import pickle
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

import numpy as np
from rank_bm25 import BM25Okapi

SourceKB = Literal["CWE", "CAPEC", "ATTACK", "OWASP_CS"]

try:  # pragma: no cover
    import faiss  # type: ignore[import-not-found]

    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False

# Preserves exact security tokens (CWE-89, CAPEC-66, T1190, T1552.001, .env, SQLITE_ERROR).
_SEC_TOKEN_RE = re.compile(r"\.?[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")


@dataclass
class KBChunk:
    """Single knowledge base chunk stored in SQLite, BM25, and vector index."""

    chunk_id: str
    source_kb: SourceKB
    section_title: str
    text: str
    cwe_ids: list[str] = field(default_factory=list)
    capec_ids: list[str] = field(default_factory=list)
    attack_ids: list[str] = field(default_factory=list)
    lang: str | None = None
    kb_version: str = "1.0"


def security_tokenize(text: str) -> list[str]:
    """Tokenize text while preserving security identifiers intact for BM25Okapi."""
    return [m.group(0).lower() for m in _SEC_TOKEN_RE.finditer(text or "")]


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize float32 row vectors so inner product equals exact Cosine Similarity (1.9)."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


class KBIndexer:
    """Builds and persists SQLite metadata, taxonomy graph, BM25, and FAISS/NumPy vector indexes."""

    def __init__(self, index_dir: str | Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.index_dir / "kb_metadata.sqlite"
        self.bm25_path = self.index_dir / "kb_bm25.pkl"
        self.faiss_path = self.index_dir / "kb_faiss.index"
        self.numpy_path = self.index_dir / "kb_vectors.npy"

    def build_lexical_and_graph(
        self,
        chunks: list[KBChunk],
        cwe_capec_edges: list[tuple[str, str]],
        capec_attack_edges: list[tuple[str, str]],
    ) -> dict[str, int]:
        """Build SQLite metadata, CWE->CAPEC->ATT&CK graph, and BM25Okapi index."""
        if self.db_path.exists():
            self.db_path.unlink()

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE chunks (
                    row_idx INTEGER PRIMARY KEY,
                    chunk_id TEXT UNIQUE NOT NULL,
                    source_kb TEXT NOT NULL,
                    section_title TEXT NOT NULL,
                    lang TEXT,
                    kb_version TEXT,
                    cwe_ids_json TEXT NOT NULL,
                    capec_ids_json TEXT NOT NULL,
                    attack_ids_json TEXT NOT NULL,
                    text TEXT NOT NULL
                );
                CREATE TABLE chunk_cwe_index (
                    cwe_id TEXT NOT NULL,
                    row_idx INTEGER NOT NULL,
                    PRIMARY KEY (cwe_id, row_idx)
                );
                CREATE INDEX idx_chunk_cwe ON chunk_cwe_index(cwe_id);
                CREATE INDEX idx_chunks_source ON chunks(source_kb);

                CREATE TABLE cwe_capec_graph (
                    cwe_id TEXT NOT NULL,
                    capec_id TEXT NOT NULL,
                    PRIMARY KEY (cwe_id, capec_id)
                );
                CREATE TABLE capec_attack_graph (
                    capec_id TEXT NOT NULL,
                    attack_id TEXT NOT NULL,
                    PRIMARY KEY (capec_id, attack_id)
                );
                CREATE TABLE kb_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

            counts: dict[str, int] = {"CWE": 0, "CAPEC": 0, "ATTACK": 0, "OWASP_CS": 0}
            tokenized_corpus: list[list[str]] = []
            seen_ids: set[str] = set()
            row_idx = 0

            for chunk in chunks:
                if chunk.chunk_id in seen_ids:
                    continue
                seen_ids.add(chunk.chunk_id)
                conn.execute(
                    """
                    INSERT INTO chunks
                    (row_idx, chunk_id, source_kb, section_title, lang, kb_version,
                     cwe_ids_json, capec_ids_json, attack_ids_json, text)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row_idx,
                        chunk.chunk_id,
                        chunk.source_kb,
                        chunk.section_title,
                        chunk.lang,
                        chunk.kb_version,
                        json.dumps(chunk.cwe_ids),
                        json.dumps(chunk.capec_ids),
                        json.dumps(chunk.attack_ids),
                        chunk.text,
                    ),
                )
                for cwe in chunk.cwe_ids:
                    conn.execute(
                        "INSERT OR IGNORE INTO chunk_cwe_index (cwe_id, row_idx) VALUES (?, ?)",
                        (cwe, row_idx),
                    )
                counts[chunk.source_kb] = counts.get(chunk.source_kb, 0) + 1
                tokenized_corpus.append(security_tokenize(chunk.text))
                row_idx += 1

            conn.executemany(
                "INSERT OR IGNORE INTO cwe_capec_graph (cwe_id, capec_id) VALUES (?, ?)",
                cwe_capec_edges,
            )
            conn.executemany(
                "INSERT OR IGNORE INTO capec_attack_graph (capec_id, attack_id) VALUES (?, ?)",
                capec_attack_edges,
            )
            conn.executemany(
                "INSERT OR REPLACE INTO kb_meta (key, value) VALUES (?, ?)",
                [
                    ("total_chunks", str(row_idx)),
                    ("counts_json", json.dumps(counts)),
                    ("lexical_built_at", datetime.now(timezone.utc).isoformat()),
                    ("vectors_built", "false"),
                    ("vector_backend", "none"),
                ],
            )
            conn.commit()
        finally:
            conn.close()

        bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        with self.bm25_path.open("wb") as fh:
            pickle.dump({"bm25": bm25, "corpus_size": len(tokenized_corpus)}, fh)

        return counts

    def build_vectors(
        self,
        embed_batch_fn: Callable[[list[str]], list[list[float]]],
        *,
        batch_size: int = 32,
        embed_max_chars: int = 1000,
        embedding_model: str = "qwen3-embedding:0.6b",
    ) -> tuple[str, int, int]:
        """Compute L2-normalized embeddings and persist FAISS IndexFlatIP + numpy matrix."""
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT row_idx, text FROM chunks ORDER BY row_idx ASC"
            ).fetchall()
        finally:
            conn.close()

        total = len(rows)
        if total == 0:
            raise ValueError("Cannot build vectors: metadata DB contains 0 chunks.")

        all_vecs: list[np.ndarray] = []
        for start in range(0, total, batch_size):
            batch_texts = [r[1][:embed_max_chars] for r in rows[start : start + batch_size]]
            batch_vecs = embed_batch_fn(batch_texts)
            if len(batch_vecs) != len(batch_texts):
                raise RuntimeError(
                    f"Embedding batch size mismatch: expected {len(batch_texts)}, got {len(batch_vecs)}"
                )
            all_vecs.append(np.asarray(batch_vecs, dtype=np.float32))

        mat = l2_normalize_rows(np.vstack(all_vecs))
        dims = int(mat.shape[1])
        np.save(self.numpy_path, mat)

        backend = "numpy"
        if HAS_FAISS and faiss is not None:  # pragma: no cover
            index = faiss.IndexFlatIP(dims)
            index.add(mat)
            faiss.write_index(index, str(self.faiss_path))
            backend = "faiss"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executemany(
                "INSERT OR REPLACE INTO kb_meta (key, value) VALUES (?, ?)",
                [
                    ("vectors_built", "true"),
                    ("vector_backend", backend),
                    ("embedding_model", embedding_model),
                    ("dimensions", str(dims)),
                    ("vectors_built_at", datetime.now(timezone.utc).isoformat()),
                ],
            )
            conn.commit()
        finally:
            conn.close()

        return backend, total, dims
